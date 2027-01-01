/*
 * Copyright © 2024 Imagination Technologies Ltd.
 *
 * SPDX-License-Identifier: MIT
 */

/**
 * \file pco_nir.c
 *
 * \brief NIR-specific functions.
 */

#include "nir/nir_builder.h"
#include "nir/nir_builtin_builder.h"
#include "nir/nir_lower_blend.h"
#include "nir/nir_xfb_info.h"
#include "pco.h"
#include "pco_internal.h"
#include "pvr_iface.h"
#include "pvr_limits.h"

#include <stdio.h>
#include "common/pvr_apple_options.h"

/* TODO: Spill only if needed rather than requiring on a threshold. */
/** Shared memory spill threshold (0.0f-1.0f). */
#define PCO_SHMEM_THRESHOLD (0.75f)

/** SPIR-V to NIR options. */
static const struct spirv_to_nir_options spirv_options = {
   .environment = NIR_SPIRV_VULKAN,

   .ubo_addr_format = nir_address_format_vec2_index_32bit_offset,
   .ssbo_addr_format = nir_address_format_vec2_index_32bit_offset,
   .phys_ssbo_addr_format = nir_address_format_2x32bit_global,
   .push_const_addr_format = nir_address_format_32bit_offset,
   .shared_addr_format = nir_address_format_32bit_offset,

   .min_ubo_alignment = PVR_UNIFORM_BUFFER_OFFSET_ALIGNMENT,
   .min_ssbo_alignment = PVR_STORAGE_BUFFER_OFFSET_ALIGNMENT,
};

/** NIR options. */
static const nir_shader_compiler_options nir_options = {
   .discard_is_demote = true,
   .has_imad32 = true,
   .float_mul_add32 = nir_float_muladd_support_has_ffma |
                      nir_float_muladd_support_fuse,

   .has_f2i32_rtne = true,
   .has_fused_comp_and_csel = true,

   .instance_id_includes_base_index = true,

   .lower_device_index_to_zero = true,

   .lower_fdiv = true,
   .lower_ffract = true,
   .lower_find_lsb = true,
   .lower_fquantize2f16 = true,
   .lower_flrp32 = true,
   .lower_fminmax_signed_zero = true,
   .lower_fmod = true,
   .lower_fpow = true,
   .lower_fsqrt = true,
   .lower_iadd_sat = true,
   .lower_ifind_msb = true,
   .lower_layer_fs_input_to_sysval = true,
   .lower_mul_2x32_64 = true,
   .compact_arrays = true,
   .scalarize_ddx = true,

   .lower_int64_options = ~0U,
   .lower_pack_64_2x32 = true,
   /*
    * apple-g4p (2026-12-06): pack_64_2x32_split / unpack_64_2x32_split_x / _y stay: they are what nir_lower_int64
    * makes, and lowered by nir_opt_algebraic they were 64-bit ops it lowered again (soft-fp64 shaders ran the opt
    * loop to its 1000-iteration cap, minutes a compile). pco_postprocess_nir folds unpack(pack(lo, hi)).
    */
   .lower_pack_64_2x32_split = false,
   .lower_unpack_64_2x32_split = false,
   /* apple-g4p (2026-12-06): 16-bit halves of a word as shifts / masks (16-bit storage, fp16 in 32 bits) */
   .lower_pack_32_2x16_split = true,
   .lower_unpack_32_2x16_split = true,
   /* apple-g4p (2027-01-01): byte / word extracts and inserts as shifts and masks (8 / 16-bit storage experiment) */
   .lower_extract_byte = true,
   .lower_extract_word = true,
   .lower_insert_byte = true,
   .lower_insert_word = true,

   .lower_interpolate_at = true,

   .lower_helper_invocation = true,

   .max_unroll_iterations = 16,
   .max_samples = 4,

   .io_options = nir_io_vectorizer_ignores_types,
};

/**
 * \brief Returns the SPIR-V to NIR options.
 *
 * \return The SPIR-V to NIR options.
 */
const struct spirv_to_nir_options *pco_spirv_options(void)
{
   return &spirv_options;
}

/**
 * \brief Returns the NIR options for a PCO compiler
 * context.
 *
 * \return The NIR options.
 */
const nir_shader_compiler_options *pco_nir_options(void)
{
   return &nir_options;
}

/**
 * \brief Returns the GLSL type size.
 *
 * \param[in] type Type.
 * \param[in] bindless Whether the access is bindless.
 * \return The size.
 */
static unsigned glsl_type_size(const struct glsl_type *type, UNUSED bool bindless)
{
   return glsl_count_attribute_slots(type, false);
}

/**
 * \brief Returns the vectorization with for a given instruction.
 *
 * \param[in] instr Instruction.
 * \param[in] data User data.
 * \return The vectorization width.
 */
static uint8_t vectorize_filter(const nir_instr *instr, UNUSED const void *data)
{
   if (instr->type == nir_instr_type_load_const)
      return 1;

   if (instr->type != nir_instr_type_alu)
      return 0;

   /* TODO */
   nir_alu_instr *alu = nir_instr_as_alu(instr);
   switch (alu->op) {
   default:
      break;
   }

   /* Basic for now. */
   return 2;
}

/**
 * \brief Filter for fragment shader inputs that need to be scalar.
 *
 * \param[in] instr Instruction.
 * \param[in] data User data.
 * \return True if the instruction was found.
 */
static bool frag_in_scalar_filter(const nir_intrinsic_instr *intr,
                                  const void *data)
{
   nir_shader *nir = (nir_shader *)data;

   if (intr->intrinsic != nir_intrinsic_load_input &&
       intr->intrinsic != nir_intrinsic_load_interpolated_input) {
      return false;
   }

   gl_varying_slot location = nir_intrinsic_io_semantics(intr).location;
   if (location == VARYING_SLOT_POS)
      return true;

   nir_variable *var =
      nir_find_variable_with_location(nir, nir_var_shader_in, location);
   assert(var);

   enum glsl_interp_mode interp_mode = var->data.interpolation;

   if (intr->intrinsic == nir_intrinsic_load_interpolated_input) {
      nir_intrinsic_instr *bary = nir_src_as_intrinsic(intr->src[0]);
      assert(bary);

      interp_mode = nir_intrinsic_interp_mode(bary);
   }

   if (interp_mode == INTERP_MODE_FLAT)
      return true;

   return false;
}

static void
shared_var_info(const struct glsl_type *type, unsigned *size, unsigned *align)
{
   assert(glsl_type_is_vector_or_scalar(type));

   uint32_t comp_size =
      glsl_type_is_boolean(type) ? 4 : glsl_get_bit_size(type) / 8;
   unsigned length = glsl_get_vector_elements(type);
   *size = comp_size * length, *align = comp_size;
}

/**
 * \brief Checks whether two varying variables are the same.
 *
 * \param[in] out_var The first varying being compared.
 * \param[in] in_var The second varying being compared.
 * \return True if the varyings match.
 */
static bool varyings_match(nir_variable *out_var, nir_variable *in_var)
{
   return in_var->data.location == out_var->data.location &&
          in_var->data.location_frac == out_var->data.location_frac &&
          in_var->type == out_var->type;
}

/**
 * \brief Gather fragment shader data pass.
 *
 * \param[in] b NIR builder.
 * \param[in] intr NIR intrinsic instruction.
 * \param[in,out] cb_data Callback data.
 * \return True if the shader was modified (always return false).
 */
static bool gather_fs_data_pass(struct nir_builder *b,
                                nir_intrinsic_instr *intr,
                                void *cb_data)
{
   pco_data *data = cb_data;

   switch (intr->intrinsic) {
   /* Check whether the shader accesses z/w. */
   case nir_intrinsic_load_input:
   case nir_intrinsic_load_interpolated_input: {
      struct nir_io_semantics io_semantics = nir_intrinsic_io_semantics(intr);
      if (io_semantics.location != VARYING_SLOT_POS)
         return false;

      unsigned component = nir_intrinsic_component(intr);
      unsigned chans = intr->def.num_components;
      assert(component == 2 || chans == 1);

      data->fs.uses.z |= (component == 2);
      data->fs.uses.w |= (component + chans > 3);
      break;
   }

   case nir_intrinsic_load_fs_coeffs_pco: {
      struct nir_io_semantics io_semantics = nir_intrinsic_io_semantics(intr);
      b->shader->info.inputs_read |= BITFIELD64_BIT(io_semantics.location);

      if (io_semantics.location != VARYING_SLOT_POS)
         return false;

      unsigned component = nir_intrinsic_component(intr);
      data->fs.uses.z |= (component == 2);
      data->fs.uses.w |= (component == 3);
      break;
   }

   case nir_intrinsic_load_blend_const_color_rgba:
   case nir_intrinsic_load_blend_const_color_r_float:
   case nir_intrinsic_load_blend_const_color_g_float:
   case nir_intrinsic_load_blend_const_color_b_float:
   case nir_intrinsic_load_blend_const_color_a_float:
      data->fs.blend_consts_needed |=
         pco_nir_blend_load_to_mask(intr->intrinsic);
      break;

   case nir_intrinsic_load_front_face_op_pco:
      BITSET_SET(b->shader->info.system_values_read, SYSTEM_VALUE_FRONT_FACE);
      break;

   /*
    * apple-g4p (2026-12-10): a fragment program that reads its outputs (an on-chip input attachment, blending)
    * loads the tile: a framebuffer fetch, so the draw is not opaque (pass type from uses.fbfetch). On-chip input
    * attachments did not count (their load_output has no fb_fetch_output semantic): as opaque, hidden surface
    * removal dropped a vkCmdClearAttachments under the draw, which then read the value from before the clear
    * (Vulkan renderpasses *.input.*.self_dep_clear_draw*).
    */
   case nir_intrinsic_load_output:
      if (data->fs.apple)
         b->shader->info.fs.uses_fbfetch_output = true;
      break;

   default:
      break;
   }

   return false;
}

/**
 * \brief Gathers fragment shader data.
 *
 * \param[in] nir NIR shader.
 * \param[in,out] data Shader data.
 */
static void gather_fs_data(nir_shader *nir, pco_data *data)
{
   nir_shader_intrinsics_pass(nir, gather_fs_data_pass, nir_metadata_all, data);

   /*
    * apple-g4p (9.69): w always (the A8 encoder iterates noperspective varyings as perspective ones, dividing by the
    * W coefficients at 0: without w those held the varying itself; Zink's blit read-backs of R8 / RG / R32 targets
    * came out black, g4pvk G4PVK_NP=1 202/4096).
    */
   if (data->fs.apple) {
      /*
       * flat inputs too: without w the first flat varying sits in the W slot and the others read v / (that
       * varying) (g4pvk flat probes: v0 x inf, v1 / 1, v2 / 2). That broke integer flat varyings only while
       * they went as raw bits; they go as exact float halves now (apple_split_int_flat).
       */
      nir_foreach_shader_in_variable (var, nir) {
         if (var->data.interpolation == INTERP_MODE_NOPERSPECTIVE ||
             (var->data.interpolation == INTERP_MODE_FLAT && var->data.location >= VARYING_SLOT_VAR0))
            data->fs.uses.w = true;
      }
   }

   /* If any inputs use smooth shading, then w is needed. */
   if (!data->fs.uses.w) {
      nir_foreach_shader_in_variable (var, nir) {
         if (var->data.interpolation > INTERP_MODE_SMOOTH)
            continue;

         data->fs.uses.w = true;
         break;
      }
   }

   data->fs.uses.fbfetch = nir->info.fs.uses_fbfetch_output;
   data->fs.uses.fbfetch |= data->fs.meta_present.color_write_enable;
   /*
    * apple-g4p (2026-12-11): a colour target the draw does not write (write mask 0: nir_lower_blend drops the store)
    * keeps what is under the draw, so the draw is not opaque: as opaque, hidden surface removal dropped the earlier
    * draws' colour and the tile kept the clear (renderpass1 low_resolution_z.blend.color_masked_after_color_depth).
    */
   if (data->fs.apple) {
      for (unsigned u = 0; u < ARRAY_SIZE(data->fs.blend_opts.rt); u++)
         if (data->fs.blend_opts.rt[u].format != PIPE_FORMAT_NONE && !data->fs.blend_opts.rt[u].colormask)
            data->fs.uses.fbfetch = true;
   }

   data->fs.uses.sample_shading |= nir->info.fs.uses_sample_shading;
   data->fs.uses.sample_shading |= data->fs.uses.sample_locations;
}

static void gather_vs_xfb_data(nir_shader *nir, pco_vs_data *vs_data)
{
   if (nir->info.internal)
      return;

   nir_gather_xfb_info_from_intrinsics(nir);
   if (!nir->xfb_info)
      return;

   unsigned xfb_info_size = nir_xfb_info_size(nir->xfb_info->output_count);
   vs_data->xfb_info = rzalloc_size(NULL, xfb_info_size);
   memcpy(vs_data->xfb_info, nir->xfb_info, xfb_info_size);
}

/**
 * \brief Gathers vertex shader data.
 *
 * \param[in] nir NIR shader.
 * \param[in,out] data Shader data.
 */
static void gather_vs_data(nir_shader *nir, pco_data *data)
{
   pco_vs_data *vs_data = &data->vs;
   gather_vs_xfb_data(nir, vs_data);

   vs_data->clip_count = nir->info.clip_distance_array_size;
   vs_data->cull_count = nir->info.cull_distance_array_size;
}

/**
 * \brief Gathers compute shader data.
 *
 * \param[in] nir NIR shader.
 * \param[in,out] data Shader data.
 */
static void gather_cs_data(nir_shader *nir, pco_data *data)
{
   for (unsigned u = 0; u < ARRAY_SIZE(data->cs.workgroup_size); ++u)
      data->cs.workgroup_size[u] = nir->info.workgroup_size[u];
}

/**
 * \brief Checks whether a NIR intrinsic op is atomic.
 *
 * \param[in] op The NIR intrinsic op.
 * \return True if the intrinsic op is atomic, else false.
 */
/* TODO: what about emulated atomic ops? */
static inline bool intr_op_is_atomic(nir_intrinsic_op op)
{
   switch (op) {
   case nir_intrinsic_ssbo_atomic:
   case nir_intrinsic_shared_atomic:
   case nir_intrinsic_shared_atomic_swap:
   case nir_intrinsic_global_atomic_pco:
      return true;

   default:
      break;
   }
   return false;
}

static void gather_common_store_data(nir_intrinsic_instr *intr,
                                     pco_common_data *common)
{
   nir_src *offset_src;
   unsigned num_components;
   switch (intr->intrinsic) {
   case nir_intrinsic_load_push_constant:
      offset_src = &intr->src[0];
      num_components = intr->def.num_components;
      break;

   default:
      return;
   }

   if (nir_src_is_const(*offset_src))
      common->push_consts.apple_const_end =
         MAX2(common->push_consts.apple_const_end, nir_src_as_uint(*offset_src) + num_components);
   if (nir_src_is_const(*offset_src) && common->push_consts.used != ~0U) {
      unsigned offset = nir_src_as_uint(*offset_src);
      common->push_consts.used =
         MAX2(common->push_consts.used, offset + num_components);
   } else {
      common->push_consts.used = ~0U;
   }
}

/**
 * \brief Gather common data pass.
 *
 * \param[in] b NIR builder.
 * \param[in] intr NIR intrinsic instruction.
 * \param[in,out] cb_data Callback data.
 * \return True if the shader was modified (always return false).
 */
static bool gather_common_data_pass(UNUSED struct nir_builder *b,
                                    nir_intrinsic_instr *intr,
                                    void *cb_data)
{
   pco_data *data = cb_data;
   data->common.uses.atomics |= intr_op_is_atomic(intr->intrinsic);
   gather_common_store_data(intr, &data->common);

   return false;
}

/**
 * \brief Gathers data common to all shader stages.
 *
 * \param[in] nir NIR shader.
 * \param[in,out] data Shader data.
 */
static void gather_common_data(nir_shader *nir, pco_data *data)
{
   nir_shader_intrinsics_pass(nir,
                              gather_common_data_pass,
                              nir_metadata_all,
                              data);

   data->common.scratch = nir->scratch_size;
}

/**
 * \brief Gathers shader data.
 *
 * \param[in] nir NIR shader.
 * \param[in,out] data Shader data.
 */
static void gather_data(nir_shader *nir, pco_data *data)
{
   gather_common_data(nir, data);

   switch (nir->info.stage) {
   case MESA_SHADER_FRAGMENT:
      return gather_fs_data(nir, data);

   case MESA_SHADER_VERTEX:
      return gather_vs_data(nir, data);

   case MESA_SHADER_COMPUTE:
      return gather_cs_data(nir, data);

   default:
      break;
   }

   UNREACHABLE("");
}

static inline bool is_inline_ubo(unsigned desc_set,
                                 unsigned binding,
                                 const pco_common_data *common)
{
   assert(desc_set < ARRAY_SIZE(common->desc_sets));
   const pco_descriptor_set_data *desc_set_data = &common->desc_sets[desc_set];
   assert(desc_set_data->bindings && binding < desc_set_data->binding_count);

   const pco_binding_data *binding_data = &desc_set_data->bindings[binding];
   return binding_data->is_inline_ubo;
}

static bool should_vectorize_mem_cb(unsigned align_mul,
                                    unsigned align_offset,
                                    unsigned bit_size,
                                    unsigned num_components,
                                    int64_t hole_size,
                                    nir_intrinsic_instr *low,
                                    nir_intrinsic_instr *high,
                                    void *data)
{
   /* Don't bother with derefs, only try to vectorize after we're lowered. */
   switch (low->intrinsic) {
   case nir_intrinsic_global_atomic:
   case nir_intrinsic_ssbo_atomic:

   case nir_intrinsic_load_global:
   case nir_intrinsic_load_ssbo:
   case nir_intrinsic_load_ubo:

   case nir_intrinsic_store_global:
   case nir_intrinsic_store_ssbo:
      break;

   default:
      return false;
   }

   if (bit_size > 32 || hole_size > 0)
      return false;

   if (!nir_num_components_valid(num_components))
      return false;

   /* apple-g4p (2026-12-08): at most four words an access (apple_mem_access_size_align) */
   if (num_components > 4 && !g4p_opt(MEMVEC16))
      return false;

   if (low->intrinsic == nir_intrinsic_load_ubo) {
      const pco_common_data *common = data;
      unsigned desc_set;
      unsigned binding;

      nir_scalar scalar = nir_scalar_resolved(low->src[0].ssa, 0);
      uint32_t packed_desc = nir_scalar_as_uint(scalar);

      pco_unpack_desc(packed_desc, &desc_set, &binding);
      return !is_inline_ubo(desc_set, binding, common);
   }

   return true;
}

static bool apple_div64_filter(const nir_instr *instr, UNUSED const void *data)
{
   if (instr->type != nir_instr_type_alu)
      return false;

   const nir_alu_instr *alu = nir_instr_as_alu((nir_instr *)instr);
   switch (alu->op) {
   case nir_op_idiv:
   case nir_op_udiv:
   case nir_op_imod:
   case nir_op_umod:
   case nir_op_irem:
      return alu->def.bit_size == 64;
   default:
      return false;
   }
}

/* apple-g4p (2026-12-06): a pass, named on stderr when it still makes progress near the loop cap */
#define APPLE_OPT_PASS(...)                                                                                            \
   do {                                                                                                                \
      bool _p = false;                                                                                                 \
      NIR_PASS(_p, nir, __VA_ARGS__);                                                                                  \
      if (_p && count > 995)                                                                                           \
         fprintf(stderr, "pco opt loop %u: %s\n", count, #__VA_ARGS__);                                               \
      progress |= _p;                                                                                                  \
   } while (0)

static bool apple_lower_f16_conv(nir_builder *b, nir_alu_instr *alu, UNUSED void *data);
static bool apple_lower_scmp64(nir_builder *b, nir_alu_instr *alu, UNUSED void *data);

/*
 * apple-g4p (2026-12-30): an [[unroll]] hint unrolls a loop whatever its size (nir_opt_loop_unroll). Past the cap
 * (NIR instruction cost x trip count, G4P_UNROLLCAP, default 6144 as pvr_poly's) the hint is dropped and the usual
 * limits decide. NIR's cost counts a sample as one instruction, before the A8's texture lowering: Vulkan
 * image_robustness *unroll* 3d / 2d_array (21 trips, cost 378..501 each) unrolled to 111416 values, 90 s of register
 * allocation per compile on the laptop, past the CTS's 90 s per case on the phone. G4P_NOUNROLLCAP=1: every hint kept.
 */
static void apple_cap_forced_unroll_list(struct exec_list *list, uint64_t cap)
{
   foreach_list_typed (nir_cf_node, node, node, list) {
      if (node->type == nir_cf_node_if) {
         nir_if *nif = nir_cf_node_as_if(node);
         apple_cap_forced_unroll_list(&nif->then_list, cap);
         apple_cap_forced_unroll_list(&nif->else_list, cap);
      } else if (node->type == nir_cf_node_loop) {
         nir_loop *loop = nir_cf_node_as_loop(node);
         const nir_loop_info *li = loop->info;
         apple_cap_forced_unroll_list(&loop->body, cap);
         if (loop->control == nir_loop_control_unroll && li && li->max_trip_count &&
             (uint64_t)li->instr_cost * li->max_trip_count > cap)
            loop->control = nir_loop_control_none;
      }
   }
}

static void apple_cap_forced_unroll(nir_shader *nir)
{
   if (g4p_opt(NOUNROLLCAP))
      return;
   const uint64_t cap = g4p_opt(UNROLLCAP) ? strtoull(g4p_opt(UNROLLCAP), NULL, 0) : 6144;
   nir_foreach_function_impl (impl, nir) {
      nir_metadata_require(impl, nir_metadata_loop_analysis, nir_var_all, false);
      apple_cap_forced_unroll_list(&impl->body, cap);
   }
}

static void pco_nir_opt(pco_ctx *ctx, nir_shader *nir, pco_data *data, bool algebraic)
{
   bool progress;

   unsigned count = 0;
   do {
      progress = false;

      if (count++ > 1000) {
         printf("WARNING! Infinite opt loop!\n");
         break;
      }

      APPLE_OPT_PASS(nir_shrink_vec_array_vars, nir_var_function_temp);
      APPLE_OPT_PASS(nir_opt_deref);

      bool progress_opt_memcpy = false;
      NIR_PASS(progress_opt_memcpy, nir, nir_opt_memcpy);
      progress |= progress_opt_memcpy;

      if (progress_opt_memcpy)
         APPLE_OPT_PASS(nir_split_var_copies);

      APPLE_OPT_PASS(nir_lower_vars_to_ssa);

      if (!nir->info.var_copies_lowered)
         APPLE_OPT_PASS(nir_opt_find_array_copies);
      APPLE_OPT_PASS(nir_opt_copy_prop_vars);
      APPLE_OPT_PASS(nir_opt_dead_write_vars);

      APPLE_OPT_PASS(nir_opt_copy_prop);
      APPLE_OPT_PASS(nir_opt_remove_phis);
      APPLE_OPT_PASS(nir_opt_dce);
      APPLE_OPT_PASS(nir_opt_dead_cf);
      APPLE_OPT_PASS(nir_opt_cse);
      APPLE_OPT_PASS(nir_opt_if, nir_opt_if_optimize_phi_true_false);
      nir_opt_peephole_select_options peep_opts = {
         .limit = 64,
         .expensive_alu_ok = true,
      };
      APPLE_OPT_PASS(nir_opt_peephole_select, &peep_opts);

      /*
       * apple-g4p (2026-12-06): 64-bit float ops the passes above made (fabs / compares / fmul of a lowered double)
       * in software again, before the 64-bit integer lowering (the driver's soft-fp64 hook, pvr_fp64.c)
       */
      APPLE_OPT_PASS(nir_shader_alu_pass, apple_lower_scmp64, nir_metadata_control_flow, NULL);
      if (pco_lower_fp64_hook)
         APPLE_OPT_PASS(pco_lower_fp64_hook);

      /*
       * apple-g4p (2026-12-27): 64-bit divisions one component at a time: nir_lower_int64 runs the 64 steps of every
       * component side by side, all their values live at once (spirv_assembly.type.vec4.i64.rem_vert: past the 96
       * registers above r31).
       */
      APPLE_OPT_PASS(nir_lower_alu_to_scalar, apple_div64_filter, NULL);
      APPLE_OPT_PASS(nir_lower_int64);
      APPLE_OPT_PASS(nir_shader_alu_pass, apple_lower_f16_conv, nir_metadata_control_flow, NULL);

      APPLE_OPT_PASS(nir_opt_phi_precision);
      APPLE_OPT_PASS(nir_lower_alu);
      APPLE_OPT_PASS(pco_nir_lower_alu);
      APPLE_OPT_PASS(nir_lower_pack);

      if (algebraic) {
         APPLE_OPT_PASS(nir_opt_algebraic);
         APPLE_OPT_PASS(pco_nir_lower_algebraic);
      }

      APPLE_OPT_PASS(nir_opt_constant_folding);

      nir_load_store_vectorize_options vectorize_opts = {
         .modes = nir_var_mem_ubo | nir_var_mem_ssbo | nir_var_mem_global,
         .callback = should_vectorize_mem_cb,
         .cb_data = &data->common,
      };

      if (data->common.robust_buffer_access)
         vectorize_opts.robust_modes = nir_var_mem_ubo | nir_var_mem_ssbo;

      APPLE_OPT_PASS(nir_opt_load_store_vectorize, &vectorize_opts);

      APPLE_OPT_PASS(nir_opt_shrink_stores, false);
      APPLE_OPT_PASS(nir_opt_shrink_vectors, true);

      APPLE_OPT_PASS(nir_opt_loop);
      APPLE_OPT_PASS(nir_lower_alu_to_scalar, NULL, NULL);
      APPLE_OPT_PASS(nir_opt_undef);
      apple_cap_forced_unroll(nir);
      APPLE_OPT_PASS(nir_opt_loop_unroll);
   } while (progress);
}

static bool check_mem_writes(nir_builder *b,
                             nir_intrinsic_instr *intr,
                             UNUSED void *cb_data)
{
   b->shader->info.writes_memory |= nir_intrinsic_writes_external_memory(intr);
   return false;
}

/**
 * \brief Runs pre-processing passes on a NIR shader.
 *
 * \param[in] ctx PCO compiler context.
 * \param[in,out] nir NIR shader.
 * \param[in,out] data Shader data.
 */
/*
 * apple-g4p (9.69): the A8 dispatch writes no coefficient registers, so gl_NumWorkGroups comes from three dwords the
 * driver keeps after the push constants (PVR_APPLE_NUM_WGS_OFFSET)
 */
/*
 * apple-g4p (2026-12-07): loads moved down to right before their first use in their block, bottom-up, when nothing
 * between can change what they read. A buffer load (load_ssbo / load_global) moves past shared-memory work, a
 * shared load past buffer / global work (the two never alias); neither past a barrier, an atomic or a store of its
 * own kind, an image store, or anything else with side effects. vec / mov ALU sink too, so a store's gathered data
 * is assembled next to the store. nir_opt_move leaves such loads in place unless they may reorder (read-only +
 * restrict). A whole struct array copied between a buffer and shared memory (glslang: one load, one store per
 * direction) otherwise loads every element first and keeps them all live (Vulkan glsl.atomic_operations.
 * *_compute_shared: 145 values each way, register allocation refused). G4P_NOSINKBUF=1: off.
 */
enum apple_sink_kind { APPLE_SINK_NONE, APPLE_SINK_BUFFER, APPLE_SINK_SHARED, APPLE_SINK_ALU };

static enum apple_sink_kind apple_sink_kind(nir_instr *instr)
{
   if (instr->type == nir_instr_type_alu) {
      const nir_op op = nir_instr_as_alu(instr)->op;
      return nir_op_is_vec_or_mov(op) ? APPLE_SINK_ALU : APPLE_SINK_NONE;
   }
   if (instr->type != nir_instr_type_intrinsic)
      return APPLE_SINK_NONE;
   switch (nir_instr_as_intrinsic(instr)->intrinsic) {
   case nir_intrinsic_load_ssbo:
   case nir_intrinsic_load_global:
      return APPLE_SINK_BUFFER;
   case nir_intrinsic_load_shared:
      return APPLE_SINK_SHARED;
   default:
      return APPLE_SINK_NONE;
   }
}

/* may a load of @kind move past @instr? */
static bool apple_sink_safe_between(nir_instr *instr, enum apple_sink_kind kind)
{
   if (kind == APPLE_SINK_ALU)
      return true;
   if (instr->type != nir_instr_type_intrinsic)
      return instr->type != nir_instr_type_call;
   nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
   switch (intr->intrinsic) {
   case nir_intrinsic_store_shared:
      return kind == APPLE_SINK_BUFFER;
   case nir_intrinsic_store_ssbo:
   case nir_intrinsic_store_global:
      return kind == APPLE_SINK_SHARED;
   case nir_intrinsic_load_shared:
   case nir_intrinsic_load_ssbo:
   case nir_intrinsic_load_global:
      return true;
   default:
      return nir_intrinsic_infos[intr->intrinsic].flags & NIR_INTRINSIC_CAN_ELIMINATE;
   }
}

static bool apple_sink_buffer_loads(nir_shader *nir)
{
   bool progress = false;
   nir_foreach_function_impl (impl, nir) {
      bool impl_progress = false;
      nir_foreach_block (block, impl) {
         nir_metadata_require(impl, nir_metadata_instr_index);
         nir_foreach_instr_reverse_safe (instr, block) {
            const enum apple_sink_kind kind = apple_sink_kind(instr);
            if (kind == APPLE_SINK_NONE)
               continue;
            nir_def *def = nir_instr_def(instr);
            /* the first use: in this block, not a phi or an if condition */
            nir_instr *first = NULL;
            bool ok = def != NULL;
            if (ok) {
               nir_foreach_use_including_if (src, def) {
                  if (nir_src_is_if(src)) {
                     ok = false;
                     break;
                  }
                  nir_instr *u = nir_src_use_instr(src);
                  if (u->block != block || u->type == nir_instr_type_phi) {
                     ok = false;
                     break;
                  }
                  if (!first || u->index < first->index)
                     first = u;
               }
            }
            if (!ok || !first || nir_instr_next(instr) == first)
               continue;
            for (nir_instr *i = nir_instr_next(instr); i != first; i = nir_instr_next(i)) {
               if (!apple_sink_safe_between(i, kind)) {
                  ok = false;
                  break;
               }
            }
            if (!ok)
               continue;
            nir_instr_move(nir_before_instr(first), instr);
            impl_progress = true;
            /* the instruction indices are stale after a move: recomputed before the next first-use search */
            nir_progress(true, impl, nir_metadata_control_flow);
            nir_metadata_require(impl, nir_metadata_instr_index);
         }
      }
      nir_progress(impl_progress, impl, nir_metadata_control_flow);
      progress |= impl_progress;
   }
   return progress;
}

/*
 * apple-g4p (2026-12-27): a vertex program that reads many values from read-only memory and uses them in more than one
 * block loads them again in each: poly's rasterisation vertex program loads every varying, stores them for transform
 * feedback behind a branch, then writes them as outputs. All of them stayed live across the branch, and with their
 * homes that is more than the 96 registers above r31 hold (KHR tessellation max_in_out_attributes, 16 vec4: refused).
 * The addresses are computed again as well (ALU down to other instructions' values), else those stay live instead.
 * Only from 48 such components on. G4P_NOLOADREMAT=1: off.
 */
#define APPLE_LOAD_REMAT_COMPS 48

static bool apple_remat_load_cand(nir_instr *instr)
{
   if (instr->type != nir_instr_type_intrinsic)
      return false;
   nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
   if ((intr->intrinsic != nir_intrinsic_load_global && intr->intrinsic != nir_intrinsic_load_global_2x32) ||
       !nir_intrinsic_can_reorder(intr))
      return false;
   bool other = false;
   nir_foreach_use_including_if (src, &intr->def) {
      if (nir_src_is_if(src) || nir_src_use_instr(src)->type == nir_instr_type_phi)
         return false;
      other |= nir_src_use_instr(src)->block != instr->block;
   }
   return other;
}

struct apple_remat_load_ctx {
   nir_shader *nir;
   nir_block *block;
   nir_cursor cursor;
   struct hash_table *map; /* def -> its copy in this block */
};

static nir_def *apple_remat_load_clone(struct apple_remat_load_ctx *c, nir_def *def, bool root);

static bool apple_remat_load_src(nir_src *src, void *data)
{
   nir_src_rewrite(src, apple_remat_load_clone(data, src->ssa, false));
   return true;
}

static nir_def *apple_remat_load_clone(struct apple_remat_load_ctx *c, nir_def *def, bool root)
{
   nir_instr *instr = nir_def_instr(def);
   if (!root && ((instr->type != nir_instr_type_alu && instr->type != nir_instr_type_load_const) ||
                 instr->block == c->block))
      return def;
   struct hash_entry *e = _mesa_hash_table_search(c->map, def);
   if (e)
      return e->data;
   nir_instr *copy = nir_instr_clone(c->nir, instr);
   /* the sources first: their copies go before this one */
   nir_instr_insert(c->cursor, copy);
   c->cursor = nir_before_instr(copy);
   nir_foreach_src(copy, apple_remat_load_src, c);
   c->cursor = nir_after_instr(copy);
   nir_def *nd = nir_instr_def(copy);
   _mesa_hash_table_insert(c->map, def, nd);
   return nd;
}

struct apple_remat_load_use {
   struct apple_remat_load_ctx *c;
   struct set *cands;
};

/* a use of a candidate outside the load's block reads the copy made in the use's block */
static bool apple_remat_load_use(nir_src *src, void *data)
{
   struct apple_remat_load_use *u = data;
   if (nir_def_instr(src->ssa)->block != u->c->block && _mesa_set_search(u->cands, src->ssa))
      nir_src_rewrite(src, apple_remat_load_clone(u->c, src->ssa, true));
   return true;
}

static bool apple_remat_loads(nir_shader *nir)
{
   bool progress = false;
   nir_foreach_function_impl (impl, nir) {
      unsigned comps = 0;
      nir_foreach_block (block, impl) {
         nir_foreach_instr (instr, block)
            comps += apple_remat_load_cand(instr) ? nir_instr_def(instr)->num_components : 0;
      }
      if (comps < APPLE_LOAD_REMAT_COMPS) {
         nir_no_progress(impl);
         continue;
      }
      struct set *cands = _mesa_pointer_set_create(NULL);
      nir_foreach_block (block, impl) {
         nir_foreach_instr (instr, block) {
            if (apple_remat_load_cand(instr))
               _mesa_set_add(cands, nir_instr_def(instr));
         }
      }
      nir_foreach_block (block, impl) {
         struct apple_remat_load_ctx c = { nir, block, .map = _mesa_pointer_hash_table_create(NULL) };
         nir_foreach_instr_safe (instr, block) {
            c.cursor = nir_before_instr(instr);
            struct apple_remat_load_use u = { &c, cands };
            nir_foreach_src(instr, apple_remat_load_use, &u);
         }
         _mesa_hash_table_destroy(c.map, NULL);
      }
      _mesa_set_destroy(cands, NULL);
      progress = true;
      nir_progress(true, impl, nir_metadata_control_flow);
   }
   return progress;
}

/* nir_lower_clip_halfz for output intrinsics (vectorised: the position is one store) */
static bool apple_lower_clip_halfz(nir_builder *b, nir_intrinsic_instr *intr, UNUSED void *data)
{
   if (intr->intrinsic != nir_intrinsic_store_output ||
       nir_intrinsic_io_semantics(intr).location != VARYING_SLOT_POS)
      return false;
   if (nir_intrinsic_component(intr) != 0 || intr->src[0].ssa->num_components != 4) {
      mesa_loge("pco/apple: position not written as one vec4: its z is not converted (depth clip control)");
      return false;
   }
   b->cursor = nir_before_instr(&intr->instr);
   nir_def *pos = intr->src[0].ssa;
   nir_def *z = nir_fmul_imm(b, nir_fadd(b, nir_channel(b, pos, 2), nir_channel(b, pos, 3)), 0.5f);
   nir_src_rewrite(&intr->src[0], nir_vector_insert_imm(b, pos, z, 2));
   return true;
}

/* the acquire barriers pco_nir_lower_barriers kept for the pass above */
static bool apple_drop_barriers(UNUSED nir_builder *b, nir_intrinsic_instr *intr, UNUSED void *data)
{
   if (intr->intrinsic != nir_intrinsic_barrier)
      return false;
   nir_instr_remove(&intr->instr);
   return true;
}

static bool apple_lower_num_wgs(nir_builder *b, nir_intrinsic_instr *intr, void *data)
{
   nir_def **ids = (nir_def **)((pco_data *)data)->common.apple_wg_ids;
   if ((intr->intrinsic != nir_intrinsic_load_num_workgroups && intr->intrinsic != nir_intrinsic_load_workgroup_id) ||
       intr->def.bit_size != 32 || (ids && &intr->def == ids[1]) ||
       (intr->intrinsic == nir_intrinsic_load_workgroup_id && !ids))
      return false;
   b->cursor = nir_before_instr(&intr->instr);
   nir_def *n = nir_load_push_constant(b, 3, 32, nir_imm_int(b, PVR_APPLE_NUM_WGS_OFFSET), .base = 0,
                                       .range = PVR_APPLE_NUM_WGS_OFFSET + 12);
   nir_def *v = n;
   if (intr->intrinsic == nir_intrinsic_load_workgroup_id) {
      /* the IDs rebuilt once at the entry (apple_build_wg_ids) */
      v = ids[0];
   }
   nir_def_replace(&intr->def, nir_trim_vector(b, v, intr->def.num_components));
   ((pco_data *)data)->common.apple_num_wgs = true;
   return true;
}

/*
 * apple-g4p (9.69): with a linear dispatch (X * Y * Z groups in x, pvr_compute_update_kernel_apple: programs with a
 * workgroup barrier, G4P_NOWG3D) y / z come from the count. Built once at the entry, the divisions behind a uniform
 * branch: a 1-D dispatch (Y * Z == 1) takes the index as is. Else the kick forwards all three (apple_wg3d).
 */
__thread bool pco_apple_no_wg3d;

/*
 * apple-g4p (2026-12-22): may the program take y / z from the kick? Not with a workgroup barrier past one task (or
 * the shared-memory clearing that adds one): the barrier kicks (pco_nir_lower_barriers) keep their word in common
 * dwords 0..3, where the grid kick puts x / y / z. Decided before the barrier lowering, so any barrier counts.
 */
static bool apple_wg3d_ok(nir_shader *nir)
{
   if (pco_apple_no_wg3d || g4p_opt(NOWG3D))
      return false;
   const unsigned wg = nir->info.workgroup_size[0] * nir->info.workgroup_size[1] * nir->info.workgroup_size[2];
   if (wg <= ROGUE_MAX_INSTANCES_PER_TASK && !nir->info.workgroup_size_variable)
      return true;
   if (nir->info.zero_initialize_shared_memory)
      return false;
   nir_foreach_function_impl (impl, nir) {
      nir_foreach_block (block, impl) {
         nir_foreach_instr (instr, block) {
            if (instr->type == nir_instr_type_intrinsic &&
                nir_instr_as_intrinsic(instr)->intrinsic == nir_intrinsic_barrier)
               return false;
         }
      }
   }
   return true;
}

/* the group ID within the API's grid: from the hardware's, counted from 0, and the dispatch's base */
static nir_def *apple_add_base_wg(nir_builder *b, const pco_data *data, nir_def *id)
{
   if (!data->cs.apple_dispatch_base)
      return id;
   return nir_iadd(b, id,
                   nir_load_push_constant(b, 3, 32, nir_imm_int(b, PVR_APPLE_BASE_WG_OFFSET), .base = 0,
                                          .range = PVR_APPLE_BASE_WG_OFFSET + 12));
}

static nir_def *apple_build_wg_ids(nir_shader *nir, pco_data *data, nir_def **hw_load)
{
   nir_function_impl *impl = nir_shader_get_entrypoint(nir);
   nir_builder b = nir_builder_at(nir_before_impl(impl));
   nir_def *n = nir_load_push_constant(&b, 3, 32, nir_imm_int(&b, PVR_APPLE_NUM_WGS_OFFSET), .base = 0,
                                       .range = PVR_APPLE_NUM_WGS_OFFSET + 12);
   *hw_load = nir_load_workgroup_id(&b);
   nir_def *l = nir_channel(&b, *hw_load, 0);
   nir_def *nx = nir_channel(&b, n, 0), *ny = nir_channel(&b, n, 1), *nz = nir_channel(&b, n, 2);
   /*
    * 2026-12-22: iOS's grid kick forwards x, y, z (pvr_compute_update_kernel_apple), the program loads all three
    * (pco_apple.c): no division. 1024 groups of 64 as 32 x 32: 0.498 ms vs 0.569, as 1024 x 1: 0.499 vs 0.526
    * (the branch); groups of 1: 3.85 ms vs 12.0 / 14.1 (glperf wgid). G4P_NOWG3D: the linear grid below.
    */
   data->cs.apple_wg3d = apple_wg3d_ok(nir);
   if (data->cs.apple_wg3d)
      return apple_add_base_wg(&b, data, *hw_load);
   nir_if *nif = nir_push_if(&b, nir_ieq_imm(&b, nir_imul(&b, ny, nz), 1));
   /* kept a branch: a 1-D dispatch must not run the divisions (peephole select would flatten them) */
   nif->control = nir_selection_control_dont_flatten;
   nir_def *v1 = nir_vec3(&b, l, nir_imm_int(&b, 0), nir_imm_int(&b, 0));
   nir_push_else(&b, NULL);
   /*
    * 2026-12-22: the exact division. A float-reciprocal estimate with a +-1 correction (two 16-bit-quotient steps,
    * 102 instructions instead of 145) was right on every grid tried (glperf wgid) but slower: 32 x 32 groups of 64
    * 0.616 ms vs 0.569 (1-D 0.53, no prologue 0.49): the converts and the reciprocal are a long dependent chain.
    */
   nir_def *q = nir_udiv(&b, l, nx);
   nir_def *v2 = nir_vec3(&b, nir_isub(&b, l, nir_imul(&b, q, nx)), nir_umod(&b, q, ny), nir_udiv(&b, q, ny));
   nir_pop_if(&b, NULL);
   return apple_add_base_wg(&b, data, nir_if_phi(&b, v1, v2));
}

static bool apple_uses_wg_id(nir_builder *b, nir_intrinsic_instr *intr, void *data)
{
   if (intr->intrinsic == nir_intrinsic_load_workgroup_id)
      *(bool *)data = true;
   return false;
}

/*
 * apple-g4p (9.69): subgroups of one invocation. The A8 encoder has no cross-lane forms (subgroup_first_invocation's
 * link register: setl / savl, refused in 49 Vulkan compute shaders); with a subgroup size of 1 every subgroup operation
 * has its single-invocation value: elect true, invocation 0, masks 1 / 0, ballot bit 0, votes their value (equality
 * true), reads / shuffles / broadcasts the value, reductions and inclusive scans the value, exclusive scans the
 * operation's identity; subgroup IDs are invocation indices.
 */
static bool apple_lower_subgroups1(nir_builder *b, nir_intrinsic_instr *intr, UNUSED void *data)
{
   b->cursor = nir_before_instr(&intr->instr);
   nir_def *r = NULL;
   switch (intr->intrinsic) {
   case nir_intrinsic_load_subgroup_invocation:
   case nir_intrinsic_first_invocation:
      r = nir_imm_intN_t(b, 0, intr->def.bit_size);
      break;
   case nir_intrinsic_load_subgroup_size:
      r = nir_imm_intN_t(b, 1, intr->def.bit_size);
      break;
   case nir_intrinsic_elect:
      r = nir_imm_true(b);
      break;
   case nir_intrinsic_load_subgroup_eq_mask:
   case nir_intrinsic_load_subgroup_ge_mask:
   case nir_intrinsic_load_subgroup_le_mask:
   case nir_intrinsic_load_subgroup_gt_mask:
   case nir_intrinsic_load_subgroup_lt_mask: {
      const bool one = intr->intrinsic == nir_intrinsic_load_subgroup_eq_mask ||
                       intr->intrinsic == nir_intrinsic_load_subgroup_ge_mask ||
                       intr->intrinsic == nir_intrinsic_load_subgroup_le_mask;
      nir_def *c[4];
      for (unsigned i = 0; i < intr->def.num_components; i++)
         c[i] = nir_imm_intN_t(b, i == 0 && one ? 1 : 0, intr->def.bit_size);
      r = nir_vec(b, c, intr->def.num_components);
      break;
   }
   case nir_intrinsic_ballot: {
      nir_def *c[4];
      for (unsigned i = 0; i < intr->def.num_components; i++)
         c[i] = i == 0 ? nir_b2iN(b, intr->src[0].ssa, intr->def.bit_size) : nir_imm_intN_t(b, 0, intr->def.bit_size);
      r = nir_vec(b, c, intr->def.num_components);
      break;
   }
   case nir_intrinsic_inverse_ballot:
      r = nir_ine_imm(b, nir_iand_imm(b, nir_channel(b, intr->src[0].ssa, 0), 1), 0);
      break;
   case nir_intrinsic_vote_any:
   case nir_intrinsic_vote_all:
      r = intr->src[0].ssa;
      break;
   case nir_intrinsic_vote_ieq:
   case nir_intrinsic_vote_feq:
      r = nir_imm_true(b);
      break;
   case nir_intrinsic_read_invocation:
   case nir_intrinsic_read_first_invocation:
   case nir_intrinsic_shuffle:
   case nir_intrinsic_shuffle_xor:
   case nir_intrinsic_shuffle_up:
   case nir_intrinsic_shuffle_down:
   case nir_intrinsic_rotate:
   case nir_intrinsic_reduce:
   case nir_intrinsic_inclusive_scan:
      r = intr->src[0].ssa;
      break;
   case nir_intrinsic_exclusive_scan: {
      const nir_const_value id = nir_alu_binop_identity(nir_intrinsic_reduction_op(intr), intr->def.bit_size);
      nir_def *c[NIR_MAX_VEC_COMPONENTS];
      for (unsigned i = 0; i < intr->def.num_components; i++)
         c[i] = nir_build_imm(b, 1, intr->def.bit_size, &id);
      r = nir_vec(b, c, intr->def.num_components);
      break;
   }
   case nir_intrinsic_load_subgroup_id:
      r = nir_load_local_invocation_index(b);
      break;
   case nir_intrinsic_load_num_subgroups: {
      /*
       * 2026-12-07: a fixed workgroup size as a constant (this runs after nir_lower_compute_system_values: the size
       * load left was an unallocated system value, pvr_alloc_cs_sysvals asserted: subgroups.size_control compute)
       */
      if (b->shader->info.stage == MESA_SHADER_COMPUTE && !b->shader->info.workgroup_size_variable) {
         const uint16_t *wg = b->shader->info.workgroup_size;
         r = nir_imm_int(b, wg[0] * wg[1] * wg[2]);
         break;
      }
      nir_def *ws = nir_load_workgroup_size(b);
      r = nir_imul(b, nir_imul(b, nir_channel(b, ws, 0), nir_channel(b, ws, 1)), nir_channel(b, ws, 2));
      break;
   }
   default:
      return false;
   }
   nir_def_replace(&intr->def, r);
   return true;
}

/*
 * apple-g4p (2026-12-02): pco allocates 32-bit registers only (pco_ra_func: only_32bit) and widens 8 / 16-bit
 * constants to 32 bits (trans_const); poly's GS wrapper counts invocations in a uint16_t (poly_nir_lower_gs), which
 * left 16-bit phis and integer ALU ops that back-propagation (mov 16 <- 32) and RA asserted on. Integer ALU ops and
 * phis narrower than 32 bits run in 32 bits; conversions stay (u2u16 truncates, u2u32 zero-extends as before).
 */
/* apple-g4p (2026-12-06): the driver's software double lowering (pvr_fp64.c), NULL if none */
bool (*pco_lower_fp64_hook)(nir_shader *nir);

/* apple-g4p (2026-12-06): 64-bit accesses as twice the 32-bit components (up to four a time); others unchanged */
static nir_mem_access_size_align apple_mem_access_size_align(nir_intrinsic_op intrin,
                                                             uint8_t bytes,
                                                             uint8_t bit_size,
                                                             uint32_t align_mul,
                                                             uint32_t align_offset,
                                                             bool offset_is_const,
                                                             enum gl_access_qualifier access,
                                                             const void *cb_data)
{
   const uint32_t align = nir_combined_align(align_mul, align_offset);
   /*
    * apple-g4p (2026-12-06): the encoder loads and stores 32-bit words only (shared memory: coefficient registers;
    * buffers: st32 / ld32): 8 / 16-bit data as whole words where aligned, else a word loaded and shifted, or stored
    * as a pair of word atomics (and / or: the rest of the word may be another invocation's)
    */
   if (bit_size < 32) {
      const bool words = align >= 4 && bytes >= 4;
      return (nir_mem_access_size_align){
         .num_components = words ? MIN2(bytes / 4, 4) : 1,
         .bit_size = 32,
         .align = 4,
         .shift = nir_mem_access_shift_method_scalar,
      };
   }
   if (bit_size == 64) {
      return (nir_mem_access_size_align){
         .num_components = MIN2(bytes / 4, 4),
         .bit_size = 32,
         .align = MIN2(align, 4),
         .shift = nir_mem_access_shift_method_scalar,
      };
   }
   /*
    * 2026-12-08: 32-bit accesses at most four words as well: a 16-word store (the vectorizer's merge of a struct /
    * array write) is one 18-register vector with its address, more than the 19 registers compute allocates beside
    * anything else live (opaque_type_indexing.sampler.const_* compute: "nothing left to spill"; vectors are not
    * spilled in compute). G4P_MEMVEC16=1: up to 16 as before.
    */
   return (nir_mem_access_size_align){
      .num_components = MIN2(bytes / (bit_size / 8), g4p_opt(MEMVEC16) ? NIR_MAX_VEC_COMPONENTS : 4),
      .bit_size = bit_size,
      .align = MIN2(align, bit_size / 8),
      .shift = nir_mem_access_shift_method_scalar,
   };
}

/*
 * apple-g4p (2026-12-06): a 16-bit input / output (storageInputOutput16, VK_KHR_16bit_storage) moved as 32 bits: the
 * value converted to / from its 32-bit type, the intrinsic's type widened (the varyings are 32-bit words anyway)
 */
static bool apple_widen_io16(nir_builder *b, nir_intrinsic_instr *intr, UNUSED void *data)
{
   switch (intr->intrinsic) {
   case nir_intrinsic_store_output:
   case nir_intrinsic_store_per_vertex_output: {
      nir_def *v = intr->src[0].ssa;
      if (v->bit_size != 16)
         return false;
      const nir_alu_type t = nir_intrinsic_src_type(intr);
      const nir_alu_type base = nir_alu_type_get_base_type(t);
      b->cursor = nir_before_instr(&intr->instr);
      nir_def *w = base == nir_type_float ? nir_f2f32(b, v) : base == nir_type_int ? nir_i2i32(b, v) : nir_u2u32(b, v);
      nir_src_rewrite(&intr->src[0], w);
      nir_intrinsic_set_src_type(intr, base | 32);
      return true;
   }
   case nir_intrinsic_load_input:
   case nir_intrinsic_load_per_vertex_input:
   case nir_intrinsic_load_interpolated_input:
   case nir_intrinsic_load_output:
   case nir_intrinsic_load_per_vertex_output: {
      if (intr->def.bit_size != 16)
         return false;
      const nir_alu_type t = nir_intrinsic_has_dest_type(intr) ? nir_intrinsic_dest_type(intr) : nir_type_float16;
      const nir_alu_type base = nir_alu_type_get_base_type(t);
      intr->def.bit_size = 32;
      if (nir_intrinsic_has_dest_type(intr))
         nir_intrinsic_set_dest_type(intr, base | 32);
      b->cursor = nir_after_instr(&intr->instr);
      nir_def *n = base == nir_type_float ? nir_f2f16(b, &intr->def) : nir_u2u16(b, &intr->def);
      nir_def_rewrite_uses_after(&intr->def, n);
      return true;
   }
   default:
      return false;
   }
}

/*
 * apple-g4p (2026-12-06): float16 conversions the encoder has no form for (b2f16, i2f16, u2f16; f2i / f2u / f2b of a
 * float16) through 32 bits: x2f16(a) -> f2f16(x2f32(a')), f2x(a16) -> f2x(f2f32(a16)). f2f16 / f2f32 stay.
 */
static bool apple_lower_f16_conv(nir_builder *b, nir_alu_instr *alu, UNUSED void *data)
{
   /*
    * apple-g4p (2027-01-01): 32-bit f2f16 / f2f32 of a float16 with IEEE edges around the A8's float16 pack / unpack
    * (pack_half_2x16, its only form): the pack truncates, an overflow to the largest finite half (Vulkan
    * 16bit_storage uniform_32_to_16 *_rte: 1.3e30 gave 0x7bff, not inf; ties and halves one low, below), the unpack gives +-inf for a NaN
    * (uniform_16_to_32 / push_constant_float_16_to_32: "expected NaN but returned inf"), and the encoder refused the
    * round-toward-zero modifier (*_rtz pipelines failed). Rounding as below; a NaN gives the quiet NaN 0x7e00, the
    * sign is x's. Checked against exact rounding on the CPU with a truncating and a round-to-nearest pack model.
    * G4P_NOF16RTZ=1: the encoder's forms.
    */
   if ((alu->op == nir_op_f2f16 || alu->op == nir_op_f2f16_rtne || alu->op == nir_op_f2f16_rtz) &&
       nir_src_bit_size(alu->src[0].src) == 32 && !g4p_opt(NOF16RTZ)) {
      b->cursor = nir_before_instr(&alu->instr);
      /* per component: pack_half_2x16 / unpack_half_2x16 take one scalar (a vector's components 1+ were garbage:
       * 16bit_storage *_vector_float 16 -> 32 on the phone) */
      nir_def *xv = nir_ssa_for_alu_src(b, alu, 0), *res[NIR_MAX_VEC_COMPONENTS];
      for (unsigned c = 0; c < xv->num_components; c++) {
      nir_def *x = nir_channel(b, xv, c);
      nir_def *ax = nir_fabs(b, x);
      nir_def *bits = nir_pack_half_2x16(b, nir_vec2(b, x, nir_imm_float(b, 0.0f)));
      nir_def *sign_inf = nir_ior_imm(b, nir_iand_imm(b, nir_ushr_imm(b, x, 16), 0x8000), 0x7c00);
      /*
       * 2027-01-01, the phone: the pack truncates (every round-to-nearest compute / tessellation case was one half low,
       * 0x38811000 -> 0x407 for 0x408; its overflow saturating to 0x7bff is truncation's too). Toward zero: the pack,
       * stepped down where it rounded up in magnitude (either behaviour), +-inf kept. To nearest: that, then the next
       * half up where it is nearer, a tie to the even one (the differences are exact in 32 bits: Sterbenz), +-inf from
       * 65520. Unspecified: the pack as it is (either rounding passes).
       */
      if (alu->op != nir_op_f2f16) {
         nir_def *back = nir_channel(b, nir_unpack_half_2x16(b, bits), 0);
         bits = nir_bcsel(b, nir_flt(b, ax, nir_fabs(b, back)), nir_iadd_imm(b, bits, -1), bits);
      }
      if (alu->op == nir_op_f2f16_rtz) {
         bits = nir_bcsel(b, nir_feq_imm(b, ax, INFINITY), sign_inf, bits);
      } else if (alu->op == nir_op_f2f16_rtne) {
         nir_def *up_bits = nir_iadd_imm(b, bits, 1);
         nir_def *flo = nir_fabs(b, nir_channel(b, nir_unpack_half_2x16(b, bits), 0));
         nir_def *fhi = nir_fabs(b, nir_channel(b, nir_unpack_half_2x16(b, up_bits), 0));
         nir_def *dlo = nir_fsub(b, ax, flo), *dhi = nir_fsub(b, fhi, ax);
         nir_def *odd = nir_ine_imm(b, nir_iand_imm(b, bits, 1), 0);
         nir_def *up = nir_ior(b, nir_flt(b, dhi, dlo), nir_iand(b, nir_feq(b, dhi, dlo), odd));
         bits = nir_bcsel(b, up, up_bits, bits);
         bits = nir_bcsel(b, nir_fge_imm(b, ax, 65520.0), sign_inf, bits);
      }
      /* the sign from x (the pack gave +0 for a negative underflow: 64_to_16 *_rtz) and a NaN by its bits (x != x
       * folds to false without NaN preservation: 0x7c00 came back for NaN) */
      bits = nir_ior(b, nir_iand_imm(b, bits, 0x7fff), nir_iand_imm(b, nir_ushr_imm(b, x, 16), 0x8000));
      bits = nir_bcsel(b, nir_ult(b, nir_imm_int(b, 0x7f800000), nir_iand_imm(b, x, 0x7fffffff)),
                       nir_imm_int(b, 0x7e00), bits);
      res[c] = nir_u2u16(b, bits);
      }
      nir_def_replace(&alu->def, nir_vec(b, res, xv->num_components));
      return true;
   }
   if (alu->op == nir_op_f2f32 && nir_src_bit_size(alu->src[0].src) == 16 && !g4p_opt(NOF16RTZ)) {
      b->cursor = nir_before_instr(&alu->instr);
      nir_def *hv = nir_u2u32(b, nir_ssa_for_alu_src(b, alu, 0)), *res[NIR_MAX_VEC_COMPONENTS];
      for (unsigned c = 0; c < hv->num_components; c++) {
         nir_def *h = nir_channel(b, hv, c);
         nir_def *f = nir_channel(b, nir_unpack_half_2x16(b, h), 0);
         nir_def *is_nan = nir_ult(b, nir_imm_int(b, 0x7c00), nir_iand_imm(b, h, 0x7fff));
         /* the sign from h (-inf came back as +inf) */
         f = nir_ior(b, nir_iand_imm(b, f, 0x7fffffff), nir_ishl_imm(b, nir_iand_imm(b, h, 0x8000), 16));
         res[c] = nir_bcsel(b, is_nan, nir_imm_int(b, 0x7fc00000), f);
      }
      nir_def_replace(&alu->def, nir_vec(b, res, hv->num_components));
      return true;
   }
   const nir_op_info *info = &nir_op_infos[alu->op];
   if (!info->is_conversion || info->num_inputs != 1)
      return false;
   const unsigned dbits = alu->def.bit_size, sbits = nir_src_bit_size(alu->src[0].src);
   const nir_alu_type dt = nir_alu_type_get_base_type(info->output_type);
   const nir_alu_type st = nir_alu_type_get_base_type(info->input_types[0]);
   if (dt == nir_type_float && st == nir_type_float)
      return false; /* f2f16 / f2f32 / f2f64: the encoder's or soft-fp64's */
   const bool to_f16 = dt == nir_type_float && dbits == 16;
   const bool from_f16 = st == nir_type_float && sbits == 16;
   if (!to_f16 && !from_f16)
      return false;

   b->cursor = nir_before_instr(&alu->instr);
   nir_def *a = nir_ssa_for_alu_src(b, alu, 0);
   nir_def *r;
   if (to_f16) {
      nir_def *w = a;
      if (st == nir_type_int && sbits < 32)
         w = nir_i2i32(b, a);
      else if (st == nir_type_uint && sbits < 32)
         w = nir_u2u32(b, a);
      nir_def *f = st == nir_type_bool ? nir_b2f32(b, a) :
                   st == nir_type_int ? nir_i2f32(b, w) : nir_u2f32(b, w);
      r = nir_f2f16(b, f);
   } else {
      nir_def *f = nir_f2f32(b, a);
      if (dt == nir_type_bool)
         r = nir_fneu(b, f, nir_imm_float(b, 0.0f));
      else {
         nir_def *i = dt == nir_type_int ? nir_f2i32(b, f) : nir_f2u32(b, f);
         r = dbits == 32 ? i : dt == nir_type_int ? nir_i2iN(b, i, dbits) : nir_u2uN(b, i, dbits);
      }
   }
   nir_def_replace(&alu->def, r);
   return true;
}

/*
 * apple-g4p (2026-12-06): 64-bit slt / sge / seq / sne (step() of doubles) as b2f(compare) and 64-bit flrp as
 * a + c * (b - a), which soft-fp64 lowers;
 * left as they were they reached the encoder as 64-bit ops once pack_64_2x32_split stopped being lowered
 */
static bool apple_lower_scmp64(nir_builder *b, nir_alu_instr *alu, UNUSED void *data)
{
   nir_op cmp;

   if (alu->op == nir_op_flrp && alu->def.bit_size == 64) {	/* flrp(a, b, c) = a + c * (b - a) */
      b->cursor = nir_before_instr(&alu->instr);
      nir_def *a = nir_ssa_for_alu_src(b, alu, 0), *bb = nir_ssa_for_alu_src(b, alu, 1);
      nir_def *c = nir_ssa_for_alu_src(b, alu, 2);
      nir_def_replace(&alu->def, nir_fadd(b, a, nir_fmul(b, c, nir_fsub(b, bb, a))));
      return true;
   }
   switch (alu->op) {
   case nir_op_slt: cmp = nir_op_flt; break;
   case nir_op_sge: cmp = nir_op_fge; break;
   case nir_op_seq: cmp = nir_op_feq; break;
   case nir_op_sne: cmp = nir_op_fneu; break;
   default: return false;
   }
   if (nir_src_bit_size(alu->src[0].src) != 64)
      return false;
   b->cursor = nir_before_instr(&alu->instr);
   nir_def *c = nir_build_alu2(b, cmp, nir_ssa_for_alu_src(b, alu, 0), nir_ssa_for_alu_src(b, alu, 1));
   nir_def_replace(&alu->def, nir_b2fN(b, c, alu->def.bit_size));
   return true;
}

/* a 2x32-bit global address (lo, hi) plus a byte offset, the carry into hi */
static nir_def *apple_addr2x32_add(nir_builder *b, nir_def *addr, unsigned off)
{
   if (!off)
      return addr;
   nir_def *lo = nir_channel(b, addr, 0), *hi = nir_channel(b, addr, 1);
   nir_def *nlo = nir_iadd_imm(b, lo, off);
   nir_def *carry = nir_b2i32(b, nir_ult(b, nlo, lo));
   return nir_vec2(b, nlo, nir_iadd(b, hi, carry));
}

/*
 * apple-g4p (2027-01-01): 64-bit load_global_2x32 / store_global_2x32 (buffer device address: doubles, int64 through a
 * physical pointer) as 32-bit ones of at most four words: nir_lower_mem_access_bit_sizes does not take the 2x32
 * intrinsics, and trans_load_global asserted bits == 32 (binding_model.buffer_device_address *crossconvertp2u*,
 * memory_model u64 physbuffer on the phone under G4P_BDA=1).
 */
static bool apple_split_global64(nir_builder *b, nir_intrinsic_instr *intr, UNUSED void *data)
{
   /*
    * 8 / 16-bit: a load takes the dword holding each component and shifts it down; a store clears and sets the
    * component's bits with two 32-bit atomics (and, or: other components of the dword are untouched; as
    * pco_nir_tex.c's sub-dword image stores). (ssbo.phys.layout *float16_t asserted in trans_load_global.)
    */
   if (intr->intrinsic == nir_intrinsic_load_global_2x32 && intr->def.bit_size < 32) {
      b->cursor = nir_before_instr(&intr->instr);
      const unsigned bits = intr->def.bit_size, n = intr->def.num_components;
      nir_def *comps[NIR_MAX_VEC_COMPONENTS];
      for (unsigned c = 0; c < n; c++) {
         nir_def *a = apple_addr2x32_add(b, intr->src[0].ssa, c * bits / 8);
         nir_def *lo = nir_channel(b, a, 0);
         nir_def *w = nir_load_global_2x32(b, 1, 32, nir_vec2(b, nir_iand_imm(b, lo, ~3u), nir_channel(b, a, 1)),
                                           .access = nir_intrinsic_access(intr), .align_mul = 4, .align_offset = 0);
         comps[c] = nir_u2uN(b, nir_ushr(b, w, nir_ishl_imm(b, nir_iand_imm(b, lo, 3), 3)), bits);
      }
      nir_def_replace(&intr->def, nir_vec(b, comps, n));
      return true;
   }
   if (intr->intrinsic == nir_intrinsic_store_global_2x32 && nir_src_bit_size(intr->src[0]) < 32) {
      b->cursor = nir_before_instr(&intr->instr);
      nir_def *v = intr->src[0].ssa;
      const unsigned bits = v->bit_size, mask = nir_intrinsic_write_mask(intr);
      for (unsigned c = 0; c < v->num_components; c++) {
         if (!(mask & (1u << c)))
            continue;
         nir_def *a = apple_addr2x32_add(b, intr->src[1].ssa, c * bits / 8);
         nir_def *lo = nir_channel(b, a, 0);
         nir_def *da = nir_vec2(b, nir_iand_imm(b, lo, ~3u), nir_channel(b, a, 1));
         nir_def *shift = nir_ishl_imm(b, nir_iand_imm(b, lo, 3), 3);
         nir_def *m = nir_ishl(b, nir_imm_int(b, (int)BITFIELD_MASK(bits)), shift);
         nir_def *val = nir_ishl(b, nir_iand_imm(b, nir_u2u32(b, nir_channel(b, v, c)), BITFIELD_MASK(bits)), shift);
         nir_global_atomic_2x32(b, 32, da, nir_inot(b, m), .atomic_op = nir_atomic_op_iand);
         nir_global_atomic_2x32(b, 32, da, val, .atomic_op = nir_atomic_op_ior);
      }
      nir_instr_remove(&intr->instr);
      return true;
   }
   if (intr->intrinsic == nir_intrinsic_load_global_2x32 && intr->def.bit_size == 64) {
      b->cursor = nir_before_instr(&intr->instr);
      const unsigned n = intr->def.num_components;
      nir_def *comps[NIR_MAX_VEC_COMPONENTS];
      for (unsigned c = 0; c < n; c += 2) {
         const unsigned k = MIN2(2, n - c); /* 64-bit components this access: 2 words each */
         nir_def *w = nir_load_global_2x32(b, 2 * k, 32, apple_addr2x32_add(b, intr->src[0].ssa, c * 8),
                                           .access = nir_intrinsic_access(intr), .align_mul = 4, .align_offset = 0);
         for (unsigned j = 0; j < k; j++)
            comps[c + j] = nir_pack_64_2x32(b, nir_channels(b, w, 3u << (2 * j)));
      }
      nir_def_replace(&intr->def, nir_vec(b, comps, n));
      return true;
   }
   if (intr->intrinsic == nir_intrinsic_store_global_2x32 && nir_src_bit_size(intr->src[0]) == 64) {
      b->cursor = nir_before_instr(&intr->instr);
      nir_def *v = intr->src[0].ssa;
      const unsigned mask = nir_intrinsic_write_mask(intr);
      for (unsigned c = 0; c < v->num_components; c++) {
         if (!(mask & (1u << c)))
            continue;
         nir_store_global_2x32(b, nir_unpack_64_2x32(b, nir_channel(b, v, c)),
                               apple_addr2x32_add(b, intr->src[1].ssa, c * 8), .write_mask = 0x3,
                               .access = nir_intrinsic_access(intr), .align_mul = 4, .align_offset = 0);
      }
      nir_instr_remove(&intr->instr);
      return true;
   }
   return false;
}

static unsigned apple_widen_small_int_cb(const nir_instr *instr, UNUSED void *data)
{
   if (instr->type == nir_instr_type_phi) {
      const nir_phi_instr *phi = nir_instr_as_phi(instr);
      return phi->def.bit_size > 1 && phi->def.bit_size < 32 ? 32 : 0;
   }
   if (instr->type != nir_instr_type_alu)
      return 0;

   const nir_alu_instr *alu = nir_instr_as_alu(instr);
   const nir_op_info *info = &nir_op_infos[alu->op];
   if (info->is_conversion || nir_op_is_vec_or_mov(alu->op))
      return 0;

   unsigned bits = alu->def.bit_size;
   nir_alu_type t = info->output_type;
   for (unsigned i = 0; i < info->num_inputs; i++) {
      if (nir_src_bit_size(alu->src[i].src) > 1 && nir_src_bit_size(alu->src[i].src) < 32) {
         bits = nir_src_bit_size(alu->src[i].src);
         t = info->input_types[i];
      }
   }
   if (bits <= 1 || bits >= 32)
      return 0;
   t = nir_alu_type_get_base_type(t);
   /* apple-g4p (2026-12-06, G4P_F16=1 experiment): 16-bit float arithmetic in 32 bits too (shaderFloat16) */
   if (t == nir_type_float && bits == 16 && g4p_opt(F16))
      return 32;
   return t == nir_type_int || t == nir_type_uint ? 32 : 0;
}

/*
 * 2026-12-17 (apple-g4p): a break nested two or more ifs deep in a loop (GLES3 shaders.switch
 * conditional_fall_through_2_dynamic: a switch is a loop, its "if (c == 4) break;" sits in a case's if) is
 * mis-encoded: lanes that broke come back at the inner if's pop. The encoder handles a break whose if sits in the
 * loop body itself, so a nested break becomes flag = true, the rest of every enclosing if body runs under
 * if (!flag), and if (flag) break; follows the outermost if. Runs on variables (before nir_lower_vars_to_ssa), as
 * nir_lower_returns does.
 */
struct apple_brk_state {
   nir_builder b;
   nir_variable *flag;
   bool *changed; /* the shader's: also set by inner loops, whose breaks do not concern the enclosing ifs */
};

/*
 * depth: the number of ifs between list and the innermost loop's body (0 = the body itself). Returns whether a
 * break of that loop was turned into a store of its flag in list.
 */
static bool apple_brk_list(struct exec_list *list, unsigned depth, struct apple_brk_state *st);

static void apple_brk_loop(nir_loop *loop, struct apple_brk_state *st)
{
   struct apple_brk_state inner = { .b = st->b, .changed = st->changed };

   assert(!nir_loop_has_continue_construct(loop));
   inner.flag = nir_local_variable_create(st->b.impl, glsl_bool_type(), "apple_brk");
   if (!apple_brk_list(&loop->body, 0, &inner))
      return;
   *st->changed = true;
   st->b.cursor = nir_before_cf_node(&loop->cf_node);
   nir_store_var(&st->b, inner.flag, nir_imm_false(&st->b), 1);
}

static bool apple_brk_list(struct exec_list *list, unsigned depth, struct apple_brk_state *st)
{
   bool progress = false;

   for (nir_cf_node *node = exec_node_data(nir_cf_node, exec_list_get_head(list), node);
        node && !exec_node_is_tail_sentinel(&node->node);
        node = nir_cf_node_next(node)) {
      switch (node->type) {
      case nir_cf_node_block: {
         nir_block *block = nir_cf_node_as_block(node);
         nir_instr *last = nir_block_last_instr(block);
         nir_cf_list dead;

         if (depth < 2 || !last || last->type != nir_instr_type_jump ||
             nir_instr_as_jump(last)->type != nir_jump_break)
            break;
         nir_instr_remove(last);
         st->b.cursor = nir_after_block(block);
         nir_store_var(&st->b, st->flag, nir_imm_true(&st->b), 1);
         /* anything after the break in this list was unreachable */
         nir_cf_extract(&dead, nir_after_block(block), nir_after_cf_list(list));
         nir_cf_delete(&dead);
         return true;
      }
      case nir_cf_node_if: {
         nir_if *nif = nir_cf_node_as_if(node);
         bool p = apple_brk_list(&nif->then_list, depth + 1, st);

         p |= apple_brk_list(&nif->else_list, depth + 1, st);
         if (!p)
            break;
         progress = true;
         st->b.cursor = nir_after_cf_node_and_phis(node);
         if (depth == 0) {
            /* the loop body: a top-level conditional break, which the encoder handles */
            nir_push_if(&st->b, nir_load_var(&st->b, st->flag));
            nir_jump(&st->b, nir_jump_break);
            nir_pop_if(&st->b, NULL);
         } else {
            /* the rest of this list runs only where no lane broke */
            nir_if *guard = nir_push_if(&st->b, nir_inot(&st->b, nir_load_var(&st->b, st->flag)));
            nir_cf_list rest;

            nir_pop_if(&st->b, NULL);
            nir_cf_extract(&rest, nir_after_cf_node(&guard->cf_node), nir_after_cf_list(list));
            nir_cf_reinsert(&rest, nir_before_cf_list(&guard->then_list));
            apple_brk_list(&guard->then_list, depth + 1, st);
            return true;
         }
         break;
      }
      case nir_cf_node_loop:
         apple_brk_loop(nir_cf_node_as_loop(node), st);
         break;
      default:
         break;
      }
   }
   return progress;
}

static bool apple_lower_nested_breaks(nir_shader *nir)
{
   bool progress = false;

   nir_foreach_function_impl (impl, nir) {
      bool changed = false;
      struct apple_brk_state st = { .b = nir_builder_create(impl), .changed = &changed };

      /* outside any loop: no flag, and no break to lower (depth counts from the function body harmlessly) */
      apple_brk_list(&impl->body, 0, &st);
      progress |= nir_progress(changed, impl, nir_metadata_none);
   }
   return progress;
}

void pco_preprocess_nir(pco_ctx *ctx, nir_shader *nir, pco_data *data)
{
   bool internal = nir->info.internal;

   if (nir->info.stage == MESA_SHADER_FRAGMENT)
      nir_shader_intrinsics_pass(nir, check_mem_writes, nir_metadata_all, NULL);

   /*
    * The driver keeps a fragment shader that writes memory running in a render
    * without colour targets (not z-only), and a vertex shader that does from
    * degenerate culling.
    */
   data->common.uses.side_effects = nir->info.writes_memory;

   /*
    * apple-g4p: the dispatch uses the workgroup size as is (KERNEL8, no padding to 32 instances), so there are no
    * extra instances to mask off (and no compare / branch encodings yet)
    */
   if (nir->info.stage == MESA_SHADER_COMPUTE && !internal && !ctx->apple_usc)
      NIR_PASS(_, nir, pco_nir_compute_instance_check);

   if (internal)
      NIR_PASS(_, nir, nir_lower_returns);

   if (nir->info.stage == MESA_SHADER_FRAGMENT) {
      const struct nir_lower_sysvals_to_varyings_options sysvals_to_varyings = {
         .frag_coord = true,
         .point_coord = true,
         .primitive_id = nir->info.stage == MESA_SHADER_FRAGMENT,
      };
      NIR_PASS(_, nir, nir_lower_sysvals_to_varyings, &sysvals_to_varyings);
      NIR_PASS(_, nir, nir_lower_system_values);
      NIR_PASS(_, nir, nir_lower_terminate_to_demote);
      NIR_PASS(_, nir, nir_lower_halt_to_return);
      NIR_PASS(_, nir, nir_lower_returns);
   }

   if (ctx->apple_usc)
      NIR_PASS(_, nir, apple_lower_nested_breaks);

   NIR_PASS(_, nir, nir_lower_system_values);

   if (nir->info.stage == MESA_SHADER_COMPUTE) {
      NIR_PASS(_,
               nir,
               nir_lower_compute_system_values,
               &(nir_lower_compute_system_values_options){
                  .lower_cs_local_id_to_index = true,
               });
      /* after the lowering above: it makes gl_GlobalInvocationIndex etc. read the workgroup count */
      if (ctx->apple_usc && !internal) {
         bool progress = false, uses_wg = false;
         nir_shader_intrinsics_pass(nir, apple_uses_wg_id, nir_metadata_all, &uses_wg);
         nir_def *wg_ids[2] = { NULL, NULL };
         if (uses_wg) {
            wg_ids[0] = apple_build_wg_ids(nir, data, &wg_ids[1]);
            data->common.apple_wg_ids = (void *)wg_ids;
         }
         /* the loads the entry block made are not rewritten: they sit before the ones the pass visits */
         NIR_PASS(progress, nir, nir_shader_intrinsics_pass, apple_lower_num_wgs, nir_metadata_none, data);
         data->common.apple_wg_ids = NULL;
         progress |= uses_wg;
         if (progress)
            nir_shader_gather_info(nir, nir_shader_get_entrypoint(nir));
      }
   }

   /* apple-g4p (9.69): subgroups of one invocation (apple_lower_subgroups1) */
   const bool apple_sg1 = ctx->apple_usc;
   if (apple_sg1)
      NIR_PASS(_, nir, nir_shader_intrinsics_pass, apple_lower_subgroups1, nir_metadata_control_flow, NULL);
   NIR_PASS(_, nir, nir_lower_subgroups, &(nir_lower_subgroups_options){
         .subgroup_size = apple_sg1 ? 1 : ROGUE_MAX_INSTANCES_PER_TASK,
         .ballot_bit_size = 32,
         .ballot_components = 1,
         .lower_to_scalar = true,
         .lower_vote_feq = true,
         .lower_vote_ieq = true,
         .lower_vote_bool_eq = true,
         .lower_read_first_invocation = true,
         .lower_subgroup_masks = true,
         .lower_relative_shuffle = true,
         .lower_quad_vote = true,
         .lower_elect = true,
         .lower_rotate_to_shuffle = true,
         .lower_rotate_clustered_to_shuffle = true,
         .lower_inverse_ballot = true,
         .lower_boolean_reduce = true,
         .lower_boolean_shuffle = true,
      });

   if (!apple_sg1) /* Rogue's 32-wide lowering; size 1 left nothing for it */
      NIR_PASS(_, nir, pco_nir_lower_subgroups);
   /*
    * 2026-12-07: again after nir_lower_subgroups, whose ballot bit counts / masks read gl_SubgroupInvocationID (an
    * unallocated system value: pvr_alloc_cs_sysvals asserted, subgroups.ballot_other / builtin_var compute)
    */
   else
      NIR_PASS(_, nir, nir_shader_intrinsics_pass, apple_lower_subgroups1, nir_metadata_control_flow, NULL);

   NIR_PASS(_,
            nir,
            nir_lower_io_vars_to_temporaries,
            nir_shader_get_entrypoint(nir),
            nir_var_shader_out | nir_var_shader_in);

   NIR_PASS(_, nir, nir_lower_global_vars_to_local);
   NIR_PASS(_, nir, nir_split_var_copies);
   NIR_PASS(_, nir, nir_lower_var_copies);
   NIR_PASS(_, nir, nir_split_per_member_structs);
   NIR_PASS(_,
            nir,
            nir_split_struct_vars,
            nir_var_function_temp | nir_var_shader_temp);
   NIR_PASS(_,
            nir,
            nir_split_array_vars,
            nir_var_function_temp | nir_var_shader_temp);

   pco_nir_opt(ctx, nir, data, true);

   NIR_PASS(_,
            nir,
            nir_lower_indirect_derefs_to_if_else_trees,
            nir_var_shader_in | nir_var_shader_out,
            UINT32_MAX);

   NIR_PASS(_, nir, nir_lower_vars_to_ssa);

   /*
    * apple-g4p (9.69): no scratch (per-instance local) memory on the A8 path yet (LOCAL_ADDR_INST_NUM): indirectly
    * indexed local arrays become if / else trees below instead.
    */
   if (!internal && (!ctx->apple_usc)) {
      /* TODO: test with different size_threshold values. */
      NIR_PASS(_,
               nir,
               nir_lower_vars_to_scratch,
               8,
               glsl_get_natural_size_align_bytes,
               glsl_get_word_size_align_bytes);
   }

   NIR_PASS(_,
            nir,
            nir_lower_indirect_derefs_to_if_else_trees,
            nir_var_function_temp,
            UINT32_MAX);

   NIR_PASS(_, nir, nir_shader_alu_pass, apple_lower_f16_conv, nir_metadata_control_flow, NULL);
   NIR_PASS(_, nir, nir_lower_bit_size, apple_widen_small_int_cb, NULL);

   pco_nir_opt(ctx, nir, data, true);
   NIR_PASS(_, nir, nir_opt_idiv_const, 32);
   NIR_PASS(_,
            nir,
            nir_lower_idiv,
            &(nir_lower_idiv_options){
               .allow_fp16 = false,
            });

   NIR_PASS(_, nir, nir_scale_fdiv);
   NIR_PASS(_, nir, nir_lower_frexp);
   NIR_PASS(_, nir, nir_lower_flrp, 32, true);

   NIR_PASS(_, nir, nir_remove_dead_derefs);
   NIR_PASS(_, nir, nir_opt_undef);
   NIR_PASS(_, nir, nir_lower_undef_to_zero, NULL);
   NIR_PASS(_, nir, nir_opt_cse);
   NIR_PASS(_, nir, nir_opt_dce);
   NIR_PASS(_,
            nir,
            nir_remove_dead_variables,
            nir_var_function_temp | nir_var_shader_temp,
            NULL);

   /* Fold constant offset srcs for IO. */
   NIR_PASS(_, nir, nir_opt_constant_folding);

   NIR_PASS(_,
            nir,
            nir_lower_io_array_vars_to_elements_no_indirects,
            nir->info.stage == MESA_SHADER_VERTEX);

   pco_nir_opt(ctx, nir, data, true);

   if (pco_should_print_nir(nir)) {
      puts("after pco_preprocess_nir:");
      nir_print_shader(nir, stdout);
   }
}

/*
 * apple-g4p: a fragment shader's descriptor loaded at a dynamic array index (sh<n>[idx0]) has no A8 form (indexed
 * shared reads unknown; fragment programs get nothing back from memory loads): the descriptor of every element is
 * loaded at a constant index and the one wanted selected (arrays of up to 16; Vulkan
 * binding_model.descriptorset_random *.dynindexed.*.frag refused in imadd32 to idx0).
 */
static unsigned apple_desc_array_len(nir_shader *nir, unsigned set, unsigned binding)
{
   nir_foreach_variable_with_modes (v, nir, nir_var_mem_ssbo | nir_var_mem_ubo | nir_var_uniform | nir_var_image) {
      if (v->data.descriptor_set == set && v->data.binding == binding)
         return glsl_type_is_array(v->type) ? glsl_get_aoa_size(v->type) : 1;
   }
   return 0;
}

static bool apple_lower_dyn_desc(nir_builder *b, nir_intrinsic_instr *intr, UNUSED void *data)
{
   if (intr->intrinsic != nir_intrinsic_load_vulkan_descriptor)
      return false;
   nir_instr *ri_instr = nir_def_instr(intr->src[0].ssa);
   if (ri_instr->type != nir_instr_type_intrinsic)
      return false;
   nir_intrinsic_instr *ri = nir_instr_as_intrinsic(ri_instr);
   if (ri->intrinsic != nir_intrinsic_vulkan_resource_index || nir_src_is_const(ri->src[0]))
      return false;
   /* storage buffers only: a uniform buffer's descriptor must stay constant for its lowering (pco_nir_io.c) */
   if (nir_intrinsic_desc_type(ri) != 7 /* VK_DESCRIPTOR_TYPE_STORAGE_BUFFER */ &&
       nir_intrinsic_desc_type(ri) != 9 /* VK_DESCRIPTOR_TYPE_STORAGE_BUFFER_DYNAMIC */)
      return false;
   const unsigned n = apple_desc_array_len(b->shader, nir_intrinsic_desc_set(ri), nir_intrinsic_binding(ri));
   if (n < 2 || n > 16)
      return false;

   b->cursor = nir_after_instr(&intr->instr);
   nir_def *idx = ri->src[0].ssa, *res = NULL;
   for (unsigned k = 0; k < n; k++) {
      nir_def *kk = nir_imm_intN_t(b, k, idx->bit_size); /* before the clone that uses it */
      nir_intrinsic_instr *ri_k = nir_instr_as_intrinsic(nir_instr_clone(b->shader, &ri->instr));
      nir_builder_instr_insert(b, &ri_k->instr);
      nir_src_rewrite(&ri_k->src[0], kk);
      nir_intrinsic_instr *ld_k = nir_instr_as_intrinsic(nir_instr_clone(b->shader, &intr->instr));
      nir_builder_instr_insert(b, &ld_k->instr);
      nir_src_rewrite(&ld_k->src[0], &ri_k->def);
      res = res ? nir_bcsel(b, nir_ieq_imm(b, idx, k), &ld_k->def, res) : &ld_k->def;
   }
   nir_def_replace(&intr->def, res);
   return true;
}

/* the element k clone of instr, its deref (an array deref of a variable) at the constant index k */
static nir_def *apple_dyn_clone(nir_builder *b, nir_instr *instr, nir_src *dsrc, nir_deref_instr *arr, unsigned k)
{
   nir_deref_instr *nd = nir_build_deref_array_imm(b, nir_deref_instr_parent(arr), k);
   nir_instr *c = nir_instr_clone(b->shader, instr);
   nir_builder_instr_insert(b, c);
   /* the clone's source at the same position as dsrc in the original */
   if (instr->type == nir_instr_type_intrinsic) {
      nir_intrinsic_instr *o = nir_instr_as_intrinsic(instr), *ci = nir_instr_as_intrinsic(c);
      for (unsigned i = 0; i < nir_intrinsic_infos[o->intrinsic].num_srcs; i++)
         if (&o->src[i] == dsrc)
            nir_src_rewrite(&ci->src[i], &nd->def);
      return nir_intrinsic_infos[o->intrinsic].has_dest ? &ci->def : NULL;
   }
   nir_tex_instr *o = nir_instr_as_tex(instr), *ct = nir_instr_as_tex(c);
   for (unsigned i = 0; i < o->num_srcs; i++)
      if (&o->src[i].src == dsrc ||
          (nir_src_as_deref(o->src[i].src) == arr && (o->src[i].src_type == nir_tex_src_texture_deref ||
                                                     o->src[i].src_type == nir_tex_src_sampler_deref)))
         nir_src_rewrite(&ct->src[i].src, &nd->def);
   return &ct->def;
}

static nir_def *apple_dyn_ladder(nir_builder *b, nir_instr *instr, nir_src *dsrc, nir_deref_instr *arr, nir_def *idx,
                                 unsigned k, unsigned n)
{
   if (k == n - 1)
      return apple_dyn_clone(b, instr, dsrc, arr, k);
   nir_push_if(b, nir_ieq_imm(b, idx, k));
   nir_def *a = apple_dyn_clone(b, instr, dsrc, arr, k);
   nir_push_else(b, NULL);
   nir_def *c = apple_dyn_ladder(b, instr, dsrc, arr, idx, k + 1, n);
   nir_pop_if(b, NULL);
   return a ? nir_if_phi(b, a, c) : NULL;
}

/*
 * apple-g4p: image ops on a descriptor array at a dynamic index: an if-ladder over the elements, each at a
 * constant index (Vulkan binding_model.descriptorset_random *.unifindexed.*.frag refused in imadd32 to idx0)
 */
static bool apple_lower_dyn_deref(nir_builder *b, nir_instr *instr, UNUSED void *data)
{
   /* textures: after the texture lowering (apple_lower_dyn_smp) */
   if (instr->type != nir_instr_type_intrinsic)
      return false;
   nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
   if (strncmp(nir_intrinsic_infos[intr->intrinsic].name, "image_deref_", 12))
      return false;
   nir_src *dsrc = &intr->src[0];
   nir_deref_instr *arr = nir_src_as_deref(*dsrc);
   if (!arr || arr->deref_type != nir_deref_type_array || nir_src_is_const(arr->arr.index))
      return false;
   nir_deref_instr *parent = nir_deref_instr_parent(arr);
   if (!parent || parent->deref_type != nir_deref_type_var || !glsl_type_is_array(parent->type))
      return false;
   const unsigned n = glsl_get_length(parent->type);
   if (n == 1) { /* the only valid index */
      b->cursor = nir_before_instr(&arr->instr);
      nir_src_rewrite(&arr->arr.index, nir_imm_intN_t(b, 0, arr->arr.index.ssa->bit_size));
      return true;
   }
   if (n < 2 || n > 16)
      return false;
   b->cursor = nir_before_instr(instr);
   nir_def *res = apple_dyn_ladder(b, instr, dsrc, arr, arr->arr.index.ssa, 0, n);
   if (nir_intrinsic_infos[intr->intrinsic].has_dest && res)
      nir_def_rewrite_uses(&intr->def, res);
   nir_instr_remove(instr);
   return true;
}

/*
 * apple-g4p (2026-12-20): a fragment program's colour outputs written as soon as their values exist. The A8's pixel
 * outputs are r0.. (reserved for the program anyway) and targets past them are tile-buffer stores; NIR keeps every
 * store_output at the end, so each value stayed in a temporary until then (GLES3.1 opaque_type_indexing
 * sampler.uniform.fragment.sampler2d: 4 RGBA32UI outputs, 16 words live across the other samples, "fragment
 * control-flow scratch" at every cut). Only stores in top-level blocks, moved (with a single-use ALU source) to just
 * after the latest top-level definition they read; programs reading outputs back are left alone.
 */
static bool apple_top_level(nir_block *blk)
{
   return blk->cf_node.parent->type == nir_cf_node_function;
}

static bool apple_hoist_fs_outputs(nir_shader *nir)
{
   nir_function_impl *impl = nir_shader_get_entrypoint(nir);
   nir_foreach_block (blk, impl)
      nir_foreach_instr (instr, blk)
         if (instr->type == nir_instr_type_intrinsic &&
             (nir_instr_as_intrinsic(instr)->intrinsic == nir_intrinsic_load_output ||
              nir_instr_as_intrinsic(instr)->intrinsic == nir_intrinsic_demote ||
              nir_instr_as_intrinsic(instr)->intrinsic == nir_intrinsic_terminate))
            return false;

   nir_metadata_require(impl, nir_metadata_block_index | nir_metadata_instr_index);
   bool progress = false;
   nir_foreach_block_safe (blk, impl) {
      if (!apple_top_level(blk))
         continue;
      nir_foreach_instr_safe (instr, blk) {
         if (instr->type != nir_instr_type_intrinsic)
            continue;
         nir_intrinsic_instr *st = nir_instr_as_intrinsic(instr);
         if (st->intrinsic != nir_intrinsic_store_output || !nir_src_is_const(st->src[1]) ||
             nir_intrinsic_io_semantics(st).location < FRAG_RESULT_DATA0)
            continue;
         nir_instr *src = nir_def_instr(st->src[0].ssa);
         /* the instructions to move: the store, and its source when an ALU op only it uses */
         nir_instr *first = st->instr.block == src->block && src->type == nir_instr_type_alu &&
                                  list_is_singular(&st->src[0].ssa->uses)
                               ? src
                               : NULL;
         /* the latest definition read, in a top-level block before the store */
         nir_instr *after = first ? NULL : src;
         bool ok = true;
         if (first) {
            nir_alu_instr *alu = nir_instr_as_alu(first);
            for (unsigned i = 0; i < nir_op_infos[alu->op].num_inputs; i++) {
               nir_instr *d = nir_def_instr(alu->src[i].src.ssa);
               if (!after || d->block->index > after->block->index ||
                   (d->block == after->block && d->index > after->index))
                  after = d;
            }
         }
         ok &= after && apple_top_level(after->block) && after->type != nir_instr_type_load_const &&
               after->type != nir_instr_type_undef;
         if (!ok)
            continue;
         /* past the phis of its block */
         nir_instr *pos = after;
         if (after->type == nir_instr_type_phi) {
            nir_phi_instr *last = nir_block_last_phi_instr(after->block);
            pos = &last->instr;
         }
         if (pos->block == st->instr.block && pos->index + 1 >= (first ? first->index : st->instr.index))
            continue;
         if (first) {
            nir_instr_remove(first);
            nir_instr_insert_after(pos, first);
            pos = first;
         }
         nir_instr_remove(&st->instr);
         nir_instr_insert_after(pos, &st->instr);
         /* the constant offset: a load_const defined before the new position */
         nir_instr *off = nir_def_instr(st->src[1].ssa);
         if (off->block->index > pos->block->index || (off->block == pos->block && off->index > pos->index)) {
            nir_builder b = nir_builder_at(nir_before_instr(&st->instr));
            nir_src_rewrite(&st->src[1], nir_imm_int(&b, nir_src_as_uint(st->src[1])));
         }
         progress = true;
      }
   }
   nir_progress(progress, impl, nir_metadata_control_flow);
   return progress;
}

/*
 * apple-g4p (2026-12-19): texture ops on a descriptor array at a dynamic index, after pco_nir_lower_tex: the texture
 * lowering ran once with the dynamic element (its fix-ups: integer formats, border emulation, 3D wrap, RG16 swizzle),
 * and only the hardware sample is laddered over the elements (its states must sit at constant shared slots); state /
 * meta words read as data at a dynamic element become a select chain of constant-element reads. Before, the whole
 * texture op was cloned per element (apple_lower_dyn_deref): GLES3.1 opaque_type_indexing.sampler.* vertex programs
 * of 4 x 8 samples spilled 431..1095 values and were refused.
 */
static bool apple_is_state_load(nir_intrinsic_instr *intr)
{
   return intr->intrinsic == nir_intrinsic_load_tex_state_pco || intr->intrinsic == nir_intrinsic_load_smp_state_pco ||
          intr->intrinsic == nir_intrinsic_load_tex_meta_pco || intr->intrinsic == nir_intrinsic_load_smp_meta_pco;
}

static unsigned apple_state_elems(nir_shader *nir, pco_data *data, nir_intrinsic_instr *ld)
{
   const unsigned set = nir_intrinsic_desc_set(ld), binding = nir_intrinsic_binding(ld);
   if (set < ARRAY_SIZE(data->common.desc_sets) && data->common.desc_sets[set].bindings &&
       binding < data->common.desc_sets[set].binding_count) {
      const pco_range *r = &data->common.desc_sets[set].bindings[binding].range;
      if (r->stride && r->count >= r->stride)
         return r->count / r->stride;
   }
   return apple_desc_array_len(nir, set, binding);
}

/* a clone of the state load @ld at the constant element k */
static nir_def *apple_state_load_at(nir_builder *b, nir_intrinsic_instr *ld, unsigned k)
{
   nir_def *kk = nir_imm_int(b, k); /* before the clone that uses it */
   nir_intrinsic_instr *c = nir_instr_as_intrinsic(nir_instr_clone(b->shader, &ld->instr));
   nir_builder_instr_insert(b, &c->instr);
   nir_src_rewrite(&c->src[0], kk);
   return &c->def;
}

static bool apple_dyn_state(nir_intrinsic_instr *intr, unsigned s)
{
   nir_intrinsic_instr *ld = nir_src_as_intrinsic(intr->src[s]);
   return ld && apple_is_state_load(ld) && !nir_src_is_const(ld->src[0]);
}

static nir_def *apple_smp_ladder(nir_builder *b, pco_data *data, nir_intrinsic_instr *smp, unsigned s, unsigned k,
                                 unsigned n)
{
   nir_intrinsic_instr *ld = nir_src_as_intrinsic(smp->src[s]);
   nir_def *elem = ld->src[0].ssa;
   const bool last = k == n - 1;
   if (!last)
      nir_push_if(b, nir_ieq_imm(b, elem, k));
   nir_def *st = apple_state_load_at(b, ld, k); /* before the sample that uses it */
   nir_intrinsic_instr *c = nir_instr_as_intrinsic(nir_instr_clone(b->shader, &smp->instr));
   nir_builder_instr_insert(b, &c->instr);
   nir_src_rewrite(&c->src[s], st);
   nir_def *a = nir_intrinsic_infos[smp->intrinsic].has_dest ? &c->def : NULL;
   /* the sampler's state at a dynamic element too: ladder it inside (s == 1 first) */
   if (s == 1 && apple_dyn_state(c, 2)) {
      nir_intrinsic_instr *sl = nir_src_as_intrinsic(c->src[2]);
      const unsigned m = CLAMP(apple_state_elems(b->shader, data, sl), 1, 16);
      nir_def *r = apple_smp_ladder(b, data, c, 2, 0, m);
      if (a)
         nir_def_rewrite_uses(a, r);
      nir_instr_remove(&c->instr);
      a = r;
   }
   if (last)
      return a;
   nir_push_else(b, NULL);
   nir_def *o = apple_smp_ladder(b, data, smp, s, k + 1, n);
   nir_pop_if(b, NULL);
   return a ? nir_if_phi(b, a, o) : NULL;
}

static bool apple_lower_dyn_smp(nir_builder *b, nir_intrinsic_instr *intr, void *cb)
{
   pco_data *data = cb;
   if (intr->intrinsic != nir_intrinsic_smp_pco && intr->intrinsic != nir_intrinsic_smp_raw_pco &&
       intr->intrinsic != nir_intrinsic_smp_coeffs_pco && intr->intrinsic != nir_intrinsic_smp_write_pco)
      return false;
   const unsigned s = apple_dyn_state(intr, 1) ? 1 : apple_dyn_state(intr, 2) ? 2 : 0;
   if (!s)
      return false;
   const unsigned n = CLAMP(apple_state_elems(b->shader, data, nir_src_as_intrinsic(intr->src[s])), 1, 16);
   b->cursor = nir_before_instr(&intr->instr);
   nir_def *r = apple_smp_ladder(b, data, intr, s, 0, n);
   if (r)
      nir_def_rewrite_uses(&intr->def, r);
   nir_instr_remove(&intr->instr);
   return true;
}

static nir_def *apple_state_tree(nir_builder *b, nir_intrinsic_instr *ld, nir_def *elem, unsigned lo, unsigned cnt)
{
   if (cnt == 1)
      return apple_state_load_at(b, ld, lo);
   const unsigned half = 1u << (util_last_bit(cnt - 1) - 1); /* the largest power of two below cnt */
   nir_def *a = apple_state_tree(b, ld, elem, lo, half);
   nir_def *c = apple_state_tree(b, ld, elem, lo + half, cnt - half);
   return nir_bcsel(b, nir_i2b(b, nir_iand_imm(b, elem, half)), c, a);
}

/* the remaining dynamic-element state / meta reads (data: sizes, levels, kinds): a select chain */
static bool apple_lower_dyn_state_load(nir_builder *b, nir_intrinsic_instr *intr, void *cb)
{
   pco_data *data = cb;
   if (!apple_is_state_load(intr) || nir_src_is_const(intr->src[0]))
      return false;
   const unsigned n = CLAMP(apple_state_elems(b->shader, data, intr), 1, 16);
   b->cursor = nir_after_instr(&intr->instr);
   nir_def *elem = intr->src[0].ssa, *res;
   /* a tree on the index bits, depth first: log2(n) tests instead of n - 1 compares, log2(n) values live */
   res = apple_state_tree(b, intr, elem, 0, n);
   nir_def_replace(&intr->def, res);
   return true;
}

static bool can_remove_var(nir_variable *var, UNUSED void *data)
{
   return !var->data.always_active_io;
}

/**
 * \brief Performs linking optimizations on consecutive NIR shader stages.
 *
 * \param[in] ctx PCO compiler context.
 * \param[in,out] producer NIR producer shader.
 * \param[in,out] consumer NIR consumer shader.
 * \param[in,out] producer_data Producer shader data.
 * \param[in,out] consumer_data Consumer shader data.
 */
/*
 * apple-g4p: the A8 iterates a flat varying through its float datapath (re/A8-GPU-MODEL.md, flat iterates): a
 * normal float arrives exactly, an integer's bits do not (denormal patterns read 0). A 32-bit integer flat varying
 * goes as two exact floats, the high and the low 16 bits: the high half in the varying's own slot, the low half in
 * the lowest VAR slot neither stage uses (same component). The fragment shader rebuilds (hi << 16) | lo.
 * Float-typed flat varyings too: after the cross-stage optimisations a "float" varying may carry integer bits (a
 * comparison moved into the vertex shader: a boolean 1 / ~0, GLES3 shaders.linkage.varying.interpolation.flat),
 * so those whose value the fragment shader uses as bits are split too (apple_flat_needs_bits;
 */
static nir_variable *apple_find_io(nir_shader *nir, nir_variable_mode mode, int loc, unsigned frac)
{
   nir_foreach_variable_with_modes (v, nir, mode) {
      if (v->data.location == loc && v->data.location_frac == frac)
         return v;
   }
   return NULL;
}

static bool apple_int_flat_ok(const nir_variable *v)
{
   const struct glsl_type *t = v->type;
   return v->data.location >= VARYING_SLOT_VAR0 && v->data.location <= VARYING_SLOT_VAR31 &&
          glsl_type_is_scalar(t) && glsl_type_is_32bit(t) &&
          (glsl_get_base_type(t) == GLSL_TYPE_UINT || glsl_get_base_type(t) == GLSL_TYPE_INT ||
           glsl_get_base_type(t) == GLSL_TYPE_FLOAT);
}

/* every access to var is a whole-variable load_deref / store_deref (anything else: the split would miss it) */
static bool apple_io_plain(nir_shader *nir, nir_variable *var)
{
   nir_foreach_function_impl (impl, nir) {
      nir_foreach_block (block, impl) {
         nir_foreach_instr (instr, block) {
            if (instr->type == nir_instr_type_deref) {
               nir_deref_instr *d = nir_instr_as_deref(instr);
               if (d->deref_type != nir_deref_type_var && nir_deref_instr_get_variable(d) == var)
                  return false;
               continue;
            }
            if (instr->type != nir_instr_type_intrinsic)
               continue;
            nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
            const nir_intrinsic_info *info = &nir_intrinsic_infos[intr->intrinsic];
            for (unsigned k = 0; k < info->num_srcs; k++) {
               nir_deref_instr *d = nir_src_as_deref(intr->src[k]);
               if (!d || nir_deref_instr_get_variable(d) != var)
                  continue;
               if (k != 0 || (intr->intrinsic != nir_intrinsic_load_deref && intr->intrinsic != nir_intrinsic_store_deref))
                  return false;
               if (intr->intrinsic == nir_intrinsic_store_deref && nir_intrinsic_write_mask(intr) != 1)
                  return false;
            }
         }
      }
   }
   return true;
}

/*
 * a float-typed flat input whose loaded value the fragment shader uses as bits (an integer / bitwise ALU op, a
 * store to an integer output, anything not a float op): it may carry integer bits (a comparison Zink moved into the
 * vertex shader), split it. Float uses only: kept whole, within an ulp under the real W (fewer coefficients).
 */
static bool apple_def_used_as_bits(nir_def *def, unsigned depth)
{
   nir_foreach_use (src, def) {
      if (nir_src_is_if(src))
         return true;
      nir_instr *u = nir_src_use_instr(src);
      if (u->type == nir_instr_type_alu) {
         nir_alu_instr *alu = nir_instr_as_alu(u);
         const unsigned i = (nir_alu_src *)container_of(src, nir_alu_src, src) - alu->src;
         const nir_alu_type t = nir_op_infos[alu->op].input_types[i];
         if (nir_alu_type_get_base_type(t) == nir_type_float)
            continue;
         /* moves / vectors / selects pass the value on: look at their uses */
         if ((alu->op == nir_op_mov || nir_op_is_vec(alu->op) || (alu->op == nir_op_bcsel && i > 0)) && depth < 4 &&
             !apple_def_used_as_bits(&alu->def, depth + 1))
            continue;
         return true;
      }
      if (u->type == nir_instr_type_intrinsic) {
         nir_intrinsic_instr *intr = nir_instr_as_intrinsic(u);
         if (intr->intrinsic == nir_intrinsic_store_deref) {
            nir_variable *v = nir_deref_instr_get_variable(nir_src_as_deref(intr->src[0]));
            if (v && glsl_get_base_type(glsl_without_array(v->type)) == GLSL_TYPE_FLOAT)
               continue;
         }
      }
      return true;
   }
   return false;
}

static bool apple_flat_needs_bits(nir_shader *consumer, nir_variable *in)
{
   if (glsl_get_base_type(in->type) != GLSL_TYPE_FLOAT)
      return true;
   nir_foreach_function_impl (impl, consumer) {
      nir_foreach_block (block, impl) {
         nir_foreach_instr (instr, block) {
            if (instr->type != nir_instr_type_intrinsic)
               continue;
            nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
            if (intr->intrinsic == nir_intrinsic_load_deref &&
                nir_deref_instr_get_variable(nir_src_as_deref(intr->src[0])) == in &&
                apple_def_used_as_bits(&intr->def, 0))
               return true;
         }
      }
   }
   return false;
}

static void apple_split_int_flat(nir_shader *producer, nir_shader *consumer)
{
   if (consumer->info.stage != MESA_SHADER_FRAGMENT || producer->xfb_info)
      return;

   /*
    * component occupancy of the 32 VAR slots in both stages, and the slots holding anything but flat 32-bit
    * scalars (a low half may join a slot only when all of it is flat: one iterator, one shade model per slot)
    */
   uint8_t comps[32] = { 0 };
   uint32_t nonflat = 0;
   nir_variable_mode modes[2] = { nir_var_shader_out, nir_var_shader_in };
   nir_shader *sh[2] = { producer, consumer };
   for (unsigned k = 0; k < 2; k++) {
      nir_foreach_variable_with_modes (v, sh[k], modes[k]) {
         if (v->data.location < VARYING_SLOT_VAR0 || v->data.location > VARYING_SLOT_VAR31)
            continue;
         const unsigned l = v->data.location - VARYING_SLOT_VAR0;
         if (glsl_type_is_scalar(v->type) && glsl_type_is_32bit(v->type)) {
            comps[l] |= BITFIELD_BIT(v->data.location_frac & 3);
            if (k == 1 && v->data.interpolation != INTERP_MODE_FLAT)
               nonflat |= BITFIELD_BIT(l);
            continue;
         }
         const unsigned ns = MAX2(1u, glsl_count_vec4_slots(v->type, false, false));
         for (unsigned j = l; j < MIN2(32u, l + ns); j++) {
            comps[j] = 0xf;
            nonflat |= BITFIELD_BIT(j);
         }
      }
   }

   /* the pairs to split: an integer flat input with its producer output, and where its low half goes */
   nir_variable *outs[128], *ins[128];
   int lo_slot[128], lo_frac[128];
   unsigned n = 0, fresh = 32, fresh_c = 4;
   nir_foreach_variable_with_modes (in, consumer, nir_var_shader_in) {
      if (!apple_int_flat_ok(in) || in->data.interpolation != INTERP_MODE_FLAT || n == ARRAY_SIZE(ins))
         continue;
      nir_variable *out = apple_find_io(producer, nir_var_shader_out, in->data.location, in->data.location_frac);
      if (!out || !apple_int_flat_ok(out) || !apple_io_plain(producer, out) || !apple_io_plain(consumer, in) ||
          !apple_flat_needs_bits(consumer, in))
         continue;
      const unsigned l = in->data.location - VARYING_SLOT_VAR0;
      int ls = -1, lf = -1;
      if (!(nonflat & BITFIELD_BIT(l)) && comps[l] != 0xf) {
         ls = l;
         lf = ffs(~comps[l] & 0xf) - 1;
      } else {
         if (fresh_c == 4) { /* a new slot, filled from component 0 */
            fresh = 32;
            for (unsigned j = 0; j < 32; j++) {
               if (!comps[j]) {
                  fresh = j;
                  break;
               }
            }
            fresh_c = 0;
         }
         if (fresh == 32)
            continue;
         ls = fresh;
         lf = fresh_c++;
      }
      comps[ls] |= BITFIELD_BIT(lf);
      outs[n] = out;
      lo_slot[n] = ls;
      lo_frac[n] = lf;
      ins[n++] = in;
   }
   if (!n)
      return;

   for (unsigned i = 0; i < n; i++) {
      const int loc = VARYING_SLOT_VAR0 + lo_slot[i];
      nir_variable *olo = nir_variable_clone(outs[i], producer);
      nir_variable *ilo = nir_variable_clone(ins[i], consumer);
      olo->data.location = loc;
      ilo->data.location = loc;
      olo->data.location_frac = ilo->data.location_frac = lo_frac[i];
      olo->name = ralloc_asprintf(producer, "%s_lo", outs[i]->name ? outs[i]->name : "flat");
      ilo->name = ralloc_asprintf(consumer, "%s_lo", ins[i]->name ? ins[i]->name : "flat");
      olo->type = ilo->type = outs[i]->type = ins[i]->type = glsl_float_type();
      olo->data.interpolation = ilo->data.interpolation = INTERP_MODE_FLAT;
      outs[i]->data.interpolation = INTERP_MODE_FLAT;
      nir_shader_add_variable(producer, olo);
      nir_shader_add_variable(consumer, ilo);

      /* producer: stores of u become stores of float(u >> 16) and float(u & 0xffff) */
      nir_foreach_function_impl (impl, producer) {
         nir_builder b = nir_builder_create(impl);
         nir_foreach_block (block, impl) {
            nir_foreach_instr_safe (instr, block) {
               if (instr->type != nir_instr_type_intrinsic)
                  continue;
               nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
               if (intr->intrinsic != nir_intrinsic_store_deref ||
                   nir_deref_instr_get_variable(nir_src_as_deref(intr->src[0])) != outs[i])
                  continue;
               nir_deref_instr *d = nir_src_as_deref(intr->src[0]);
               if (d->deref_type != nir_deref_type_var)
                  continue;
               b.cursor = nir_before_instr(instr);
               nir_def *u = intr->src[1].ssa;
               nir_store_var(&b, olo, nir_u2f32(&b, nir_iand_imm(&b, u, 0xffff)), 1);
               nir_src_rewrite(&intr->src[1], nir_u2f32(&b, nir_ushr_imm(&b, u, 16)));
               d->type = glsl_float_type();
            }
         }
         nir_progress(true, impl, nir_metadata_control_flow);
      }

      /* consumer: loads rebuild (uint(hi) << 16) | uint(lo) */
      nir_foreach_function_impl (impl, consumer) {
         nir_builder b = nir_builder_create(impl);
         nir_foreach_block (block, impl) {
            nir_foreach_instr_safe (instr, block) {
               if (instr->type != nir_instr_type_intrinsic)
                  continue;
               nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
               if (intr->intrinsic != nir_intrinsic_load_deref ||
                   nir_deref_instr_get_variable(nir_src_as_deref(intr->src[0])) != ins[i])
                  continue;
               nir_deref_instr *d = nir_src_as_deref(intr->src[0]);
               if (d->deref_type != nir_deref_type_var)
                  continue;
               d->type = glsl_float_type();
               b.cursor = nir_after_instr(instr);
               /*
                * rounded: with the real W (pos.w) and the flat perspective bit the halves arrive within an ulp, not
                * exact (g4pvk per-vertex w: 16608 read as 16607.99)
                */
               nir_def *hi = nir_f2u32(&b, nir_fround_even(&b, &intr->def));
               nir_def *lo = nir_f2u32(&b, nir_fround_even(&b, nir_load_var(&b, ilo)));
               nir_def *u = nir_ior(&b, nir_ishl_imm(&b, hi, 16), lo);
               nir_def_rewrite_uses_after(&intr->def, u);
            }
         }
         nir_progress(true, impl, nir_metadata_control_flow);
      }
   }
}

/*
 * apple-g4p: struct varyings (Vulkan keeps them whole through linking) split into one variable per member at
 * consecutive locations, so the flat transport below sees their scalars (Vulkan glsl.linkage.varying.struct.*).
 * Only when every access is through a member deref of the variable. 2026-12-30: arrays of structs too, at
 * constant indices, one variable per element and member: a struct array stayed whole and its integer members went
 * as raw bits through the float iterator (pipeline interface_matching *member_of_array_of_structures*_frag_in).
 */
static void apple_split_io_structs(nir_shader *nir, nir_variable_mode mode)
{
   nir_variable *vars[64];
   unsigned n = 0;
   nir_foreach_variable_with_modes (v, nir, mode) {
      const struct glsl_type *t = v->type;
      if (glsl_type_is_array(t) && glsl_type_is_struct(glsl_get_array_element(t)) && !glsl_type_is_unsized_array(t))
         t = glsl_get_array_element(t);
      if (glsl_type_is_struct(t) && v->data.location >= VARYING_SLOT_VAR0 && n < ARRAY_SIZE(vars))
         vars[n++] = v;
   }
   for (unsigned i = 0; i < n; i++) {
      nir_variable *v = vars[i];
      const bool arr = glsl_type_is_array(v->type);
      const struct glsl_type *st = arr ? glsl_get_array_element(v->type) : v->type;
      const unsigned ne = arr ? glsl_get_length(v->type) : 1;
      const unsigned nm = glsl_get_length(st);
      bool ok = ne * nm <= 64;
      /* an array's members are placed by count: explicit member locations only in a plain struct */
      for (unsigned m = 0; arr && m < nm; m++)
         ok &= glsl_get_struct_field_data(st, m)->location < VARYING_SLOT_VAR0;
      nir_foreach_function_impl (impl, nir) {
         nir_foreach_block (block, impl) {
            nir_foreach_instr (instr, block) {
               if (instr->type != nir_instr_type_deref)
                  continue;
               nir_deref_instr *d = nir_instr_as_deref(instr);
               if (d->deref_type != nir_deref_type_var || d->var != v)
                  continue;
               nir_foreach_use_including_if (src, &d->def) {
                  if (nir_src_is_if(src) || nir_src_use_instr(src)->type != nir_instr_type_deref) {
                     ok = false;
                     continue;
                  }
                  nir_deref_instr *u = nir_instr_as_deref(nir_src_use_instr(src));
                  if (!arr) {
                     ok &= u->deref_type == nir_deref_type_struct;
                     continue;
                  }
                  if (u->deref_type != nir_deref_type_array || !nir_src_is_const(u->arr.index) ||
                      nir_src_as_uint(u->arr.index) >= ne) {
                     ok = false;
                     continue;
                  }
                  nir_foreach_use_including_if (src2, &u->def) {
                     if (nir_src_is_if(src2) || nir_src_use_instr(src2)->type != nir_instr_type_deref ||
                         nir_instr_as_deref(nir_src_use_instr(src2))->deref_type != nir_deref_type_struct)
                        ok = false;
                  }
               }
            }
         }
      }
      if (!ok)
         continue;

      nir_variable *mv[64];
      unsigned loc = v->data.location;
      for (unsigned e = 0; e < ne; e++) {
         for (unsigned m = 0; m < nm; m++) {
            const struct glsl_struct_field *f = glsl_get_struct_field_data(st, m);
            nir_variable *x = mv[e * nm + m] = nir_variable_clone(v, nir);
            x->type = f->type;
            x->name = arr ? ralloc_asprintf(nir, "%s_%u_%u", v->name ? v->name : "io", e, m)
                          : ralloc_asprintf(nir, "%s_%u", v->name ? v->name : "io", m);
            x->data.location = f->location >= VARYING_SLOT_VAR0 ? (int)f->location : (int)loc;
            x->data.location_frac = 0;
            if (f->interpolation != INTERP_MODE_NONE || x->data.interpolation == INTERP_MODE_NONE)
               x->data.interpolation = f->interpolation ? f->interpolation : v->data.interpolation;
            if (glsl_base_type_is_integer(glsl_get_base_type(glsl_without_array_or_matrix(f->type))) &&
                mode == nir_var_shader_in)
               x->data.interpolation = INTERP_MODE_FLAT;
            loc = x->data.location + glsl_count_vec4_slots(f->type, false, false);
            nir_shader_add_variable(nir, x);
         }
      }

      nir_foreach_function_impl (impl, nir) {
         nir_builder b = nir_builder_create(impl);
         nir_foreach_block (block, impl) {
            nir_foreach_instr_safe (instr, block) {
               if (instr->type != nir_instr_type_deref)
                  continue;
               nir_deref_instr *d = nir_instr_as_deref(instr);
               if (d->deref_type != nir_deref_type_struct)
                  continue;
               nir_deref_instr *p = nir_deref_instr_parent(d), *a = NULL;
               if (arr) {
                  if (!p || p->deref_type != nir_deref_type_array)
                     continue;
                  a = p;
                  p = nir_deref_instr_parent(p);
               }
               if (!p || p->deref_type != nir_deref_type_var || p->var != v)
                  continue;
               /* v's own array derefs only: their indices were checked constant above */
               const unsigned e = a ? nir_src_as_uint(a->arr.index) : 0;
               b.cursor = nir_before_instr(instr);
               nir_deref_instr *nd = nir_build_deref_var(&b, mv[e * nm + d->strct.index]);
               nir_def_replace(&d->def, &nd->def);
            }
         }
         nir_progress(true, impl, nir_metadata_control_flow);
      }
      exec_node_remove(&v->node);
   }
}

/*
 * apple-g4p: every fragment iterate divides by the W slot. From pos.w (1 / w) a noperspective value reads v x w
 * (Vulkan draw.renderpass.linear_interpolation); a fragment shader with noperspective but no perspective inputs gets
 * its W from a vertex output fixed at 1.0 (this slot). Shaders with perspective inputs keep pos.w (their
 * noperspective values are right only where w = 1). Flat iterates carry the perspective bit and are right with
 * either source.w always.
 */
static void apple_link_ones(nir_shader *producer, nir_shader *consumer, pco_data *consumer_data)
{
   if (consumer->info.stage != MESA_SHADER_FRAGMENT)
      return;

   /*
    * with perspective inputs too: W stays pos.w, and a noperspective varying fixed at 1.0 iterates to the factor
    * every noperspective value carries (w): the noperspective values are divided by it (to within an ulp;
    * Vulkan draw.renderpass.multiple_interpolation compares the two kinds of pipeline).
    */
   bool any_np = false, any_persp = false;
   uint32_t used = 0;
   nir_foreach_variable_with_modes (v, consumer, nir_var_shader_in) {
      if (v->data.location < VARYING_SLOT_VAR0)
         continue;
      if (v->data.interpolation == INTERP_MODE_NOPERSPECTIVE)
         any_np = true;
      else if (v->data.interpolation != INTERP_MODE_FLAT)
         any_persp = true;
   }
   /*
    * no perspective inputs: the 1.0 W source also for flat-only shaders (flat values exact there, no perspective
    * bit; with pos.w and the bit they come within an ulp, and a split low half near 65535 rounded wrong: GLES3
    * fragment_out.basic.int.rg32i_highp_*)
    */
   bool any_flat = false;
   nir_foreach_variable_with_modes (v, consumer, nir_var_shader_in) {
      if (v->data.location >= VARYING_SLOT_VAR0 && v->data.interpolation == INTERP_MODE_FLAT)
         any_flat = true;
   }
   if (any_persp ? (!any_np) : (!any_np && (!any_flat)))
      return;

   nir_variable_mode modes[2] = { nir_var_shader_out, nir_var_shader_in };
   nir_shader *sh[2] = { producer, consumer };
   for (unsigned k = 0; k < 2; k++) {
      nir_foreach_variable_with_modes (v, sh[k], modes[k]) {
         if (v->data.location >= VARYING_SLOT_VAR0 && v->data.location <= VARYING_SLOT_VAR31)
            used |= BITFIELD_RANGE(v->data.location - VARYING_SLOT_VAR0,
                                   MIN2(32u - (v->data.location - VARYING_SLOT_VAR0),
                                        MAX2(1u, glsl_count_vec4_slots(v->type, false, false))));
      }
   }
   if (!~used)
      return;

   const unsigned loc = VARYING_SLOT_VAR0 + ffs(~used) - 1;
   nir_variable *ones = nir_variable_create(producer, nir_var_shader_out, glsl_float_type(), "apple_ones");
   ones->data.location = loc;
   ones->data.interpolation = INTERP_MODE_FLAT;
   ones->data.always_active_io = true;
   nir_function_impl *impl = nir_shader_get_entrypoint(producer);
   nir_builder b = nir_builder_at(nir_after_impl(impl));
   nir_store_var(&b, ones, nir_imm_float(&b, 1.0f), 1);
   nir_progress(true, impl, nir_metadata_control_flow);
   producer->info.outputs_written |= BITFIELD64_BIT(loc);
   if (!any_persp) {
      consumer_data->fs.apple_ones_loc = loc;
      return;
   }

   nir_variable *np[128];
   unsigned nn = 0;
   nir_foreach_variable_with_modes (v, consumer, nir_var_shader_in) {
      if (v->data.location >= VARYING_SLOT_VAR0 && v->data.interpolation == INTERP_MODE_NOPERSPECTIVE &&
          nn < ARRAY_SIZE(np))
         np[nn++] = v;
   }
   ones->data.interpolation = INTERP_MODE_NOPERSPECTIVE;
   nir_variable *in = nir_variable_create(consumer, nir_var_shader_in, glsl_float_type(), "apple_np_ones");
   in->data.location = loc;
   in->data.interpolation = INTERP_MODE_NOPERSPECTIVE;
   nir_function_impl *ci = nir_shader_get_entrypoint(consumer);
   nir_builder cb = nir_builder_at(nir_before_impl(ci));
   nir_def *rf = nir_frcp(&cb, nir_load_var(&cb, in));
   nir_foreach_block (block, ci) {
      nir_foreach_instr_safe (instr, block) {
         if (instr->type != nir_instr_type_intrinsic)
            continue;
         nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
         if (intr->intrinsic != nir_intrinsic_load_deref || intr->def.bit_size != 32)
            continue;
         nir_variable *v = nir_deref_instr_get_variable(nir_src_as_deref(intr->src[0]));
         bool hit = false;
         for (unsigned i = 0; i < nn && !hit; i++)
            hit = np[i] == v;
         if (!hit)
            continue;
         cb.cursor = nir_after_instr(instr);
         nir_def *c = nir_fmul(&cb, &intr->def, rf);
         nir_def_rewrite_uses_after(&intr->def, c);
      }
   }
   nir_progress(true, ci, nir_metadata_control_flow);
}

void pco_link_nir(pco_ctx *ctx,
                  nir_shader *producer,
                  nir_shader *consumer,
                  pco_data *producer_data,
                  pco_data *consumer_data)
{
   pco_nir_link_multiview(producer, consumer, consumer_data, ctx->apple_usc);
   pco_nir_link_clip_cull_vars(producer, consumer);

   nir_lower_io_array_vars_to_elements(producer, consumer);
   nir_validate_shader(producer, "after nir_lower_io_array_vars_to_elements");
   nir_validate_shader(consumer, "after nir_lower_io_array_vars_to_elements");

   if (ctx->apple_usc && consumer->info.stage == MESA_SHADER_FRAGMENT) {
      apple_split_io_structs(producer, nir_var_shader_out);
      apple_split_io_structs(consumer, nir_var_shader_in);
      NIR_PASS(_, producer, nir_opt_dce);
      NIR_PASS(_, consumer, nir_opt_dce);
   }

   NIR_PASS(_, producer, nir_lower_io_vars_to_scalar, nir_var_shader_out);
   NIR_PASS(_, consumer, nir_lower_io_vars_to_scalar, nir_var_shader_in);

   pco_nir_opt(ctx, producer, producer_data, true);
   pco_nir_opt(ctx, consumer, consumer_data, true);

   if (nir_link_opt_varyings(producer, consumer))
      pco_nir_opt(ctx, consumer, consumer_data, true);

   nir_remove_dead_variables_options rdv = {
      .can_remove_var = can_remove_var,
   };

   NIR_PASS(_, producer, nir_remove_dead_variables, nir_var_shader_out, &rdv);
   NIR_PASS(_, consumer, nir_remove_dead_variables, nir_var_shader_in, &rdv);

   bool progress = nir_remove_unused_varyings(producer, consumer);
   nir_compact_varyings(producer, consumer, true);

   if (progress) {
      NIR_PASS(_, producer, nir_lower_global_vars_to_local);
      NIR_PASS(_, consumer, nir_lower_global_vars_to_local);

      NIR_PASS(_,
               producer,
               nir_lower_indirect_derefs_to_if_else_trees,
               nir_var_shader_in | nir_var_shader_out,
               UINT32_MAX);
      NIR_PASS(_,
               consumer,
               nir_lower_indirect_derefs_to_if_else_trees,
               nir_var_shader_in | nir_var_shader_out,
               UINT32_MAX);

      pco_nir_opt(ctx, producer, producer_data, true);
      pco_nir_opt(ctx, consumer, consumer_data, true);
   }

   if (ctx->apple_usc) {
      apple_split_int_flat(producer, consumer);
      apple_link_ones(producer, consumer, consumer_data);
   }

   /*
    * apple-g4p (2026-12-15): where compaction left the view index varying (pco_nir_link_multiview), for loads added
    * after linking (input attachment layer); before vectorizing merges it into another variable
    */
   if (consumer->info.stage == MESA_SHADER_FRAGMENT && consumer_data->common.multiview) {
      nir_foreach_shader_in_variable (v, consumer) {
         if (v->name && !strcmp(v->name, "view_index")) {
            consumer_data->fs.view_index_slot = v->data.location;
            consumer_data->fs.view_index_frac = v->data.location_frac;
         }
      }
   }

   NIR_PASS(_, producer, nir_opt_vectorize_io_vars, nir_var_shader_out);
   NIR_PASS(_, producer, nir_opt_combine_stores, nir_var_shader_out);
   NIR_PASS(_, consumer, nir_opt_vectorize_io_vars, nir_var_shader_in);

   if (pco_should_print_nir(producer)) {
      puts("producer after pco_link_nir:");
      nir_print_shader(producer, stdout);
   }

   if (pco_should_print_nir(consumer)) {
      puts("consumer after pco_link_nir:");
      nir_print_shader(consumer, stdout);
   }
}

/**
 * \brief Performs reverse linking optimizations on consecutive NIR shader
 * stages.
 *
 * \param[in] ctx PCO compiler context.
 * \param[in,out] producer NIR producer shader.
 * \param[in,out] consumer NIR consumer shader.
 */
void pco_rev_link_nir(pco_ctx *ctx, nir_shader *producer, nir_shader *consumer)
{
   /* Propagate back/adjust the interpolation qualifiers. */
   nir_foreach_shader_in_variable (in_var, consumer) {
      if (in_var->data.location == VARYING_SLOT_POS ||
          in_var->data.location == VARYING_SLOT_PNTC) {
         in_var->data.interpolation = INTERP_MODE_NOPERSPECTIVE;
      } else if (in_var->data.interpolation == INTERP_MODE_NONE) {
         in_var->data.interpolation = INTERP_MODE_SMOOTH;
      }

      nir_foreach_shader_out_variable (out_var, producer) {
         if (!varyings_match(out_var, in_var))
            continue;

         out_var->data.interpolation = in_var->data.interpolation;
         break;
      }
   }

   if (pco_should_print_nir(producer)) {
      puts("producer after pco_rev_link_nir:");
      nir_print_shader(producer, stdout);
   }

   if (pco_should_print_nir(consumer)) {
      puts("consumer after pco_rev_link_nir:");
      nir_print_shader(consumer, stdout);
   }
}

/* the descriptor's third component (pco_nir_lower_vk: always 0) */
static bool apple_is_desc_z(nir_scalar sc)
{
   sc = nir_scalar_chase_movs(sc);
   if (sc.comp != 2 || !nir_scalar_is_intrinsic(sc))
      return false;
   return nir_scalar_intrinsic_op(sc) == nir_intrinsic_load_vulkan_descriptor;
}

/* apple-g4p: a UBO offset that becomes a constant once the descriptor is lowered: c, desc.z or c + desc.z */
static bool apple_ubo_offset_const(nir_def *off)
{
   nir_scalar sc = nir_scalar_chase_movs(nir_get_scalar(off, 0));
   if (nir_scalar_is_const(sc) || apple_is_desc_z(sc))
      return true;
   if (!nir_scalar_is_alu(sc) || nir_scalar_alu_op(sc) != nir_op_iadd)
      return false;
   const nir_scalar a = nir_scalar_chase_movs(nir_scalar_chase_alu_src(sc, 0));
   const nir_scalar b = nir_scalar_chase_movs(nir_scalar_chase_alu_src(sc, 1));
   return (nir_scalar_is_const(a) && apple_is_desc_z(b)) || (nir_scalar_is_const(b) && apple_is_desc_z(a));
}

/*
 * apple-g4p (2026-12-23): robustImageAccess for texelFetch (storage images: nir_lower_robust_access): a texel outside the
 * level returns zero, and is fetched at 0, inside the image. Texel buffers have their own check (apple_bound_texel_buffer).
 */

/* G4P_DBGTEXZERO=mask (tool, hang bisection): compute texture ops of the masked kinds give zero instead
 * (1 tex, 2 txl, 4 txd, 8 txf, 16 any other op) */
static bool apple_dbg_tex_zero(nir_builder *b, nir_tex_instr *tex, void *data)
{
   unsigned mask = *(unsigned *)data, bit;
   switch (tex->op) {
   case nir_texop_tex: bit = 1; break;
   case nir_texop_txl: bit = 2; break;
   case nir_texop_txd: bit = 4; break;
   case nir_texop_txf: bit = 8; break;
   default: bit = 16; break;
   }
   if (!(mask & bit))
      return false;
   b->cursor = nir_before_instr(&tex->instr);
   nir_def_replace(&tex->def, nir_imm_zero(b, tex->def.num_components, tex->def.bit_size));
   return true;
}


/* apple-g4p (2026-12-30): any loop left in the shader (the job may run long: the longest deadline) */
static bool apple_cf_has_loop(struct exec_list *list)
{
   foreach_list_typed (nir_cf_node, node, node, list) {
      if (node->type == nir_cf_node_loop)
         return true;
      if (node->type == nir_cf_node_if) {
         nir_if *nif = nir_cf_node_as_if(node);
         if (apple_cf_has_loop(&nif->then_list) || apple_cf_has_loop(&nif->else_list))
            return true;
      }
   }
   return false;
}

static bool apple_robust_txf(nir_builder *b, nir_tex_instr *tex, void *cb_data)
{
   if ((tex->op != nir_texop_txf && tex->op != nir_texop_txf_ms) || tex->sampler_dim == GLSL_SAMPLER_DIM_BUF ||
       tex->sampler_dim == GLSL_SAMPLER_DIM_SUBPASS || tex->sampler_dim == GLSL_SAMPLER_DIM_SUBPASS_MS || tex->is_sparse)
      return false;

   const int ci = nir_tex_instr_src_index(tex, nir_tex_src_coord);
   const int li = nir_tex_instr_src_index(tex, nir_tex_src_lod);
   if (ci < 0)
      return false;

   b->cursor = nir_before_instr(&tex->instr);
   nir_def *coord = tex->src[ci].src.ssa;
   nir_def *size = nir_get_texture_size(b, tex);
   nir_def *lod = li >= 0 ? nir_u2u32(b, tex->src[li].src.ssa) : NULL;
   nir_def *in = NULL;
   for (unsigned i = 0; i < tex->coord_components; i++) {
      nir_def *n = nir_channel(b, size, i);
      if (lod && !(tex->is_array && i == tex->coord_components - 1))
         n = nir_umax_imm(b, nir_ushr(b, n, lod), 1);
      nir_def *ok = nir_ult(b, nir_i2i32(b, nir_channel(b, coord, i)), n);
      in = in ? nir_iand(b, in, ok) : ok;
   }
   /*
    * apple-g4p (2026-12-31): the level too: a level past the image's (or negative: unsigned) is out of bounds
    * (robustness2 sampled_image texelFetch(t, 0, c), c = -10..10, expects the out-of-bounds value; the A8 clamps the
    * level and returned texels). Fetched at level 0 then. G4P_NOROBUSTLOD=1: the level unchecked.
    */
   if (lod && tex->op == nir_texop_txf && !g4p_opt(NOROBUSTLOD)) {
      unsigned nsrc = 0;
      for (unsigned i = 0; i < tex->num_srcs; i++)
         nsrc += tex->src[i].src_type == nir_tex_src_texture_deref ||
                 tex->src[i].src_type == nir_tex_src_texture_offset ||
                 tex->src[i].src_type == nir_tex_src_texture_handle;
      nir_tex_instr *q = nir_tex_instr_create(b->shader, nsrc);
      q->op = nir_texop_query_levels;
      q->sampler_dim = tex->sampler_dim;
      q->is_array = tex->is_array;
      q->dest_type = nir_type_int32;
      q->texture_index = tex->texture_index;
      q->sampler_index = tex->sampler_index;
      for (unsigned i = 0, k = 0; i < tex->num_srcs; i++)
         if (tex->src[i].src_type == nir_tex_src_texture_deref || tex->src[i].src_type == nir_tex_src_texture_offset ||
             tex->src[i].src_type == nir_tex_src_texture_handle) {
            q->src[k].src_type = tex->src[i].src_type;
            q->src[k++].src = nir_src_for_ssa(tex->src[i].src.ssa);
         }
      nir_def_init(&q->instr, &q->def, 1, 32);
      nir_builder_instr_insert(b, &q->instr);
      nir_def *lod_ok = nir_ult(b, lod, &q->def);
      in = in ? nir_iand(b, in, lod_ok) : lod_ok;
      nir_def *lsrc = tex->src[li].src.ssa;
      nir_src_rewrite(&tex->src[li].src, nir_bcsel(b, lod_ok, lsrc, nir_imm_zero(b, 1, lsrc->bit_size)));
   }
   nir_src_rewrite(&tex->src[ci].src, nir_bcsel(b, in, coord, nir_imm_zero(b, coord->num_components, coord->bit_size)));

   b->cursor = nir_after_instr(&tex->instr);
   nir_def *oob = nir_imm_zero(b, tex->def.num_components, tex->def.bit_size);
   /*
    * apple-g4p (2026-12-31): robustness2: (0, 0, 0, 1) for a view without alpha (the view's channel count from its
    * formatless info, APPLE_TXSFMT; G4P_NOROBUST2ALPHA=1: zero as robustness 1)
    */
   const pco_data *pdata = cb_data;
   if (pdata && pdata->common.robust_image_access2 && tex->def.num_components == 4 && tex->def.bit_size == 32 &&
       !g4p_opt(NOROBUST2ALPHA)) {
      unsigned nsrc = 0;
      for (unsigned i = 0; i < tex->num_srcs; i++)
         nsrc += tex->src[i].src_type == nir_tex_src_texture_deref ||
                 tex->src[i].src_type == nir_tex_src_texture_offset ||
                 tex->src[i].src_type == nir_tex_src_texture_handle;
      nir_tex_instr *q = nir_tex_instr_create(b->shader, nsrc);
      q->op = nir_texop_texture_samples;
      q->sampler_dim = tex->sampler_dim;
      q->is_array = tex->is_array;
      q->dest_type = nir_type_int32;
      q->texture_index = tex->texture_index;
      q->sampler_index = tex->sampler_index;
      q->backend_flags |= APPLE_TXSFMT;
      for (unsigned i = 0, k = 0; i < tex->num_srcs; i++)
         if (tex->src[i].src_type == nir_tex_src_texture_deref || tex->src[i].src_type == nir_tex_src_texture_offset ||
             tex->src[i].src_type == nir_tex_src_texture_handle) {
            q->src[k].src_type = tex->src[i].src_type;
            q->src[k++].src = nir_src_for_ssa(tex->src[i].src.ssa);
         }
      nir_def_init(&q->instr, &q->def, 1, 32);
      nir_builder_instr_insert(b, &q->instr);
      /*
       * bits 7..8: channels - 1. No info (0: every format has texel bytes) is a null descriptor, whose reads are all
       * zero, alpha too (robustness2 null_descriptor: expectedOOB zzzz; push.template.r32ui.dontunroll
       * ...null_descriptor.samples_1.1d.frag failed with alpha 1)
       */
      nir_def *has_alpha = nir_ior(b, nir_ieq_imm(b, nir_iand_imm(b, nir_ushr_imm(b, &q->def, 7), 3), 3),
                                   nir_ieq_imm(b, &q->def, 0));
      const bool flt = nir_alu_type_get_base_type(tex->dest_type) == nir_type_float;
      nir_def *one = flt ? nir_imm_float(b, 1.0f) : nir_imm_int(b, 1);
      nir_def *zero = nir_imm_int(b, 0);
      oob = nir_vec4(b, zero, zero, zero, nir_bcsel(b, has_alpha, zero, one));
   }
   nir_def *res = nir_bcsel(b, in, &tex->def, oob);
   nir_def_rewrite_uses_after(&tex->def, res);
   return true;
}

static bool robustness_filter(const nir_intrinsic_instr *intr, const void *data)
{
   const pco_common_data *common = data;

   switch (intr->intrinsic) {
   case nir_intrinsic_image_deref_load:
   case nir_intrinsic_image_deref_store:
   case nir_intrinsic_image_deref_atomic:
   case nir_intrinsic_image_deref_atomic_swap: {
      /*
       * Writes always: the A8's image stores are plain memory stores with no bounds check, so one past the image
       * lands in the next allocation, a control stream among them (pipeline_robustness.robustness2 *.vert draw 1000
       * points into an 8x8 image with image robustness disabled: TA / compute hangs). G4P_NOSTOREGUARD=1: robustness
       * only.
       */
      const bool write = intr->intrinsic != nir_intrinsic_image_deref_load && common->apple_image_store_guard;
      return (common->robust_image_access || common->apple_image_oob || write) &&
             nir_intrinsic_image_dim(intr) != GLSL_SAMPLER_DIM_SUBPASS &&
             nir_intrinsic_image_dim(intr) != GLSL_SAMPLER_DIM_SUBPASS_MS;
   }

   default:
      if (!common->robust_buffer_access)
         return false;
      break;
   }

   switch (intr->intrinsic) {
   case nir_intrinsic_load_ssbo:
   case nir_intrinsic_store_ssbo:
   case nir_intrinsic_ssbo_atomic:
   case nir_intrinsic_ssbo_atomic_swap:
      return true;

   case nir_intrinsic_load_ubo: {
      /* apple-g4p: constant offsets read from shareds (pco_nir_lower_io), nothing to fault */
      if (common->apple_fs_ubo && apple_ubo_offset_const(intr->src[1].ssa))
         return false;

      nir_scalar scalar = nir_scalar_resolved(intr->src[0].ssa, 0);
      nir_intrinsic_instr *load_vk_desc = nir_scalar_as_intrinsic(scalar);
      assert(load_vk_desc->intrinsic == nir_intrinsic_load_vulkan_descriptor);

      nir_intrinsic_instr *vk_res_idx = nir_src_as_intrinsic(load_vk_desc->src[0]);
      assert(vk_res_idx->intrinsic == nir_intrinsic_vulkan_resource_index);

      unsigned desc_set = nir_intrinsic_desc_set(vk_res_idx);
      unsigned binding = nir_intrinsic_binding(vk_res_idx);

      return !is_inline_ubo(desc_set, binding, common);
   }

   default:
      break;
   }

   return false;
}

/*
 * apple-g4p (2026-12-30): robustBufferAccess2. nir_lower_robust_access moves an access out of range to offset 0 (the
 * robustBufferAccess behaviour: any value from the buffer); robustness2 wants zero for a load past the range
 * (robustness2 ...storage_buffer / uniform_buffer ... len_N: element 0 read where zero was expected). The load stays
 * (its offset made safe later) and its result is replaced by zero when any byte of it is past the size.
 * G4P_NOROBUST2ZERO=1: off.
 */
/*
 * apple-g4p (2026-12-30): the value of a formatless image load out of bounds. nir_lower_robust_access gives
 * (0, 0, 0, 1) for PIPE_FORMAT_NONE; robustness wants alpha 0 for a view whose format has alpha (robustness2
 * ...rgba32*...storage_image / storage_texel_buffer.no_fmt_qual: r32 / rg32 passed, rgba32 failed). The view's channel
 * count from its formatless info (image_deref_format, lowered in pco_nir_tex.c): four channels, alpha 0. Matches the
 * if / phi nir_lower_robust_access builds. G4P_NOFMTLESSALPHA=1: off.
 */
static bool apple_fmtless_oob_alpha(nir_builder *b, nir_instr *instr, UNUSED void *data)
{
   if (instr->type != nir_instr_type_phi)
      return false;
   nir_phi_instr *phi = nir_instr_as_phi(instr);
   if (phi->def.num_components != 4 || phi->def.bit_size != 32 || exec_list_length(&phi->srcs) != 2)
      return false;
   nir_intrinsic_instr *ld = NULL;
   nir_def *k = NULL;
   nir_foreach_phi_src (src, phi) {
      nir_instr *p = nir_def_instr(src->src.ssa);
      if (p->type == nir_instr_type_intrinsic && nir_instr_as_intrinsic(p)->intrinsic == nir_intrinsic_image_deref_load)
         ld = nir_instr_as_intrinsic(p);
      else
         k = src->src.ssa;
   }
   if (!ld || !k || nir_intrinsic_format(ld) != PIPE_FORMAT_NONE)
      return false;
   /* the out-of-bounds value: a vec4 of constants (folded later) or a load_const, (0, 0, 0, 1 / 1.0) */
   uint32_t kv[4];
   for (unsigned c = 0; c < 4; c++) {
      nir_scalar sc = nir_scalar_resolved(k, c);
      if (!nir_scalar_is_const(sc))
         return false;
      kv[c] = nir_scalar_as_uint(sc);
   }
   if (kv[0] || kv[1] || kv[2] || (kv[3] != 1 && kv[3] != 0x3f800000))
      return false;
   nir_cf_node *prev = nir_cf_node_prev(&phi->instr.block->cf_node);
   if (!prev || prev->type != nir_cf_node_if)
      return false;
   nir_if *nif = nir_cf_node_as_if(prev);
   if (ld->instr.block != nir_if_last_then_block(nif))
      return false;
   b->cursor = nir_after_phis(phi->instr.block);
   nir_def *info = nir_image_deref_format(b, 32, ld->src[0].ssa, .image_dim = nir_intrinsic_image_dim(ld),
                                          .image_array = nir_intrinsic_image_array(ld), .format = PIPE_FORMAT_NONE,
                                          .access = nir_intrinsic_access(ld));
   /* no info (0): a null descriptor, alpha 0 as well (its reads are all zero) */
   nir_def *has_alpha = nir_ior(b, nir_ieq_imm(b, nir_iand_imm(b, nir_ushr_imm(b, info, 7), 3), 3),
                                nir_ieq_imm(b, info, 0));
   nir_def *w = nir_bcsel(b, nif->condition.ssa, nir_channel(b, &phi->def, 3),
                          nir_bcsel(b, has_alpha, nir_imm_int(b, 0), nir_imm_int(b, kv[3])));
   nir_def *res = nir_vec4(b, nir_channel(b, &phi->def, 0), nir_channel(b, &phi->def, 1), nir_channel(b, &phi->def, 2), w);
   nir_def_rewrite_uses_after(&phi->def, res);
   return true;
}

static bool apple_robust2_zero_loads(nir_builder *b, nir_intrinsic_instr *intr, void *data)
{
   if (intr->intrinsic != nir_intrinsic_load_ssbo && intr->intrinsic != nir_intrinsic_load_ubo)
      return false;
   const pco_common_data *common = data;
   bool checked = robustness_filter(intr, data);
   /*
    * a constant UBO offset is read from shareds (nothing to fault, so the filter leaves it unchecked), but robustness2
    * wants zero past the range there too (robustness2 ...uniform_buffer...len_4 / len_31 .frag): the load stays in
    * shareds, its result selected by the run-time size. Not inline uniform blocks (no range).
    */
   if (!checked && intr->intrinsic == nir_intrinsic_load_ubo && common->apple_fs_ubo &&
       apple_ubo_offset_const(intr->src[1].ssa)) {
      nir_scalar scalar = nir_scalar_resolved(intr->src[0].ssa, 0);
      nir_intrinsic_instr *desc = nir_scalar_as_intrinsic(scalar);
      nir_intrinsic_instr *res = desc && desc->intrinsic == nir_intrinsic_load_vulkan_descriptor
                                    ? nir_src_as_intrinsic(desc->src[0])
                                    : NULL;
      checked = res && res->intrinsic == nir_intrinsic_vulkan_resource_index &&
                !is_inline_ubo(nir_intrinsic_desc_set(res), nir_intrinsic_binding(res), common);
   }
   if (!checked)
      return false;
   b->cursor = nir_after_instr(&intr->instr);
   nir_def *index = intr->src[0].ssa;
   nir_def *size = intr->intrinsic == nir_intrinsic_load_ubo ? nir_get_ubo_size(b, 32, index)
                                                              : nir_get_ssbo_size(b, 32, index);
   const unsigned bytes = intr->def.num_components * intr->def.bit_size / 8;
   nir_def *last = nir_iadd_imm(b, intr->src[1].ssa, bytes - 1);
   nir_def *res = nir_bcsel(b, nir_ult(b, last, size), &intr->def,
                            nir_imm_zero(b, intr->def.num_components, intr->def.bit_size));
   nir_def_rewrite_uses_after(&intr->def, res);
   return true;
}

/* apple-g4p: the threadgroup memory of a workgroup, the barrier's reserved words included */
#define APPLE_SHM_BYTES 16384u

/**
 * \brief Returns if shared memory should be spilled according to the threshold.
 *
 * \param[in,out] ctx PCO compiler context.
 * \param[in] shared_size The shared memory size in bytes.
 * \return True if shared memory should be spilled, else false.
 */
static inline bool should_spill_shmem(const pco_ctx *ctx, unsigned shared_size)
{
   if (!shared_size)
      return false;

   /*
    * apple-g4p (2026-12-26): the global form needs cluster_num, which the A8 encoder does not have: every program over
    * 12 KB was refused. The hardware holds 16384 bytes, measured: the words past them read back wrong
    * (max_workgroup_memory with the barrier's 8 reserved bytes: index 4094). So a program with a barrier between
    * tasks has 16376 (or 16368) bytes and is still refused past them.
    */
   if (ctx->apple_usc && shared_size <= APPLE_SHM_BYTES)
      return false;

   const unsigned max_shmem_regs =
      ctx->dev_runtime_info->cdm_max_local_mem_size_regs;
   assert(max_shmem_regs);

   /* Dword -> byte granularity. */
   const unsigned max_shmem = max_shmem_regs << 2u;

   return ((float)shared_size / (float)max_shmem) > PCO_SHMEM_THRESHOLD;
}

static void
nir_remove_non_entrypoints_or_preamble(nir_shader *nir)
{
   nir_foreach_function_safe(func, nir) {
      if (!func->is_entrypoint && !func->is_preamble)
         exec_node_remove(&func->node);
   }
}

/**
 * \brief Lowers a NIR shader.
 *
 * \param[in] ctx PCO compiler context.
 * \param[in,out] nir NIR shader.
 * \param[in,out] data Shader data.
 */
/*
 * apple-g4p (re/GPU-BRINGUP.md 9.53): no transcendental encodings yet: sin / cos as NIR's polynomial
 * (nir_opt_algebraic lowered_sincos); floor stays pco's source modifier.
 */
/* apple-g4p: the low 16 bits of x spread to the even bits (Morton order; apple_lower_alu's interleave) */
static nir_def *apple_spread16(nir_builder *b, nir_def *x)
{
   x = nir_iand_imm(b, x, 0xffff);
   x = nir_iand_imm(b, nir_ior(b, x, nir_ishl_imm(b, x, 8)), 0x00ff00ff);
   x = nir_iand_imm(b, nir_ior(b, x, nir_ishl_imm(b, x, 4)), 0x0f0f0f0f);
   x = nir_iand_imm(b, nir_ior(b, x, nir_ishl_imm(b, x, 2)), 0x33333333);
   x = nir_iand_imm(b, nir_ior(b, x, nir_ishl_imm(b, x, 1)), 0x55555555);
   return x;
}

/*
 * apple-g4p (2026-12-03): vk_meta's copy shaders (pvr_g4p_meta.c, "vk-meta-*") as the A8 takes them: a 64-bit push
 * constant (the buffer address) as two 32-bit loads (the common store holds 32-bit words, trans_load_common_store()),
 * and global loads / stores of a 64-bit address in the 2x32 forms the encoder has (load / store_global_2x32).
 */
static bool apple_lower_meta_io(nir_builder *b, nir_intrinsic_instr *intr, UNUSED void *data)
{
   b->cursor = nir_before_instr(&intr->instr);
   switch (intr->intrinsic) {
   case nir_intrinsic_load_push_constant: {
      if (intr->def.bit_size != 64)
         return false;
      nir_def *comps[NIR_MAX_VEC_COMPONENTS];
      for (unsigned c = 0; c < intr->def.num_components; c++) {
         nir_def *off = nir_iadd_imm(b, intr->src[0].ssa, 8 * c);
         nir_def *lo = nir_load_push_constant(b, 1, 32, off, .base = nir_intrinsic_base(intr),
                                              .range = nir_intrinsic_range(intr));
         nir_def *hi = nir_load_push_constant(b, 1, 32, nir_iadd_imm(b, off, 4), .base = nir_intrinsic_base(intr),
                                              .range = nir_intrinsic_range(intr));
         comps[c] = nir_pack_64_2x32_split(b, lo, hi);
      }
      nir_def_replace(&intr->def, nir_vec(b, comps, intr->def.num_components));
      return true;
   }
   case nir_intrinsic_load_global: {
      if (intr->src[0].ssa->bit_size != 64)
         return false;
      nir_def *v = nir_load_global_2x32(b, intr->def.num_components, intr->def.bit_size,
                                        nir_unpack_64_2x32(b, intr->src[0].ssa), .align_mul = nir_intrinsic_align_mul(intr),
                                        .align_offset = nir_intrinsic_align_offset(intr));
      nir_def_replace(&intr->def, v);
      return true;
   }
   case nir_intrinsic_store_global: {
      if (intr->src[1].ssa->bit_size != 64)
         return false;
      nir_store_global_2x32(b, intr->src[0].ssa, nir_unpack_64_2x32(b, intr->src[1].ssa),
                            .write_mask = nir_intrinsic_write_mask(intr), .align_mul = nir_intrinsic_align_mul(intr),
                            .align_offset = nir_intrinsic_align_offset(intr));
      nir_instr_remove(&intr->instr);
      return true;
   }
   default:
      return false;
   }
}

static bool apple_lower_usub_sat(nir_builder *b, nir_alu_instr *alu, UNUSED void *data)
{
   if (alu->op != nir_op_usub_sat || alu->def.bit_size != 32)
      return false;
   b->cursor = nir_before_instr(&alu->instr);
   nir_def *a = nir_ssa_for_alu_src(b, alu, 0), *s = nir_ssa_for_alu_src(b, alu, 1);
   /* iadd of the negation: the late run (pco_postprocess_nir) is past the isub lowering */
   nir_def_replace(&alu->def, nir_bcsel(b, nir_ult(b, a, s), nir_imm_zero(b, a->num_components, 32),
                                        nir_iadd(b, a, nir_ineg(b, s))));
   return true;
}

/*
 * apple-g4p (2026-12-21): a counted loop's exit `if (i >= K) break;` as `if (i == K) break;` where the counter
 * provably reaches K exactly: Apple's compiler does the same (iOS probes var/gpu-cap/probe-20261221-114310: every
 * loop with a known trip count exits on `1181 .. a1bd`, an equality against the count) and pco_apple_cf.c encodes
 * an equality with a constant as that one instruction. Conditions: the counter is a header phi of exactly two
 * sources (no continue: every iteration reaches the exit), a constant start and phi + 1 computed at the loop's top
 * level; the exit is a top-level if whose then-list is only a break and whose else-list is empty; the compare is
 * ige / uge (counter or counter + 1, constant K) and the first value compared is <= K.
 */
static nir_if *apple_eqbrk_exit(nir_loop *loop, nir_cf_node *node)
{
   if (node->type != nir_cf_node_if)
      return NULL;
   nir_if *nif = nir_cf_node_as_if(node);
   if (!nir_cf_list_is_empty_block(&nif->else_list) || !exec_list_is_singular(&nif->then_list))
      return NULL;
   nir_block *tb = nir_if_first_then_block(nif);
   nir_instr *last = nir_block_last_instr(tb);
   if (!last || last->type != nir_instr_type_jump || nir_instr_as_jump(last)->type != nir_jump_break ||
       exec_list_length(&tb->instr_list) != 1)
      return NULL;
   return nif;
}

static bool apple_eqbrk_loop(nir_builder *b, nir_loop *loop)
{
   nir_block *header = nir_loop_first_block(loop);
   nir_block *pre = nir_block_cf_tree_prev(header);
   bool progress = false;

   foreach_list_typed(nir_cf_node, node, node, &loop->body) {
      nir_if *nif = apple_eqbrk_exit(loop, node);
      if (!nif || !nir_def_is_alu(nif->condition.ssa))
         continue;
      nir_alu_instr *cmp = nir_def_as_alu(nif->condition.ssa);
      if ((cmp->op != nir_op_ige && cmp->op != nir_op_uge) || cmp->def.num_components != 1 ||
          !nir_src_is_const(cmp->src[1].src) || cmp->src[0].src.ssa->bit_size != 32)
         continue;
      const bool sgn = cmp->op == nir_op_ige;
      const uint32_t k = nir_src_comp_as_uint(cmp->src[1].src, cmp->src[1].swizzle[0]);
      nir_def *v = cmp->src[0].src.ssa;
      if (cmp->src[0].swizzle[0] != 0 || v->num_components != 1)
         continue;

      /* v = phi, or v = phi + 1 */
      nir_phi_instr *phi = NULL;
      bool plus1 = false;
      if (nir_def_is_phi(v)) {
         phi = nir_def_as_phi(v);
      } else if (nir_def_is_alu(v)) {
         nir_alu_instr *a = nir_def_as_alu(v);
         for (unsigned i = 0; i < 2 && a->op == nir_op_iadd && !phi; i++) {
            if (nir_src_is_const(a->src[!i].src) && nir_src_comp_as_uint(a->src[!i].src, a->src[!i].swizzle[0]) == 1 &&
                nir_def_is_phi(a->src[i].src.ssa))
               phi = nir_def_as_phi(a->src[i].src.ssa), plus1 = true;
         }
      }
      if (!phi || phi->instr.block != header || exec_list_length(&phi->srcs) != 2)
         continue;

      /* the phi: a constant from before the loop, phi + 1 (at the loop's top level) from the back edge */
      bool init_ok = false, step_ok = false;
      uint32_t init = 0;
      nir_foreach_phi_src (ps, phi) {
         if (ps->pred == pre && nir_src_is_const(ps->src)) {
            init = nir_src_as_uint(ps->src);
            init_ok = true;
         } else if (ps->pred != pre && nir_def_is_alu(ps->src.ssa)) {
            nir_alu_instr *u = nir_def_as_alu(ps->src.ssa);
            if (u->op != nir_op_iadd || u->instr.block->cf_node.parent != &loop->cf_node)
               continue;
            for (unsigned i = 0; i < 2; i++)
               if (u->src[i].src.ssa == &phi->def && nir_src_is_const(u->src[!i].src) &&
                   nir_src_comp_as_uint(u->src[!i].src, u->src[!i].swizzle[0]) == 1)
                  step_ok = true;
         }
      }
      if (!init_ok || !step_ok)
         continue;
      const uint32_t first = init + (plus1 ? 1 : 0);
      if (plus1 && first == (sgn ? 0x80000000u : 0))	/* init + 1 wrapped */
         continue;
      if (sgn ? (int32_t)first > (int32_t)k : first > k)
         continue;

      b->cursor = nir_before_instr(&cmp->instr);
      nir_def *eq = nir_ieq_imm(b, v, k);
      nir_src_rewrite(&nif->condition, eq);
      progress = true;
   }
   return progress;
}

static bool apple_eqbrk(nir_shader *nir)
{
   bool progress = false;
   nir_foreach_function_impl (impl, nir) {
      nir_builder b = nir_builder_create(impl);
      bool p = false;
      nir_foreach_block (block, impl) {
         nir_cf_node *parent = block->cf_node.parent;
         if (parent->type == nir_cf_node_loop && nir_loop_first_block(nir_cf_node_as_loop(parent)) == block)
            p |= apple_eqbrk_loop(&b, nir_cf_node_as_loop(parent));
      }
      progress |= nir_progress(p, impl, nir_metadata_control_flow);
   }
   return progress;
}

/* apple-g4p: a 32-bit float with a zero exponent (zero / denormal) as its signed zero; integer ops, no select */
static nir_def *apple_flush_denorm(nir_builder *b, nir_def *a)
{
   nir_def *e = nir_iand_imm(b, a, 0x7f800000);
   return nir_iand(b, a, nir_ior_imm(b, nir_ishr_imm(b, nir_ineg(b, e), 31), 0x80000000));
}

static bool apple_lower_alu(nir_builder *b, nir_alu_instr *alu, UNUSED void *data)
{
   if (alu->def.bit_size != 32)
      return false;
   b->cursor = nir_before_instr(&alu->instr);
   nir_def *a = nir_ssa_for_alu_src(b, alu, 0), *r;

   switch (alu->op) {
   /*
    * 9.69: integer sign as max(min(x, 1), -1) (signed min / max: enc_minmax_group's verified forms); pco's form (a
    * signed 64-bit multiply-add for the sign word, a test, a select) was refused (Vulkan binding_model.shader_access
    * vertex shaders: 111 in the sample, laptop census)
    */
   /*
    * 9.69: packUnorm2x16 / packSnorm2x16 (pco: pck with scale, no A8 form): round-to-even of the clamped scaled
    * value per half, the halves joined with a shift by a constant
    */
   /*
    * 9.69: bit counts, reversal and the highest set bit (pco's cbs / rev / ftb, no A8 form; GLES3.1 builtin integer
    * functions): from shifts by constants, masks, adds, a multiply and selects
    */
   /*
    * 2026-11-27: nir_op_interleave (Morton order: usclib tex.cl's twiddled image addresses; pco's shuffle has no A8
    * form: GLES3.1 image_load_store atomics / stores, "shuffle (52) not encodable") as shifts and masks, src0 in the
    * even bits; bitfield_insert (pco's bfi = msk_lsl, no A8 form: bitfieldInsert, the same image addresses) as masks
    * below.
    */
   /*
    * 2026-11-28: uaddCarry / usubBorrow (pco: a 64-bit add group with a test and a two-destination select, no A8
    * form: GLES3 builtin_functions.integer.uaddcarry, 100 vertex refusals in the census) as a 32-bit add / subtract
    * and an unsigned compare.
    */
   case nir_op_uadd_with_carry_out:
   case nir_op_usub_with_borrow_out: {
      nir_def *c = nir_ssa_for_alu_src(b, alu, 1);
      const bool add = alu->op == nir_op_uadd_with_carry_out;
      nir_def *res = add ? nir_iadd(b, a, c) : nir_iadd(b, a, nir_iadd_imm(b, nir_inot(b, c), 1)); /* no isub (trans_alu) */
      r = nir_vec2(b, res, nir_b2i32(b, add ? nir_ult(b, res, a) : nir_ult(b, a, c)));
      break;
   }
   case nir_op_interleave: {
      r = nir_ior(b, apple_spread16(b, a), nir_ishl_imm(b, apple_spread16(b, nir_ssa_for_alu_src(b, alu, 1)), 1));
      break;
   }
   case nir_op_bit_count: {
      nir_def *x = nir_isub(b, a, nir_iand_imm(b, nir_ushr_imm(b, a, 1), 0x55555555));
      x = nir_iadd(b, nir_iand_imm(b, x, 0x33333333), nir_iand_imm(b, nir_ushr_imm(b, x, 2), 0x33333333));
      x = nir_iand_imm(b, nir_iadd(b, x, nir_ushr_imm(b, x, 4)), 0x0f0f0f0f);
      r = nir_ushr_imm(b, nir_imul_imm(b, x, 0x01010101), 24);
      break;
   }
   case nir_op_bitfield_reverse: {
      static const uint32_t m[4] = { 0x55555555, 0x33333333, 0x0f0f0f0f, 0x00ff00ff };
      nir_def *x = a;
      for (unsigned i = 0; i < 4; i++) {
         const unsigned sh = 1u << i;
         x = nir_ior(b, nir_iand_imm(b, nir_ushr_imm(b, x, sh), m[i]), nir_ishl_imm(b, nir_iand_imm(b, x, m[i]), sh));
      }
      r = nir_ior(b, nir_ushr_imm(b, x, 16), nir_ishl_imm(b, x, 16));
      break;
   }
   case nir_op_ufind_msb: {
      nir_def *t = a, *n = nir_imm_int(b, 0);
      for (int sh = 16; sh >= 1; sh /= 2) {
         nir_def *c = nir_uge_imm(b, t, 1ull << sh);
         t = nir_bcsel(b, c, nir_ushr_imm(b, t, sh), t);
         n = nir_bcsel(b, c, nir_iadd_imm(b, n, sh), n);
      }
      r = nir_bcsel(b, nir_ieq_imm(b, a, 0), nir_imm_int(b, -1), n);
      break;
   }
   /* 2026-11-28: packUnorm4x8 / packSnorm4x8 too (GLES3.1 pack_unpack.packunorm4x8 / packsnorm4x8: pck refused) */
   case nir_op_pack_unorm_2x16:
   case nir_op_pack_snorm_2x16:
   case nir_op_pack_unorm_4x8:
   case nir_op_pack_snorm_4x8: {
      const bool sn = alu->op == nir_op_pack_snorm_2x16 || alu->op == nir_op_pack_snorm_4x8;
      const bool b8 = alu->op == nir_op_pack_unorm_4x8 || alu->op == nir_op_pack_snorm_4x8;
      const unsigned n = b8 ? 4 : 2, w = b8 ? 8 : 16;
      const double sc = sn ? (b8 ? 127.0 : 32767.0) : (b8 ? 255.0 : 65535.0);
      r = NULL;
      for (unsigned c = 0; c < n; c++) {
         nir_def *v = nir_channel(b, a, c);
         v = sn ? nir_fmin(b, nir_fmax(b, v, nir_imm_float(b, -1.0f)), nir_imm_float(b, 1.0f)) : nir_fsat(b, v);
         nir_def *q = nir_fround_even(b, nir_fmul_imm(b, v, sc));
         nir_def *h = nir_iand_imm(b, sn ? nir_f2i32(b, q) : nir_f2u32(b, q), (1u << w) - 1);
         h = c ? nir_ishl_imm(b, h, c * w) : h;
         r = r ? nir_ior(b, r, h) : h;
      }
      break;
   }
   /*
    * 2026-11-28: ceil as -floor(-x), trunc as x < 0 ? ceil : floor (pco's fceil: a select between floor + 0 and
    * floor + 1, refused in compute groups: GLES3.1 builtin_functions.common.modf *_compute "alu form").
    * Default since the compute r0 fix (pco_apple.c reload_scratch; the earlier Pass -> Fail of trunc.vec4 /
    * round.float_lowp compute was that): keeps -0 (pco's fceil gave +0 for ceil(-0.25)); g4pcsprobe 14 / 14.
    */
   /*
    * 2026-12-22: floor of a denormal as of a signed zero, as the A8's comparisons see it: trunc is lowered to
    * x < 0 ? ceil : floor before this pass (pco_nir_algebraic.py), and the compare flushes -denorm to 0, so
    * floor(-denorm) = -1 came out (GLES3 builtin_functions.precision trunc.highp_fragment.vec3 QualityWarning).
    * Integer ops, no select. Once: a floor of a flush (an iand) is left alone.
    */
   case nir_op_ffloor: {
      if (nir_def_is_alu(a) && nir_def_as_alu(a)->op == nir_op_iand)
         return false;
      r = nir_ffloor(b, apple_flush_denorm(b, a));
      break;
   }
   case nir_op_fceil:
   case nir_op_ftrunc: {
      /* trunc without a select (compute selects: GLES3.1 trunc.vec4_*_compute failed / lost the job with one): floor(|x|)
       * with x's sign bit */
      /* the negation / absolute value as integer bit operations: floor with pco's source modifiers folded in came
       * out wrong on the A8 (trunc.vec4 compute, emulator-identical) */
      a = apple_flush_denorm(b, a);
      r = alu->op == nir_op_fceil
             ? nir_ixor(b, nir_ffloor(b, nir_ixor(b, a, nir_imm_int(b, 0x80000000))), nir_imm_int(b, 0x80000000))
             : nir_ior(b, nir_ffloor(b, nir_iand_imm(b, a, 0x7fffffff)), nir_iand_imm(b, a, 0x80000000));
      break;
   }
   case nir_op_isign:
      r = nir_imax(b, nir_imin(b, a, nir_imm_int(b, 1)), nir_imm_int(b, -1));
      break;
   /*
    * 2026-12-01: sin / cos to fp32 accuracy (dEQP builtin_functions.precision sin / cos / tan: NIR's lowered_sincos
    * parabola is off by up to 1.1e-3, over highp's 2^-11 and mediump's 2 ulp near the zeros). The structure of v3d's
    * ntq_fsincos (periods of pi, the sign from the period's parity) with cephes sinf's three-part pi (Cody-Waite: k *
    * P1 is exact for |k| < 2^16 even without a fused multiply-add) and the Taylor series of sin to r^11 on
    * [-pi/2, pi/2]. sin: x = k pi + r, sin x = (-1)^k sin r; cos: x = (k + 1/2) pi + r, cos x = -(-1)^k sin r.
    * Laptop model (float32, fused and unfused): 0 out of bounds for highp / mediump / lowp, worst error 1.6e-7
    * inside [-pi, pi]. Clamped to [-1, 1] (huge arguments).
    */
   case nir_op_fsin:
   case nir_op_fcos: {
      const bool cosine = alu->op == nir_op_fcos;
      const uint32_t old_ctrl = b->fp_math_ctrl;
      b->fp_math_ctrl = nir_fp_exact; /* no reassociation / folding of the split constants */
      nir_def *k, *m;
      if (cosine) {
         k = nir_ffloor(b, nir_fmul_imm(b, a, 0.31830988618379067));
         m = nir_fadd_imm(b, k, 0.5);
      } else {
         k = nir_ffloor(b, nir_ffma(b, a, nir_imm_float(b, 0.31830988618379067f), nir_imm_float(b, 0.5f)));
         m = k;
      }
      nir_def *nm = nir_fneg(b, m);
      nir_def *x = nir_ffma(b, nm, nir_imm_float(b, 3.140625f), a);
      x = nir_ffma(b, nm, nir_imm_float(b, 9.67502593994140625e-4f), x);
      x = nir_ffma(b, nm, nir_imm_float(b, 1.509957990978376432e-7f), x);
      nir_def *x2 = nir_fmul(b, x, x);
      static const float s[] = { -1.6666667163e-01f, 8.3333337680e-03f, -1.9841270114e-04f, 2.7557314297e-06f,
                                 -2.5052108385e-08f };
      nir_def *p = nir_imm_float(b, s[4]);
      for (int i = 3; i >= 0; i--)
         p = nir_ffma(b, p, x2, nir_imm_float(b, s[i]));
      nir_def *sr = nir_ffma(b, nir_fmul(b, x, x2), p, x);
      /* (-1)^k from k / 2's fraction (0 or 1/2): 1 - 4 f for sin, 4 f - 1 for cos */
      nir_def *h = nir_fmul_imm(b, k, 0.5);
      nir_def *odd = nir_fsub(b, h, nir_ffloor(b, h));
      nir_def *sg = nir_ffma(b, odd, nir_imm_float(b, cosine ? 4.0f : -4.0f), nir_imm_float(b, cosine ? -1.0f : 1.0f));
      r = nir_fmin(b, nir_fmax(b, nir_fmul(b, sr, sg), nir_imm_float(b, -1.0f)), nir_imm_float(b, 1.0f));
      b->fp_math_ctrl = old_ctrl;
      break;
   }
   /*
    * 2026-12-01: fsign as selects (v3d's ntq_fsign: 1 / -1 / the input itself for zero and NaN). pco's group is
    * (x >= 0 as s32) ? sat(x * inf) : -1, and on the A8 0 * inf = NaN survives the saturate: sign(0) was NaN (dEQP precision.sign,
    * and acos / asinh through NIR's asin / vtn's asinh, which multiply by sign(x): the one NaN at input 0).
    * 2026-12-11: zero and NaN give the input's sign bit (+-0): sign(NaN) is -1, -0, +0 or +1 (float_controls2
    * sign_testedWithout_NotNaN_*_res_signNan returned NaN).
    */
   case nir_op_fsign: {
      r = nir_bcsel(b, nir_flt(b, nir_imm_float(b, 0.0f), a), nir_imm_float(b, 1.0f),
                    nir_bcsel(b, nir_flt(b, a, nir_imm_float(b, 0.0f)), nir_imm_float(b, -1.0f),
                              nir_iand_imm(b, a, 1ull << (a->bit_size - 1))));
      break;
   }
   /*
    * 9.69: bitfield extract / insert and copysign use pco's mask unit (msk_lsl / msk_bbyp0s1), which the A8 encoder
    * has no form for: as shifts (logical right shifts by a register are encodable, left shifts only by a constant),
    * logic ops and adds. Masks are ~0 >> (32 - bits) (ushr takes the amount mod 32: bits == 32 gives ~0, bits == 0
    * is selected separately); -m is (m ^ ~0) + 1.
    */
   case nir_op_ubitfield_extract:
   case nir_op_ibitfield_extract: {
      nir_def *off = nir_ssa_for_alu_src(b, alu, 1), *bits = nir_ssa_for_alu_src(b, alu, 2);
      nir_def *rem = nir_isub(b, nir_imm_int(b, 32), bits);
      nir_def *u = nir_iand(b, nir_ushr(b, a, off), nir_ushr(b, nir_imm_int(b, ~0), rem));
      if (alu->op == nir_op_ibitfield_extract) {
         nir_def *m = nir_ushr(b, nir_imm_int(b, (int)0x80000000), rem);
         nir_def *neg_m = nir_iadd_imm(b, nir_ixor(b, m, nir_imm_int(b, ~0)), 1);
         u = nir_iadd(b, nir_ixor(b, u, m), neg_m);
      }
      r = nir_bcsel(b, nir_ieq_imm(b, bits, 0), nir_imm_int(b, 0), u);
      break;
   }
   case nir_op_bitfield_insert: {
      nir_def *ins = nir_ssa_for_alu_src(b, alu, 1), *off = nir_ssa_for_alu_src(b, alu, 2),
              *bits = nir_ssa_for_alu_src(b, alu, 3);
      nir_def *mask, *shifted;
      if (nir_src_is_const(alu->src[2].src)) {
         const unsigned o = nir_src_comp_as_uint(alu->src[2].src, alu->src[2].swizzle[0]) & 31;
         mask = nir_ishl_imm(b, nir_ushr(b, nir_imm_int(b, ~0), nir_iadd_imm(b, nir_inot(b, bits), 33)), o);
         shifted = nir_ishl_imm(b, ins, o);
      } else {
         /*
          * 2026-11-27: a variable offset (usclib tex.cl's twiddled image addresses, GLES3.1 image atomics) without a
          * variable left shift: x << n as x * 2^n, 2^n = 0x80000000 >> (31 - n)
          */
         nir_def *p2 = nir_ushr(b, nir_imm_int(b, (int)0x80000000), nir_ixor(b, nir_iand_imm(b, off, 31), nir_imm_int(b, 31)));
         mask = nir_imul(b, nir_ushr(b, nir_imm_int(b, ~0), nir_iadd_imm(b, nir_inot(b, bits), 33)), p2);
         shifted = nir_imul(b, ins, p2);
      }
      nir_def *v = nir_ior(b, nir_iand(b, a, nir_ixor(b, mask, nir_imm_int(b, ~0))), nir_iand(b, shifted, mask));
      r = nir_bcsel(b, nir_ieq_imm(b, bits, 0), a, v);
      break;
   }
   /*
    * 9.69: the high word of a product (integer division by constants, nir_lower_idiv) has no A8 form: from four
    * 16 x 16 products (nir_lower_alu's lower_mul_high, Hacker's Delight 8-2)
    */
   case nir_op_umul_high:
   case nir_op_imul_high: {
      const bool sgn = alu->op == nir_op_imul_high;
      nir_def *c = nir_ssa_for_alu_src(b, alu, 1);
      nir_def *al = nir_iand_imm(b, a, 0xffff), *cl = nir_iand_imm(b, c, 0xffff);
      nir_def *ah = sgn ? nir_ishr_imm(b, a, 16) : nir_ushr_imm(b, a, 16);
      nir_def *ch = sgn ? nir_ishr_imm(b, c, 16) : nir_ushr_imm(b, c, 16);
      nir_def *lo = nir_imul(b, al, cl), *m1 = nir_imul(b, al, ch), *m2 = nir_imul(b, ah, cl);
      nir_def *hi = nir_imul(b, ah, ch);
      nir_def *t = nir_iadd(b, m2, nir_ushr_imm(b, lo, 16));
      nir_def *w1 = nir_iadd(b, m1, nir_iand_imm(b, t, 0xffff));
      nir_def *w2 = sgn ? nir_ishr_imm(b, t, 16) : nir_ushr_imm(b, t, 16);
      r = nir_iadd(b, hi, nir_iadd(b, sgn ? nir_ishr_imm(b, w1, 16) : nir_ushr_imm(b, w1, 16), w2));
      break;
   }
   /*
    * 9.69: unpacking normalised 8 / 16-bit fields (vertex attributes such as GL_UNSIGNED_BYTE colours) has no A8
    * form: each field extracted with shift / mask, converted and scaled (signed: sign-extended, clamped to -1)
    */
   case nir_op_unpack_unorm_4x8:
   case nir_op_unpack_snorm_4x8:
   case nir_op_unpack_unorm_2x16:
   case nir_op_unpack_snorm_2x16: {
      const bool sn = alu->op == nir_op_unpack_snorm_4x8 || alu->op == nir_op_unpack_snorm_2x16;
      const unsigned bits = alu->op == nir_op_unpack_unorm_4x8 || alu->op == nir_op_unpack_snorm_4x8 ? 8 : 16;
      const unsigned n = 32 / bits;
      const float maxv = sn ? (float)((1u << (bits - 1)) - 1) : (float)((1u << bits) - 1);
      nir_def *c[4];
      for (unsigned i = 0; i < n; i++) {
         nir_def *f;
         if (sn) {
            nir_def *v = nir_ishr_imm(b, nir_ishl_imm(b, a, 32 - bits * (i + 1)), 32 - bits);
            f = nir_fmax(b, nir_fmul_imm(b, nir_i2f32(b, v), 1.0 / maxv), nir_imm_float(b, -1.0f));
         } else {
            nir_def *v = nir_iand_imm(b, nir_ushr_imm(b, a, bits * i), (1u << bits) - 1);
            f = nir_fmul_imm(b, nir_u2f32(b, v), 1.0 / maxv);
         }
         c[i] = f;
      }
      r = nir_vec(b, c, n);
      break;
   }
   case nir_op_ishl: {
      /*
       * 9.69: a left shift by a register has no A8 form (only by constants): x * 2^n, 2^n as the f32 bits
       * (n + 127) << 23 converted to an integer (exact for n = 0..31)
       */
      if (nir_src_is_const(alu->src[1].src)) {
         /*
          * 2026-12-02: a constant amount of 32 or more (NIR shifts take the amount mod 32): the 64-bit shifts
          * nir_lower_int64 makes after the last algebraic round (poly's tessellator / indirect kernels) left
          * ishl x, 32, and the A8's constant form stops at 31 (refused: shift (54))
          */
         const uint32_t k = nir_alu_src_as_uint(alu->src[1]);
         if (k < 32)
            return false;
         r = (k & 31) ? nir_ishl_imm(b, a, k & 31) : a;
         break;
      }
      nir_def *n = nir_iand_imm(b, nir_ssa_for_alu_src(b, alu, 1), 31);
      nir_def *p = nir_f2u32(b, nir_ishl_imm(b, nir_iadd_imm(b, n, 127), 23));
      r = nir_imul(b, a, p);
      break;
   }
   case nir_op_uadd_sat: {
      /* 9.69: pco's form needs the add's carry out (no A8 form): a wrapped sum is below either operand */
      nir_def *sum = nir_iadd(b, a, nir_ssa_for_alu_src(b, alu, 1));
      r = nir_bcsel(b, nir_ult(b, sum, a), nir_imm_int(b, ~0), sum);
      break;
   }
   case nir_op_fcopysign_pco: {
      nir_def *sgn = nir_ssa_for_alu_src(b, alu, 1);
      r = nir_ior(b, nir_iand_imm(b, a, 0x7fffffff), nir_iand_imm(b, sgn, 0x80000000));
      break;
   }
   default:
      return false;
   }
   nir_def_replace(&alu->def, r);
   return true;
}

/* 2D / 2D-array textureGathers apple_lower_tg4 takes (the border emulation's register guard counts them) */
static bool apple_tg4_is_2d(const nir_tex_instr *tex)
{
   return tex->op == nir_texop_tg4 && tex->sampler_dim == GLSL_SAMPLER_DIM_2D &&
          !nir_tex_instr_has_explicit_tg4_offsets((nir_tex_instr *)tex);
}

static unsigned apple_count_tg4_2d(nir_shader *nir)
{
   unsigned n = 0;
   nir_foreach_function_impl (impl, nir)
      nir_foreach_block (block, impl)
         nir_foreach_instr (instr, block)
            n += instr->type == nir_instr_type_tex && apple_tg4_is_2d(nir_instr_as_tex(instr));
   return n;
}

/* the level that makes a gather's samples read level 0: less the sampler's LOD bias, which the hardware adds */
static nir_def *apple_gather_lod(nir_builder *b, const nir_tex_instr *tex)
{
   const int si = nir_tex_instr_src_index(tex, nir_tex_src_backend2);
   unsigned set, binding;

   if (tex->sampler_index == ~0u)
      return nir_imm_float(b, 0.0f);
   pco_unpack_desc(tex->sampler_index, &set, &binding);
   nir_def *w = nir_load_smp_state_pco(b, ROGUE_NUM_TEXSTATE_DWORDS, si >= 0 ? tex->src[si].src.ssa : nir_imm_int(b, 0),
                                       .desc_set = set, .binding = binding);
   return nir_fneg(b, pco_apple_smp_lod_bias(b, nir_channel(b, w, 0)));
}

/*
 * apple-g4p (9.69): textureGather as four explicit-level samples at the footprint's texel centres (no A8 gather form
 * is known; a sample at a texel centre is that texel with any filter, and the hardware applies the wrap mode):
 * i0 = floor(u w - 0.5), j0 = floor(v h - 0.5), result (t(i0, j1), t(i1, j1), t(i1, j0), t(i0, j0)) of the gathered
 * channel. 2D and 2D-array, one optional offset; not shadow gathers or the four-offset form.
 */
static bool apple_lower_tg4(nir_builder *b, nir_instr *instr, void *data)
{
   if (instr->type != nir_instr_type_tex)
      return false;
   nir_tex_instr *tex = nir_instr_as_tex(instr);
   /* 9.69: shadow gathers too: four depth compares at the texel centres (the comparator kept, result channel 0) */
   if (!apple_tg4_is_2d(tex))
      return false;
   const int ci = nir_tex_instr_src_index(tex, nir_tex_src_coord);
   if (ci < 0 || nir_tex_instr_src_index(tex, nir_tex_src_texture_handle) >= 0 ||
       nir_tex_instr_src_index(tex, nir_tex_src_sampler_handle) >= 0 ||
       nir_tex_instr_src_type(tex, ci) != nir_type_float)
      return false;
   b->cursor = nir_before_instr(instr);
   nir_def *coord = tex->src[ci].src.ssa;
   const int oi = nir_tex_instr_src_index(tex, nir_tex_src_offset);
   nir_def *size = nir_i2f32(b, nir_build_texture_query(b, tex, nir_texop_txs, tex->is_array ? 3 : 2,
                                                        nir_type_int32, false, false));
   nir_def *w = nir_channel(b, size, 0), *h = nir_channel(b, size, 1);
   nir_def *tu = nir_fadd_imm(b, nir_fmul(b, nir_channel(b, coord, 0), w), -0.5f);
   nir_def *tv = nir_fadd_imm(b, nir_fmul(b, nir_channel(b, coord, 1), h), -0.5f);
   if (oi >= 0) {
      nir_def *off = nir_i2f32(b, tex->src[oi].src.ssa);
      tu = nir_fadd(b, tu, nir_channel(b, off, 0));
      tv = nir_fadd(b, tv, nir_channel(b, off, 1));
   }
   nir_def *i0 = nir_ffloor(b, tu), *j0 = nir_ffloor(b, tv);
   static const int d[4][2] = { { 0, 1 }, { 1, 1 }, { 1, 0 }, { 0, 0 } };

   /*
    * 2026-12-01: clamp to border. The A8 samples CLAMP_TO_BORDER as clamp to edge (pvr_arch_sampler.c: the
    * border-colour table is not set up, 9.51), which put the edge texels where the footprint leaves the texture
    * (GLES3.1 texture.border_clamp gathers of unorm8 / compressed / depth formats). A footprint texel outside the
    * texture on an axis in clamp-to-border mode is the sampler's border colour (the gather words, through the view
    * swizzle: pco_data.h). The outside texels as one mask (bits 4 / 5: column i0 / i0 + 1, bits 6 / 7: row j0 /
    * j0 + 1), and-ed with the sampler's (meta RSVD0: 4 + 5 U, 6 + 7 V): one value live across the samples. Shadow
    * gathers compare the border instead (pco_nir_tex.c, APPLE_GATHER).
    */
   const bool border_emul = *(const bool *)data;
   const int si = nir_tex_instr_src_index(tex, nir_tex_src_backend2);
   unsigned smp_set = ~0u, smp_binding = 0;
   if (tex->sampler_index != ~0u)
      pco_unpack_desc(tex->sampler_index, &smp_set, &smp_binding);
   nir_def *smp_elem = si >= 0 ? tex->src[si].src.ssa : nir_imm_int(b, 0);
   nir_def *border_mask = NULL;
   if (border_emul && !tex->is_shadow && smp_set != ~0u && tex->def.bit_size == 32) {
      /* only the columns / rows of the lanes read (textureGatherOffsets reads one lane of each gather) */
      const nir_component_mask_t read = nir_def_components_read(&tex->def);
      unsigned need = 0;
      for (unsigned k = 0; k < 4; k++)
         if (read & (1u << k))
            need |= 1u << d[k][0] | 4u << d[k][1];
      /*
       * texel x outside 0 .. n - 1: n / 2 - |x + 0.5 - n / 2| < 0 (never 0: x is an integer), its sign bit moved to
       * the mask bit (ALU ops, no selects)
       */
      nir_def *m = NULL;
      for (unsigned q = 0; q < 4; q++) {
         if (!(need & (1u << q)))
            continue;
         const unsigned bit = PCO_SAMPLER_META_APPLE_BORDER_AXES_SHIFT + q;
         nir_def *n = q < 2 ? w : h, *half = nir_fmul_imm(b, n, 0.5f);
         nir_def *x = nir_fadd(b, q < 2 ? i0 : j0, nir_fsub_imm(b, (q & 1) + 0.5f, half));
         nir_def *v = nir_fsub(b, half, nir_fabs(b, x));
         nir_def *mb = nir_iand_imm(b, nir_ushr_imm(b, v, 31 - bit), 1u << bit);
         m = m ? nir_ior(b, m, mb) : mb;
      }
      /* the sampler's mask has the bits of the axes in clamp-to-border mode (pco_data.h) */
      nir_def *axes = nir_load_smp_meta_pco(b, 1, smp_elem, .desc_set = smp_set, .binding = smp_binding,
                                            .component = PCO_SAMPLER_META_RSVD0);
      border_mask = m ? nir_iand(b, m, axes) : NULL;
   }

   nir_def *lod0 = apple_gather_lod(b, tex);
   nir_def *chans[4];
   for (unsigned k = 0; k < 4; k++) {
      nir_def *u = nir_fdiv(b, nir_fadd_imm(b, i0, d[k][0] + 0.5f), w);
      nir_def *v = nir_fdiv(b, nir_fadd_imm(b, j0, d[k][1] + 0.5f), h);
      nir_def *c = tex->is_array ? nir_vec3(b, u, v, nir_channel(b, coord, 2)) : nir_vec2(b, u, v);
      /* the texture / sampler sources as the gather has them, then the coordinate and level 0 */
      unsigned nkeep = 0;
      for (unsigned s = 0; s < tex->num_srcs; s++)
         nkeep += tex->src[s].src_type != nir_tex_src_coord && tex->src[s].src_type != nir_tex_src_offset;
      nir_tex_instr *t = nir_tex_instr_create(b->shader, nkeep + 2);
      t->op = nir_texop_txl;
      t->sampler_dim = tex->sampler_dim;
      t->is_array = tex->is_array;
      t->coord_components = tex->coord_components;
      t->dest_type = tex->dest_type;
      t->is_shadow = tex->is_shadow;
      t->is_new_style_shadow = tex->is_new_style_shadow;
      t->texture_index = tex->texture_index;
      t->sampler_index = tex->sampler_index;
      t->backend_flags = tex->backend_flags;
      /*
       * 2026-12-11: and every non-shadow gather's (texel centres: the ordinary samples' clamp-to-border emulation,
       * pco_nir_tex.c, is not for them; on GLES3.1 gather 2d_array cases it hung the GPU)
       */
      if ((border_emul && tex->is_shadow) || !tex->is_shadow)
         t->backend_flags |= APPLE_GATHER;
      unsigned n = 0;
      for (unsigned s = 0; s < tex->num_srcs; s++) {
         if (tex->src[s].src_type == nir_tex_src_coord || tex->src[s].src_type == nir_tex_src_offset)
            continue;
         t->src[n++] = nir_tex_src_for_ssa(tex->src[s].src_type, tex->src[s].src.ssa);
      }
      t->src[n++] = nir_tex_src_for_ssa(nir_tex_src_coord, c);
      t->src[n++] = nir_tex_src_for_ssa(nir_tex_src_lod, lod0);
      nir_def_init(&t->instr, &t->def, 4, tex->def.bit_size);
      nir_builder_instr_insert(b, &t->instr);
      chans[k] = nir_channel(b, &t->def, tex->is_shadow ? 0 : tex->component);
   }
   if (border_mask) {
      /* the gathered lane of the border colour, loaded after the samples (short-lived) */
      nir_def *border = nir_load_smp_meta_pco(b, 1, smp_elem, .desc_set = smp_set, .binding = smp_binding,
                                              .component = PCO_SAMPLER_META_APPLE_BORDER + tex->component);
      for (unsigned k = 0; k < 4; k++) {
         const unsigned bits = (1u << d[k][0] | 4u << d[k][1]) << PCO_SAMPLER_META_APPLE_BORDER_AXES_SHIFT;
         chans[k] = nir_bcsel(b, nir_ine_imm(b, nir_iand_imm(b, border_mask, bits), 0), border, chans[k]);
      }
   }
   nir_def_replace(&tex->def, nir_vec(b, chans, 4));
   return true;
}

/*
 * apple-g4p (2026-12-01): a cube textureGather as four level-0 cube samples: the face and its (s, t) from
 * the direction (GL's selection table), the footprint's texel centres on that face, each turned back into a direction
 * (a centre past an edge lands on the neighbouring face). GLES3.1 texture.gather.basic.cube.*.
 * A shadow gather (2026-12-02, as the iPhone 6s driver does it) takes four depth comparisons, the comparator kept as a
 * source of each sample;
 * Cube arrays (2026-12-26) the same way, the layer kept in each sample's coordinate (KHR-GLES31
 * texture_cube_map_array.sampling: refused before).
 */
static bool apple_lower_tg4_cube(nir_builder *b, nir_instr *instr, UNUSED void *data)
{
   if (instr->type != nir_instr_type_tex)
      return false;
   nir_tex_instr *tex = nir_instr_as_tex(instr);
   if (tex->op != nir_texop_tg4 || tex->sampler_dim != GLSL_SAMPLER_DIM_CUBE ||
       nir_tex_instr_has_explicit_tg4_offsets(tex) || nir_tex_instr_src_index(tex, nir_tex_src_offset) >= 0)
      return false;
   const int ci = nir_tex_instr_src_index(tex, nir_tex_src_coord);
   if (ci < 0 || nir_tex_instr_src_index(tex, nir_tex_src_texture_handle) >= 0 ||
       nir_tex_instr_src_index(tex, nir_tex_src_sampler_handle) >= 0 || nir_tex_instr_src_type(tex, ci) != nir_type_float)
      return false;
   b->cursor = nir_before_instr(instr);
   nir_def *coord = tex->src[ci].src.ssa;
   nir_def *x = nir_channel(b, coord, 0), *y = nir_channel(b, coord, 1), *z = nir_channel(b, coord, 2);
   nir_def *ax = nir_fabs(b, x), *ay = nir_fabs(b, y), *az = nir_fabs(b, z);
   nir_def *isx = nir_iand(b, nir_fge(b, ax, ay), nir_fge(b, ax, az));
   nir_def *isy = nir_iand(b, nir_inot(b, isx), nir_fge(b, ay, az));
   nir_def *px = nir_fge_imm(b, x, 0.0f), *py = nir_fge_imm(b, y, 0.0f), *pz = nir_fge_imm(b, z, 0.0f);
   /* sc, tc, ma per face: +X (-z, -y), -X (z, -y), +Y (x, z), -Y (x, -z), +Z (x, -y), -Z (-x, -y) */
   nir_def *sc = nir_bcsel(b, isx, nir_bcsel(b, px, nir_fneg(b, z), z),
                           nir_bcsel(b, isy, x, nir_bcsel(b, pz, x, nir_fneg(b, x))));
   nir_def *tc = nir_bcsel(b, isy, nir_bcsel(b, py, z, nir_fneg(b, z)), nir_fneg(b, y));
   nir_def *ma = nir_bcsel(b, isx, ax, nir_bcsel(b, isy, ay, az));
   nir_def *fs = nir_fmul_imm(b, nir_fadd_imm(b, nir_fdiv(b, sc, ma), 1.0f), 0.5f);
   nir_def *ft = nir_fmul_imm(b, nir_fadd_imm(b, nir_fdiv(b, tc, ma), 1.0f), 0.5f);
   nir_def *w = nir_i2f32(b, nir_channel(b, nir_build_texture_query(b, tex, nir_texop_txs, 2, nir_type_int32, false, false), 0));
   nir_def *i0 = nir_ffloor(b, nir_fadd_imm(b, nir_fmul(b, fs, w), -0.5f));
   nir_def *j0 = nir_ffloor(b, nir_fadd_imm(b, nir_fmul(b, ft, w), -0.5f));
   static const int d[4][2] = { { 0, 1 }, { 1, 1 }, { 1, 0 }, { 0, 0 } };
   nir_def *lod0 = apple_gather_lod(b, tex);
   nir_def *chans[4];
   for (unsigned k = 0; k < 4; k++) {
      /* the centre on the face in [-1, 1], then the direction for that face (|ma| = 1) */
      nir_def *s2 = nir_fadd_imm(b, nir_fmul_imm(b, nir_fdiv(b, nir_fadd_imm(b, i0, d[k][0] + 0.5f), w), 2.0f), -1.0f);
      nir_def *t2 = nir_fadd_imm(b, nir_fmul_imm(b, nir_fdiv(b, nir_fadd_imm(b, j0, d[k][1] + 0.5f), w), 2.0f), -1.0f);
      /*
       * 2026-12-24: a centre past an edge is the edge texel of the neighbouring face at the same place along the edge:
       * the crossed axis is that face's major one (1), this face's becomes its 1 - 1 / w. Left at (1 + 1 / w, t, 1) the
       * neighbour's t was divided by 1 + 1 / w, between two texels, and a linear filter mixed them (GLES3.1
       * texture.gather.basic.cube.*_mag_linear). Past a corner no such texel exists: the edge's last one.
       */
      nir_def *edge = nir_fsub_imm(b, 1.0f, nir_frcp(b, w));
      nir_def *s_over = nir_flt_imm(b, nir_fsub_imm(b, 1.0f, nir_fabs(b, s2)), 0.0f);
      nir_def *t_over = nir_flt_imm(b, nir_fsub_imm(b, 1.0f, nir_fabs(b, t2)), 0.0f);
      nir_def *t_lim = nir_bcsel(b, s_over, edge, nir_imm_float(b, 1.0f));
      s2 = nir_fmax(b, nir_fmin(b, s2, nir_imm_float(b, 1.0f)), nir_imm_float(b, -1.0f));
      t2 = nir_fmax(b, nir_fmin(b, t2, t_lim), nir_fneg(b, t_lim));
      nir_def *one = nir_bcsel(b, nir_ior(b, s_over, t_over), edge, nir_imm_float(b, 1.0f)), *mone = nir_fneg(b, one);
      /* +X: (1, -t, -s); -X: (-1, -t, s); +Y: (s, 1, t); -Y: (s, -1, -t); +Z: (s, -t, 1); -Z: (-s, -t, -1) */
      nir_def *dx = nir_bcsel(b, isx, nir_bcsel(b, px, one, mone),
                              nir_bcsel(b, isy, s2, nir_bcsel(b, pz, s2, nir_fneg(b, s2))));
      nir_def *dy = nir_bcsel(b, isy, nir_bcsel(b, py, one, mone), nir_fneg(b, t2));
      nir_def *dz = nir_bcsel(b, isx, nir_bcsel(b, px, nir_fneg(b, s2), s2),
                              nir_bcsel(b, isy, nir_bcsel(b, py, t2, nir_fneg(b, t2)), nir_bcsel(b, pz, one, mone)));
      unsigned nkeep = 0;
      for (unsigned s = 0; s < tex->num_srcs; s++)
         nkeep += tex->src[s].src_type != nir_tex_src_coord;
      nir_tex_instr *t = nir_tex_instr_create(b->shader, nkeep + 2);
      t->op = nir_texop_txl;
      t->sampler_dim = GLSL_SAMPLER_DIM_CUBE;
      t->coord_components = tex->is_array ? 4 : 3;
      t->is_array = tex->is_array;
      t->is_shadow = tex->is_shadow;
      t->is_new_style_shadow = tex->is_shadow;
      t->dest_type = tex->dest_type;
      t->texture_index = tex->texture_index;
      t->sampler_index = tex->sampler_index;
      /* texel centres: no seam filtering of the array's faces (pco_nir_tex.c; a cube's native sample has none) */
      t->backend_flags = tex->backend_flags | (tex->is_array ? APPLE_GATHER : 0);
      unsigned n = 0;
      for (unsigned s = 0; s < tex->num_srcs; s++)
         if (tex->src[s].src_type != nir_tex_src_coord)
            t->src[n++] = nir_tex_src_for_ssa(tex->src[s].src_type, tex->src[s].src.ssa);
      t->src[n++] = nir_tex_src_for_ssa(nir_tex_src_coord, tex->is_array ? nir_vec4(b, dx, dy, dz, nir_channel(b, coord, 3))
                                                                         : nir_vec3(b, dx, dy, dz));
      t->src[n++] = nir_tex_src_for_ssa(nir_tex_src_lod, lod0);
      nir_def_init(&t->instr, &t->def, tex->is_shadow ? 1 : 4, tex->def.bit_size);
      nir_builder_instr_insert(b, &t->instr);
      chans[k] = nir_channel(b, &t->def, tex->is_shadow ? 0 : tex->component);
   }
   nir_def_replace(&tex->def, nir_vec(b, chans, 4));
   return true;
}

/*
 * apple-g4p (iOS phase-B capture 2026-12-02, B3): fragment 3D / cube samples with a bias (default since 2026-12-03,
 * per-lane 09d8 inferred) or gradients (default, 01f8 captured), and 2D gradients (G4P_SMPGRAD2D=1, 01b8 inferred) left
 * as they are for the A8's own forms (pco_apple.c); otherwise made a level below, as before. No offsets (the native
 * forms have no lookup word) and no compares, except shadow cubes (2026-12-18: the depth cube's native state is bound
 * with compare samplers too, the compare after the sample; since 2026-12-22
 * the face-layer path is the default for shadow cubes: the shader-side PCF filters across the face edges there).
 */
static bool apple_smp_native_lod(nir_builder *b, nir_tex_instr *tex)
{
   if (b->shader->info.stage != MESA_SHADER_FRAGMENT ||
       tex->is_shadow || tex->is_array ||
       nir_tex_instr_src_index(tex, nir_tex_src_offset) >= 0 ||
       nir_tex_instr_src_index(tex, nir_tex_src_texture_handle) >= 0 ||
       nir_tex_instr_src_index(tex, nir_tex_src_sampler_handle) >= 0)
      return false;
   if (tex->sampler_dim == GLSL_SAMPLER_DIM_3D || tex->sampler_dim == GLSL_SAMPLER_DIM_CUBE)
      return (tex->op == nir_texop_txb) || (tex->op == nir_texop_txd);
   return tex->sampler_dim == GLSL_SAMPLER_DIM_2D && tex->op == nir_texop_txd && g4p_opt(SMPGRAD2D);
}

/*
 * cube gradients made a level (lower_txd_cube_map), except the A8's native cube gradient samples (APPLE_NATIVE,
 * apple_smp_native_lod(): G4P_SMPGRAD=1)
 */
static bool apple_lower_txd_cube_cb(const nir_tex_instr *tex, UNUSED const void *data)
{
   return tex->sampler_dim == GLSL_SAMPLER_DIM_CUBE && !(tex->backend_flags & APPLE_NATIVE);
}

/*
 * whether a cube / 3D sample takes the vertex form of the native sample (pco_apple_tex.c): vertex programs and, 2026-12-25,
 * compute (compute shaders, and tessellation control / geometry shaders run as compute), there for the images that have
 * a native state (apple_split_native_cs).
 */
static bool apple_vtx_native(const nir_builder *b, const nir_tex_instr *tex)
{
   return b->shader->info.stage == MESA_SHADER_VERTEX ||
          (b->shader->info.stage == MESA_SHADER_COMPUTE &&
           !(tex->backend_flags & APPLE_FACEPATH));
}

/*
 * apple-g4p (2026-12-26): cube / 3D samples of a compute program: images with storage usage are linear, sampled by face /
 * slice through a 2D-array state (below), all others twiddled with a CUBE / 3D state for the native sample, and the
 * program is not told which: both, by the state's type. Always the first: wrong colours, and read faults (3D), from
 * twiddled images (Vulkan binding_model.shader_access *.tess_ctrl.*.{cube,3d}*); always native: GLES3.1
 * image_load_store.{cube,3d}.load_store.rgba8 failed. The implicit level is the base level (no derivatives), a bias the
 * level. Vertex and fragment programs always take the native sample: wrong for storage images still.
 */
static bool apple_split_native_cs(nir_builder *b, nir_instr *instr, UNUSED void *data)
{
   if (instr->type != nir_instr_type_tex)
      return false;
   nir_tex_instr *tex = nir_instr_as_tex(instr);
   const bool cube = tex->sampler_dim == GLSL_SAMPLER_DIM_CUBE;
   if ((!cube && tex->sampler_dim != GLSL_SAMPLER_DIM_3D) || tex->is_array || tex->is_shadow ||
       (tex->backend_flags & APPLE_FACEPATH) ||
       (tex->op != nir_texop_tex && tex->op != nir_texop_txb && tex->op != nir_texop_txl && tex->op != nir_texop_txd &&
        (cube || tex->op != nir_texop_txf)) ||
       nir_tex_instr_src_index(tex, nir_tex_src_texture_handle) >= 0 ||
       nir_tex_instr_src_index(tex, nir_tex_src_sampler_handle) >= 0)
      return false;

   b->cursor = nir_before_instr(instr);
   if (tex->op == nir_texop_tex) {
      nir_tex_instr_add_src(tex, nir_tex_src_lod, nir_imm_float(b, 0.0f));
      tex->op = nir_texop_txl;
   } else if (tex->op == nir_texop_txb) {
      tex->src[nir_tex_instr_src_index(tex, nir_tex_src_bias)].src_type = nir_tex_src_lod;
      tex->op = nir_texop_txl;
   }
   nir_def *native = nir_build_texture_query(b, tex, nir_texop_txs, cube ? 2 : 3, nir_type_int32, false, false);
   nir_def_as_tex(native)->backend_flags |= APPLE_TXSNATIVE;

   nir_tex_instr *face = nir_instr_as_tex(nir_instr_clone(b->shader, instr));
   nir_tex_instr *nat = nir_instr_as_tex(nir_instr_clone(b->shader, instr));
   face->backend_flags |= APPLE_FACEPATH;
   nir_push_if(b, nir_ine_imm(b, nir_channel(b, native, 0), 0));
   nir_builder_instr_insert(b, &nat->instr);
   nir_push_else(b, NULL);
   nir_builder_instr_insert(b, &face->instr);
   nir_pop_if(b, NULL);
   nir_def_replace(&tex->def, nir_if_phi(b, &nat->def, &face->def));
   return true;
}

/*
 * apple-g4p (9.69): cube texture ops as 2D-array ones: the A8's linear cube views are 2D-array stride states of six
 * faces per cube (pvr_arch_tex_state.c), sampled as one tall image (pco_nir_tex.c). The direction picks the face and
 * its (s, t) as GL's cube map selection does (major axis; layer = cube * 6 + face). No filtering across faces; size
 * and level queries stay cube.
 */
static bool apple_lower_tex_cube(nir_builder *b, nir_instr *instr, UNUSED void *data)
{
   if (instr->type != nir_instr_type_tex)
      return false;
   nir_tex_instr *tex = nir_instr_as_tex(instr);
   if (tex->sampler_dim != GLSL_SAMPLER_DIM_CUBE)
      return false;
   if (apple_smp_native_lod(b, tex)) {
      tex->backend_flags |= APPLE_NATIVE;
      return false;
   }
   /*
    * 2026-11-28 (G4P_NATIVECUBE=1, with twiddled cube images: G4P_TWIDDLE=1 G4P_TWIDDLEALL=1): fragment cube samples
    * at the implicit level stay cube samples, the A8's own (iOS capture 2026-11-27: `591a .. 01c8 .. 8000`, the raw
    * direction; the hardware picks the face and filters across the edges; re/IOS-TEXSTATE-3D-CUBE.md)
    */
   /*
    * vertex too (the cube state is native for every stage): implicit / explicit level (pco_apple.c: 05e8 inferred as
    * 05a8 + bit 6, the per-lane level 0de8 measured for 3D)
    */
   /*
    * 2026-12-18: shadow cube samples native too (the default since 2026-12-22 is the
    * face-layer path again, whose shader-side PCF is seamless: GLES3 texture.shadow.cube.* 90 Warn -> Pass), the compare
    * after the (filtered) sample
    * (pco_nir_tex.c): iOS compares in the shader as well (cap1218 d18-a8-cmp-cube, a gather form, tail 8600, not
    * encoded yet); the depth cube's native state with compare samplers too (pvr_arch_descriptor_set.c)
    */
   if (!tex->is_shadow &&
       !tex->is_array &&
       ((b->shader->info.stage == MESA_SHADER_FRAGMENT &&
         (tex->op == nir_texop_tex || (tex->op == nir_texop_txl))) ||
        (apple_vtx_native(b, tex) && (tex->op == nir_texop_tex || tex->op == nir_texop_txl)))) {
      tex->backend_flags |= APPLE_NATIVE;
      return false;
   }
   switch (tex->op) {
   case nir_texop_tex:
   case nir_texop_txb:
   case nir_texop_txl:
      break;
   case nir_texop_txd: /* textureGrad: the level from the given direction gradients (default) */
      break;
   default:
      return false;
   }
   const int ci = nir_tex_instr_src_index(tex, nir_tex_src_coord);
   if (ci < 0 || nir_tex_instr_src_index(tex, nir_tex_src_texture_handle) >= 0 ||
       nir_tex_instr_src_index(tex, nir_tex_src_sampler_handle) >= 0 ||
       nir_tex_instr_src_index(tex, nir_tex_src_offset) >= 0)
      return false;
   /* shadow cube samples too (9.69): the comparator is its own source, kept; compared in ALU code (pco_nir_tex.c) */
   b->cursor = nir_before_instr(instr);
   nir_def *coord = tex->src[ci].src.ssa;
   nir_def *x = nir_channel(b, coord, 0), *y = nir_channel(b, coord, 1), *z = nir_channel(b, coord, 2);
   nir_def *ax = nir_fabs(b, x), *ay = nir_fabs(b, y), *az = nir_fabs(b, z);
   nir_def *is_x = nir_iand(b, nir_fge(b, ax, ay), nir_fge(b, ax, az));
   nir_def *is_y = nir_iand(b, nir_inot(b, is_x), nir_fge(b, ay, az));
   nir_def *zero = nir_imm_floatN_t(b, 0.0, x->bit_size);
   nir_def *xp = nir_fge(b, x, zero), *yp = nir_fge(b, y, zero), *zp = nir_fge(b, z, zero);
   /* x: sc = -z (+x) / z (-x), tc = -y; y: sc = x, tc = z (+y) / -z (-y); z: sc = x (+z) / -x (-z), tc = -y */
   nir_def *sc = nir_bcsel(b, is_x, nir_bcsel(b, xp, nir_fneg(b, z), z),
                           nir_bcsel(b, is_y, x, nir_bcsel(b, zp, x, nir_fneg(b, x))));
   nir_def *tc = nir_bcsel(b, is_y, nir_bcsel(b, yp, z, nir_fneg(b, z)), nir_fneg(b, y));
   nir_def *ma = nir_bcsel(b, is_x, ax, nir_bcsel(b, is_y, ay, az));
   nir_def *face = nir_bcsel(b, is_x, nir_b2iN(b, nir_inot(b, xp), 32),
                             nir_bcsel(b, is_y, nir_iadd_imm(b, nir_b2iN(b, nir_inot(b, yp), 32), 2),
                                       nir_iadd_imm(b, nir_b2iN(b, nir_inot(b, zp), 32), 4)));
   nir_def *rcp = nir_frcp(b, nir_fmax(b, ma, nir_imm_floatN_t(b, 1e-20, x->bit_size)));
   nir_def *half = nir_imm_floatN_t(b, 0.5, x->bit_size);
   nir_def *s = nir_ffma(b, nir_fmul(b, sc, rcp), half, half);
   nir_def *t = nir_ffma(b, nir_fmul(b, tc, rcp), half, half);
   /*
    * apple-g4p (9.69): with real mip chains per face (address overrides, the default) the hardware's implicit level
    * comes from the face coordinates' derivatives, which jump where a 2x2 quad spans two faces (the face edges read
    * a far smaller level: GLES3 texture.size.cube.*_mipmap). The level instead from the direction's derivatives
    * projected on each pixel's own face: ds = (dsc ma - sc dma) / (2 ma^2), lod = log2(max |d(s, t)| x size).
    * Fragment shaders, implicit level / bias.
    */
   const bool grad = tex->op == nir_texop_txd;
   if ((grad || ((tex->op == nir_texop_tex || tex->op == nir_texop_txb) &&
                 b->shader->info.stage == MESA_SHADER_FRAGMENT)) && x->bit_size == 32) {
      nir_def *size = nir_channel(b, nir_build_texture_query(b, tex, nir_texop_txs, tex->is_array ? 3 : 2,
                                                             nir_type_int32, false, false), 0);
      nir_def *sizef = nir_i2f32(b, nir_imax(b, size, nir_imm_int(b, 1)));
      nir_def *rho = NULL;
      for (unsigned k = 0; k < 2; k++) {
         nir_def *d = grad ? tex->src[nir_tex_instr_src_index(tex, k ? nir_tex_src_ddy : nir_tex_src_ddx)].src.ssa
                      : k ? nir_ddy(b, coord) : nir_ddx(b, coord);
         nir_def *dx = nir_channel(b, d, 0), *dy = nir_channel(b, d, 1), *dz = nir_channel(b, d, 2);
         nir_def *dsc = nir_bcsel(b, is_x, nir_bcsel(b, xp, nir_fneg(b, dz), dz),
                                  nir_bcsel(b, is_y, dx, nir_bcsel(b, zp, dx, nir_fneg(b, dx))));
         nir_def *dtc = nir_bcsel(b, is_y, nir_bcsel(b, yp, dz, nir_fneg(b, dz)), nir_fneg(b, dy));
         /* d|m| = sign(m) dm */
         nir_def *dma = nir_bcsel(b, is_x, nir_bcsel(b, xp, dx, nir_fneg(b, dx)),
                                  nir_bcsel(b, is_y, nir_bcsel(b, yp, dy, nir_fneg(b, dy)),
                                            nir_bcsel(b, zp, dz, nir_fneg(b, dz))));
         nir_def *r2 = nir_fmul(b, half, nir_fmul(b, rcp, rcp));
         nir_def *ds = nir_fmul(b, nir_fsub(b, nir_fmul(b, dsc, ma), nir_fmul(b, sc, dma)), r2);
         nir_def *dt = nir_fmul(b, nir_fsub(b, nir_fmul(b, dtc, ma), nir_fmul(b, tc, dma)), r2);
         nir_def *len = nir_fsqrt(b, nir_ffma(b, ds, ds, nir_fmul(b, dt, dt)));
         rho = rho ? nir_fmax(b, rho, len) : len;
      }
      nir_def *lod = nir_flog2(b, nir_fmax(b, nir_fmul(b, rho, sizef), nir_imm_float(b, 1e-20f)));
      const int bi = nir_tex_instr_src_index(tex, nir_tex_src_bias);
      if (bi >= 0) {
         lod = nir_fadd(b, lod, tex->src[bi].src.ssa);
         nir_tex_instr_remove_src(tex, bi);
      }
      if (grad) {
         nir_tex_instr_remove_src(tex, nir_tex_instr_src_index(tex, nir_tex_src_ddx));
         nir_tex_instr_remove_src(tex, nir_tex_instr_src_index(tex, nir_tex_src_ddy));
      }
      nir_tex_instr_add_src(tex, nir_tex_src_lod, lod);
      tex->op = nir_texop_txl;
      /* native cubes: a vertex textureGrad stays a cube sample at that level (the native cube state) */
      /* 2026-11-28: fragment too, the explicit-level form with the cube bit (09e8, inferred; GLES3 cube set +1, no regressions) */
      if (grad &&
          (apple_vtx_native(b, tex) ||
           (b->shader->info.stage == MESA_SHADER_FRAGMENT)) && !tex->is_shadow &&
          !tex->is_array) {
         tex->backend_flags |= APPLE_NATIVE;
         return true;
      }
   }
   nir_def *layer = face;
   /*
    * cube arrays: the fourth channel is the cube, clamp(RNE(r), 0, cubes - 1) before it picks the face layer
    * (2026-12-22: clamped only as the face layer, by the 2D array path, an out-of-range cube read another cube's or
    * the last layer's faces: GLES31 texture.filtering.cube_array.*, whose r runs past the cubes). The lower bound
    * here, the upper one where the layer count is loaded (pco_nir_tex.c, APPLE_CUBEFACE), which
    * saves a size query a lookup
    */
   if (tex->is_array) {
      nir_def *cube = nir_imax(b, nir_f2i32(b, nir_fround_even(b, nir_channel(b, coord, 3))), nir_imm_int(b, 0));
      layer = nir_iadd(b, nir_imul_imm(b, cube, 6), face);
   }
   nir_src_rewrite(&tex->src[ci].src, nir_vec3(b, s, t, nir_i2fN(b, layer, x->bit_size)));
   tex->sampler_dim = GLSL_SAMPLER_DIM_2D;
   tex->is_array = true;
   tex->coord_components = 3;
   tex->backend_flags |= APPLE_CUBEFACE;
   return true;
}

/*
 * apple-g4p (9.69): textureGrad on 2D textures and 2D arrays (and the cube faces / 3D slices lowered to them) as an
 * explicit level: the A8 encoder has bias / level forms only (the address override too). lod = log2(max(|ddx| w, |ddy| h)) with the
 * gradients scaled per axis (isotropic, as Rogue's lower_txd).
 */
static bool apple_lower_txd_array(nir_builder *b, nir_instr *instr, UNUSED void *data)
{
   if (instr->type != nir_instr_type_tex)
      return false;
   nir_tex_instr *tex = nir_instr_as_tex(instr);
   /* 2D arrays need the override path (default; plain 2D takes the explicit-level sample already) */
   /* 9.69: 3D too (textureGrad / textureProjGrad of 3D textures, before the 3D rewrite: its level form) */
   const bool is3d = tex->sampler_dim == GLSL_SAMPLER_DIM_3D && !tex->is_array;
   if (tex->op != nir_texop_txd || apple_smp_native_lod(b, tex) ||
       (tex->sampler_dim != GLSL_SAMPLER_DIM_2D && !is3d) ||
       nir_tex_instr_src_index(tex, nir_tex_src_texture_handle) >= 0 ||
       nir_tex_instr_src_index(tex, nir_tex_src_sampler_handle) >= 0)
      return false;
   const int xi = nir_tex_instr_src_index(tex, nir_tex_src_ddx), yi = nir_tex_instr_src_index(tex, nir_tex_src_ddy);
   if (xi < 0 || yi < 0 || tex->src[xi].src.ssa->bit_size != 32)
      return false;
   b->cursor = nir_before_instr(instr);
   const unsigned nc = tex->is_array || is3d ? 3 : 2, ng = is3d ? 3 : 2;
   nir_def *size = nir_i2f32(b, nir_imax(b, nir_trim_vector(b, nir_build_texture_query(b, tex, nir_texop_txs, nc,
                                                                                      nir_type_int32, false, false), ng),
                                        nir_imm_int(b, 1)));
   nir_def *dx = nir_fmul(b, tex->src[xi].src.ssa, size), *dy = nir_fmul(b, tex->src[yi].src.ssa, size);
   nir_def *rho = nir_fmax(b, nir_fsqrt(b, nir_fdot(b, dx, dx)), nir_fsqrt(b, nir_fdot(b, dy, dy)));
   nir_def *lod = nir_flog2(b, nir_fmax(b, rho, nir_imm_float(b, 1e-20f)));
   nir_tex_instr_remove_src(tex, nir_tex_instr_src_index(tex, nir_tex_src_ddx));
   nir_tex_instr_remove_src(tex, nir_tex_instr_src_index(tex, nir_tex_src_ddy));
   nir_tex_instr_add_src(tex, nir_tex_src_lod, lod);
   tex->op = nir_texop_txl;
   return true;
}

/*
 * apple-g4p (9.69): texel offsets of float samples folded into the coordinates: the A8 encoder has no lookup
 * (.soo) form, so the offset was dropped (GLES3 texture_functions.*offset*). u' = u + offset / size at the level:
 * the explicit level rounded (txl), level 0 otherwise (exact for magnification and the base level). 2D / 2D arrays
 * (cube / 3D already lowered).
 */
static bool apple_lower_tex_offset(nir_builder *b, nir_instr *instr, UNUSED void *data)
{
   if (instr->type != nir_instr_type_tex)
      return false;
   nir_tex_instr *tex = nir_instr_as_tex(instr);
   /*
    * 2026-12-01: native 3D samples too (APPLE_NATIVE, left 3D by apple_lower_tex_3d: vertex tex / txl, fragment tex /
    * txl, textureGrad made txl by apple_lower_txd_array): their offset went to pco's lookup word (.soo), which the
    * A8 encoder drops (GLES3 texturegradoffset.sampler3d_fixed_vertex, textureprojgradoffset.usampler3d_vertex,
    * Vulkan texturegradoffset.mirrored.sampler3d_fixed_fragment).
    */
   const bool n3 = tex->sampler_dim == GLSL_SAMPLER_DIM_3D && !tex->is_array && (tex->backend_flags & APPLE_NATIVE);
   if ((tex->op != nir_texop_tex && tex->op != nir_texop_txb && tex->op != nir_texop_txl) ||
       (tex->sampler_dim != GLSL_SAMPLER_DIM_2D && !n3))
      return false;
   const unsigned ns = n3 ? 3 : 2; /* spatial coordinates the offset moves */
   const int oi = nir_tex_instr_src_index(tex, nir_tex_src_offset), ci = nir_tex_instr_src_index(tex, nir_tex_src_coord);
   if (oi < 0 || ci < 0 || nir_tex_instr_src_index(tex, nir_tex_src_texture_handle) >= 0 ||
       nir_tex_instr_src_index(tex, nir_tex_src_sampler_handle) >= 0)
      return false;
   nir_def *coord = tex->src[ci].src.ssa;
   if (coord->bit_size != 32 || nir_tex_instr_src_index(tex, nir_tex_src_projector) >= 0)
      return false;
   b->cursor = nir_before_instr(instr);
   nir_def *size = nir_trim_vector(b, nir_build_texture_query(b, tex, nir_texop_txs, tex->is_array || n3 ? 3 : 2,
                                                             nir_type_int32, false, false), ns);
   /* implicit level (fragment): the level from the coordinate derivatives, so the offset is the level's texels */
   /* (bias samples keep the hardware level: with the derived level + bias GLES3 textureoffset.*_bias_* failed) */
   if (tex->op == nir_texop_tex && b->shader->info.stage == MESA_SHADER_FRAGMENT) {
      nir_def *sz = nir_i2f32(b, nir_imax(b, size, nir_imm_int(b, 1)));
      nir_def *uv = nir_trim_vector(b, coord, ns);
      nir_def *dx = nir_fmul(b, nir_ddx(b, uv), sz), *dy = nir_fmul(b, nir_ddy(b, uv), sz);
      nir_def *rho = nir_fmax(b, nir_fsqrt(b, nir_fdot(b, dx, dx)), nir_fsqrt(b, nir_fdot(b, dy, dy)));
      nir_def *lod = nir_flog2(b, nir_fmax(b, rho, nir_imm_float(b, 1e-20f)));
      const int bi = nir_tex_instr_src_index(tex, nir_tex_src_bias);
      if (bi >= 0) {
         lod = nir_fadd(b, lod, tex->src[bi].src.ssa);
         nir_tex_instr_remove_src(tex, bi);
      }
      nir_tex_instr_add_src(tex, nir_tex_src_lod, lod);
      tex->op = nir_texop_txl;
   }
   const int li = nir_tex_instr_src_index(tex, nir_tex_src_lod);
   if (li >= 0) {
      nir_def *level = nir_imax(b, nir_f2i32(b, nir_fround_even(b, tex->src[li].src.ssa)), nir_imm_int(b, 0));
      size = nir_ushr(b, size, level);
   }
   nir_def *sizef = nir_i2f32(b, nir_imax(b, size, nir_imm_int(b, 1)));
   const int oi2 = nir_tex_instr_src_index(tex, nir_tex_src_offset); /* sources moved with the bias removed */
   nir_def *off = nir_fdiv(b, nir_i2f32(b, nir_trim_vector(b, tex->src[oi2].src.ssa, ns)), sizef);
   nir_def *c[4];
   for (unsigned i = 0; i < tex->coord_components; i++)
      c[i] = i < ns ? nir_fadd(b, nir_channel(b, coord, i), nir_channel(b, off, i)) : nir_channel(b, coord, i);
   nir_src_rewrite(&tex->src[nir_tex_instr_src_index(tex, nir_tex_src_coord)].src, nir_vec(b, c, tex->coord_components));
   nir_tex_instr_remove_src(tex, oi2);
   return true;
}

/*
 * apple-g4p (2026-12-10): a size query at a texture instruction's own level. nir_build_texture_query's include_lod
 * adds a level-0 source, not the instruction's: texel fetches at level 1..n were normalized by the level-0 size
 * (Vulkan glsl.texture_functions.texelfetch 1D / 2D / arrays at a level > 0: 20 of 40 failed, read at half the
 * coordinates). The level source copied in (a float level rounded to the nearest).
 * Not used by apple_lower_tex_3d: its layers are the base level's slices (its query stays at level 0).
 */
static nir_def *apple_txs_at_level(nir_builder *b, nir_tex_instr *tex, unsigned components)
{
   nir_def *size = nir_build_texture_query(b, tex, nir_texop_txs, components, nir_type_int32, false, true);
   const int li = nir_tex_instr_src_index(tex, nir_tex_src_lod);
   if (li < 0)
      return size;
   nir_tex_instr *q = nir_instr_as_tex(nir_def_instr(size));
   const int qi = nir_tex_instr_src_index(q, nir_tex_src_lod);
   nir_def *lod = tex->src[li].src.ssa;
   if (nir_tex_instr_src_type(tex, li) == nir_type_float)
      lod = nir_f2i32(b, nir_fround_even(b, nir_fmax(b, lod, nir_imm_floatN_t(b, 0.0, lod->bit_size))));
   nir_src_rewrite(&q->src[qi].src, lod);
   return size;
}

/*
 * apple-g4p (9.69): 3D texture ops as 2D-array ones: the A8's linear 3D views are 2D-array stride states whose layers
 * are the slices of the view's base level (pvr_arch_image.c, pvr_arch_tex_state.c). The layer is the nearest slice:
 * floor(r * depth) for samples (no filtering between slices), z for fetches. Size and level queries stay 3D (the
 * depth comes from the image meta word, usclib tex.cl).
 */
static bool apple_lower_tex_3d(nir_builder *b, nir_instr *instr, UNUSED void *data)
{
   if (instr->type != nir_instr_type_tex)
      return false;
   nir_tex_instr *tex = nir_instr_as_tex(instr);
   if (tex->sampler_dim != GLSL_SAMPLER_DIM_3D || tex->is_array)
      return false;
   /*
    * 2026-11-28 (default; with 3D-twiddled images): fragment 3D samples at the implicit level stay 3D, the A8's
    * own three-coordinate sample on a 3D state (iOS capture 2026-11-27, re/IOS-TEXSTATE-3D-CUBE.md)
    */
   /*
    * 2026-12-01: with 3D-twiddled images every 3D op must take the native sample (the slice rewrite below reads a
    * linear layout: GLES3 texture_functions 3D cases crashed): fragment txl / txb too, and texelFetch as a native
    * explicit-level sample at the texel centre.
    */
   if (tex->op == nir_texop_txf && !(tex->backend_flags & APPLE_FACEPATH) &&
       nir_tex_instr_src_index(tex, nir_tex_src_texture_handle) < 0 && nir_tex_instr_src_index(tex, nir_tex_src_ms_index) < 0) {
      const int ci = nir_tex_instr_src_index(tex, nir_tex_src_coord);
      const int li = nir_tex_instr_src_index(tex, nir_tex_src_lod);
      const int oi = nir_tex_instr_src_index(tex, nir_tex_src_offset);
      if (ci >= 0) {
         b->cursor = nir_before_instr(instr);
         nir_def *ic = tex->src[ci].src.ssa;
         if (oi >= 0)
            ic = nir_iadd(b, ic, tex->src[oi].src.ssa);
         nir_def *lod = li >= 0 ? tex->src[li].src.ssa : nir_imm_int(b, 0);
         nir_tex_instr *q = nir_tex_instr_create(b->shader, 1 + (tex->num_srcs - 1 - (li >= 0) - (oi >= 0)) + 1);
         /* the size at that level: a txs with the texture / sampler sources and the level */
         q->op = nir_texop_txs;
         q->sampler_dim = GLSL_SAMPLER_DIM_3D;
         q->dest_type = nir_type_int32;
         q->texture_index = tex->texture_index;
         q->sampler_index = tex->sampler_index;
         unsigned n = 0;
         for (unsigned s2 = 0; s2 < tex->num_srcs; s2++) {
            const nir_tex_src_type t = tex->src[s2].src_type;
            if (t == nir_tex_src_coord || t == nir_tex_src_lod || t == nir_tex_src_offset)
               continue;
            q->src[n++] = nir_tex_src_for_ssa(t, tex->src[s2].src.ssa);
         }
         q->src[n++] = nir_tex_src_for_ssa(nir_tex_src_lod, lod);
         q->num_srcs = n;
         nir_def_init(&q->instr, &q->def, 3, 32);
         nir_builder_instr_insert(b, &q->instr);
         nir_def *fc = nir_fdiv(b, nir_fadd_imm(b, nir_i2f32(b, ic), 0.5f), nir_i2f32(b, &q->def));
         /* the fetch becomes txl: coordinate and level replaced, the offset dropped */
         nir_def *flod = nir_i2f32(b, lod);
         for (unsigned s2 = 0; s2 < tex->num_srcs; s2++) {
            if (tex->src[s2].src_type == nir_tex_src_coord)
               nir_src_rewrite(&tex->src[s2].src, fc);
            else if (tex->src[s2].src_type == nir_tex_src_lod)
               nir_src_rewrite(&tex->src[s2].src, flod);
         }
         if (oi >= 0)
            nir_tex_instr_remove_src(tex, nir_tex_instr_src_index(tex, nir_tex_src_offset));
         if (li < 0)
            nir_tex_instr_add_src(tex, nir_tex_src_lod, flod);
         tex->op = nir_texop_txl;
         tex->backend_flags |= APPLE_NATIVE;
         return true;
      }
   }
   /*
    * 2026-12-01: 3D gradient samples (any stage) and fragment bias samples as native explicit-level ones: the level
    * from the gradients (or the derivatives) scaled by the size, log2 of the larger length (+ the bias)
    */
   /* (G4P_SMPBIAS / G4P_SMPGRAD: the A8's own bias / gradient forms instead, apple_smp_native_lod()) */
   const bool nlod = apple_smp_native_lod(b, tex);
   if (!nlod &&
       (tex->op == nir_texop_txd || (tex->op == nir_texop_txb && b->shader->info.stage == MESA_SHADER_FRAGMENT)) &&
       nir_tex_instr_src_index(tex, nir_tex_src_texture_handle) < 0) {
      const int ci = nir_tex_instr_src_index(tex, nir_tex_src_coord);
      if (ci >= 0) {
         b->cursor = nir_before_instr(instr);
         nir_def *coord = tex->src[ci].src.ssa;
         nir_def *size = nir_i2f32(b, nir_build_texture_query(b, tex, nir_texop_txs, 3, nir_type_int32, false, true));
         /* an offset folded into the coordinate at the base level's size (the native sample has no offset form) */
         const int oi = nir_tex_instr_src_index(tex, nir_tex_src_offset);
         if (oi >= 0) {
            nir_def *oc = nir_fadd(b, coord, nir_fdiv(b, nir_i2f32(b, tex->src[oi].src.ssa), size));
            nir_src_rewrite(&tex->src[ci].src, oc);
            nir_tex_instr_remove_src(tex, oi);
         }
         nir_def *dx, *dy;
         if (tex->op == nir_texop_txd) {
            dx = tex->src[nir_tex_instr_src_index(tex, nir_tex_src_ddx)].src.ssa;
            dy = tex->src[nir_tex_instr_src_index(tex, nir_tex_src_ddy)].src.ssa;
         } else {
            dx = nir_ddx(b, coord);
            dy = nir_ddy(b, coord);
         }
         nir_def *lx = nir_fdot(b, nir_fmul(b, dx, size), nir_fmul(b, dx, size));
         nir_def *ly = nir_fdot(b, nir_fmul(b, dy, size), nir_fmul(b, dy, size));
         nir_def *lod = nir_fmul_imm(b, nir_flog2(b, nir_fmax(b, nir_fmax(b, lx, ly), nir_imm_float(b, 1e-20f))), 0.5f);
         if (tex->op == nir_texop_txb) {
            const int bi = nir_tex_instr_src_index(tex, nir_tex_src_bias);
            lod = nir_fadd(b, lod, tex->src[bi].src.ssa);
            nir_tex_instr_remove_src(tex, bi);
         } else {
            nir_tex_instr_remove_src(tex, nir_tex_instr_src_index(tex, nir_tex_src_ddx));
            nir_tex_instr_remove_src(tex, nir_tex_instr_src_index(tex, nir_tex_src_ddy));
         }
         nir_tex_instr_add_src(tex, nir_tex_src_lod, nir_fmax(b, lod, nir_imm_float(b, 0.0f)));
         tex->op = nir_texop_txl;
         if (!(tex->backend_flags & APPLE_FACEPATH)) {
            tex->backend_flags |= APPLE_NATIVE;
            return true;
         }
      }
   }
   if ((nlod ||
       (b->shader->info.stage == MESA_SHADER_FRAGMENT &&
         (tex->op == nir_texop_tex || tex->op == nir_texop_txl || tex->op == nir_texop_txb)) ||
        (apple_vtx_native(b, tex) && (tex->op == nir_texop_tex || tex->op == nir_texop_txl)))) {
      tex->backend_flags |= APPLE_NATIVE;
      return false;
   }
   switch (tex->op) {
   case nir_texop_tex:
   case nir_texop_txb:
   case nir_texop_txl:
   case nir_texop_txf:
      break;
   default:
      return false;
   }
   const int ci = nir_tex_instr_src_index(tex, nir_tex_src_coord);
   if (ci < 0 || nir_tex_instr_src_index(tex, nir_tex_src_texture_handle) >= 0 ||
       nir_tex_instr_src_index(tex, nir_tex_src_sampler_handle) >= 0)
      return false;
   b->cursor = nir_before_instr(instr);
   nir_def *coord = tex->src[ci].src.ssa, *layer;
   if (tex->op == nir_texop_txf) {
      layer = nir_channel(b, coord, 2);
      const int oi = nir_tex_instr_src_index(tex, nir_tex_src_offset);
      if (oi >= 0)
         layer = nir_iadd(b, layer, nir_channel(b, tex->src[oi].src.ssa, 2));
   } else {
      /* the depth at the sample's level (lod 0 without a level source) */
      nir_def *size = nir_build_texture_query(b, tex, nir_texop_txs, 3, nir_type_int32, false, true);
      nir_def *depth = nir_i2fN(b, nir_imax(b, nir_channel(b, size, 2), nir_imm_int(b, 1)), coord->bit_size);
      /*
       * the slice coordinate r x depth, unfloored, with APPLE_TEX3D (pco_nir_tex.c: the nearest slice, or the two
       * nearest blended for a linear sampler); floored here without the address override or with
       */
      layer = nir_fmul(b, nir_channel(b, coord, 2), depth);
      tex->backend_flags |= APPLE_TEX3D;
   }
   nir_src_rewrite(&tex->src[ci].src, nir_vec3(b, nir_channel(b, coord, 0), nir_channel(b, coord, 1), layer));
   const int oi = nir_tex_instr_src_index(tex, nir_tex_src_offset);
   if (oi >= 0)
      nir_src_rewrite(&tex->src[oi].src, nir_channels(b, tex->src[oi].src.ssa, 0x3));
   tex->sampler_dim = GLSL_SAMPLER_DIM_2D;
   tex->is_array = true;
   return true;
}

/*
 * apple-g4p (9.69): 1D texture ops as 2D ones of height 1 (the A8's 1D views are 2D texture states,
 * pvr_arch_tex_state.c): a y coordinate of 0.5 (0 for texel fetches) after x. Size / level queries stay 1D.
 */
static bool apple_lower_tex_1d(nir_builder *b, nir_instr *instr, UNUSED void *data)
{
   if (instr->type != nir_instr_type_tex)
      return false;
   nir_tex_instr *tex = nir_instr_as_tex(instr);
   /*
    * 9.69: textureGrad too, its gradients made 2D with 0 in y (robustness2 1D compute shaders: smp.1d refused); the LOD
    * query too (a constant y: the same level; robustness2 1d.frag smp.1d.coeffs refused)
    */
   if (tex->sampler_dim != GLSL_SAMPLER_DIM_1D || tex->op == nir_texop_txs || tex->op == nir_texop_query_levels ||
       tex->op == nir_texop_texture_samples)
      return false;
   /* a LOD query pco already lowered (backend sources): left as it is */
   if (tex->op == nir_texop_lod && (nir_tex_instr_src_index(tex, nir_tex_src_backend1) >= 0 || tex->backend_flags))
      return false;
   b->cursor = nir_before_instr(instr);
   for (unsigned i = 0; i < tex->num_srcs; i++) {
      nir_def *s = tex->src[i].src.ssa, *n;
      if (tex->src[i].src_type == nir_tex_src_coord) {
         const bool f = nir_tex_instr_src_type(tex, i) == nir_type_float;
         nir_def *y = f ? nir_imm_floatN_t(b, 0.5, s->bit_size) : nir_imm_intN_t(b, 0, s->bit_size);
         n = tex->is_array ? nir_vec3(b, nir_channel(b, s, 0), y, nir_channel(b, s, 1)) : nir_vec2(b, s, y);
      } else if (tex->src[i].src_type == nir_tex_src_offset) {
         n = nir_vec2(b, nir_channel(b, s, 0), nir_imm_intN_t(b, 0, s->bit_size));
      } else if (tex->src[i].src_type == nir_tex_src_ddx || tex->src[i].src_type == nir_tex_src_ddy) {
         n = nir_vec2(b, nir_channel(b, s, 0), nir_imm_floatN_t(b, 0.0, s->bit_size));
      } else {
         continue;
      }
      nir_src_rewrite(&tex->src[i].src, n);
   }
   tex->sampler_dim = GLSL_SAMPLER_DIM_2D;
   tex->coord_components++;
   return true;
}

/*
 * apple-g4p (9.69): texel fetches (txf) as explicit-level samples at texel centres, ((x + 0.5) / w, (y + 0.5) / h)
 * with the level's size from a size query: the A8's sample has no unnormalised-coordinate form known (pco's
 * nncoords is ignored by the encoder, so a fetch at (50, 30) clamped to the edge: Zink's R32UI read-back conversion
 * returned 0). 2D / 2D-array / 3D only; multisample and buffer fetches stay.
 */
static bool apple_lower_txf(nir_builder *b, nir_instr *instr, UNUSED void *data)
{
   if (instr->type != nir_instr_type_tex)
      return false;
   nir_tex_instr *tex = nir_instr_as_tex(instr);
   /*
    * 2026-11-28: buffer fetches too: a buffer view is a stride state PVR_BUFFER_VIEW_WIDTH
    * (8192) texels wide (pvr_arch_image.c), element i at (i % 8192, i / 8192); pco's integer coordinates read the
    * wrong texels (Vulkan shader_access uniform_texel_buffer RGBA8: every read 1.0). Rows from the element count.
    */
   if (tex->op == nir_texop_txf && tex->sampler_dim == GLSL_SAMPLER_DIM_BUF) {
      const int bi = nir_tex_instr_src_index(tex, nir_tex_src_coord);
      if (bi < 0 || nir_tex_instr_src_index(tex, nir_tex_src_texture_handle) >= 0)
         return false;
      b->cursor = nir_before_instr(instr);
      nir_def *x = nir_channel(b, tex->src[bi].src.ssa, 0);
      nir_def *elems = nir_build_texture_query(b, tex, nir_texop_txs, 1, nir_type_int32, false, false);
      if (!g4p_opt(NORGB32BUF)) { /* a 96-bit view has three texels an element */
         nir_def *kind = nir_build_texture_query(b, tex, nir_texop_txs, 1, nir_type_int32, false, false);
         nir_def_as_tex(kind)->backend_flags |= APPLE_TXSALPHA;
         elems = nir_bcsel(b, nir_ieq_imm(b, kind, APPLE_TXS_RGB32), nir_imul_imm(b, elems, 3), elems);
      }
      nir_def *rows = nir_imax(b, nir_ushr_imm(b, nir_iadd_imm(b, elems, 8191), 13), nir_imm_int(b, 1));
      nir_def *u = nir_fmul_imm(b, nir_fadd_imm(b, nir_u2f32(b, nir_iand_imm(b, x, 8191)), 0.5f), 1.0f / 8192.0f);
      nir_def *v = nir_fdiv(b, nir_fadd_imm(b, nir_u2f32(b, nir_ushr_imm(b, x, 13)), 0.5f), nir_u2f32(b, rows));
      nir_src_rewrite(&tex->src[bi].src, nir_vec2(b, u, v));
      tex->sampler_dim = GLSL_SAMPLER_DIM_2D;
      tex->coord_components = 2;
      /* 2026-11-29: not promoted to a 3D sample by image2DViewOf3D (pco_nir_tex.c: buffer views have no z slice) */
      tex->backend_flags |= APPLE_BUF2D;
      const int li = nir_tex_instr_src_index(tex, nir_tex_src_lod);
      if (li >= 0)
         nir_tex_instr_remove_src(tex, li);
      nir_tex_instr_add_src(tex, nir_tex_src_lod, nir_imm_float(b, 0.0f));
      tex->op = nir_texop_txl;
      return true;
   }
   if (tex->op != nir_texop_txf ||
       (tex->sampler_dim != GLSL_SAMPLER_DIM_2D && tex->sampler_dim != GLSL_SAMPLER_DIM_3D &&
        tex->sampler_dim != GLSL_SAMPLER_DIM_RECT))
      return false;
   const int ci = nir_tex_instr_src_index(tex, nir_tex_src_coord);
   if (ci < 0 || nir_tex_instr_src_index(tex, nir_tex_src_texture_handle) >= 0 ||
       nir_tex_instr_src_index(tex, nir_tex_src_sampler_handle) >= 0)
      return false;
   b->cursor = nir_before_instr(instr);
   nir_def *coord = tex->src[ci].src.ssa;
   const int oi = nir_tex_instr_src_index(tex, nir_tex_src_offset);
   const unsigned n = tex->coord_components, spatial = n - (tex->is_array ? 1 : 0);
   if (oi >= 0) { /* texelFetchOffset: the offset added to the spatial coordinates */
      nir_def *off = tex->src[oi].src.ssa, *c[4];
      for (unsigned i = 0; i < n; i++)
         c[i] = i < spatial ? nir_iadd(b, nir_channel(b, coord, i), nir_channel(b, off, i)) : nir_channel(b, coord, i);
      coord = nir_vec(b, c, n);
   }
   /* the size at the fetch's level */
   nir_def *size = apple_txs_at_level(b, tex, n);
   nir_def *f[4];
   for (unsigned i = 0; i < n; i++) {
      nir_def *ci32 = nir_i2f32(b, nir_channel(b, coord, i));
      f[i] = i < spatial && tex->sampler_dim != GLSL_SAMPLER_DIM_RECT
                ? nir_fdiv(b, nir_fadd_imm(b, ci32, 0.5f), nir_i2f32(b, nir_imax(b, nir_channel(b, size, i), nir_imm_int(b, 1))))
                : i < spatial ? nir_fadd_imm(b, ci32, 0.5f) : ci32;
   }
   nir_src_rewrite(&tex->src[ci].src, nir_vec(b, f, n));
   if (oi >= 0)
      nir_tex_instr_remove_src(tex, oi);
   const int li = nir_tex_instr_src_index(tex, nir_tex_src_lod);
   if (li >= 0)
      nir_src_rewrite(&tex->src[li].src, nir_i2f32(b, tex->src[li].src.ssa));
   else
      nir_tex_instr_add_src(tex, nir_tex_src_lod, nir_imm_float(b, 0.0f));
   tex->op = nir_texop_txl;
   return true;
}

/*
 * apple-g4p (9.69): transform feedback as stores from the vertex shader (re/HANDOFF-GPU.md "Transform feedback on the
 * A8"; nir_lower_xfb_to_stores): its system values from the driver's push-constant block (PVR_APPLE_XFB_OFFSET,
 * written per draw by pvr_arch_xfb.c): the record base of buffer b (the draw's first vertex folded in by the driver)
 * and the vertex count; the raw vertex index is the hardware's clamped to the block's limit (dword 9: an indexed
 * draw's vertex index is an index value, unbounded: its stores went past the scratch records and corrupted memory, a
 * device loss in the next GLES3 test), its offset 0. The 64-bit stores as store_global_2x32, the form the A8 encoder
 * takes.
 */
static bool apple_lower_xfb_sysvals(nir_builder *b, nir_intrinsic_instr *intr, void *data)
{
   b->cursor = nir_before_instr(&intr->instr);
   nir_def *repl;
   switch (intr->intrinsic) {
   case nir_intrinsic_load_xfb_address: {
      /* dword offsets: this runs after pco_nir_lower_io turned push-constant byte offsets into dwords */
      nir_def *a = nir_load_push_constant(b, 2, 32, nir_imm_int(b, (PVR_APPLE_XFB_OFFSET + 8 * nir_intrinsic_base(intr)) / 4),
                                          .base = 0, .range = PVR_APPLE_XFB_OFFSET + PVR_APPLE_XFB_SIZE);
      repl = intr->def.bit_size == 64 ? nir_pack_64_2x32(b, a) : nir_channel(b, a, 0);
      break;
   }
   case nir_intrinsic_load_num_vertices:
      repl = nir_load_push_constant(b, 1, 32, nir_imm_int(b, (PVR_APPLE_XFB_OFFSET + 32) / 4), .base = 0,
                                    .range = PVR_APPLE_XFB_OFFSET + PVR_APPLE_XFB_SIZE);
      break;
   case nir_intrinsic_load_raw_vertex_id:
      repl = nir_umin(b, nir_load_vertex_id(b),
                      nir_load_push_constant(b, 1, 32, nir_imm_int(b, (PVR_APPLE_XFB_OFFSET + 36) / 4), .base = 0,
                                             .range = PVR_APPLE_XFB_OFFSET + PVR_APPLE_XFB_SIZE));
      break;
   case nir_intrinsic_load_raw_vertex_offset:
      /*
       * the program's own gl_VertexID, which nir_lower_xfb_to_stores made raw id + this offset: the plain index. The
       * limit above is for the records only: it is 0 in a draw that captures nothing (every vertex read 0 there,
       * KHR-GLESEXT draw_elements_base_vertex_tests).
       */
      nir_foreach_use_safe (use, &intr->def) {
         nir_instr *ui = nir_src_use_instr(use);
         if (ui->type != nir_instr_type_alu || nir_instr_as_alu(ui)->op != nir_op_iadd)
            continue;
         b->cursor = nir_before_instr(ui);
         nir_def_rewrite_uses(&nir_instr_as_alu(ui)->def, nir_load_vertex_id(b));
      }
      b->cursor = nir_before_instr(&intr->instr);
      repl = nir_imm_int(b, 0);
      break;
   case nir_intrinsic_store_global: {
      nir_def *addr = intr->src[1].ssa;
      if (addr->bit_size != 64)
         return false;
      /*
       * the record address iadd(pack_64_2x32(base), u2u64(offset)) from 32-bit halves with the carry (uadd64_32):
       * the 64-bit add became a pack the A8 encoder has no form for (GLES3 transform_feedback.*: the vertex shader
       * refused)
       */
      nir_def *a2 = NULL;
#define APPLE_ALU_OF(src) (nir_def_instr_type((src).ssa) == nir_instr_type_alu ? nir_instr_as_alu(nir_def_instr((src).ssa)) : NULL)
      nir_alu_instr *add = APPLE_ALU_OF(intr->src[1]);
      nir_def *blo = NULL, *bhi = NULL, *off32 = NULL;
      int buf = -1;
      if (add && add->op == nir_op_iadd) {
         for (unsigned k = 0; k < 2 && !a2; k++) {
            nir_alu_instr *pk = APPLE_ALU_OF(add->src[k].src);
            nir_alu_instr *cv = APPLE_ALU_OF(add->src[1 - k].src);
            if (pk && pk->op == nir_op_pack_64_2x32 && cv && cv->op == nir_op_u2u64) {
               nir_def *v = nir_ssa_for_alu_src(b, pk, 0);
               blo = nir_channel(b, v, 0);
               bhi = nir_channel(b, v, 1);
               off32 = nir_ssa_for_alu_src(b, cv, 0);
               a2 = nir_uadd64_32(b, blo, bhi, off32);
               /* the buffer: the push-constant dword the base came from (load_xfb_address above) */
               if (nir_def_instr_type(v) == nir_instr_type_intrinsic) {
                  nir_intrinsic_instr *ld = nir_instr_as_intrinsic(nir_def_instr(v));
                  if (ld->intrinsic == nir_intrinsic_load_push_constant && nir_src_is_const(ld->src[0])) {
                     const int dw = (int)nir_src_as_uint(ld->src[0]) - (int)(PVR_APPLE_XFB_OFFSET / 4);
                     if (dw >= 0 && dw < 8 && !(dw & 1))
                        buf = dw / 2;
                  }
               }
            }
         }
      }
#undef APPLE_ALU_OF
      const unsigned stride = buf >= 0 ? b->shader->info.xfb_stride[buf] * 4 : 0;
      const unsigned topo = data ? ((const pco_data *)data)->vs.apple_xfb_topo : 0;
      if (!a2 || !stride || !topo) {
         nir_store_global_2x32(b, intr->src[0].ssa, a2 ? a2 : nir_unpack_64_2x32(b, addr),
                               .write_mask = nir_intrinsic_write_mask(intr), .align_mul = 4);
         nir_instr_remove(&intr->instr);
         return true;
      }
      /*
       * 9.69: strips and fans. Transform feedback captures them as separate primitives (Vulkan provoking-first
       * order, as src/poly/prim.h: line strip (i, i + 1); triangle strip (i, i + 1, i + 2), odd i (i, i + 2, i + 1);
       * fan (i + 1, i + 2, 0)): a vertex goes into every record it is in. The block's dword 10 is the mode (0 lists,
       * 1 line strip, 2 triangle strip, 3 fan), dword 11 the draw's first vertex (strip bases are not offset by it);
       * the field's offset within its record is the store's offset less the list record's.
       */
#define XFB_PC(dwo) nir_load_push_constant(b, 1, 32, nir_imm_int(b, (PVR_APPLE_XFB_OFFSET + (dwo)) / 4), .base = 0, \
                                           .range = PVR_APPLE_XFB_OFFSET + PVR_APPLE_XFB_SIZE)
      nir_def *data = intr->src[0].ssa;
      const unsigned wm = nir_intrinsic_write_mask(intr);
      /* dword 10: the mode in bits 0..1, the primitives that fit the buffers above (a partial capture) */
      nir_def *mode_cap = XFB_PC(40), *nv = XFB_PC(32), *first = XFB_PC(44), *lim = XFB_PC(36);
      /* the pipeline's static strip topology (the selects below fold away); the driver's dword gives the cap */
      nir_def *mode = nir_imm_int(b, topo), *cap = nir_ushr_imm(b, mode_cap, 2);
      nir_def *vid = nir_load_vertex_id(b), *inst = nir_load_instance_id(b);
      nir_def *rec_list = nir_iadd(b, nir_imul(b, inst, nv), nir_umin(b, vid, lim));
      nir_def *field = nir_isub(b, off32, nir_imul_imm(b, rec_list, stride));
      {
         /*
          * three stores at most (a vertex is in up to three strip primitives), each valid / at a record chosen per
          * mode, the list's being the first store at its own record: few paths, the vertex shader stays small
          */
         nir_def *list = nir_ieq_imm(b, mode, 0), *line = nir_ieq_imm(b, mode, 1);
         nir_def *tri = nir_ieq_imm(b, mode, 2), *fan = nir_ieq_imm(b, mode, 3);
         nir_def *k = nir_isub(b, vid, first);
         nir_def *np_line = nir_bcsel(b, nir_uge_imm(b, nv, 2), nir_iadd_imm(b, nv, -1), nir_imm_int(b, 0));
         nir_def *np_tri = nir_bcsel(b, nir_uge_imm(b, nv, 3), nir_iadd_imm(b, nv, -2), nir_imm_int(b, 0));
         nir_def *np_all = nir_bcsel(b, line, np_line, np_tri);
         nir_def *rpi = nir_imul(b, np_all, nir_bcsel(b, line, nir_imm_int(b, 2), nir_imm_int(b, 3)));
         nir_def *np = nir_umin(b, np_all, cap);
         nir_def *ib = nir_imul(b, inst, rpi);
         for (unsigned d = 0; d < 3; d++) {
            nir_def *pp = nir_iadd_imm(b, k, -(int)d), *kge = nir_uge_imm(b, k, d), *pin = nir_ult(b, pp, np);
            /* triangle strip: primitive k - d, slot d (even) / 0, 2, 1 (odd) */
            const unsigned odd_slot = d == 0 ? 0 : d == 1 ? 2 : 1;
            nir_def *tslot = nir_bcsel(b, nir_ieq_imm(b, nir_iand_imm(b, pp, 1), 0), nir_imm_int(b, d),
                                       nir_imm_int(b, odd_slot));
            nir_def *v_tri = nir_iand(b, kge, pin), *r_tri = nir_iadd(b, nir_imul_imm(b, pp, 3), tslot);
            /* line strip: d 0 -> primitive k - 1 slot 1, d 1 -> primitive k slot 0 */
            nir_def *v_line = d == 0 ? nir_iand(b, nir_uge_imm(b, k, 1), nir_ult(b, nir_iadd_imm(b, k, -1), np))
                            : d == 1 ? nir_ult(b, k, np) : nir_imm_false(b);
            nir_def *r_line = d == 0 ? nir_iadd_imm(b, nir_imul_imm(b, k, 2), -1) : nir_imul_imm(b, k, 2);
            /* fan (k >= 1): d 0 -> primitive k - 1 slot 0, d 1 -> primitive k - 2 slot 1 */
            nir_def *v_fan = d == 0 ? nir_iand(b, nir_uge_imm(b, k, 1), nir_ult(b, nir_iadd_imm(b, k, -1), np))
                           : d == 1 ? nir_iand(b, nir_uge_imm(b, k, 2), nir_ult(b, nir_iadd_imm(b, k, -2), np))
                                    : nir_imm_false(b);
            nir_def *r_fan = d == 0 ? nir_imul_imm(b, nir_iadd_imm(b, k, -1), 3)
                                    : nir_iadd_imm(b, nir_imul_imm(b, nir_iadd_imm(b, k, -2), 3), 1);
            nir_def *valid = nir_bcsel(b, list, nir_imm_bool(b, d == 0),
                                       nir_bcsel(b, line, v_line, nir_bcsel(b, tri, v_tri, v_fan)));
            nir_def *rec = nir_bcsel(b, line, r_line, nir_bcsel(b, tri, r_tri, r_fan));
            /* the list record keeps its own (first-vertex) base; the strip records are from the instance's base */
            nir_def *roff = nir_bcsel(b, list, nir_imul_imm(b, rec_list, stride),
                                      nir_imul_imm(b, nir_iadd(b, ib, rec), stride));
            nir_push_if(b, valid);
            nir_store_global_2x32(b, data, nir_uadd64_32(b, blo, bhi, nir_iadd(b, field, roff)), .write_mask = wm,
                                  .align_mul = 4);
            nir_pop_if(b, NULL);
         }
         /* fan: vertex 0 is slot 2 of every primitive */
         nir_push_if(b, nir_iand(b, fan, nir_ieq_imm(b, k, 0)));
         {
            nir_variable *pv = nir_local_variable_create(b->impl, glsl_uint_type(), "apple_xfb_fan");
            nir_store_var(b, pv, nir_imm_int(b, 0), 1);
            nir_push_loop(b);
            {
               nir_def *pi = nir_load_var(b, pv);
               nir_break_if(b, nir_uge(b, pi, np));
               nir_def *roff = nir_imul_imm(b, nir_iadd(b, ib, nir_iadd_imm(b, nir_imul_imm(b, pi, 3), 2)), stride);
               nir_store_global_2x32(b, data, nir_uadd64_32(b, blo, bhi, nir_iadd(b, field, roff)),
                                     .write_mask = wm, .align_mul = 4);
               nir_store_var(b, pv, nir_iadd_imm(b, pi, 1), 1);
            }
            nir_pop_loop(b, NULL);
         }
         nir_pop_if(b, NULL);
      }
#undef XFB_PC
      nir_instr_remove(&intr->instr);
      return true;
   }
   default:
      return false;
   }
   nir_def_replace(&intr->def, repl);
   return true;
}

/*
 * apple-g4p (9.69): the A8 renders single-sampled, one layer: the per-sample system values are constants (sample 0
 * at the pixel centre, input mask 1) and the layer 0 (pco reads them from special registers the A8 encoder has no
 * form for: GLES3.1 multisample_interpolation / sample_variables, "alu source" refused)
 */
/*
 * apple-g4p (2026-12-01, experiment, G4P_PERSAMPLE=1): the position of sample s in the A8's 4x pattern, (6, 2) (14, 6)
 * (2, 10) (10, 14) / 16 (PPP_MULTISAMPLECTL 0xeaa26e26, re/MSAA-A8.md section 2; Vulkan's standard 4x locations, which
 * Zink reports for GL_SAMPLE_POSITION), as packed nibbles
 */
static nir_def *apple_sample_pos_4x(nir_builder *b, nir_def *s)
{
   nir_def *sh = nir_ishl_imm(b, nir_iand_imm(b, s, 3), 2);
   nir_def *x = nir_iand_imm(b, nir_ushr(b, nir_imm_int(b, 0xa2e6), sh), 15);
   nir_def *y = nir_iand_imm(b, nir_ushr(b, nir_imm_int(b, 0xea62), sh), 15);
   nir_def *pos = nir_fmul_imm(b, nir_u2f32(b, nir_vec2(b, x, y)), 1.0f / 16.0f);
   /*
    * 2026-12-18: the same program draws single-sampled targets too (instance rate, sample 0): the pixel centre there,
    * from the fragment meta word's sample-shading bit (set for multisampled draws of such programs), for
    * gl_SamplePosition and sample interpolation alike (GLES3.1 sample_pos.distribution.singlesample_* /
    * default_framebuffer read (6, 2) / 16)
    */
   return nir_bcsel(b,
                    nir_i2b(b, nir_ubitfield_extract_imm(b, nir_load_fs_meta_pco(b), PVR_FS_META_SAMPLE_SHADING,
                                                         PVR_FS_META_SAMPLE_SHADING_LENGTH)),
                    pos, nir_imm_vec2(b, 0.5f, 0.5f));
}

/*
 * 2026-12-19: interpolateAtSample at that sample's offset in pixel-rate programs too (it fixes the sample index, the
 * program needs no per-sample run): it took the pixel centre (GLES3.1 multisample_interpolation.interpolate_at_sample.*
 * found 2 shades of n + 1). True when a program needs the fragment meta word's sample-shading bit (multisampled draw)
 * for that or for gl_SampleMaskIn.
 */
static bool apple_reads_at_sample(nir_shader *nir)
{
   nir_foreach_function_impl (impl, nir) {
      nir_foreach_block (block, impl) {
         nir_foreach_instr (instr, block) {
            if (instr->type != nir_instr_type_intrinsic)
               continue;
            nir_intrinsic_op op = nir_instr_as_intrinsic(instr)->intrinsic;
            if (op == nir_intrinsic_load_barycentric_at_sample || op == nir_intrinsic_load_sample_mask_in)
               return true;
         }
      }
   }
   return false;
}

static bool apple_lower_sample_sysvals(nir_builder *b, nir_intrinsic_instr *intr, void *data)
{
   b->cursor = nir_before_instr(&intr->instr);
   /* data: per-sample shading (G4P_PERSAMPLE=1, a program that runs at the FULL rate): the sample from the hardware */
   const bool persample = data != NULL;
   nir_def *r;
   switch (intr->intrinsic) {
   case nir_intrinsic_load_sample_id:
      if (persample)
         return false;
      FALLTHROUGH;
   case nir_intrinsic_load_layer_id:
      r = nir_imm_intN_t(b, 0, intr->def.bit_size);
      break;
   /* the input sample mask: pco's own path (folded to 1 it failed sample_mask.inverse_per_sample on the phone) */
   case nir_intrinsic_load_sample_pos:
   case nir_intrinsic_load_sample_pos_or_center:
   case nir_intrinsic_load_sample_pos_from_id:
      if (persample && intr->def.bit_size == 32) {
         r = apple_sample_pos_4x(b, intr->intrinsic == nir_intrinsic_load_sample_pos_from_id ? intr->src[0].ssa
                                                                                              : nir_load_sample_id(b));
         break;
      }
      r = nir_imm_vec2(b, 0.5f, 0.5f);
      break;
   /*
    * interpolateAtOffset: the pixel-centre value moved by its screen derivatives (exact for linear interpolation,
    * first order with perspective); pco computes it from the coefficients, which the A8 encoder cannot read
    */
   case nir_intrinsic_load_interpolated_input: {
      nir_def *bary = intr->src[0].ssa;
      if (nir_def_instr_type(bary) != nir_instr_type_intrinsic)
         return false;
      nir_intrinsic_instr *bi = nir_instr_as_intrinsic(nir_def_instr(bary));
      nir_def *off;
      if (bary->bit_size == 32 && ((persample && bi->intrinsic == nir_intrinsic_load_barycentric_sample) ||
                                   bi->intrinsic == nir_intrinsic_load_barycentric_at_sample)) {
         /* per sample: interpolateAtSample / sample-qualified inputs as the offset of that sample from the centre */
         nir_def *s = bi->intrinsic == nir_intrinsic_load_barycentric_at_sample ? bi->src[0].ssa : nir_load_sample_id(b);
         off = nir_fadd_imm(b, apple_sample_pos_4x(b, s), -0.5f);
      } else if (bi->intrinsic != nir_intrinsic_load_barycentric_at_offset) {
         return false;
      } else {
         off = bi->src[0].ssa;
      }
      nir_def *pix = nir_load_barycentric_pixel(b, bary->bit_size, .interp_mode = nir_intrinsic_interp_mode(bi));
      nir_intrinsic_instr *ld = nir_instr_as_intrinsic(nir_instr_clone(b->shader, &intr->instr));
      nir_builder_instr_insert(b, &ld->instr);
      nir_src_rewrite(&ld->src[0], pix);
      nir_def *v = &ld->def;
      r = nir_ffma(b, nir_ddy(b, v), nir_channel(b, off, 1), nir_ffma(b, nir_ddx(b, v), nir_channel(b, off, 0), v));
      break;
   }
   /* interpolation at a sample / the centroid of a single-sampled pixel: at the pixel centre */
   case nir_intrinsic_load_barycentric_at_sample:
      if (intr->def.bit_size == 32)
         return false; /* its loads were rewritten above */
      FALLTHROUGH;
   case nir_intrinsic_load_barycentric_sample:
      if (persample && intr->def.bit_size == 32)
         return false; /* their loads were rewritten above (the barycentric is visited first: left for them) */
      FALLTHROUGH;
   case nir_intrinsic_load_barycentric_centroid:
      r = nir_load_barycentric_pixel(b, intr->def.bit_size, .interp_mode = nir_intrinsic_interp_mode(intr));
      break;
   default:
      return false;
   }
   nir_def_replace(&intr->def, r);
   return true;
}

/* apple-g4p (2026-12-16): whether a fragment program reads a multisampled input attachment */
static bool apple_reads_subpass_ms(nir_shader *nir)
{
   nir_foreach_variable_with_modes (var, nir, nir_var_uniform | nir_var_image) {
      const struct glsl_type *t = glsl_without_array(var->type);
      if ((glsl_type_is_image(t) || glsl_type_is_sampler(t) || glsl_type_is_texture(t)) &&
          glsl_get_sampler_dim(t) == GLSL_SAMPLER_DIM_SUBPASS_MS)
         return true;
   }
   nir_foreach_function_impl (impl, nir) {
      nir_foreach_block (block, impl) {
         nir_foreach_instr (instr, block) {
            if (instr->type == nir_instr_type_tex &&
                nir_instr_as_tex(instr)->sampler_dim == GLSL_SAMPLER_DIM_SUBPASS_MS)
               return true;
            if (instr->type == nir_instr_type_intrinsic) {
               nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
               if (nir_intrinsic_has_image_dim(intr) && nir_intrinsic_image_dim(intr) == GLSL_SAMPLER_DIM_SUBPASS_MS)
                  return true;
            }
         }
      }
   }
   return false;
}

/* the colour targets (bit u: FRAG_RESULT_DATA0 + u) a fragment shader stores */
static uint32_t apple_fs_stored_targets(nir_shader *nir)
{
   uint32_t m = 0;
   nir_foreach_function_impl (impl, nir) {
      nir_foreach_block (block, impl) {
         nir_foreach_instr (instr, block) {
            if (instr->type != nir_instr_type_intrinsic)
               continue;
            nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
            if (intr->intrinsic != nir_intrinsic_store_output)
               continue;
            const unsigned loc = nir_intrinsic_io_semantics(intr).location;
            if (loc >= FRAG_RESULT_DATA0 && loc < FRAG_RESULT_DATA0 + 8)
               m |= BITFIELD_BIT(loc - FRAG_RESULT_DATA0);
         }
      }
   }
   return m;
}

/*
 * apple-g4p (2026-12-18): a colour target with write mask 0 loses its store in nir_lower_blend, but in a multi-target
 * render the pixel emit still covers its output registers, which then hold whatever the program left there, not
 * the tile's value (g4pglmrt MRT_MASK=0:0000 rg16ui r32ui rgba8: 0 0 for 5 5). Its value is read back and stored
 * again, as a partly masked target's masked channels are. Only while another target is still stored (otherwise
 * nothing is emitted), and whether or not the program writes that target itself: also the attachments dynamic
 * rendering maps to no output location (pvr_init_fs_blend).
 */
static bool apple_keep_masked_targets(nir_shader *nir, const nir_lower_blend_options *opts)
{
   const uint32_t stored = apple_fs_stored_targets(nir);
   uint32_t keep = 0;
   for (unsigned u = 0; u < ARRAY_SIZE(opts->rt); u++)
      if (!(stored & BITFIELD_BIT(u)) && !opts->rt[u].colormask &&
          opts->rt[u].format != PIPE_FORMAT_NONE)
         keep |= BITFIELD_BIT(u);
   if (!keep || !stored)
      return false;
   nir_function_impl *impl = nir_shader_get_entrypoint(nir);
   nir_builder b = nir_builder_at(nir_after_block_before_jump(nir_impl_last_block(impl)));
   u_foreach_bit (u, keep) {
      const enum pipe_format f = opts->rt[u].format;
      const nir_alu_type t = util_format_is_pure_sint(f)   ? nir_type_int32
                             : util_format_is_pure_uint(f) ? nir_type_uint32
                                                           : nir_type_float32;
      const unsigned nc = util_format_get_nr_components(f);
      nir_io_semantics sem = { .location = FRAG_RESULT_DATA0 + u, .num_slots = 1, .fb_fetch_output = true };
      nir->info.outputs_read |= BITFIELD64_BIT(sem.location);
      nir->info.outputs_written |= BITFIELD64_BIT(sem.location);
      if (!nir_find_variable_with_location(nir, nir_var_shader_out, sem.location)) {
         nir_variable *var = nir_variable_create(nir, nir_var_shader_out, glsl_uvec_type(nc), "apple_keep");
         var->data.location = sem.location;
      }
      nir->info.fs.uses_fbfetch_output = true;
      nir_def *dst = nir_load_output(&b, 4, 32, nir_imm_int(&b, 0), .dest_type = t, .io_semantics = sem);
      sem.fb_fetch_output = false;
      nir_store_output(&b, nir_trim_vector(&b, dst, nc), nir_imm_int(&b, 0), .src_type = t,
                       .write_mask = BITFIELD_MASK(nc), .io_semantics = sem);
   }
   return nir_progress(true, impl, nir_metadata_none);
}

/*
 * apple-g4p (2026-12-15): alpha to coverage (Apple writes it from the fragment program: iOS's 3D state is the same with
 * it on or off): the first round(sat(alpha) x 4) samples are kept, the rest dropped through the coverage feedback
 * (pco_nir_pvfio.c, a demote_samples of the drop mask). Enabled dynamically through the fs meta bit, as Rogue.
 */
static bool apple_lower_alpha_to_coverage(nir_shader *nir)
{
   nir_function_impl *impl = nir_shader_get_entrypoint(nir);
   nir_block *block = nir_impl_last_block(impl);
   nir_intrinsic_instr *store = NULL;
   nir_foreach_instr_reverse (instr, block) {
      if (instr->type != nir_instr_type_intrinsic)
         continue;
      nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
      if (intr->intrinsic != nir_intrinsic_store_output)
         continue;
      nir_io_semantics sem = nir_intrinsic_io_semantics(intr);
      if (sem.location == FRAG_RESULT_DATA0 && !sem.dual_source_blend_index) {
         store = intr;
         break;
      }
   }
   if (!store || store->src[0].ssa->num_components < 4)
      return nir_no_progress(impl);

   nir_builder b = nir_builder_at(nir_before_instr(&store->instr));
   nir_def *alpha = nir_channel(&b, store->src[0].ssa, 3);
   if (alpha->bit_size != 32)
      alpha = nir_f2f32(&b, alpha);
   nir_def *on = nir_ine_imm(&b,
                             nir_ubitfield_extract_imm(&b,
                                                       nir_load_fs_meta_pco(&b),
                                                       PVR_FS_META_ALPHA_TO_COVERAGE_OFFSET,
                                                       PVR_FS_META_ALPHA_TO_COVERAGE_LENGTH),
                             0);
   nir_def *n = nir_f2u32(&b, nir_fround_even(&b, nir_fmul_imm(&b, nir_fsat(&b, alpha), 4.0f)));
   nir_def *keep = nir_iadd_imm(&b, nir_ishl(&b, nir_imm_int(&b, 1), n), -1);
   nir_def *drop = nir_bcsel(&b, on, nir_inot(&b, keep), nir_imm_int(&b, 0));
   nir_demote_samples(&b, drop);
   return nir_progress(true, impl, nir_metadata_control_flow);
}

/*
 * apple-g4p (2026-12-26): alpha to one: after alpha to coverage, before the blend is lowered (multisample.alpha_to_one,
 * extended_dynamic_state *_alpha_to_one_enable); pco_nir_pvfio.c's pass for Rogue is not run on the A8
 */
static bool apple_lower_alpha_to_one(nir_builder *b, nir_intrinsic_instr *intr, UNUSED void *data)
{
   if (intr->intrinsic != nir_intrinsic_store_output)
      return false;
   const nir_io_semantics sem = nir_intrinsic_io_semantics(intr);
   nir_def *c = intr->src[0].ssa;
   if (sem.location < FRAG_RESULT_DATA0 || nir_intrinsic_component(intr) || c->num_components != 4 ||
       nir_alu_type_get_base_type(nir_intrinsic_src_type(intr)) != nir_type_float)
      return false;
   b->cursor = nir_before_instr(&intr->instr);
   nir_def *on = nir_ine_imm(b,
                             nir_ubitfield_extract_imm(b,
                                                       nir_load_fs_meta_pco(b),
                                                       PVR_FS_META_ALPHA_TO_ONE_OFFSET,
                                                       PVR_FS_META_ALPHA_TO_ONE_LENGTH),
                             0);
   nir_def *a = nir_bcsel(b, on, nir_imm_floatN_t(b, 1.0, c->bit_size), nir_channel(b, c, 3));
   nir_src_rewrite(&intr->src[0], nir_vector_insert_imm(b, c, a, 3));
   return true;
}

/* G4P_PERSAMPLE=1: at the FULL rate gl_SampleMaskIn is the running sample's bit (coverage of it assumed) */
static bool apple_lower_sample_mask_in_persample(nir_builder *b, nir_intrinsic_instr *intr, UNUSED void *data)
{
   if (intr->intrinsic != nir_intrinsic_load_sample_mask_in)
      return false;
   b->cursor = nir_before_instr(&intr->instr);
   nir_def_replace(&intr->def, nir_ishl(b, nir_imm_int(b, 1), nir_load_sample_id(b)));
   return true;
}

/* a copy of texel-buffer fetch @tex at index @at, inserted at the cursor (marked as done for the pass below) */
static nir_def *apple_texbuf_fetch(nir_builder *b, nir_tex_instr *tex, int ci, nir_def *at)
{
   nir_tex_instr *t = nir_instr_as_tex(nir_instr_clone(b->shader, &tex->instr));
   t->instr.pass_flags |= 1;
   nir_builder_instr_insert(b, &t->instr);
   nir_src_rewrite(&t->src[ci].src, at);
   return &t->def;
}

/*
 * apple-g4p (9.69): uniform texel-buffer fetches bounded in the shader. An out-of-range index faults on the A8 (the
 * texture unit reads index x 8 from an address we do not program: robustness.oob_access ..._read_off_256, BIF read
 * fault at VA 0x180 = 48 x 8); Rogue leaves the bound to the hardware. In range: unchanged; out of range: index 0 is
 * fetched and the result replaced by (0, 0, 0, 1) (robustness texel replacement, the formats without alpha).
 * 2026-12-20: (0, 0, 0, 0) for a format with alpha and for a null descriptor, as robustness2 requires: the view says
 * which (a second size query, APPLE_TXSALPHA): robustness2 ...rgba32f...uniform_texel_buffer...null_descriptor.
 * 2026-12-22: the view also says whether it is a 96-bit one (APPLE_TXS_RGB32): the A8 has no such texel, the state is
 * R32 with three texels an element (pvr_arch_image.c CreateBufferView) and the fetch becomes three.
 */
static bool apple_bound_texel_buffer(nir_builder *b, nir_instr *instr, UNUSED void *data)
{
   if (instr->type != nir_instr_type_tex)
      return false;
   nir_tex_instr *tex = nir_instr_as_tex(instr);
   if (tex->op != nir_texop_txf || tex->sampler_dim != GLSL_SAMPLER_DIM_BUF || (tex->instr.pass_flags & 1))
      return false;
   const int ci = nir_tex_instr_src_index(tex, nir_tex_src_coord);
   if (ci < 0)
      return false;
   tex->instr.pass_flags |= 1;
   b->cursor = nir_before_instr(instr);

   /* the buffer's element count: a size query on the same texture */
   unsigned nsrc = 0;
   for (unsigned i = 0; i < tex->num_srcs; i++)
      nsrc += tex->src[i].src_type == nir_tex_src_texture_deref || tex->src[i].src_type == nir_tex_src_texture_offset ||
              tex->src[i].src_type == nir_tex_src_texture_handle;
   nir_tex_instr *q = nir_tex_instr_create(b->shader, nsrc);
   q->op = nir_texop_txs;
   q->sampler_dim = GLSL_SAMPLER_DIM_BUF;
   q->dest_type = nir_type_int32;
   q->texture_index = tex->texture_index;
   q->sampler_index = tex->sampler_index;
   for (unsigned i = 0, k = 0; i < tex->num_srcs; i++)
      if (tex->src[i].src_type == nir_tex_src_texture_deref || tex->src[i].src_type == nir_tex_src_texture_offset ||
          tex->src[i].src_type == nir_tex_src_texture_handle) {
         q->src[k].src_type = tex->src[i].src_type;
         q->src[k++].src = nir_src_for_ssa(tex->src[i].src.ssa);
      }
   nir_def_init(&q->instr, &q->def, 1, 32);
   nir_builder_instr_insert(b, &q->instr);
   nir_tex_instr *qa = nir_instr_as_tex(nir_instr_clone(b->shader, &q->instr));
   qa->backend_flags |= APPLE_TXSALPHA;
   nir_builder_instr_insert(b, &qa->instr);
   nir_def *no_alpha = tex->def.num_components == 4 ? nir_ine_imm(b, &qa->def, 0) : NULL;
   nir_def *rgb32 = nir_ieq_imm(b, &qa->def, APPLE_TXS_RGB32);

   nir_def *idx = tex->src[ci].src.ssa;
   nir_def *inb = nir_ult(b, idx, &q->def);
   nir_def *at = nir_bcsel(b, inb, idx, nir_imm_int(b, 0));
   at = nir_bcsel(b, rgb32, nir_imul_imm(b, at, 3), at);
   const unsigned nc = tex->def.num_components, bs = tex->def.bit_size;
   nir_def *val = apple_texbuf_fetch(b, tex, ci, at);
   if (nc > 1) {
      nir_def *ch[4] = { nir_channel(b, val, 0) };
      nir_push_if(b, rgb32);
      for (unsigned c = 1; c < MIN2(nc, 3); c++)
         ch[c] = nir_channel(b, apple_texbuf_fetch(b, tex, ci, nir_iadd_imm(b, at, c)), 0);
      if (nc == 4)
         ch[3] = nir_alu_type_get_base_type(tex->dest_type) == nir_type_float ? nir_imm_floatN_t(b, 1.0, bs)
                                                                              : nir_imm_intN_t(b, 1, bs);
      nir_def *wide = nir_vec(b, ch, nc);
      nir_pop_if(b, NULL);
      val = nir_if_phi(b, wide, val);
   }
   nir_def *zero[4];
   for (unsigned c = 0; c < nc; c++)
      zero[c] = c == 3 ? (nir_alu_type_get_base_type(tex->dest_type) == nir_type_float ? nir_imm_floatN_t(b, 1.0, bs)
                                                                                      : nir_imm_intN_t(b, 1, bs))
                       : nir_imm_intN_t(b, 0, bs);
   if (no_alpha)
      zero[3] = nir_bcsel(b, no_alpha, zero[3], nir_imm_intN_t(b, 0, bs));
   nir_def *r = nir_bcsel(b, inb, val, nir_vec(b, zero, nc));
   nir_def_replace(&tex->def, r);
   return true;
}



/*
 * apple-g4p (2026-12-02): VK_KHR_zero_initialize_workgroup_memory (shared variables with a null initializer) on the
 * A8. pco keeps shared memory in coefficient registers, which Rogue's PDS kick zeroes (pdsc_compute.c zero_start /
 * zero_count, pvr_compute_update_kernel); the A8 keeps it in threadgroup memory and its kick
 * (pvr_compute_update_kernel_apple) clears nothing, so such a program read what the previous workgroup / program
 * left there. Before a8060df9d71 every dynamically indexed access went to the constant offset (one word, by chance
 * zero), which hid it: zero_initialize_workgroup_memory specialize_workgroup.3_2_8 / composites.10 failed once the
 * index was honoured (shm_keep_idx). Here the program clears it itself first, as nir_zero_initialize_shared_memory
 * does (hk, radv, nvk ...): one word per lane per round.
 * Up to one task (32 lanes, which run together): the workgroup's lanes split the words, no barrier needed. Past one
 * task with a workgroup barrier available (the default since 2026-12-18): split, then a barrier. Past one task without
 * (G4P_TGBARRIER=0: pco's barrier, refused by the A8 encoder): every task clears all the words with its own 32 lanes, so a task never reads
 * a word another task has yet to clear (a task's own later stores can still meet another task's clearing: only a
 * barrier orders tasks). The size is known only once the shared variables are laid out (pco_lower_nir, below): the
 * loop bound is a placeholder constant patched there.
 */
#define APPLE_SHM_ZERO_PLACEHOLDER 0xa8a8a8a8u

/*
 * 2026-12-26: may every task clear all the words itself, without the barrier? Only for shared memory too large to
 * leave room for the barrier's reserved words, when the program never writes it (all tasks then store and read zeros
 * only) and has no workgroup barrier of its own (it would need the words anyway).
 */
static bool apple_zero_shared_nobar(nir_shader *nir)
{
   unsigned size = 0;
   nir_foreach_variable_with_modes (var, nir, nir_var_mem_shared) {
      unsigned s, a;
      glsl_get_explicit_type_for_size_align(var->type, shared_var_info, &s, &a);
      size = align(size, a) + s;
   }
   if (size + 16 <= APPLE_SHM_BYTES)
      return false;
   nir_foreach_function_impl (impl, nir) {
      nir_foreach_block (block, impl) {
         nir_foreach_instr (instr, block) {
            if (instr->type == nir_instr_type_call)
               return false;
            if (instr->type != nir_instr_type_intrinsic)
               continue;
            nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
            if (intr->intrinsic == nir_intrinsic_barrier) {
               if (nir_intrinsic_execution_scope(intr) >= SCOPE_WORKGROUP)
                  return false;
               continue;
            }
            /* anything but a load through a shared pointer may write it */
            if (intr->intrinsic == nir_intrinsic_load_deref)
               continue;
            for (unsigned i = 0; i < nir_intrinsic_infos[intr->intrinsic].num_srcs; i++) {
               nir_deref_instr *d = nir_src_as_deref(intr->src[i]);
               if (d && nir_deref_mode_may_be(d, nir_var_mem_shared))
                  return false;
            }
         }
      }
   }
   return true;
}

static unsigned apple_zero_shared_begin(nir_shader *nir, nir_load_const_instr *bounds[3])
{
   const unsigned wg = nir->info.workgroup_size[0] * nir->info.workgroup_size[1] * nir->info.workgroup_size[2];
   const bool split = wg <= ROGUE_MAX_INSTANCES_PER_TASK || (!g4p_tgbarrier_off() && !apple_zero_shared_nobar(nir));
   const unsigned lanes = split ? wg : ROGUE_MAX_INSTANCES_PER_TASK;
   nir_function_impl *impl = nir_shader_get_entrypoint(nir);
   nir_builder b = nir_builder_at(nir_before_impl(impl));

   nir_def *li = nir_load_local_invocation_index(&b);
   if (!split)
      li = nir_iand_imm(&b, li, ROGUE_MAX_INSTANCES_PER_TASK - 1);
   /* rounds (one word per lane each) and the size: patched (the loop's break is on the round count, the size check
    * a separate if, so an unrolled loop is a row of ifs, not one nested in the other: the encoder allows 7 levels) */
   nir_def *size = nir_imm_int(&b, APPLE_SHM_ZERO_PLACEHOLDER);
   nir_def *rounds = nir_imm_int(&b, APPLE_SHM_ZERO_PLACEHOLDER);
   nir_variable *it = nir_local_variable_create(impl, glsl_uint_type(), "apple_zero_shared");
   nir_store_var(&b, it, nir_imm_int(&b, 0), 0x1);
   nir_push_loop(&b);
   {
      nir_def *k = nir_load_var(&b, it);
      nir_break_if(&b, nir_uge(&b, k, rounds));
      nir_def *off = nir_iadd(&b, nir_imul_imm(&b, li, 4), nir_imul_imm(&b, k, 4 * lanes));
      /* cs-v5: and not below the barrier's reserved words (patched with the size, apple_zero_bound[2]) */
      if (!g4p_tgbarrier_off()) {
         nir_def *resv = nir_imm_int(&b, APPLE_SHM_ZERO_PLACEHOLDER - 1); /* distinct from the other placeholders */
         bounds[2] = nir_def_as_load_const(resv);
         nir_push_if(&b, nir_iand(&b, nir_ult(&b, off, size), nir_uge(&b, off, resv)));
      } else {
         nir_push_if(&b, nir_ult(&b, off, size));
      }
      nir_store_shared(&b, nir_imm_int(&b, 0), off, .align_mul = 4, .write_mask = 0x1);
      nir_pop_if(&b, NULL);
      nir_store_var(&b, it, nir_iadd_imm(&b, k, 1), 0x1);
   }
   nir_pop_loop(&b, NULL);
   if (wg > ROGUE_MAX_INSTANCES_PER_TASK && split)
      nir_barrier(&b, SCOPE_WORKGROUP, SCOPE_WORKGROUP, NIR_MEMORY_ACQ_REL, nir_var_mem_shared);
   nir_progress(true, impl, nir_metadata_none);
   NIR_PASS(_, nir, nir_lower_vars_to_ssa);
   bounds[0] = nir_def_as_load_const(size);
   bounds[1] = nir_def_as_load_const(rounds);
   return lanes;
}

/*
 * apple-g4p (2026-12-03): a fragment colour store whose write mask has holes (x_zw: a channel that was undefined, e.g.
 * a varying component the linker dropped because a geometry shader never writes it, trimmed by the optimiser:
 * dEQP-VK.clipping.user_defined.clip_distance.vert_geom.*) gets 0 in the holes. Otherwise the outputs are
 * re-vectorised around the hole into two stores (component 0, then 2), and nir_lower_blend, which takes one store
 * per target at component 0, failed validation. Runs while the colour still has its single final store_deref.
 */
static bool apple_fill_fs_output_holes(nir_builder *b, nir_intrinsic_instr *intr, UNUSED void *cb_data)
{
   if (intr->intrinsic != nir_intrinsic_store_deref)
      return false;
   nir_variable *var = nir_intrinsic_get_var(intr, 0);
   if (!var || var->data.mode != nir_var_shader_out || var->data.location < FRAG_RESULT_DATA0)
      return false;
   const unsigned mask = nir_intrinsic_write_mask(intr);
   const unsigned top = util_last_bit(mask);
   if (!mask || mask == BITFIELD_MASK(top))
      return false; /* no hole below the highest written channel */

   b->cursor = nir_before_instr(&intr->instr);
   nir_def *val = intr->src[1].ssa;
   nir_def *zero = nir_imm_zero(b, 1, val->bit_size);
   nir_def *chans[NIR_MAX_VEC_COMPONENTS];
   for (unsigned c = 0; c < val->num_components; c++)
      chans[c] = c < top && !(mask & BITFIELD_BIT(c)) ? zero : nir_channel(b, val, c);
   nir_src_rewrite(&intr->src[1], nir_vec(b, chans, val->num_components));
   nir_intrinsic_set_write_mask(intr, BITFIELD_MASK(top));
   return true;
}

void pco_lower_nir(pco_ctx *ctx, nir_shader *nir, pco_data *data)
{
   if (ctx->apple_usc) {
      nir_shader_clear_pass_flags(nir);
      NIR_PASS(_, nir, nir_shader_instructions_pass, apple_bound_texel_buffer, nir_metadata_none, NULL);
   }


   bool internal = nir->info.internal;

   if (ctx->apple_usc && nir->info.stage == MESA_SHADER_FRAGMENT)
      NIR_PASS(_, nir, nir_shader_intrinsics_pass, apple_fill_fs_output_holes, nir_metadata_control_flow, NULL);

   /* internal (driver) shaders too: only ops the A8 has no form for are rewritten */
   if (ctx->apple_usc)
      NIR_PASS(_, nir, nir_shader_alu_pass, apple_lower_alu, nir_metadata_control_flow, NULL);

   if (nir->info.stage == MESA_SHADER_VERTEX && nir->xfb_info)
      pco_nir_link_clip_cull_vars(nir, NULL);


   NIR_PASS(_,
            nir,
            nir_opt_access,
            &(nir_opt_access_options){ .is_vulkan = true });

   NIR_PASS(_, nir, nir_opt_barrier_modes);
   NIR_PASS(_, nir, nir_opt_combine_barriers, NULL, NULL);
   nir_load_const_instr *apple_zero_bound[3] = { NULL, NULL, NULL };
   unsigned apple_zero_lanes = 0;
   if (ctx->apple_usc && !internal && nir->info.stage == MESA_SHADER_COMPUTE &&
       nir->info.zero_initialize_shared_memory)
      apple_zero_lanes = apple_zero_shared_begin(nir, apple_zero_bound);
   NIR_PASS(_, nir, pco_nir_lower_barriers, data, ctx->apple_usc && !nir->info.internal);

   NIR_PASS(_, nir, nir_lower_memory_model);

   NIR_PASS(_, nir, nir_opt_licm, NULL);

   NIR_PASS(_, nir, nir_lower_memcpy);

   if (nir->info.stage == MESA_SHADER_FRAGMENT)
      NIR_PASS(_, nir, nir_opt_vectorize_io_vars, nir_var_shader_out);

   NIR_PASS(_, nir, pco_nir_prop_access);

   bool progress = false;
   NIR_PASS(progress,
            nir,
            nir_lower_explicit_io,
            nir_var_mem_ubo | nir_var_mem_ssbo,
            nir_address_format_vec2_index_32bit_offset);

   if (progress)
      NIR_PASS(_, nir, nir_opt_idiv_const, 32);

   NIR_PASS(_,
            nir,
            nir_lower_explicit_io,
            nir_var_mem_global,
            nir_address_format_2x32bit_global);

   nir_move_options move_options = nir_move_load_global | nir_move_load_ubo |
                                   nir_move_load_ssbo | nir_move_load_input |
                                   nir_move_load_frag_coord | nir_move_alu |
                                   nir_move_comparisons | nir_move_copies;

   NIR_PASS(_, nir, nir_opt_sink, move_options);
   NIR_PASS(_, nir, nir_opt_move, move_options);

   NIR_PASS(_,
            nir,
            nir_lower_vars_to_explicit_types,
            nir_var_mem_shared,
            shared_var_info);

   NIR_PASS(_,
            nir,
            nir_lower_explicit_io,
            nir_var_mem_push_const | nir_var_mem_shared,
            nir_address_format_32bit_offset);
   if (apple_zero_lanes) { /* the clearing loop's bounds: every shared byte, in whole words (apple_zero_shared_begin) */
      assert(apple_zero_bound[0]->value[0].u32 == APPLE_SHM_ZERO_PLACEHOLDER &&
             apple_zero_bound[1]->value[0].u32 == APPLE_SHM_ZERO_PLACEHOLDER);
      nir->info.shared_size = align(nir->info.shared_size, 4);
      apple_zero_bound[0]->value[0].u32 = nir->info.shared_size;
      /*
       * cs-v5: the barrier's reserved words (pco_nir_sync.c, Apple's barrier) are the kick's to zero, not the
       * program's: a task's clearing loop may run after another task arrived on them (if the tasks share the
       * memory). Their bytes are skipped (the store goes to off, and off < reserve are left alone).
       */
      apple_zero_bound[1]->value[0].u32 = DIV_ROUND_UP(nir->info.shared_size, 4 * apple_zero_lanes);
      if (apple_zero_bound[2]) {
         assert(apple_zero_bound[2]->value[0].u32 == APPLE_SHM_ZERO_PLACEHOLDER - 1);
         apple_zero_bound[2]->value[0].u32 =
            data->cs.apple_tgbar_kick ? (data->cs.apple_tgbar_kick == 2 ? 16 : 8) : 0;
      }
   }
   if (ctx->apple_usc && !g4p_opt(NOSINKBUF))
      NIR_PASS(_, nir, apple_sink_buffer_loads);
   if (ctx->apple_usc && nir->info.stage == MESA_SHADER_VERTEX && !g4p_opt(NOLOADREMAT)) {
      bool remat = false;
      NIR_PASS(remat, nir, apple_remat_loads);
      if (remat)
         NIR_PASS(_, nir, nir_opt_dce); /* the first loads: a later CSE would take the copies back to them */
   }
   if (ctx->apple_usc)
      NIR_PASS(_, nir, nir_shader_intrinsics_pass, apple_drop_barriers, nir_metadata_control_flow, NULL);
   /*
    * apple-g4p (2026-12-06): 64-bit memory accesses (shaderInt64 / soft-fp64 doubles in buffers) as 32-bit pairs:
    * pco's buffer, global and shared accesses are 32-bit (trans_load_buffer asserted)
    */
   NIR_PASS(_,
            nir,
            nir_lower_mem_access_bit_sizes,
            &(nir_lower_mem_access_bit_sizes_options){
               .callback = apple_mem_access_size_align,
               .modes = nir_var_mem_ubo | nir_var_mem_ssbo | nir_var_mem_global | nir_var_mem_shared |
                        nir_var_mem_push_const,
               .may_lower_unaligned_stores_to_atomics = true,
            });
   /*
    * apple-g4p (2027-01-01): the 8 / 16-bit accesses' shifts and masks are 8 / 16-bit ops: in 32 bits as well
    * (trans_shift asserted; 8 / 16-bit storage experiment)
    */
   if (ctx->apple_usc)
      NIR_PASS(_, nir, nir_shader_intrinsics_pass, apple_split_global64, nir_metadata_control_flow, NULL);
   if (ctx->apple_usc)
      NIR_PASS(_, nir, nir_lower_bit_size, apple_widen_small_int_cb, NULL);
   NIR_PASS(_,
            nir,
            nir_lower_io_to_scalar,
            nir_var_mem_push_const | nir_var_mem_shared,
            NULL,
            NULL);
   if (ctx->apple_usc && nir->info.internal && nir->info.name && !strncmp(nir->info.name, "vk-meta-", 8))
      NIR_PASS(_, nir, nir_shader_intrinsics_pass, apple_lower_meta_io, nir_metadata_control_flow, NULL);

   /*
    * apple-g4p (2026-12-01): usub_sat as a compare and a select. pco's form is uadd_sat's group (a 64-bit add of
    * -b and a, its high word tested), and the encoder's select reads that group's high word as zero: the result was
    * a - b always (an SSBO's runtime array length after a header, nir_lower_explicit_io's usub_sat(size, offset):
    * 0xfffffff0 / stride for a null or short buffer; Vulkan robustness2 storage_buffer* null_descriptor
    * ssbo0_1_pad.val.length()). uadd_sat has the same lowering (apple_lower_alu), before this point.
    */
   if (ctx->apple_usc)
      NIR_PASS(_, nir, nir_shader_alu_pass, apple_lower_usub_sat, nir_metadata_control_flow, NULL);

   /* (vertex programs too: no address arithmetic, no null guard; 9.60) */
   data->common.apple_desc_mem = ctx->apple_usc && !nir->info.internal;
   data->common.apple_fs_ubo = (nir->info.stage == MESA_SHADER_FRAGMENT || nir->info.stage == MESA_SHADER_VERTEX) &&
                               ctx->apple_usc && !nir->info.internal;
   if (data->common.apple_fs_ubo) { /* constant UBO offsets visible to the robustness filter and the scan */
      NIR_PASS(_, nir, nir_opt_copy_prop);
      NIR_PASS(_, nir, nir_opt_constant_folding);
      NIR_PASS(_, nir, nir_opt_algebraic);
      NIR_PASS(_, nir, nir_opt_constant_folding);
      NIR_PASS(_, nir, nir_opt_copy_prop);
   }
   data->common.apple_has_loop = apple_cf_has_loop(&nir_shader_get_entrypoint(nir)->body);
   if (nir->info.stage == MESA_SHADER_COMPUTE && g4p_opt(DBGTEXZERO)) {
      unsigned mask = (unsigned)strtoul(g4p_opt(DBGTEXZERO), NULL, 0);
      NIR_PASS(_, nir, nir_shader_tex_pass, apple_dbg_tex_zero, nir_metadata_control_flow, &mask);
   }
   if (data->common.robust_image_access && !g4p_opt(NOROBUSTTXF))
      NIR_PASS(_, nir, nir_shader_tex_pass, apple_robust_txf, nir_metadata_control_flow, data);
   /*
    * apple-g4p (2026-12-26): storage images checked without robustness too: their accesses are plain memory loads and
    * stores here, nothing drops a texel outside the level (a store past a mip level or layer landed in the next one:
    * KHR-GLES31 shader_image_load_store.advanced-allMips / -sso-simple; GL: such a store does nothing, a load gives
    * zero). For Zink only (pvr_arch_pipeline.c): undefined for Vulkan without robustImageAccess.
    */
   data->common.apple_image_oob &= ctx->apple_usc && !nir->info.internal;
   data->common.apple_image_store_guard = ctx->apple_usc && !nir->info.internal && !g4p_opt(NOSTOREGUARD);
   /*
    * apple-g4p (2026-12-26): the null guards of images before the bounds checks, so outside them: the checks give
    * (0, 0, 0, 1) for a load past an image of unknown format, a null descriptor (size 0, so always past it) must read
    * (0, 0, 0, 0) (robustness2 ...storage_image / storage_texel_buffer.no_fmt_qual.null_descriptor.*). One guard around the
    * size query and the access too, not one each. Not for vk_meta's shaders (below).
    */
   const bool apple_null_images = ctx->apple_usc && data->common.null_descriptor && !nir->info.internal &&
                                  (data->common.robust_image_access || data->common.apple_image_oob);
   if (apple_null_images)
      NIR_PASS(_, nir, pco_nir_lower_null_descriptors, pco_nir_lower_null_descriptor_image);
   /* before nir_lower_robust_access, which then moves the offset of an access out of range to 0 (always safe) */
   if (data->common.robust_buffer_access && data->common.robust_buffer_access2 && !g4p_opt(NOROBUST2ZERO))
      NIR_PASS(_, nir, nir_shader_intrinsics_pass, apple_robust2_zero_loads, nir_metadata_control_flow, &data->common);
   if (data->common.robust_buffer_access || data->common.robust_image_access || data->common.apple_image_oob ||
       data->common.apple_image_store_guard) {
      NIR_PASS(_,
               nir,
               nir_lower_robust_access,
               robustness_filter,
               &data->common);
      if (ctx->apple_usc && !g4p_opt(NOFMTLESSALPHA))
         NIR_PASS(_, nir, nir_shader_instructions_pass, apple_fmtless_oob_alpha, nir_metadata_control_flow, NULL);
   }

   if (nir->info.stage == MESA_SHADER_COMPUTE &&
       (PCO_DEBUG(GLOBAL_SHMEM) ||
        should_spill_shmem(ctx, nir->info.shared_size))) {
      unsigned usc_slots = PVR_GET_FEATURE_VALUE(ctx->dev_info, usc_slots, 0U);
      NIR_PASS(_, nir, pco_nir_lower_shared_io_to_global, usc_slots);
      data->cs.global_shmem = true;
   }

   /*
    * apple-g4p (2026-12-03): not for vk_meta's transfer shaders (rogue/pvr_g4p_meta.c): their descriptors are the
    * driver's own views, never null, and the guard's if made them too big for the A8 fragment encoder's control-flow
    * scratch (refused under Zink, which enables nullDescriptor: blits / copies drawn as nothing).
    * G4P_GPUXFER_NULLGUARD=1 (debugging the variant probe): guarded as before
    */
   const bool apple_meta = ctx->apple_usc && nir->info.internal && nir->info.name &&
                           !strncmp(nir->info.name, "vk-meta-", 8) && !g4p_opt(GPUXFER_NULLGUARD);
   if (data->common.null_descriptor && !apple_meta) {
      /*
       * apple-g4p (9.60): the guards (an if around every access, with copies) cost registers the A8 does not have
       * (32): none for textures (TODO: a dummy texture state for null image descriptors; Zink requires
       * nullDescriptor) nor for the fragment shader's uniform buffers (PDS-loaded from a valid address when null)
       */
      unsigned nd_opts = pco_nir_lower_null_descriptor_all;
      if (apple_null_images) /* guarded before the bounds checks */
         nd_opts &= ~pco_nir_lower_null_descriptor_image;
      if (ctx->apple_usc && !nir->info.internal && !data->common.apple_null_tex_guard) {
         nd_opts &= ~pco_nir_lower_null_descriptor_texture;
         if (nir->info.stage == MESA_SHADER_FRAGMENT || nir->info.stage == MESA_SHADER_VERTEX)
            nd_opts &= ~pco_nir_lower_null_descriptor_ubo;
      }
      NIR_PASS(_,
               nir,
               pco_nir_lower_null_descriptors,
               (pco_nir_lower_null_descriptor_options)nd_opts);
   }

   /*
    * every stage (2026-11-28: vertex / compute descriptor arrays at a dynamic index were refused too, imadd32 to idx0:
    * GLES3.1 opaque_type_indexing.sampler.{uniform,dynamically_uniform}.{vertex,compute})
    */
   if (ctx->apple_usc) {
      NIR_PASS(_, nir, nir_shader_intrinsics_pass, apple_lower_dyn_desc, nir_metadata_control_flow, NULL);
      /* image / texture ops on descriptor arrays at a dynamic index: an if-ladder over the elements */
      NIR_PASS(_, nir, nir_shader_instructions_pass, apple_lower_dyn_deref, nir_metadata_none, NULL);
      /* a texture and a sampler both at dynamic indices: the second pass ladders the sampler in each clone */
      NIR_PASS(_, nir, nir_shader_instructions_pass, apple_lower_dyn_deref, nir_metadata_none, NULL);
   }
   /* 2026-12-16: before the input attachments are lowered (the per-sample decision below) */
   const bool apple_ms_ia = ctx->apple_usc && nir->info.stage == MESA_SHADER_FRAGMENT && apple_reads_subpass_ms(nir);
   NIR_PASS(_, nir, pco_nir_lower_vk, data);
   NIR_PASS(_, nir, pco_nir_lower_io, data);

   NIR_PASS(_, nir, nir_opt_constant_folding);

   NIR_PASS(_,
            nir,
            nir_lower_io,
            nir_var_shader_in | nir_var_shader_out,
            glsl_type_size,
            nir_lower_io_lower_64bit_to_32 |
               nir_lower_io_use_interpolated_input_intrinsics);
   /* apple-g4p (2026-12-06): 16-bit varyings (storageInputOutput16) as 32-bit ones */
   NIR_PASS(_, nir, nir_shader_intrinsics_pass, apple_widen_io16, nir_metadata_control_flow, NULL);

   /*
    * apple-g4p (9.69): software transform feedback, while the outputs are intrinsics (they become variables again
    * below): the xfb info onto them (it also sets info.xfb_stride), then the stores and their system values
    * (apple_lower_xfb_sysvals). Every draw of such a pipeline stores (the driver points inactive draws at scratch
    * memory).
    */
   if (ctx->apple_usc && nir->info.stage == MESA_SHADER_VERTEX && nir->xfb_info && !internal) {
      const nir_lower_xfb_to_stores_options xo = { .address_format = nir_address_format_64bit_global,
                                                   .keep_outputs = true };
      /* fold constant io offsets into the base first (gl_ClipDistance[i]: nir_io_add_intrinsic_xfb_info wants offset 0) */
      NIR_PASS(_, nir, nir_opt_constant_folding);
      NIR_PASS(_, nir, nir_io_add_intrinsic_xfb_info);
      NIR_PASS(_, nir, nir_lower_xfb_to_stores, &xo);
      NIR_PASS(_, nir, nir_shader_intrinsics_pass, apple_lower_xfb_sysvals, nir_metadata_none, data);
      NIR_PASS(_, nir, nir_lower_vars_to_ssa); /* the fan loop's counter */
      NIR_PASS(_, nir, nir_opt_constant_folding);
      NIR_PASS(_, nir, nir_opt_dead_cf);
      if (g4p_opt(XFBDBG))
         nir_print_shader(nir, stderr);
   }

   nir_variable_mode vec_modes = nir->info.stage == MESA_SHADER_FRAGMENT
                                    ? nir_var_shader_out
                                    : nir_var_shader_in;
   NIR_PASS(_, nir, nir_lower_io_to_scalar, vec_modes, NULL, NULL);
   NIR_PASS(_, nir, nir_opt_copy_prop);
   NIR_PASS(_, nir, nir_opt_dce);
   NIR_PASS(_, nir, nir_opt_cse);
   NIR_PASS(_, nir, nir_opt_vectorize_io, vec_modes, false);

   NIR_PASS(_, nir, nir_opt_dce);
   NIR_PASS(_, nir, nir_opt_constant_folding);

   if (nir->info.stage == MESA_SHADER_FRAGMENT && !internal)
      NIR_PASS(_, nir, nir_lower_helper_writes, true);

   /* Internal shaders will be using invalid32 types at this stage. */
   if (!internal)
      NIR_PASS(_, nir, nir_unlower_io_to_vars, true);

   /*
    * apple-g4p (2026-12-27): VK_EXT_depth_clip_control: z = (z + w) / 2 on the way to the rasteriser only. After the
    * transform feedback stores (above, and poly's in its rasterisation vertex program), which take z as written: Zink
    * did this itself in the captured stage without the extension (KHR tessellation max_in_out_attributes).
    */
   if (nir->info.stage == MESA_SHADER_VERTEX && !internal && data->vs.apple_neg_one_to_one)
      NIR_PASS(_, nir, nir_shader_intrinsics_pass, apple_lower_clip_halfz, nir_metadata_control_flow, NULL);

   if (nir->info.stage == MESA_SHADER_VERTEX && !internal)
      pco_nir_lower_clip_cull_vars(nir);

   if (ctx->apple_usc) {
      /*
       * 2026-12-01: the clamp-to-border emulation for at most two gathers a shader: textureGatherOffsets (four
       * gathers) of 2D arrays ran out of scratch registers with it (GLES3.1 texture.gather.offsets.*.2d_array.rgba8,
       * refused)
       * 2026-12-27: up to 16 (KHR gpu_shader5.texture_gather_offset_color_clamp_to_*: six); past two they count as
       * emulations, so a program refused with them is compiled again without (pvr_arch_pipeline.c,
       * pco_apple_extras_off).
       */
      /*
       * 2026-12-10: textureGatherOffsets (explicit tg4 offsets, Vulkan ConstOffsets) split into four gathers first, so
       * the emulation below takes them; split after it (nir_lower_tex below) they reached the A8 as plain gathers and
       * read nothing (Vulkan glsl.texture_gather offsets.*: all black).
       */
      NIR_PASS(_, nir, nir_lower_tex, &(nir_lower_tex_options){ .lower_tg4_offsets = true });
      const unsigned gathers = apple_count_tg4_2d(nir);
      bool border_emul = gathers <= 2 ||
                         (gathers <= 16 && !(pco_apple_extras_off & PCO_APPLE_EXTRA_GATHER_BORDER));
      if (border_emul && gathers > 2) {
         pco_apple_border_emitted++;
         pco_apple_extras_used |= PCO_APPLE_EXTRA_GATHER_BORDER;
      }
      const bool several = gathers > 1;
      NIR_PASS(_, nir, nir_shader_instructions_pass, apple_lower_tg4, nir_metadata_control_flow, &border_emul);
      /*
       * 2026-12-26: the gathers of several channels at one place sample the same four texels: merged here, before each
       * sample gets its format fix-ups (KHR-GLES31 gpu_shader5.texture_gather_offset_color_*: 32 samples, refused for
       * registers).
       */
      if (several) {
         NIR_PASS(_, nir, nir_opt_copy_prop);
         NIR_PASS(_, nir, nir_opt_constant_folding);
         NIR_PASS(_, nir, nir_opt_cse);
         NIR_PASS(_, nir, nir_opt_dce);
      }
   }
   if (ctx->apple_usc) {
      bool cube = false;
      NIR_PASS(cube, nir, nir_shader_instructions_pass, apple_lower_tg4_cube, nir_metadata_control_flow, NULL);
      /* the gathers of several channels at one place: the same four samples, as above */
      if (cube) {
         NIR_PASS(_, nir, nir_opt_copy_prop);
         NIR_PASS(_, nir, nir_opt_constant_folding);
         NIR_PASS(_, nir, nir_opt_cse);
         NIR_PASS(_, nir, nir_opt_dce);
      }
   }
   /*
    * apple-g4p (9.69): projective samples divided up front, for every dimension: the A8's 3D / cube / 1D rewrites
    * below do not carry a projector (GLES3 textureProj* of 3D textures: smp refused, 20 shaders in the sample)
    */
   if (ctx->apple_usc)
      NIR_PASS(_, nir, nir_lower_tex, &(nir_lower_tex_options){ .lower_txp = ~0u });
   if (ctx->apple_usc && nir->info.stage == MESA_SHADER_COMPUTE)
      NIR_PASS(_, nir, nir_shader_instructions_pass, apple_split_native_cs, nir_metadata_none, NULL);
   if (ctx->apple_usc)
      NIR_PASS(_, nir, nir_shader_instructions_pass, apple_lower_tex_cube, nir_metadata_control_flow, NULL);
   if (ctx->apple_usc) /* 3D gradients to a level first: the 3D rewrite takes levels */
      NIR_PASS(_, nir, nir_shader_instructions_pass, apple_lower_txd_array, nir_metadata_control_flow, NULL);
   if (ctx->apple_usc)
      NIR_PASS(_, nir, nir_shader_instructions_pass, apple_lower_tex_3d, nir_metadata_control_flow, NULL);
   if (ctx->apple_usc)
      NIR_PASS(_, nir, nir_shader_instructions_pass, apple_lower_tex_1d, nir_metadata_control_flow, NULL);
   if (ctx->apple_usc)
      NIR_PASS(_, nir, nir_shader_instructions_pass, apple_lower_txd_array, nir_metadata_control_flow, NULL);
   if (ctx->apple_usc)
      NIR_PASS(_, nir, nir_shader_instructions_pass, apple_lower_tex_offset, nir_metadata_control_flow, NULL);
   if (ctx->apple_usc)
      NIR_PASS(_, nir, nir_shader_instructions_pass, apple_lower_txf, nir_metadata_control_flow, NULL);
   NIR_PASS(_, nir, pco_nir_lower_images, data, ctx);
   NIR_PASS(_, nir, pco_nir_lower_atomics, data, ctx->apple_usc);
   NIR_PASS(_,
            nir,
            nir_lower_tex,
            &(nir_lower_tex_options){
               .lower_txd_cb = apple_lower_txd_cube_cb,
               .lower_tg4_offsets = true,
            });
   NIR_PASS(_, nir, pco_nir_lower_tex, data, ctx);
   if (ctx->apple_usc) {
      NIR_PASS(_, nir, nir_shader_intrinsics_pass, apple_lower_dyn_smp, nir_metadata_none, data);
      NIR_PASS(_, nir, nir_shader_intrinsics_pass, apple_lower_dyn_state_load, nir_metadata_control_flow, data);
   }

   if (nir->info.stage == MESA_SHADER_FRAGMENT) {
      data->fs.apple = ctx->apple_usc;
      if (!internal && !ctx->apple_usc)
         NIR_PASS(_, nir, pco_nir_lower_alpha_to_coverage);
      if (!internal && ctx->apple_usc && data->fs.uses.alpha_to_coverage)
         NIR_PASS(_, nir, apple_lower_alpha_to_coverage);
      if (!internal && ctx->apple_usc && data->fs.uses.apple_alpha_to_one)
         NIR_PASS(_, nir, nir_shader_intrinsics_pass, apple_lower_alpha_to_one, nir_metadata_control_flow, NULL);

      NIR_PASS(_, nir, nir_lower_blend, &data->fs.blend_opts);
      if (ctx->apple_usc && !internal)
         NIR_PASS(_, nir, apple_keep_masked_targets, &data->fs.blend_opts);

      nir_opt_peephole_select_options peep_opts = {
         .limit = 0,
         .discard_ok = true,
      };
      NIR_PASS(_, nir, nir_opt_peephole_select, &peep_opts);
      /*
       * 2026-12-01 (experiment, G4P_PERSAMPLE=1): a program that needs per-sample shading (sample ID / position /
       * sample-qualified or at-sample inputs, min sample shading, a written gl_SampleMask) keeps its sample ID (read
       * from the hardware, pco_apple.c) and runs at the FULL rate (pvr_arch_cmd_buffer.c); gl_SampleMask is then
       * Rogue's per-sample discard and gl_SampleMaskIn this sample's bit
       */
      /*
       * 2026-12-16: on by default for programs that read a multisampled input attachment (subpassLoad of the running
       * sample: renderpass formats.*.input.*.store.self_dep_*_ms read sample 0 for every sample); the global switch
       * lost 7 GLES3.1 cases on 12-02.
       */
      /*
       * 2026-12-18: on by default for every such program (G4P_NOPERSAMPLE=1: only the input-attachment ones): with
       * single-sampled draws at the pixel centre (apple_sample_pos_4x) the GLES3.1 multisample list (558, 353
       * supported) went 293 -> 322 with nothing lost; the 12-02 losses were the single-sampled positions.
       */
      /* 2026-12-19: also an internal program that asks for it (pvr_usc.c: a multisampled render-pass load) */
      const bool apple_persample = (ctx->apple_usc && internal && data->fs.uses.apple_persample) ||
                                   (ctx->apple_usc && !internal &&
                                    (!g4p_opt(NOPERSAMPLE) || apple_ms_ia) &&
                                    (nir->info.fs.uses_sample_shading ||
                                     nir_find_variable_with_location(nir, nir_var_shader_out, FRAG_RESULT_SAMPLE_MASK) ||
                                     apple_ms_ia));
      if (apple_persample)
         data->fs.uses.sample_shading = true;
      /* the fragment meta word's sample-shading bit tells interpolateAtSample a multisampled draw (apple_sample_pos_4x) */
      if (ctx->apple_usc && !internal && apple_reads_at_sample(nir))
         data->fs.uses.sample_shading = true;
      data->fs.uses.apple_persample = apple_persample;
      if (ctx->apple_usc) /* single-sampled: sample / centroid at the centre */
         NIR_PASS(_, nir, nir_shader_intrinsics_pass, apple_lower_sample_sysvals, nir_metadata_control_flow,
                  apple_persample ? (void *)data : NULL);
      NIR_PASS(_, nir, pco_nir_lower_interpolation, &data->fs);
      if (!internal && (!ctx->apple_usc || apple_persample))
         NIR_PASS(_, nir, pco_nir_lower_sample_mask_out);
      NIR_PASS(_, nir, pco_nir_pfo, &data->fs);
      NIR_PASS(_, nir, nir_lower_is_helper_invocation);
      /*
       * 2026-12-01: the helper-invocation lowering just above builds (1 << sample ID) & input mask, a sample ID read
       * after the fold (GLES3.1 min_sample_shading.*_discard: "logical (53) not encodable", pipeline skipped):
       * folded again.
       */
      if (ctx->apple_usc && !apple_persample)
         NIR_PASS(_, nir, nir_shader_intrinsics_pass, apple_lower_sample_sysvals, nir_metadata_control_flow, NULL);
      if (apple_persample)
         NIR_PASS(_, nir, nir_shader_intrinsics_pass, apple_lower_sample_mask_in_persample, nir_metadata_control_flow,
                  NULL);
      NIR_PASS(_, nir, pco_nir_lower_fs_intrinsics, ctx->apple_usc);
   } else if (nir->info.stage == MESA_SHADER_VERTEX) {
      /* If needed, duplicate the point size for xfb prior to it being clamped.
       */
      NIR_PASS(_, nir, pco_nir_point_size_xfb);

      NIR_PASS(_,
               nir,
               nir_lower_point_size,
               PVR_POINT_SIZE_RANGE_MIN,
               PVR_POINT_SIZE_RANGE_MAX);

      if (!internal)
         NIR_PASS(_, nir, pco_nir_point_size);

      data->vs.apple = ctx->apple_usc;
      NIR_PASS(_, nir, pco_nir_pvi, &data->vs);
      NIR_PASS(_, nir, pco_nir_lower_vs_intrinsics);
   }

   if (!nir->info.internal && PCO_DEBUG(PREAMBLE)) {
      NIR_PASS(_, nir, nir_opt_reassociate, nir_reassociate_scalar_math |
                                            nir_reassociate_cse_heuristic);

      NIR_PASS(_, nir, pco_nir_opt_preamble, data);
      NIR_PASS(_, nir, pco_nir_lower_preamble_to_scalar);
   }

   if (data->common.uses.usclib) {
      assert(ctx->usclib);

      nir_link_shader_functions(nir, ctx->usclib);
      NIR_PASS(_, nir, nir_inline_functions);
      nir_remove_non_entrypoints_or_preamble(nir);
      NIR_PASS(_, nir, nir_opt_deref);
      NIR_PASS(_, nir, nir_lower_vars_to_ssa);
      NIR_PASS(_, nir, nir_remove_dead_derefs);
      NIR_PASS(_,
               nir,
               nir_remove_dead_variables,
               nir_var_function_temp | nir_var_shader_temp,
               NULL);
      NIR_PASS(_,
               nir,
               nir_lower_vars_to_explicit_types,
               nir_var_shader_temp | nir_var_function_temp,
               glsl_get_cl_type_size_align);

      NIR_PASS(_, nir, nir_opt_idiv_const, 32);
      NIR_PASS(_,
               nir,
               nir_lower_idiv,
               &(nir_lower_idiv_options){
                  .allow_fp16 = false,
               });
   }

   NIR_PASS(_,
            nir,
            nir_lower_io_to_scalar,
            nir_var_shader_in | nir_var_shader_out,
            NULL,
            NULL);

   NIR_PASS(_, nir, nir_lower_vars_to_ssa);
   NIR_PASS(_, nir, nir_opt_copy_prop_vars);
   NIR_PASS(_, nir, nir_opt_dead_write_vars);
   NIR_PASS(_, nir, nir_opt_combine_stores, nir_var_all);

   pco_nir_opt(ctx, nir, data, true);

   NIR_PASS(_, nir, nir_opt_vectorize_io, nir_var_shader_in, false);

   /* Special case for frag coords:
    * - x,y come from (non-consecutive) special regs - always scalar.
    * - z,w are iterated and driver will make sure they're consecutive.
    *   - TODO: keep scalar for now, but add pass to vectorize.
    */
   if (nir->info.stage == MESA_SHADER_FRAGMENT) {
      NIR_PASS(_,
               nir,
               nir_lower_io_to_scalar,
               nir_var_shader_in,
               frag_in_scalar_filter,
               nir);
   }

   pco_nir_opt(ctx, nir, data, true);

   if (ctx->apple_usc && nir->info.stage == MESA_SHADER_FRAGMENT)
      NIR_PASS(_, nir, apple_hoist_fs_outputs);

   if (pco_should_print_nir(nir)) {
      puts("after pco_lower_nir:");
      nir_print_shader(nir, stdout);
   }
}

/* unpack_64_2x32_split_x / _y (pack_64_2x32_split(lo, hi)) -> lo / hi (pco_postprocess_nir) */
static bool apple_fold_unpack_pack(nir_builder *b, nir_alu_instr *alu, UNUSED void *data)
{
   if (alu->op != nir_op_unpack_64_2x32_split_x && alu->op != nir_op_unpack_64_2x32_split_y)
      return false;
   nir_def *src = alu->src[0].src.ssa;
   if (nir_def_instr_type(src) != nir_instr_type_alu)
      return false;
   nir_alu_instr *pk = nir_instr_as_alu(nir_def_instr(src));
   if (pk->op != nir_op_pack_64_2x32_split)
      return false;
   const unsigned i = alu->op == nir_op_unpack_64_2x32_split_x ? 0 : 1;
   b->cursor = nir_before_instr(&alu->instr);
   nir_def_replace(&alu->def, nir_mov_alu(b, pk->src[i], 1));
   return true;
}

static bool
lower_phi_with_undefs(nir_builder *b, nir_phi_instr *phi, UNUSED void *cb_data)
{
   bool progress = false;
   nir_foreach_phi_src (phi_src, phi) {
      if (nir_src_is_undef(phi_src->src)) {
         b->cursor = nir_after_block(phi_src->pred);
         nir_src_rewrite(&phi_src->src,
                         nir_imm_intN_t(b, 0, phi_src->src.ssa->bit_size));
         progress = true;
      }
   }

   return progress;
}

static bool
remat_load_const(nir_builder *b, nir_instr *instr, UNUSED void *cb_data)
{
   if (instr->type != nir_instr_type_load_const)
      return false;

   nir_load_const_instr *nconst = nir_instr_as_load_const(instr);

   if (list_is_singular(&nconst->def.uses))
      return false;

   nir_foreach_use_safe (src, &nconst->def) {
      nir_instr *use_instr = nir_src_use_instr(src);
      b->cursor = nir_before_instr(use_instr);

      nir_def *remat_const = nir_build_imm(b,
                                           nconst->def.num_components,
                                           nconst->def.bit_size,
                                           nconst->value);

      nir_src_rewrite(src, remat_const);
   }

   nir_instr_remove(instr);

   return true;
}
/**
 * \brief Runs post-processing passes on a NIR shader.
 *
 * \param[in] ctx PCO compiler context.
 * \param[in,out] nir NIR shader.
 * \param[in,out] data Shader data.
 */
/*
 * apple-g4p (9.69): unpack_pco (vertex attribute formats, pco_nir_pvfio) has no A8 form for packed 8 / 16-bit
 * fields: one-dword formats with equal channels are unpacked with shifts, masks, conversions and scales
 */
static bool apple_lower_unpack(nir_builder *b, nir_intrinsic_instr *intr, UNUSED void *data)
{
   if (intr->intrinsic != nir_intrinsic_unpack_pco)
      return false;
   const struct util_format_description *d = util_format_description(nir_intrinsic_format(intr));
   if (g4p_opt(WSIDBG))
      mesa_loge("pco/apple: unpack_pco %s, %u components", d->short_name, intr->def.num_components);
   const int c0 = util_format_get_first_non_void_channel(d->format);
   if (c0 < 0 || d->block.bits > 32 || d->nr_channels < 1 || d->nr_channels > 4)
      return false;
   const unsigned bits = d->channel[c0].size;
   if (bits != 8 && bits != 16)
      return false;
   for (unsigned i = 0; i < d->nr_channels; i++)
      if (d->channel[i].size != bits || d->channel[i].type != d->channel[c0].type ||
          d->channel[i].normalized != d->channel[c0].normalized)
         return false;
   const bool sgn = d->channel[c0].type == UTIL_FORMAT_TYPE_SIGNED, norm = d->channel[c0].normalized;
   if (!sgn && d->channel[c0].type != UTIL_FORMAT_TYPE_UNSIGNED)
      return false;
   b->cursor = nir_before_instr(&intr->instr);
   nir_def *w = nir_channel(b, intr->src[0].ssa, 0), *c[4];
   const unsigned n = intr->def.num_components;
   for (unsigned i = 0; i < n; i++) {
      if (i >= d->nr_channels) {
         c[i] = nir_imm_int(b, 0);
         continue;
      }
      nir_def *v = sgn ? nir_ishr_imm(b, nir_ishl_imm(b, w, 32 - bits * (i + 1)), 32 - bits)
                       : nir_iand_imm(b, nir_ushr_imm(b, w, bits * i), (1u << bits) - 1);
      if (norm) {
         const float maxv = sgn ? (float)((1u << (bits - 1)) - 1) : (float)((1u << bits) - 1);
         v = nir_fmul_imm(b, sgn ? nir_i2f32(b, v) : nir_u2f32(b, v), 1.0 / maxv);
         if (sgn)
            v = nir_fmax(b, v, nir_imm_float(b, -1.0f));
      }
      c[i] = v;
   }
   nir_def_replace(&intr->def, nir_vec(b, c, n));
   return true;
}

/*
 * apple-g4p (2026-12-22): `x + constant` recomputed next to each use in another block (not into a deeper loop).
 * CSE merges the addresses of a program's first and last accesses (GLES3.1 inter_invocation *_alias_overwrite:
 * 8 element addresses kept across two barriers, 24 registers); a workgroup with Apple's barrier has 32 registers per
 * instance at 4 tasks, so such programs lost the barrier. One add per use instead of a register each.
 */
static nir_loop *apple_block_loop(nir_block *block)
{
   for (nir_cf_node *n = block->cf_node.parent; n; n = n->parent)
      if (n->type == nir_cf_node_loop)
         return nir_cf_node_as_loop(n);
   return NULL;
}

static bool apple_remat_iadd_src(nir_builder *b, nir_instr *use, nir_src *src)
{
   nir_instr *def = nir_def_instr(src->ssa);
   if (def->type != nir_instr_type_alu || def->block == use->block ||
       apple_block_loop(def->block) != apple_block_loop(use->block))
      return false;
   nir_alu_instr *add = nir_instr_as_alu(def);
   if (add->op != nir_op_iadd || add->def.num_components != 1 ||
       (!nir_src_is_const(add->src[0].src) && !nir_src_is_const(add->src[1].src)))
      return false;
   b->cursor = nir_before_instr(use);
   nir_def *n = nir_iadd(b, nir_ssa_for_alu_src(b, add, 0), nir_ssa_for_alu_src(b, add, 1));
   nir_src_rewrite(src, n);
   return true;
}

struct apple_remat_state {
   nir_builder *b;
   nir_instr *use;
   bool progress;
};

static bool apple_remat_iadd_src_cb(nir_src *src, void *data)
{
   struct apple_remat_state *st = data;
   st->progress |= apple_remat_iadd_src(st->b, st->use, src);
   return true;
}

static bool apple_remat_iadd_instr(nir_builder *b, nir_instr *instr, void *data)
{
   if (instr->type == nir_instr_type_phi)
      return false;
   struct apple_remat_state st = { b, instr, false };
   nir_foreach_src(instr, apple_remat_iadd_src_cb, &st);
   return st.progress;
}

/*
 * apple-g4p (2027-01-01): a 2x32-bit global address is the previous one plus a constant (nir_lower_explicit_io's
 * 2x32bit_global deref chain: lo = P.x + c, hi = P.y + b2i32(lo < P.x)). The algebraic passes fold the low words to
 * root + constant, but the high word still chains carry by carry through every earlier address, and CSE shares the
 * addresses between a load and the store to the same place: in ssbo.phys row-major layouts 288 of them (576
 * registers) stayed live from the loads at the top to the stores at the end (register allocation spilled 1132 values,
 * ~20 s a pipeline on the shim). Right before each access, when the high word is the root's plus carries only and the
 * low word the root's plus a constant, the address is rebuilt as root + constant with one carry (exact below 4 GiB):
 * only the root stays live. Runs after the last CSE. G4P_NOADDRREMAT=1: off.
 */
static bool apple_addr_remat_intr(const nir_instr *instr)
{
   if (instr->type != nir_instr_type_intrinsic)
      return false;
   switch (nir_instr_as_intrinsic(instr)->intrinsic) {
   case nir_intrinsic_load_global_2x32:
   case nir_intrinsic_store_global_2x32:
      return true;
   default:
      return false;
   }
}

static nir_src *apple_addr_remat_src(nir_intrinsic_instr *intr)
{
   return intr->intrinsic == nir_intrinsic_store_global_2x32 ? &intr->src[1] : &intr->src[0];
}

static bool apple_scalar_eq(nir_scalar a, nir_scalar b)
{
   return a.def == b.def && a.comp == b.comp;
}

/* *hi = Y + b2i32(ult(..)), a carry into the high word (a 64-bit add's): one link down, to Y */
static bool apple_addr_step(nir_scalar *hi)
{
   if (!nir_scalar_is_alu(*hi) || nir_scalar_alu_op(*hi) != nir_op_iadd)
      return false;
   for (unsigned k = 0; k < 2; k++) {
      nir_scalar bs = nir_scalar_chase_movs(nir_scalar_chase_alu_src(*hi, 1 - k));
      if (!nir_scalar_is_alu(bs) || nir_scalar_alu_op(bs) != nir_op_b2i32)
         continue;
      nir_scalar cmp = nir_scalar_chase_movs(nir_scalar_chase_alu_src(bs, 0));
      if (!nir_scalar_is_alu(cmp) || nir_scalar_alu_op(cmp) != nir_op_ult)
         continue;
      *hi = nir_scalar_chase_movs(nir_scalar_chase_alu_src(*hi, k));
      return true;
   }
   return false;
}

/* @lo = root + constant: root's low word and the constant */
static bool apple_addr_lo_off(nir_scalar lo, nir_scalar *root, uint32_t *c)
{
   if (!nir_scalar_is_alu(lo) || nir_scalar_alu_op(lo) != nir_op_iadd)
      return false;
   for (unsigned k = 0; k < 2; k++) {
      nir_scalar cs = nir_scalar_chase_movs(nir_scalar_chase_alu_src(lo, k));
      if (nir_scalar_is_const(cs)) {
         *c = nir_scalar_as_uint(cs);
         *root = nir_scalar_chase_movs(nir_scalar_chase_alu_src(lo, 1 - k));
         return true;
      }
   }
   return false;
}

/* @lo, @hi: the two words of one 64-bit value (one vector's x / y, or push-constant dwords o / o + 4) */
static bool apple_addr_pair(nir_scalar lo, nir_scalar hi)
{
   if (lo.def == hi.def)
      return lo.comp == 0 && hi.comp == 1;
   nir_instr *li = nir_def_instr(lo.def), *hi_i = nir_def_instr(hi.def);
   if (li->type != nir_instr_type_intrinsic || hi_i->type != nir_instr_type_intrinsic)
      return false;
   nir_intrinsic_instr *l = nir_instr_as_intrinsic(li), *h = nir_instr_as_intrinsic(hi_i);
   return l->intrinsic == nir_intrinsic_load_push_constant && h->intrinsic == nir_intrinsic_load_push_constant &&
          lo.def->num_components == 1 && hi.def->num_components == 1 &&
          nir_intrinsic_base(l) == nir_intrinsic_base(h) && nir_src_is_const(l->src[0]) &&
          nir_src_is_const(h->src[0]) &&
          /* the offset is in dwords once pco has lowered it, in bytes before: the alignment says which */
          (nir_src_as_uint(h->src[0]) == nir_src_as_uint(l->src[0]) + 1 ||
           nir_src_as_uint(h->src[0]) == nir_src_as_uint(l->src[0]) + 4) &&
          nir_intrinsic_align_mul(l) == nir_intrinsic_align_mul(h) && nir_intrinsic_align_mul(l) >= 8 &&
          nir_intrinsic_align_offset(h) == (nir_intrinsic_align_offset(l) + 4) % nir_intrinsic_align_mul(l);
}

static bool apple_addr_remat(nir_shader *nir)
{
   bool progress = false;
   nir_foreach_function_impl (impl, nir) {
      bool impl_progress = false;
      nir_builder b = nir_builder_create(impl);
      nir_foreach_block (block, impl) {
         nir_foreach_instr_safe (instr, block) {
            if (!apple_addr_remat_intr(instr))
               continue;
            nir_src *src = apple_addr_remat_src(nir_instr_as_intrinsic(instr));
            const nir_scalar lo0 = nir_scalar_chase_movs(nir_get_scalar(src->ssa, 0));
            nir_scalar rhi = nir_scalar_chase_movs(nir_get_scalar(src->ssa, 1)), rlo;
            unsigned depth = 0;
            while (depth < 4096 && apple_addr_step(&rhi))
               depth++;
            /*
             * the low word is the root's plus a constant and the high word the root's plus carries only: the address
             * is root + that constant (exact for offsets below 4 GiB)
             */
            uint32_t c;
            if (depth < 2 || !apple_addr_lo_off(lo0, &rlo, &c) || !apple_addr_pair(rlo, rhi))
               continue;
            b.cursor = nir_before_instr(instr);
            nir_def *r0 = nir_mov_scalar(&b, rlo);
            nir_def *lo = nir_iadd_imm(&b, r0, c);
            nir_def *hi = nir_iadd(&b, nir_mov_scalar(&b, rhi), nir_b2i32(&b, nir_ult(&b, lo, r0)));
            nir_src_rewrite(src, nir_vec2(&b, lo, hi));
            impl_progress = true;
         }
      }
      nir_progress(impl_progress, impl, nir_metadata_control_flow);
      progress |= impl_progress;
   }
   return progress;
}


void pco_postprocess_nir(pco_ctx *ctx, nir_shader *nir, pco_data *data)
{
   bool internal = nir->info.internal;

   nir_move_options move_options = nir_move_const_undef | nir_move_copies |
                                   nir_move_comparisons | nir_move_alu;
   NIR_PASS(_, nir, nir_opt_sink, move_options);
   NIR_PASS(_, nir, nir_opt_move, move_options);

   bool progress;
   do {
      progress = false;

      NIR_PASS(_, nir, nir_opt_algebraic_late);
      NIR_PASS(_, nir, pco_nir_lower_algebraic_late);
      NIR_PASS(_, nir, nir_opt_constant_folding);
      NIR_PASS(_, nir, nir_lower_load_const_to_scalar);
      NIR_PASS(_, nir, nir_lower_all_phis_to_scalar);
   /* apple-g4p (2026-12-21): counted compute loops exit on an equality (Apple's `1181 .. a1bd`) */
   if (ctx->apple_usc && nir->info.stage == MESA_SHADER_COMPUTE) {
      bool eqb = false;
      NIR_PASS(eqb, nir, apple_eqbrk);
      if (eqb)
         NIR_PASS(_, nir, nir_opt_dce);
   }
      NIR_PASS(_, nir, nir_opt_copy_prop);
      NIR_PASS(_, nir, nir_opt_dce);
      NIR_PASS(_, nir, nir_opt_cse);
   } while (progress);

   NIR_PASS(_, nir, nir_opt_uadd_carry, 32);

   if (ctx->apple_usc)
      NIR_PASS(_, nir, nir_shader_intrinsics_pass, apple_lower_unpack, nir_metadata_control_flow, NULL);
   /* apple-g4p: again, for what the late passes made (umul_high from divisions by constants) */
   if (ctx->apple_usc)
      NIR_PASS(_, nir, nir_shader_alu_pass, apple_lower_alu, nir_metadata_control_flow, NULL);

   pco_nir_opt(ctx, nir, data, false);

   /*
    * apple-g4p (2026-12-02): the last round lowers 64-bit integer ops (nir_lower_int64 / nir_lower_pack) without the
    * algebraic folds after them: unpack_64_2x32_split_x / _y of a pack_64_2x32_split were left, and the pack is not
    * translatable (64-bit address arithmetic: poly's helpers, pvr_poly.c, aborted in trans_alu). Folded here; a
    * program without such pairs or 64-bit phis is unchanged.
    */
   /* apple-g4p (2026-12-06): doubles the last rounds made (fsqrt -> frsq of a lowered double), then their int64 */
   if (pco_lower_fp64_hook && pco_lower_fp64_hook(nir)) {
      NIR_PASS(_, nir, nir_shader_alu_pass, apple_lower_f16_conv, nir_metadata_control_flow, NULL);
      NIR_PASS(_, nir, nir_lower_int64);
      NIR_PASS(_, nir, nir_lower_pack);
      NIR_PASS(_, nir, nir_opt_constant_folding);
      NIR_PASS(_, nir, nir_opt_dce);
   }

   bool apple_folded = false;
   /* 64-bit phis (registers: pack_64_2x32_split stored to them) as two 32-bit ones, their packs folded below */
   NIR_PASS(apple_folded, nir, nir_lower_64bit_phis);
   NIR_PASS(apple_folded, nir, nir_shader_alu_pass, apple_fold_unpack_pack, nir_metadata_control_flow, NULL);
   if (apple_folded) {
      NIR_PASS(_, nir, nir_opt_constant_folding); /* unpacks of 64-bit constants (phi sources) */
      NIR_PASS(_, nir, nir_shader_alu_pass, apple_fold_unpack_pack, nir_metadata_control_flow, NULL);
      NIR_PASS(_, nir, nir_opt_copy_prop);
      NIR_PASS(_, nir, nir_opt_dce);
   }

   NIR_PASS(_, nir, nir_lower_all_phis_to_scalar);

   /* G4P_PACKDBG=1 (debug): the uses of 64-bit packs left after the folds */
   if (g4p_opt(PACKDBG)) {
      nir_foreach_function_impl (impl, nir) {
         nir_foreach_block (block, impl) {
            nir_foreach_instr (instr, block) {
               if (instr->type != nir_instr_type_alu || nir_instr_as_alu(instr)->op != nir_op_pack_64_2x32_split)
                  continue;
               nir_foreach_use (src, &nir_instr_as_alu(instr)->def) {
                  fprintf(stderr, "packdbg use: ");
                  nir_print_instr(nir_src_use_instr(src), stderr);
                  fprintf(stderr, "\n");
               }
            }
         }
      }
   }

   if (ctx->apple_usc && nir->info.stage == MESA_SHADER_COMPUTE && data->cs.apple_tgbar_kick) {
      bool remat = false;
      NIR_PASS(remat, nir, nir_shader_instructions_pass, apple_remat_iadd_instr, nir_metadata_control_flow, NULL);
      if (remat)
         NIR_PASS(_, nir, nir_opt_dce);
   }
   if (ctx->apple_usc && !g4p_opt(NOADDRREMAT)) {
      bool remat = false;
      NIR_PASS(remat, nir, apple_addr_remat);
      if (remat)
         NIR_PASS(_, nir, nir_opt_dce);
   }

   /* Temporary: lower phi undefs to zero because at this stage we don't want to
    * lower *all* undefs to zero, but still want to avoid undefined behaviour...
    */
   nir_shader_phi_pass(nir,
                       lower_phi_with_undefs,
                       nir_metadata_control_flow,
                       NULL);

   NIR_PASS(_, nir, nir_convert_from_ssa, true, false);
   NIR_PASS(_, nir, nir_opt_copy_prop);
   NIR_PASS(_, nir, nir_move_vec_src_uses_to_dest, false);
   NIR_PASS(_, nir, nir_opt_dce);

   /*
    * apple-g4p (2026-12-21): nir_schedule (latency) interleaving a fragment program's independent FMA chains gave
    * nothing (fragfma is instruction-cache bound); the encoder's FMA reorder interleaves in-place runs instead.
    */

   progress = false;
   NIR_PASS(progress, nir, nir_opt_rematerialize_compares);
   if (progress)
      NIR_PASS(_, nir, nir_opt_dce);

   NIR_PASS(_, nir, nir_trivialize_registers);

   /*
    * apple-g4p (9.69): the A8's ALU lowering again: later passes (nir_opt_idiv_const in pco_lower_nir's IO lowering)
    * create imul_high / umul_high after the first run (signed division by a constant reached imadd64: not encodable)
    */
   if (ctx->apple_usc) {
      bool late = false;
      NIR_PASS(late, nir, nir_shader_alu_pass, apple_lower_alu, nir_metadata_control_flow, NULL);
      /*
       * 2026-12-20: and usub_sat (apple_lower_usub_sat, pco_lower_nir): vertex and fragment programs still had it
       * here (an SSBO's runtime array length after a header: 0xfffffff0 / stride for a null buffer; every Vulkan
       * robustness2 storage_buffer* null_descriptor .vert / .frag case failed, compute passed).
       */
      NIR_PASS(late, nir, nir_shader_alu_pass, apple_lower_usub_sat, nir_metadata_control_flow, NULL);
      if (late) { /* no nir_opt_algebraic: it could rebuild the forms just lowered */
         NIR_PASS(_, nir, nir_opt_constant_folding);
         NIR_PASS(_, nir, nir_opt_dce);
      }
   }

   if (!internal) {
      nir_shader_instructions_pass(nir,
                                   remat_load_const,
                                   nir_metadata_none,
                                   NULL);
   }

   /* Re-index everything. */
   nir_foreach_function_with_impl (_, impl, nir) {
      nir_index_blocks(impl);
      nir_index_instrs(impl);
      nir_index_ssa_defs(impl);
   }

   nir_shader_gather_info(nir, nir_shader_get_entrypoint(nir));

   gather_data(nir, data);

   if (pco_should_print_nir(nir)) {
      puts("after pco_postprocess_nir:");
      nir_print_shader(nir, stdout);
   }
}

/*
 * apple-g4p (2026-12-23): the descriptor words a graphics program reads (texture / sampler state and metadata at a
 * constant element: moves from the shared registers) moved again next to every use, one word where one is read.
 * CSE merges them into one load per descriptor at the top, live across the whole program: 96 of the 184 values live
 * at once with an array of 8 shadow samplers (GLES3.1 opaque_type_indexing), more than the registers above r31, and
 * these stages have no memory homes. Run on the final NIR, only for a program every other retry left refused.
 */
struct apple_remat_desc_state {
   nir_builder *b;
   nir_instr *use;
   bool progress;
};

static bool apple_remat_desc_src(nir_src *src, void *data)
{
   struct apple_remat_desc_state *st = data;
   nir_instr *def = nir_def_instr(src->ssa);
   if (def->type != nir_instr_type_intrinsic || !apple_is_state_load(nir_instr_as_intrinsic(def)) ||
       !nir_src_is_const(nir_instr_as_intrinsic(def)->src[0]) || nir_instr_prev(st->use) == def)
      return true;

   st->b->cursor = nir_before_instr(st->use);
   nir_intrinsic_instr *load = nir_instr_as_intrinsic(nir_instr_clone(st->b->shader, def));
   nir_alu_src *alu = st->use->type == nir_instr_type_alu ? container_of(src, nir_alu_src, src) : NULL;
   nir_alu_instr *user = alu ? nir_instr_as_alu(st->use) : NULL;
   if (alu && nir_ssa_alu_instr_src_components(user, alu - user->src) == 1) {
      nir_intrinsic_set_component(load, nir_intrinsic_component(load) + alu->swizzle[0]);
      load->num_components = 1;
      load->def.num_components = 1;
      alu->swizzle[0] = 0;
   }
   nir_builder_instr_insert(st->b, &load->instr);
   nir_src_rewrite(src, &load->def);
   st->progress = true;
   return true;
}

static bool apple_remat_desc_instr(nir_builder *b, nir_instr *instr, UNUSED void *data)
{
   if (instr->type == nir_instr_type_phi)
      return false;
   struct apple_remat_desc_state st = { b, instr, false };
   nir_foreach_src(instr, apple_remat_desc_src, &st);
   return st.progress;
}

bool pco_nir_apple_remat_desc(nir_shader *nir)
{
   if (!nir_shader_instructions_pass(nir, apple_remat_desc_instr, nir_metadata_control_flow, NULL))
      return false;
   nir_opt_dce(nir);
   nir_foreach_function_impl (impl, nir) {
      nir_index_blocks(impl);
      nir_index_instrs(impl);
      nir_index_ssa_defs(impl);
   }
   return true;
}
