/*
 * Copyright © 2026 Imagination Technologies Ltd.
 * Copyright © 2017 Intel Corporation
 * SPDX-License-Identifier: MIT
 *
 * Based on vk_nir_convert_ycbcr.c.
 *
 * We need this to fixup YCBCR_IDENTITY conversion since the TPU clamps the
 * output from csc into the range 0.0 to 1.0.
 */
#include "pvr_nir_lower_ycbcr.h"

#include "pvr_formats.h"

#include "nir_builder.h"
#include "vk_format.h"
#include "vk_nir_convert_ycbcr.h"
#include "vk_ycbcr_conversion.h"

struct lower_ycbcr_tex_state {
   nir_pvr_ycbcr_conversion_lookup_cb cb;
   const void *cb_data;
};

static bool
lower_ycbcr_tex_instr(nir_builder *b, nir_tex_instr *tex, void *_state)
{
   const struct lower_ycbcr_tex_state *state = _state;

   /* For the following instructions, we don't apply any change and let the
    * instruction apply to the first plane.
    */
   if (tex->op == nir_texop_txs || tex->op == nir_texop_query_levels ||
       tex->op == nir_texop_lod)
      return false;

   int deref_src_idx = nir_tex_instr_src_index(tex, nir_tex_src_texture_deref);
   assert(deref_src_idx >= 0);
   nir_deref_instr *deref = nir_src_as_deref(tex->src[deref_src_idx].src);

   nir_variable *var = nir_deref_instr_get_variable(deref);
   uint32_t set = var->data.descriptor_set;
   uint32_t binding = var->data.binding;

   assert(tex->texture_index == 0);
   unsigned array_index = 0;
   if (deref->deref_type != nir_deref_type_var) {
      assert(deref->deref_type == nir_deref_type_array);
      if (!nir_src_is_const(deref->arr.index))
         return false;
      array_index = nir_src_as_uint(deref->arr.index);
   }

   const struct vk_ycbcr_conversion_state *conversion =
      state->cb(state->cb_data, set, binding, array_index);
   if (conversion == NULL)
      return false;

   /* Range expansion fix only needed for YCbCr Identity */
   if (conversion->ycbcr_model !=
       VK_SAMPLER_YCBCR_MODEL_CONVERSION_YCBCR_IDENTITY)
      return false;

   b->cursor = nir_after_instr(&tex->instr);
   nir_def *result =
      nir_fsub(b, &tex->def, nir_imm_vec4(b, 0.5, 0.0, 0.5, 0.0));
   nir_def_rewrite_uses_after(&tex->def, result);
   return true;
}

/* The combined image samplers a descriptor of @var takes (pvr_descriptor_set.c apple_binding_planes()). */
static unsigned
ycbcr_var_planes(const struct lower_ycbcr_tex_state *state, const nir_variable *var)
{
   unsigned planes = 1;
   const unsigned len = glsl_type_is_array(var->type) ? glsl_get_length(var->type) : 1;
   for (unsigned i = 0; i < len; i++) {
      const struct vk_ycbcr_conversion_state *conversion =
         state->cb(state->cb_data, var->data.descriptor_set, var->data.binding, i);
      if (conversion)
         planes = MAX2(planes, vk_format_get_plane_count(conversion->format));
   }
   return planes;
}

/*
 * apple-g4p (2026-12-23): after nir_vk_lower_ycbcr_tex(): the plane source becomes part of the array index, so that
 * what follows sees an array of ordinary combined image samplers.
 */
static bool
lower_ycbcr_plane_index(nir_builder *b, nir_tex_instr *tex, void *_state)
{
   const struct lower_ycbcr_tex_state *state = _state;
   unsigned plane = 0;
   bool progress = false;

   const int plane_idx = nir_tex_instr_src_index(tex, nir_tex_src_plane);
   if (plane_idx >= 0) {
      plane = nir_src_as_uint(tex->src[plane_idx].src);
      nir_tex_instr_remove_src(tex, plane_idx);
      progress = true;
   }

   b->cursor = nir_before_instr(&tex->instr);
   for (unsigned i = 0; i < tex->num_srcs; i++) {
      if (tex->src[i].src_type != nir_tex_src_texture_deref && tex->src[i].src_type != nir_tex_src_sampler_deref)
         continue;

      nir_deref_instr *deref = nir_src_as_deref(tex->src[i].src);
      nir_variable *var = nir_deref_instr_get_variable(deref);
      if (!var)
         continue;
      const unsigned planes = ycbcr_var_planes(state, var);
      if (planes == 1)
         continue;

      /* a variable of its own (same set and binding): the original's other uses keep their type */
      const bool is_array = deref->deref_type == nir_deref_type_array;
      const unsigned len = glsl_type_is_array(var->type) ? glsl_get_length(var->type) : 1;
      nir_variable *pvar = nir_variable_clone(var, b->shader);
      pvar->type = glsl_array_type(glsl_without_array(var->type), len * planes, 0);
      nir_shader_add_variable(b->shader, pvar);

      nir_def *elem = is_array ? nir_imul_imm(b, deref->arr.index.ssa, planes) : nir_imm_int(b, 0);
      /* the planes' samplers are the same: always the first (the A8 has 16 sampler slots, an array of 3-plane samplers
       * took one per plane) */
      if (tex->src[i].src_type == nir_tex_src_texture_deref)
         elem = nir_iadd_imm(b, elem, plane);
      nir_deref_instr *pderef = nir_build_deref_array(b, nir_build_deref_var(b, pvar), elem);
      nir_src_rewrite(&tex->src[i].src, &pderef->def);
      progress = true;
   }

   return progress;
}

bool nir_pvr_lower_ycbcr_tex(nir_shader *nir,
                             nir_pvr_ycbcr_conversion_lookup_cb cb,
                             const void *cb_data)
{
   struct lower_ycbcr_tex_state state = {
      .cb = cb,
      .cb_data = cb_data,
   };

   /* apple-g4p: no multi-planar textures on the A8: each plane is sampled and converted here */
   if (pvr_apple_f16_outputs) {
      bool progress = false;
      NIR_PASS(progress, nir, nir_vk_lower_ycbcr_tex, cb, cb_data);
      NIR_PASS(progress, nir, nir_shader_tex_pass, lower_ycbcr_plane_index, nir_metadata_control_flow, &state);
      if (progress)
         NIR_PASS(_, nir, nir_opt_constant_folding);
      return progress;
   }

   return nir_shader_tex_pass(nir,
                              lower_ycbcr_tex_instr,
                              nir_metadata_control_flow,
                              &state);
}
