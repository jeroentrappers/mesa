/*
 * Copyright © 2025 Imagination Technologies Ltd.
 *
 * SPDX-License-Identifier: MIT
 */

/**
 * \file pco_nir_tex.c
 *
 * \brief PCO NIR texture/image/sampler lowering passes.
 */

#include "common/pvr_apple_wide.h"
#include "hwdef/rogue_hw_defs.h"
#include "nir.h"
#include "nir_builder.h"
#include "nir_builtin_builder.h"
#include "nir_format_convert.h"
#include "pco.h"
#include "pco_builder.h"
#include "pco_common.h"
#include "pco_internal.h"
#include "pco_usclib.h"
#include "pvr_iface.h"
#include "util/macros.h"

#include <assert.h>
#include <stdbool.h>
#include <stdio.h>
#include "common/pvr_apple_options.h"

struct state {
   pco_data *data;
   pco_ctx *ctx;
};

static inline nir_def *get_src_def(nir_tex_instr *tex,
                                   nir_tex_src_type src_type)
{
   int src_idx = nir_tex_instr_src_index(tex, src_type);
   return src_idx >= 0 ? tex->src[src_idx].src.ssa : NULL;
}

/**
 * \brief Lowers a basic texture query (no sampling required).
 *
 * \param[in] b NIR builder.
 * \param[in] tex NIR texture instruction.
 * \param[in] tex_state Texture state words.
 * \return True if progress was made.
 */
static bool lower_tex_query_basic(nir_builder *b,
                                  nir_tex_instr *tex,
                                  nir_def *tex_state,
                                  nir_def *tex_meta,
                                  pco_data *data,
                                  bool apple)
{
   nir_def *new_def;

   b->cursor = nir_before_instr(&tex->instr);

   switch (tex->op) {
   case nir_texop_query_levels:
      data->common.uses.usclib = true;
      new_def = usclib_tex_state_levels_m(b, tex_state, nir_channel(b, tex_meta, PCO_IMAGE_META_BUFFER_ELEMS));
      break;

   case nir_texop_texture_samples:
      data->common.uses.usclib = true;
      new_def = usclib_tex_state_samples(b, tex_state);
      break;

   case nir_texop_txs: {
      if (tex->sampler_dim == GLSL_SAMPLER_DIM_BUF) {
         assert(tex->def.num_components == 1);
         assert(!tex->is_array);

         new_def = nir_channel(b, tex_meta,
                               (tex->backend_flags & APPLE_TXSALPHA) ? PCO_IMAGE_META_Z_SLICE
                                                                     : PCO_IMAGE_META_BUFFER_ELEMS);
         break;
      }

      /* the state's texture type (word 0 bits 2:0): 3D (2) or CUBE (3) */
      if (tex->backend_flags & APPLE_TXSNATIVE) {
         new_def = nir_replicate(b, nir_b2i32(b, nir_ieq_imm(b, nir_iand_imm(b, nir_channel(b, tex_state, 0), 6), 2)),
                                 tex->def.num_components);
         break;
      }

      nir_def *num_comps = nir_imm_int(b, tex->def.num_components);
      nir_def *dim = nir_imm_int(b, tex->sampler_dim);
      nir_def *is_array = nir_imm_bool(b, tex->is_array);
      nir_def *is_image = nir_imm_bool(b, false);
      nir_def *lod = get_src_def(tex, nir_tex_src_lod);
      nir_def *size_comps = usclib_tex_state_size_m(b,
                                                    tex_state,
                                                    nir_channel(b, tex_meta, PCO_IMAGE_META_BUFFER_ELEMS),
                                                    nir_channel(b, tex_meta, PCO_IMAGE_META_LAYER_SIZE),
                                                    num_comps,
                                                    dim,
                                                    is_array,
                                                    is_image,
                                                    lod);

      data->common.uses.usclib = true;

      new_def = nir_trim_vector(b, size_comps, tex->def.num_components);
      /*
       * apple-g4p (2026-12-10): a twiddled cube-array view is a 2D-array state of its faces (pvr_arch_tex_state.c:
       * its depth counts faces) without a valid meta word (linear views have one, and tex.cl divides by 6 there):
       * textureSize returned the face count (Vulkan query.texturesize *cubearray*: 8 Fail). G4P_NOCUBEARRAYTXS=1: as
       * before.
       */
      if (apple && tex->sampler_dim == GLSL_SAMPLER_DIM_CUBE && tex->is_array && tex->def.num_components == 3 &&
          !g4p_opt(NOCUBEARRAYTXS)) {
         nir_def *meta = nir_channel(b, tex_meta, PCO_IMAGE_META_BUFFER_ELEMS);
         nir_def *valid = nir_ine_imm(b, nir_iand_imm(b, meta, 0x80000000), 0);
         nir_def *z = nir_channel(b, new_def, 2);
         new_def = nir_vector_insert_imm(b, new_def, nir_bcsel(b, valid, z, nir_udiv_imm(b, z, 6)), 2);
      }
      break;
   }

   default:
      UNREACHABLE("");
   }

   nir_def_rewrite_uses(&tex->def, new_def);
   return true;
}

static inline enum pco_dim to_pco_dim(enum glsl_sampler_dim dim)
{
   switch (dim) {
   case GLSL_SAMPLER_DIM_1D:
   case GLSL_SAMPLER_DIM_BUF:
      return PCO_DIM_1D;

   case GLSL_SAMPLER_DIM_2D:
   case GLSL_SAMPLER_DIM_MS:
   case GLSL_SAMPLER_DIM_SUBPASS:
   case GLSL_SAMPLER_DIM_SUBPASS_MS:
      return PCO_DIM_2D;

   case GLSL_SAMPLER_DIM_3D:
   case GLSL_SAMPLER_DIM_CUBE:
      return PCO_DIM_3D;

   /* case GLSL_SAMPLER_DIM_RECT: */
   /* case GLSL_SAMPLER_DIM_EXTERNAL: */
   default:
      break;
   }

   UNREACHABLE("");
}

static nir_def *lower_tex_query_lod(nir_builder *b,
                                    nir_def *coords,
                                    nir_def *smp_coeffs,
                                    pco_smp_params *params,
                                    pco_data *data,
                                    pco_ctx *ctx)
{
   nir_def *lod_dval_post_clamp =
      nir_channel(b, smp_coeffs, ROGUE_SMP_COEFF_LOD_DVAL_POST_CLAMP);
   nir_def *lod_dval_pre_clamp =
      nir_channel(b, smp_coeffs, ROGUE_SMP_COEFF_LOD_DVAL_PRE_CLAMP);
   nir_def *tfrac_post_clamp =
      nir_channel(b, smp_coeffs, ROGUE_SMP_COEFF_TFRAC_POST_CLAMP);
   nir_def *tfrac_pre_clamp =
      nir_channel(b, smp_coeffs, ROGUE_SMP_COEFF_TFRAC_PRE_CLAMP);

   /* Unpack. */
   lod_dval_post_clamp = nir_fmul_imm(b, lod_dval_post_clamp, 255.0f);
   lod_dval_pre_clamp = nir_fmul_imm(b, lod_dval_pre_clamp, 255.0f);

   tfrac_post_clamp = nir_fmul_imm(b, tfrac_post_clamp, 255.0f);
   tfrac_pre_clamp = nir_fmul_imm(b, tfrac_pre_clamp, 255.0f);

   /* Scale. */
   tfrac_post_clamp = nir_fdiv_imm(b, tfrac_post_clamp, 256.0f);
   tfrac_pre_clamp = nir_fdiv_imm(b, tfrac_pre_clamp, 256.0f);

   if (PVR_HAS_QUIRK(ctx->dev_info, 74056)) {
      lod_dval_post_clamp =
         usclib_tex_lod_dval_post_clamp_resource_to_view_space(
            b,
            params->tex_state,
            params->smp_state,
            lod_dval_post_clamp);

      data->common.uses.usclib = true;
   }

   /* Calculate coord deltas. */
   nir_def *coord_deltas = nir_imm_int(b, 0);
   for (unsigned c = 0; c < coords->num_components; ++c) {
      nir_def *coord = nir_channel(b, coords, c);
      coord_deltas = nir_fadd(b,
                              coord_deltas,
                              nir_fadd(b,
                                       nir_fabs(b, nir_ddx(b, coord)),
                                       nir_fabs(b, nir_ddy(b, coord))));
   }

   nir_def *lod_comps[2] = {
      [0] = nir_fadd(b, lod_dval_post_clamp, tfrac_post_clamp),
      [1] = nir_fadd(
         b,
         nir_fadd_imm(b, tfrac_pre_clamp, -128.0f),
         nir_fcsel(b, coord_deltas, lod_dval_pre_clamp, nir_imm_float(b, 0.0f))),
   };

   return nir_vec(b, lod_comps, ARRAY_SIZE(lod_comps));
}

static inline unsigned process_coords(nir_builder *b,
                                      bool is_array,
                                      bool coords_are_float,
                                      nir_def *coords,
                                      nir_def **float_coords,
                                      nir_def **int_coords,
                                      nir_def **float_array_index,
                                      nir_def **int_array_index)
{
   unsigned num_comps = coords->num_components;

   *float_coords = coords_are_float ? coords : nir_i2f32(b, coords);
   *int_coords = !coords_are_float ? coords : nir_f2i32(b, coords);
   *float_array_index = NULL;
   *int_array_index = NULL;

   if (!is_array)
      return num_comps;

   *float_array_index = nir_channel(b, *float_coords, num_comps - 1);
   *int_array_index = coords_are_float
                         ? nir_f2i32_rtne(b, *float_array_index)
                         : nir_channel(b, *int_coords, num_comps - 1);

   *float_coords = nir_trim_vector(b, *float_coords, num_comps - 1);
   *int_coords = nir_trim_vector(b, *int_coords, num_comps - 1);

   return num_comps - 1;
}

static inline bool tex_src_is_float(nir_tex_instr *tex,
                                    nir_tex_src_type src_type)
{
   int src_idx = nir_tex_instr_src_index(tex, src_type);
   assert(src_idx >= 0);
   return nir_tex_instr_src_type(tex, src_idx) == nir_type_float;
}

nir_intrinsic_instr *pco_emit_nir_smp(nir_builder *b, pco_smp_params *params)
{
   nir_def *comps[NIR_MAX_VEC_COMPONENTS];
   unsigned count = 0;
   pco_smp_flags smp_flags = {
      .dim = to_pco_dim(params->sampler_dim),
      .fcnorm = nir_alu_type_get_base_type(params->dest_type) == nir_type_float,
      .nncoords = params->nncoords,
      .lod_mode = PCO_LOD_MODE_NORMAL,
      .integer = params->int_mode,
      /* apple-g4p (2026-11-28, G4P_NATIVECUBE=1 / G4P_NATIVE3D=1): a cube / 3D sample left as one (pco_nir.c) */
      /* not the driver's own shaders (blits / copies sample 3D dimensions directly, never lowered: GLES3 readbacks broke) */
      /* exactly the samples pco_nir.c left native (APPLE_NATIVE), not others of those dimensions */
      .apple_cube = params->apple_native && !params->addr_lo,
   };

   /* Emit coords (excluding array component if present). */
   for (unsigned c = 0; c < params->coords->num_components; ++c)
      comps[count++] = nir_channel(b, params->coords, c);

   /* Emit projector (if present). */
   if (params->proj) {
      comps[count++] = params->proj;
      smp_flags.proj = true;
   }

   /* Emit hardware array component (if present). */
   if (params->array_index) {
      comps[count++] = params->array_index;
      smp_flags.array = true;
   }

   /* Emit LOD (if present). */
   bool lod_present = false;
   assert(!!params->lod_ddx == !!params->lod_ddy);
   assert((!!params->lod_bias + !!params->lod_replace + !!params->lod_ddx) < 2);
   if (params->lod_bias) {
      lod_present = true;
      comps[count++] = params->lod_bias;

      smp_flags.pplod = true;
      smp_flags.lod_mode = PCO_LOD_MODE_BIAS;
   } else if (params->lod_replace) {
      lod_present = true;
      comps[count++] = params->lod_replace;

      smp_flags.pplod = true;
      smp_flags.lod_mode = PCO_LOD_MODE_REPLACE;
   } else if (params->lod_ddx) {
      lod_present = true;

      for (unsigned c = 0; c < params->lod_ddx->num_components; ++c) {
         comps[count++] = nir_channel(b, params->lod_ddx, c);
         comps[count++] = nir_channel(b, params->lod_ddy, c);
      }

      smp_flags.lod_mode = PCO_LOD_MODE_GRADIENTS;
   }

   /* Emit address override (if present). */
   assert(!!params->addr_lo == !!params->addr_hi);
   if (params->addr_lo) {
      /* Set a per-pixel lod bias of 0 if none has been set yet. */
      if (!lod_present) {
         comps[count++] = nir_imm_int(b, 0);
         smp_flags.pplod = true;
         smp_flags.lod_mode = PCO_LOD_MODE_BIAS;
         lod_present = true;
      }

      comps[count++] = params->addr_lo;
      comps[count++] = params->addr_hi;

      smp_flags.tao = true;
   }

   /* Emit lookup options (if present). */
   if (params->offset || params->ms_index) {
      nir_def *lookup = nir_imm_int(b, 0);

      if (params->offset) {
         const unsigned packed_offset_start[] = { ROGUE_SMP_LOOKUP_U_OFF_START,
                                                  ROGUE_SMP_LOOKUP_V_OFF_START,
                                                  ROGUE_SMP_LOOKUP_W_OFF_START };
         const unsigned packed_offset_size[] = { ROGUE_SMP_LOOKUP_U_OFF_BITS,
                                                 ROGUE_SMP_LOOKUP_V_OFF_BITS,
                                                 ROGUE_SMP_LOOKUP_W_OFF_BITS };

         for (unsigned c = 0; c < params->offset->num_components; ++c) {
            lookup = nir_bitfield_insert(b,
                                         lookup,
                                         nir_channel(b, params->offset, c),
                                         nir_imm_int(b, packed_offset_start[c]),
                                         nir_imm_int(b, packed_offset_size[c]));
         }

         smp_flags.soo = true;
      }

      if (params->ms_index) {
         lookup =
            nir_bitfield_insert(b,
                                lookup,
                                params->ms_index,
                                nir_imm_int(b, ROGUE_SMP_LOOKUP_MS_NUM_START),
                                nir_imm_int(b, ROGUE_SMP_LOOKUP_MS_NUM_BITS));

         smp_flags.sno = true;
      }

      comps[count++] = lookup;
   }

   /* Emit write data (if present). */
   if (params->write_data) {
      for (unsigned c = 0; c < params->write_data->num_components; ++c)
         comps[count++] = nir_channel(b, params->write_data, c);

      smp_flags.wrt = true;
   }

   /* Pad out the rest of the data words. */
   assert(count <= NIR_MAX_VEC_COMPONENTS);

   nir_def *undef = nir_undef(b, 1, 32);
   for (unsigned c = count; c < ARRAY_SIZE(comps); ++c)
      comps[c] = undef;

   nir_def *smp_data = nir_vec(b, comps, ARRAY_SIZE(comps));

   if (params->sample_coeffs) {
      assert(!params->sample_raw);
      assert(!params->sample_components);
      assert(!params->write_data);

      nir_def *def = nir_smp_coeffs_pco(b,
                                        smp_data,
                                        params->tex_state,
                                        params->smp_state,
                                        .smp_flags_pco = smp_flags._,
                                        .range = count);

      return nir_def_as_intrinsic(def);
   }

   if (params->sample_raw) {
      assert(!params->sample_coeffs);
      assert(params->sample_components >= 1 && params->sample_components <= 4);
      assert(!params->write_data);

      nir_def *def = nir_smp_raw_pco(b,
                                     smp_data,
                                     params->tex_state,
                                     params->smp_state,
                                     .smp_flags_pco = smp_flags._,
                                     .range = count,
                                     .enabled_channels = params->sample_components);

      return nir_def_as_intrinsic(def);
   }

   if (params->write_data) {
      assert(!params->sample_coeffs);
      assert(!params->sample_raw);
      assert(!params->sample_components);

      return nir_smp_write_pco(b,
                               smp_data,
                               params->tex_state,
                               params->smp_state,
                               .smp_flags_pco = smp_flags._,
                               .range = count);
   }

   assert(!params->sample_coeffs);
   assert(!params->sample_raw);
   assert(!params->write_data);

   if (!params->sample_components)
      params->sample_components = 4;

   nir_def *def = nir_smp_pco(b,
                              params->sample_components,
                              smp_data,
                              params->tex_state,
                              params->smp_state,
                              .smp_flags_pco = smp_flags._,
                              .range = count);

   return nir_def_as_intrinsic(def);
}

static nir_def *
lower_tex_gather(nir_builder *b, nir_tex_instr *tex, nir_def *raw_data)
{
   assert(!nir_tex_instr_has_explicit_tg4_offsets(tex));

#define TG4_SEL(sample) (((sample) * (tex->component + 1)) + tex->component)
   unsigned swiz[] = { TG4_SEL(2), TG4_SEL(3), TG4_SEL(1), TG4_SEL(0) };
#undef TG4_SEL

   return nir_swizzle(b, raw_data, swiz, ARRAY_SIZE(swiz));
}

static nir_def *lower_tex_shadow(nir_builder *b,
                                 nir_def *data,
                                 nir_def *comparator,
                                 nir_def *compare_op)
{
   nir_def *result_comps[NIR_MAX_VEC_COMPONENTS];

   for (unsigned u = 0; u < data->num_components; ++u) {
      result_comps[u] =
         nir_alphatst_pco(b, nir_channel(b, data, u), comparator, compare_op);
   }

   return nir_vec(b, result_comps, data->num_components);
}

/*
 * apple-g4p (9.69): the depth compare as ALU code: the A8 encoder has no alphatst (pco_apple.c refused every shadow
 * sample: GLES3 texture.shadow.*, ~44 of the sample's failures). VkCompareOp from the sampler meta word, at run time:
 * result = Dref op texel ? 1.0 : 0.0 (0 never, 1 <, 2 ==, 3 <=, 4 >, 5 !=, 6 >=, 7 always).
 */
/* a + (b - a) f: flrp is lowered before this pass runs (pco_trans_nir has no flrp) */
/*
 * apple-g4p (9.69): a 3D texture's slice index wrapped by the sampler's R address mode (sampler meta RSVD0 bits 2..3:
 * 0 clamp, 1 repeat, 2 mirrored repeat; NULL: clamp), slices 0..max (GLES3 texture.filtering.3d with repeat / mirror
 * on R read the edge slice)
 */
static nir_def *apple_wrap_slice(nir_builder *b, nir_def *s, nir_def *max, nir_def *mode)
{
   nir_def *clamped = nir_iclamp(b, s, nir_imm_int(b, 0), max);
   if (!mode)
      return clamped;
   /* float floor-modulo (an integer modulo by a run-time value lowers to a long division: 3D mipmap shaders spilled) */
   nir_def *n = nir_iadd_imm(b, max, 1);
   nir_def *sf = nir_i2f32(b, s), *nf = nir_i2f32(b, n), *n2 = nir_fmul_imm(b, nf, 2.0f);
   nir_def *rep = nir_f2i32(b, nir_fsub(b, sf, nir_fmul(b, nf, nir_ffloor(b, nir_fdiv(b, nir_fadd_imm(b, sf, 0.5f), nf)))));
   nir_def *p = nir_f2i32(b, nir_fsub(b, sf, nir_fmul(b, n2, nir_ffloor(b, nir_fdiv(b, nir_fadd_imm(b, sf, 0.5f), n2)))));
   nir_def *mir = nir_bcsel(b, nir_ilt(b, p, n), p, nir_isub(b, nir_iadd(b, n, max), p)); /* 2n - 1 - p */
   return nir_bcsel(b, nir_ieq_imm(b, mode, 1), nir_iclamp(b, rep, nir_imm_int(b, 0), max),
                    nir_bcsel(b, nir_ieq_imm(b, mode, 2), nir_iclamp(b, mir, nir_imm_int(b, 0), max), clamped));
}

static nir_def *apple_lerp(nir_builder *b, nir_def *x, nir_def *y, nir_def *f)
{
   return nir_ffma(b, nir_fsub(b, y, x), f, x);
}

/*
 * apple-g4p (2026-12-22): seamless cube filtering for the shader-side shadow PCF on cube faces (APPLE_CUBEFACE, layer =
 * cube * 6 + face): a texel centre (u, v) off its face is the neighbour face's texel in that direction, as GL's
 * seamless cube maps filter. The direction of (u, v) on the face plane (major axis +-1), the face selection again
 * (pco_nir.c apple_lower_tex_cube), snapped to that face's texel centre. Inside the face: unchanged.
 */
static nir_def *apple_cube_seam_texel(nir_builder *b, nir_def *coords, nir_def *layer, nir_def *w, nir_def *h,
                                      nir_def **dface)
{
   nir_def *u = nir_channel(b, coords, 0), *v = nir_channel(b, coords, 1);
   nir_def *f = nir_umod_imm(b, layer, 6);
   nir_def *sc = nir_fadd_imm(b, nir_fmul_imm(b, u, 2.0f), -1.0f), *tc = nir_fadd_imm(b, nir_fmul_imm(b, v, 2.0f), -1.0f);
   nir_def *one = nir_imm_float(b, 1.0f), *mone = nir_imm_float(b, -1.0f);
   /* +x (1, -tc, -sc), -x (-1, -tc, sc), +y (sc, 1, tc), -y (sc, -1, -tc), +z (sc, -tc, 1), -z (-sc, -tc, -1) */
   nir_def *fx[6] = { one, mone, sc, sc, sc, nir_fneg(b, sc) };
   nir_def *fy[6] = { nir_fneg(b, tc), nir_fneg(b, tc), one, mone, nir_fneg(b, tc), nir_fneg(b, tc) };
   nir_def *fz[6] = { nir_fneg(b, sc), sc, tc, nir_fneg(b, tc), one, mone };
   nir_def *x = fx[5], *y = fy[5], *z = fz[5];
   for (int k = 4; k >= 0; k--) {
      nir_def *is = nir_ieq_imm(b, f, k);
      x = nir_bcsel(b, is, fx[k], x);
      y = nir_bcsel(b, is, fy[k], y);
      z = nir_bcsel(b, is, fz[k], z);
   }
   nir_def *ax = nir_fabs(b, x), *ay = nir_fabs(b, y), *az = nir_fabs(b, z);
   nir_def *is_x = nir_iand(b, nir_fge(b, ax, ay), nir_fge(b, ax, az));
   nir_def *is_y = nir_iand(b, nir_inot(b, is_x), nir_fge(b, ay, az));
   nir_def *zero = nir_imm_float(b, 0.0f);
   nir_def *xp = nir_fge(b, x, zero), *yp = nir_fge(b, y, zero), *zp = nir_fge(b, z, zero);
   nir_def *nsc = nir_bcsel(b, is_x, nir_bcsel(b, xp, nir_fneg(b, z), z),
                            nir_bcsel(b, is_y, x, nir_bcsel(b, zp, x, nir_fneg(b, x))));
   nir_def *ntc = nir_bcsel(b, is_y, nir_bcsel(b, yp, z, nir_fneg(b, z)), nir_fneg(b, y));
   nir_def *ma = nir_bcsel(b, is_x, ax, nir_bcsel(b, is_y, ay, az));
   nir_def *nf = nir_bcsel(b, is_x, nir_b2i32(b, nir_inot(b, xp)),
                           nir_bcsel(b, is_y, nir_iadd_imm(b, nir_b2i32(b, nir_inot(b, yp)), 2),
                                     nir_iadd_imm(b, nir_b2i32(b, nir_inot(b, zp)), 4)));
   nir_def *rcp = nir_frcp(b, ma);
   nir_def *ns = nir_fadd_imm(b, nir_fmul_imm(b, nir_fmul(b, nsc, rcp), 0.5f), 0.5f);
   nir_def *nt = nir_fadd_imm(b, nir_fmul_imm(b, nir_fmul(b, ntc, rcp), 0.5f), 0.5f);
   /* the texel centre on the new face */
   nir_def *si = nir_fmin(b, nir_fmax(b, nir_ffloor(b, nir_fmul(b, ns, w)), zero), nir_fadd_imm(b, w, -1.0f));
   nir_def *ti = nir_fmin(b, nir_fmax(b, nir_ffloor(b, nir_fmul(b, nt, h)), zero), nir_fadd_imm(b, h, -1.0f));
   ns = nir_fdiv(b, nir_fadd_imm(b, si, 0.5f), w);
   nt = nir_fdiv(b, nir_fadd_imm(b, ti, 0.5f), h);
   /* only finite texel centres move (defensive: a non-finite direction, inf x 0 = NaN, keeps its own face) */
   nir_def *finite = nir_iand(b, nir_iand(b, nir_feq(b, ns, ns), nir_feq(b, nt, nt)),
                              nir_iand(b, nir_flt_imm(b, nir_fabs(b, u), 4.0f), nir_flt_imm(b, nir_fabs(b, v), 4.0f)));
   nir_def *off = nir_iand(b, finite,
                           nir_ior(b, nir_ior(b, nir_flt_imm(b, u, 0.0f), nir_fgt_imm(b, u, 1.0f)),
                                   nir_ior(b, nir_flt_imm(b, v, 0.0f), nir_fgt_imm(b, v, 1.0f))));
   nf = nir_umin(b, nf, nir_imm_int(b, 5));
   *dface = nir_bcsel(b, off, nir_isub(b, nf, f), nir_imm_int(b, 0));
   return nir_vector_insert_imm(b, nir_vector_insert_imm(b, coords, nir_bcsel(b, off, ns, u), 0),
                                nir_bcsel(b, off, nt, v), 1);
}

static nir_def *apple_tex_shadow(nir_builder *b, nir_def *data, nir_def *ref, nir_def *op)
{
   nir_def *comps[NIR_MAX_VEC_COMPONENTS];
   for (unsigned u = 0; u < data->num_components; ++u) {
      nir_def *d = nir_channel(b, data, u);
      nir_def *lt = nir_flt(b, ref, d), *eq = nir_feq(b, ref, d), *gt = nir_flt(b, d, ref);
      nir_def *r = nir_imm_true(b); /* 7: always */
      r = nir_bcsel(b, nir_ieq_imm(b, op, 6), nir_ior(b, gt, eq), r);
      r = nir_bcsel(b, nir_ieq_imm(b, op, 5), nir_inot(b, eq), r);
      r = nir_bcsel(b, nir_ieq_imm(b, op, 4), gt, r);
      r = nir_bcsel(b, nir_ieq_imm(b, op, 3), nir_ior(b, lt, eq), r);
      r = nir_bcsel(b, nir_ieq_imm(b, op, 2), eq, r);
      r = nir_bcsel(b, nir_ieq_imm(b, op, 1), lt, r);
      r = nir_bcsel(b, nir_ieq_imm(b, op, 0), nir_imm_false(b), r);
      comps[u] = nir_b2f32(b, r);
   }
   return nir_vec(b, comps, data->num_components);
}

/*
 * apple-g4p (2026-12-01): clamp to border for the texel-centre samples of an emulated shadow textureGather
 * (APPLE_GATHER, pco_nir.c apple_lower_tg4, which handles the other gathers itself). The A8 samples CLAMP_TO_BORDER as
 * clamp to edge (pvr_arch_sampler.c: its border-colour table is not set up, 9.51), so a centre outside [0, 1] on an
 * axis in clamp-to-border mode (sampler meta RSVD0 bit 4 U, bit 6 V) compares the border colour's first lane (the
 * gather words, pco_data.h) instead of the edge texel. A gather does not filter, so replacing whole texels is exact.
 */
static nir_def *apple_gather_border_hit(nir_builder *b, nir_def *coords, nir_def *axes)
{
   nir_def *hit = nir_imm_false(b);
   for (unsigned a = 0; a < 2; a++) {
      nir_def *x = nir_channel(b, coords, a);
      nir_def *out = nir_ior(b, nir_flt_imm(b, x, 0.0f), nir_fgt_imm(b, x, 1.0f));
      nir_def *mode =
         nir_ine_imm(b, nir_iand_imm(b, axes, 1u << (PCO_SAMPLER_META_APPLE_BORDER_AXES_SHIFT + 2 * a)), 0);
      hit = nir_ior(b, hit, nir_iand(b, out, mode));
   }
   return hit;
}

/*
 * apple-g4p (2026-12-11): clamp to border for ordinary samples. The A8 samples CLAMP_TO_BORDER as clamp to edge
 * (pvr_arch_sampler.c), so a sample whose footprint leaves the image on an axis in clamp-to-border mode (sampler meta
 * RSVD0 bit 4 U, bit 6 V) returned the edge texels instead of the border colour (meta APPLE_BORDER, pco_data.h). With
 * clamp to edge every tap outside the image collapses onto the edge texel, so for one level the true filtered value
 * is P E + (1 - P) B: E the clamp-to-edge sample, B the border colour, P the product over the border axes of the
 * in-range weight (bit 8: W of a native 3D sample). Cube faces (APPLE_CUBEFACE) ignore the address modes. In texel units t (n texels): linear 1 - sat(0.5 - t) - sat(t - n + 0.5), nearest 0 when t < 0 or
 * t >= n. The level and filter from the sampler's LOD (below); between two levels (a linear mip filter) the two
 * levels' P blended by the fraction (exact when the two levels' edge texels agree).
 */
static nir_def *apple_border_in_weight(nir_builder *b, nir_def *t, nir_def *n, nir_def *linear)
{
   nir_def *lo = nir_fsat(b, nir_fsub_imm(b, 0.5f, t));
   nir_def *hi = nir_fsat(b, nir_fadd(b, nir_fsub(b, t, n), nir_imm_float(b, 0.5f)));
   nir_def *lin = nir_fsat(b, nir_fsub(b, nir_fsub_imm(b, 1.0f, lo), hi));
   nir_def *out = nir_ior(b, nir_flt_imm(b, t, 0.0f), nir_fge(b, t, n));
   nir_def *near = nir_bcsel(b, out, nir_imm_float(b, 0.0f), nir_imm_float(b, 1.0f));
   return nir_bcsel(b, linear, lin, near);
}

/* the product over the border axes of the in-range weights at level d (apple_border_in_weight) */
static nir_def *apple_border_level(nir_builder *b, nir_def *d, unsigned nax, nir_def **n0, nir_def **t0,
                                   nir_def *offset, nir_def *fmeta, nir_def *linear, nir_def *texels)
{
   nir_def *scale = nir_fexp2(b, nir_fneg(b, d));
   nir_def *pl = nir_imm_float(b, 1.0f);
   for (unsigned a = 0; a < nax; a++) {
      nir_def *n = nir_fmax(b, nir_ffloor(b, nir_fmul(b, n0[a], scale)), nir_imm_float(b, 1.0f));
      /* a sampler with unnormalized coordinates: already in texels */
      nir_def *t = nir_bcsel(b, texels, t0[a], nir_fmul(b, t0[a], n));
      if (offset && a < offset->num_components)
         t = nir_fadd(b, t, nir_i2f32(b, nir_channel(b, offset, a)));
      nir_def *mode = nir_ine_imm(b, nir_iand_imm(b, fmeta, 1u << (PCO_SAMPLER_META_APPLE_BORDER_AXES_SHIFT + 2 * a)), 0);
      pl = nir_fmul(b, pl, nir_bcsel(b, mode, apple_border_in_weight(b, t, n, linear), nir_imm_float(b, 1.0f)));
   }
   return pl;
}

/**
 * \brief Lowers a texture instruction.
 *
 * \param[in] b NIR builder.
 * \param[in] instr NIR texture instruction.
 * \param[in] cb_data User callback data.
 * \return True if progress was made.
 */
/*
 * apple-g4p: 8 / 16-bit integer textures (and input attachments) are sampled as UNORM / raw words on the A8
 * (pvr_arch_tex_state.c, the kind in PCK_INFO bits 24..26); this turns @result back into the integer.
 */
static nir_def *apple_int_unorm_fixup(nir_builder *b, nir_def *result, nir_def *tex_meta)
{
      nir_def *pck = nir_channel(b, tex_meta, PCO_IMAGE_META_PCK_INFO);
      nir_def *kind = nir_ubitfield_extract_imm(b, pck, 24, 3);
      nir_def *chans[4], *dlane[4];
      for (unsigned c = 0; c < result->num_components; c++) {
         nir_def *v = nir_channel(b, result, c);
         nir_def *wide = nir_uge_imm(b, kind, 3);
         nir_def *scale = nir_bcsel(b, wide, nir_imm_float(b, 65535.0f), nir_imm_float(b, 255.0f));
         nir_def *u = nir_f2u32(b, nir_ffma(b, v, scale, nir_imm_float(b, 0.5f)));
         /* sign extension without shifts by a register amount: u - (u >= half ? range : 0) */
         nir_def *half = nir_bcsel(b, wide, nir_imm_int(b, 0x8000), nir_imm_int(b, 0x80));
         nir_def *range = nir_bcsel(b, wide, nir_imm_int(b, 0x10000), nir_imm_int(b, 0x100));
         nir_def *sx = nir_isub(b, u, nir_bcsel(b, nir_uge(b, u, half), range, nir_imm_int(b, 0)));
         nir_def *is_signed = nir_ieq_imm(b, nir_iand_imm(b, kind, 1), 0); /* 2, 4 */
         nir_def *conv = nir_bcsel(b, is_signed, sx, u);
         /*
          * 9.69: a lane the view swizzle makes a constant (R8I's alpha: 1.0 from the UNORM sample) is that constant,
          * 0 or 1, not 255 (sign-extended to -1: GLES3 texture.format.sized.*r8i / rg16i / rgb8i, alpha off by 255)
          */
         nir_def *data_lane = nir_ine_imm(b, nir_iand_imm(b, pck, 1u << (27 + c)), 0);
         dlane[c] = data_lane;
         conv = nir_bcsel(b, data_lane, conv, nir_f2u32(b, v));
         chans[c] = nir_bcsel(b, nir_ieq_imm(b, kind, 0), v, conv);
      }
      nir_def *unorm_result = nir_vec(b, chans, result->num_components);

      /*
       * kinds 5..7: the state is R32UI and channel 0 the texel's raw word (pvr_arch_tex_state.c): 5 RG16UI, 6 RG16I
       * (low, high, 0, 1), 7 RGB10A2UI (10, 10, 10, 2 bits)
       */
      nir_def *w = nir_channel(b, result, 0); /* the raw word: before the UNORM rebuild above */
      nir_def *raw0 = nir_iand_imm(b, w, 0xffff), *raw1 = nir_ushr_imm(b, w, 16);
      /*
       * 2026-12-10: kinds 5 / 6 with any view swizzle (pvr_arch_tex_state.c): a data lane (bits 27..30, the UNORM
       * kinds' data lanes) takes the high half when its bit in 21 / 22 / 23 / 31 is set, else the low half; another
       * lane is that bit, the swizzle's 0 / 1. The data lane tests are shared with the UNORM rebuild above
       * (Was opt-in: this much pushes robustness2 programs at the register limit over it, gate vkf-50: 2 lost for 1.)
       */
      nir_def *rg[4] = { raw0, raw1, nir_imm_int(b, 0), nir_imm_int(b, 1) };
      static const unsigned hi_pos[4] = { 21, 22, 23, 31 };
      /*
       * 2026-12-19: default (G4P_NORG16SWZ=1: off); counted with the border emulations, so a program refused for
       * registers is compiled again without them too (pvr_arch_pipeline.c, pco_apple_extras_off): such a program reads
       * an RG16 view with a swizzle unswizzled, as before
       */
      /* at most 16 per program: Zink's dynamically indexed sampler arrays sample at dozens of sites (GLES3.1
       * opaque_type_indexing.sampler.*.compute.usampler2d compiled in 182 s instead of 114 s, over the run's limit; not in
       * compute either: 126 s with the cap) */
      const bool rg16swz = !g4p_opt(NORG16SWZ) && !(pco_apple_extras_off & PCO_APPLE_EXTRA_RG16_SWIZZLE) &&
                           pco_apple_border_emitted < 16 && b->shader->info.stage != MESA_SHADER_COMPUTE;
      if (rg16swz) {
         pco_apple_border_emitted++;
         pco_apple_extras_used |= PCO_APPLE_EXTRA_RG16_SWIZZLE;
      }
      for (unsigned c = 0; c < result->num_components && rg16swz; c++) {
         nir_def *hb = nir_ine_imm(b, nir_iand_imm(b, pck, 1u << hi_pos[c]), 0);
         rg[c] = nir_bcsel(b, dlane[c], nir_bcsel(b, hb, raw1, raw0), nir_b2i32(b, hb));
      }
      /*
       * 2026-12-15: RG16I's channels are RG16UI's sign-extended from 16 bits ((x ^ 0x8000) - 0x8000), not a second
       * set of selects. Still opt-in: on by default it made the shim refuse 12 of 543 robustness2 fragment cases for
       * registers instead of 8 (vkf-62: the same 2 null_descriptor 1d.frag lost), a shift form did not help
       */
      nir_def *srg[4];
      for (unsigned c = 0; c < 4; c++)
         srg[c] = nir_iadd_imm(b, nir_ixor(b, rg[c], nir_imm_int(b, 0x8000)), -0x8000);
      nir_def *a10[4] = { nir_iand_imm(b, w, 0x3ff), nir_iand_imm(b, nir_ushr_imm(b, w, 10), 0x3ff),
                          nir_iand_imm(b, nir_ushr_imm(b, w, 20), 0x3ff), nir_ushr_imm(b, w, 30) };
      nir_def *rk[4];
      for (unsigned c = 0; c < result->num_components; c++) {
         nir_def *v = nir_channel(b, unorm_result, c);
         v = nir_bcsel(b, nir_ieq_imm(b, kind, 5), rg[c], v);
         v = nir_bcsel(b, nir_ieq_imm(b, kind, 6), srg[c], v);
         v = nir_bcsel(b, nir_ieq_imm(b, kind, 7), a10[c], v);
         rk[c] = v;
      }
      result = nir_vec(b, rk, result->num_components);
      return result;
}

/*
 * apple-g4p: the sampler's LOD bias (word 0's dadjust, 5.8 fixed point). The hardware adds it to every level, an explicit
 * one too: a level computed here has it added (as Vulkan's lambda'), one that is final passes the sample less the bias.
 */
nir_def *pco_apple_smp_lod_bias(nir_builder *b, nir_def *smp_word0)
{
   nir_def *raw = nir_u2f32(b, nir_iand_imm(b, smp_word0, 0x1fff));
   return nir_fmul_imm(b, nir_fadd_imm(b, raw, -4095.0f /* DADJUST ZERO_UINT */), 1.0f / 256.0f);
}

static bool lower_tex(nir_builder *b, nir_tex_instr *tex, void *cb_data)
{
   struct state *state = cb_data;
   pco_data *data = state->data;
   pco_ctx *ctx = state->ctx;
   const struct pvr_device_info *dev_info = ctx->dev_info;

   unsigned tex_desc_set;
   unsigned tex_binding;
   pco_unpack_desc(tex->texture_index, &tex_desc_set, &tex_binding);

   unsigned smp_desc_set;
   unsigned smp_binding;
   pco_unpack_desc(tex->sampler_index, &smp_desc_set, &smp_binding);

   bool hw_array_support = false;
   bool hw_int_support =
      PCO_DEBUG(INT_SMP)
         ? PVR_HAS_FEATURE(dev_info, tpu_extended_integer_lookup)
         : false;

   b->cursor = nir_before_instr(&tex->instr);

   /* Process tex sources, build up the smp flags and data words. */
   BITSET_DECLARE(tex_src_set, nir_num_tex_src_types) = { 0 };
   nir_def *tex_srcs[nir_num_tex_src_types];
   /* the dimension before the 2D-view-of-3D / buffer overrides below (the border emulation's axes) */
   const enum glsl_sampler_dim orig_dim = tex->sampler_dim;
   pco_smp_params params = {
      .dest_type = tex->dest_type,
      .sampler_dim = tex->sampler_dim,
      .apple_native = (tex->backend_flags & APPLE_NATIVE) != 0,
   };

   for (unsigned s = 0; s < nir_num_tex_src_types; ++s)
      if ((tex_srcs[s] = get_src_def(tex, s)) != NULL)
         BITSET_SET(tex_src_set, s);

   nir_def *tex_elem = nir_imm_int(b, 0);
   if (BITSET_TEST(tex_src_set, nir_tex_src_backend1)) {
      tex_elem = tex_srcs[nir_tex_src_backend1];
      BITSET_CLEAR(tex_src_set, nir_tex_src_backend1);
   }

   nir_def *smp_elem = nir_imm_int(b, 0);
   if (BITSET_TEST(tex_src_set, nir_tex_src_backend2)) {
      smp_elem = tex_srcs[nir_tex_src_backend2];
      BITSET_CLEAR(tex_src_set, nir_tex_src_backend2);
   }

   nir_def *tex_state = nir_load_tex_state_pco(b,
                                               ROGUE_NUM_TEXSTATE_DWORDS,
                                               tex_elem,
                                               .desc_set = tex_desc_set,
                                               .binding = tex_binding);

   nir_def *tex_meta = nir_load_tex_meta_pco(b,
                                             PCO_IMAGE_META_COUNT,
                                             tex_elem,
                                             .desc_set = tex_desc_set,
                                             .binding = tex_binding);

   if (nir_tex_instr_is_query(tex) && tex->op != nir_texop_lod)
      return lower_tex_query_basic(b, tex, tex_state, tex_meta, data, ctx->apple_usc);

   nir_def *smp_state =
      nir_load_smp_state_pco(b,
                             ROGUE_NUM_TEXSTATE_DWORDS,
                             smp_elem,
                             .desc_set = smp_desc_set,
                             .binding = smp_binding,
                             /*
                              * apple-g4p (2026-12-01): the A8 has no gather form (pco_nir.c emulates gathers with
                              * texel-centre samples); a tg4 left raw (cube shadow) takes the normal words: the gather
                              * words hold a border colour there (pco_data.h), not sampler state
                              */
                             .flags = tex->op == nir_texop_tg4 && !(ctx->apple_usc));

   params.tex_state = tex_state;
   params.smp_state = smp_state;

   bool is_cube_array = tex->sampler_dim == GLSL_SAMPLER_DIM_CUBE &&
                        tex->is_array;
   bool is_2d_view_of_3d = false;
   nir_def *apple_layer = NULL, *apple_layer_stride = NULL; /* 2D arrays: the layer address offset's parts */

   /* Special case, override buffers to be 2D. */
   if ((tex->op == nir_texop_txf || tex->op == nir_texop_txf_ms) &&
       tex->sampler_dim == GLSL_SAMPLER_DIM_BUF) {
      assert(!tex_src_is_float(tex, nir_tex_src_coord));

      tex->sampler_dim = GLSL_SAMPLER_DIM_2D;
      params.sampler_dim = tex->sampler_dim;
      tex_srcs[nir_tex_src_coord] =
         nir_vec2(b,
                  nir_umod_imm(b, tex_srcs[nir_tex_src_coord], 8192),
                  nir_udiv_imm(b, tex_srcs[nir_tex_src_coord], 8192));
   } else if (data->common.image_2d_view_of_3d && tex->op != nir_texop_lod &&
              tex->sampler_dim == GLSL_SAMPLER_DIM_2D && !tex->is_array && !(tex->backend_flags & APPLE_BUF2D)) {
      tex->sampler_dim = GLSL_SAMPLER_DIM_3D;
      params.sampler_dim = tex->sampler_dim;

      nir_def *tex_meta = nir_load_tex_meta_pco(b,
                                                PCO_IMAGE_META_COUNT,
                                                tex_elem,
                                                .desc_set = tex_desc_set,
                                                .binding = tex_binding);

      nir_def *z_slice = nir_channel(b, tex_meta, PCO_IMAGE_META_Z_SLICE);

      if (tex_src_is_float(tex, nir_tex_src_coord))
         z_slice = nir_i2f32(b, z_slice);

      tex_srcs[nir_tex_src_coord] =
         nir_pad_vector(b, tex_srcs[nir_tex_src_coord], 3);
      tex_srcs[nir_tex_src_coord] =
         nir_vector_insert_imm(b, tex_srcs[nir_tex_src_coord], z_slice, 2);

      is_2d_view_of_3d = true;
   }

   assert((BITSET_TEST(tex_src_set, nir_tex_src_bias) +
           BITSET_TEST(tex_src_set, nir_tex_src_lod) +
           BITSET_TEST(tex_src_set, nir_tex_src_ddx)) < 2);

   bool lod_set = false;
   if (BITSET_TEST(tex_src_set, nir_tex_src_bias)) {
      params.lod_bias = tex_src_is_float(tex, nir_tex_src_bias)
                           ? tex_srcs[nir_tex_src_bias]
                           : nir_i2f32(b, tex_srcs[nir_tex_src_bias]);

      lod_set = true;
      BITSET_CLEAR(tex_src_set, nir_tex_src_bias);
   } else if (BITSET_TEST(tex_src_set, nir_tex_src_lod)) {
      params.lod_replace = tex_src_is_float(tex, nir_tex_src_lod)
                              ? tex_srcs[nir_tex_src_lod]
                              : nir_i2f32(b, tex_srcs[nir_tex_src_lod]);

      lod_set = true;
      BITSET_CLEAR(tex_src_set, nir_tex_src_lod);
   } else if (BITSET_TEST(tex_src_set, nir_tex_src_ddx)) {
      assert(BITSET_TEST(tex_src_set, nir_tex_src_ddy));
      assert(tex_src_is_float(tex, nir_tex_src_ddx) &&
             tex_src_is_float(tex, nir_tex_src_ddy));

      params.lod_ddx = tex_srcs[nir_tex_src_ddx];
      params.lod_ddy = tex_srcs[nir_tex_src_ddy];

      if (is_2d_view_of_3d) {
         params.lod_ddx = nir_pad_vector(b, params.lod_ddx, 3);
         params.lod_ddx =
            nir_vector_insert_imm(b, params.lod_ddx, nir_imm_int(b, 0), 2);

         params.lod_ddy = nir_pad_vector(b, params.lod_ddy, 3);
         params.lod_ddy =
            nir_vector_insert_imm(b, params.lod_ddy, nir_imm_int(b, 0), 2);
      }

      lod_set = true;
      BITSET_CLEAR(tex_src_set, nir_tex_src_ddx);
      BITSET_CLEAR(tex_src_set, nir_tex_src_ddy);
   }

   /* Disable integer coordinate support if LOD is present due to lack of
    * clamping in this scenario.
    */
   if (lod_set)
      hw_int_support = false;

   nir_def *float_coords;
   nir_def *int_coords;
   nir_def *float_array_index;
   nir_def *int_array_index;
   nir_def *tex3d_max = NULL; /* APPLE_TEX3D: the last slice (the override path) */
   nir_def *tex3d_wrap = NULL; /* APPLE_TEX3D: the R address mode (apple_wrap_slice()) */
   process_coords(b,
                  tex->is_array && tex->op != nir_texop_lod,
                  tex_src_is_float(tex, nir_tex_src_coord),
                  tex_srcs[nir_tex_src_coord],
                  &float_coords,
                  &int_coords,
                  &float_array_index,
                  &int_array_index);

   bool use_int_coords = !tex_src_is_float(tex, nir_tex_src_coord) &&
                         hw_int_support;

   params.int_mode = use_int_coords,

   assert(BITSET_TEST(tex_src_set, nir_tex_src_coord));
   if (BITSET_TEST(tex_src_set, nir_tex_src_coord)) {
      params.coords = use_int_coords ? int_coords : float_coords;
      BITSET_CLEAR(tex_src_set, nir_tex_src_coord);
   }

   nir_def *proj = NULL;
   if (BITSET_TEST(tex_src_set, nir_tex_src_projector)) {
      assert(tex_src_is_float(tex, nir_tex_src_projector));
      proj = tex_srcs[nir_tex_src_projector];
      params.proj = use_int_coords ? nir_f2i32(b, proj) : proj;
      BITSET_CLEAR(tex_src_set, nir_tex_src_projector);
   }

   if (tex->op == nir_texop_tg4) {
      assert(!lod_set);
      params.lod_replace = nir_imm_int(b, 0);
      lod_set = true;
   }

   /*
    * apple-g4p (2026-12-20): not on the A8: the forced 0 bias selects the per-pixel bias form (pco_apple_tex.c 0998 /
    * 09d8), which runs at half the rate; the slice coordinate is constant, so the implicit level is the same. With
    * image_2d_view_of_3d on (Zink) every 2D sample came here: glperf's textured draws halved when the bias form became
    * the default (c22, 12-16: 3069 -> 1454 /s at 1024 x 1024). G4P_KEEPBIAS0=1: forced (old).
    */
   if (!lod_set && is_2d_view_of_3d && !(ctx->apple_usc && !g4p_opt(KEEPBIAS0))) {
      params.lod_bias = nir_imm_int(b, 0);
      lod_set = true;
   }

   /*
    * apple-g4p (9.69): array layers (and the cube faces / 3D slices lowered to them) by texture address override, as
    * iOS samples arrays (re/A8-GPU-MODEL.md P1); with
    */
   if (tex->is_array && tex->op != nir_texop_lod && ctx->apple_usc &&
       !use_int_coords && tex->op != nir_texop_txd) {
      /*
       * apple-g4p (9.69, probe P1): the layer by texture address override, as iOS samples arrays and as Rogue's
       * path below: address = state base + layer x layer size (bytes; no tall state). Default;
       */
      nir_def *array_max =
         usclib_tex_state_array_max_m(b, tex_state, nir_channel(b, tex_meta, PCO_IMAGE_META_BUFFER_ELEMS));
      /* a 3D sample (APPLE_TEX3D): the slice coordinate is unfloored, the nearest slice is floor(r x depth), wrapped */
      nir_def *li = (tex->backend_flags & APPLE_TEX3D) ? nir_f2i32(b, nir_ffloor(b, float_array_index)) : int_array_index;
      if ((tex->backend_flags & APPLE_TEX3D) && smp_desc_set != ~0u)
         tex3d_wrap = nir_ubitfield_extract_imm(b, nir_load_smp_meta_pco(b, 1, smp_elem, .desc_set = smp_desc_set,
                                                                         .binding = smp_binding,
                                                                         .component = PCO_SAMPLER_META_RSVD0), 2, 2);
      nir_def *layer = apple_wrap_slice(b, li, array_max, tex3d_wrap);
      /* a cube face layer (cube x 6 + face, pco_nir.c): the cube clamped to the last one, the face kept */
      if (tex->backend_flags & APPLE_CUBEFACE)
         layer = nir_umin(b, nir_imax(b, li, nir_imm_int(b, 0)),
                          nir_iadd(b, nir_iadd_imm(b, array_max, -5), nir_umod_imm(b, nir_imax(b, li, nir_imm_int(b, 0)), 6)));
      if (is_cube_array)
         layer = nir_imul_imm(b, layer, 6);
      tex3d_max = array_max;
      apple_layer = layer;
      apple_layer_stride = nir_channel(b, tex_meta, PCO_IMAGE_META_LAYER_SIZE);
      nir_def *offset = nir_imul(b, layer, nir_channel(b, tex_meta, PCO_IMAGE_META_LAYER_SIZE));
      nir_def *base_addr = usclib_tex_state_address(b, tex_state);
      nir_def *addr = nir_uadd64_32(b, nir_channel(b, base_addr, 0), nir_channel(b, base_addr, 1), offset);
      params.addr_lo = nir_channel(b, addr, 0);
      params.addr_hi = nir_channel(b, addr, 1);
      data->common.uses.usclib = true;
   } else if (tex->is_array && tex->op != nir_texop_lod && ctx->apple_usc) {
      nir_def *array_max =
         usclib_tex_state_array_max_m(b, tex_state, nir_channel(b, tex_meta, PCO_IMAGE_META_BUFFER_ELEMS));
      nir_def *layer = nir_iclamp(b, int_array_index, nir_imm_int(b, 0), array_max);
      if (is_cube_array)
         layer = nir_imul_imm(b, layer, 6);
      nir_def *layer_meta = nir_channel(b, tex_meta, PCO_IMAGE_META_LAYER_SIZE);
      nir_def *elems_meta = nir_channel(b, tex_meta, PCO_IMAGE_META_BUFFER_ELEMS);
      nir_def *c = params.coords;
      if (use_int_coords) {
         nir_def *rows = nir_bcsel(b, nir_ine_imm(b, nir_iand_imm(b, layer_meta, 0x80000000), 0),
                                   nir_iand_imm(b, layer_meta, 0x7fffffff), nir_imm_int(b, 0));
         nir_def *y = nir_iadd(b, nir_channel(b, c, 1), nir_imul(b, layer, rows));
         params.coords = nir_vector_insert_imm(b, c, y, 1);
      } else {
         nir_def *v = usclib_apple_tall_v(b, tex_state, layer_meta, elems_meta, nir_channel(b, c, 1), layer);
         params.coords = nir_vector_insert_imm(b, c, v, 1);
      }
      data->common.uses.usclib = true;
   } else if (tex->is_array && tex->op != nir_texop_lod) {
      if (hw_array_support) {
         params.array_index = int_array_index;
         UNREACHABLE("Hardware support for array indexing not implemented");
      } else {
         nir_def *array_index = int_array_index;
         assert(array_index);

         nir_def *array_max =
            usclib_tex_state_array_max_m(b, tex_state, nir_channel(b, tex_meta, PCO_IMAGE_META_BUFFER_ELEMS));
         array_index = nir_iclamp(b, array_index, nir_imm_int(b, 0), array_max);
         if (is_cube_array)
            array_index = nir_imul_imm(b, array_index, 6);

         nir_def *tex_meta = nir_load_tex_meta_pco(b,
                                                   PCO_IMAGE_META_COUNT,
                                                   tex_elem,
                                                   .desc_set = tex_desc_set,
                                                   .binding = tex_binding);

         nir_def *array_stride =
            nir_channel(b, tex_meta, PCO_IMAGE_META_LAYER_SIZE);

         nir_def *array_offset = nir_imul(b, array_index, array_stride);

         nir_def *base_addr = usclib_tex_state_address(b, tex_state);
         nir_def *base_addr_lo = nir_channel(b, base_addr, 0);
         nir_def *base_addr_hi = nir_channel(b, base_addr, 1);

         nir_def *addr =
            nir_uadd64_32(b, base_addr_lo, base_addr_hi, array_offset);

         params.addr_lo = nir_channel(b, addr, 0);
         params.addr_hi = nir_channel(b, addr, 1);

         data->common.uses.usclib = true;
      }
   }

   if (BITSET_TEST(tex_src_set, nir_tex_src_offset)) {
      params.offset = tex_srcs[nir_tex_src_offset];
      BITSET_CLEAR(tex_src_set, nir_tex_src_offset);
   }

   if (BITSET_TEST(tex_src_set, nir_tex_src_ms_index)) {
      params.ms_index = tex_srcs[nir_tex_src_ms_index];
      /*
       * apple-g4p (2026-12-01, experiment, G4P_MSPERM=hex): the stored 4x surface's sample order is not known
       * (re/MSAA-A8.md section 3): sample s is fetched as nibble s of the value (read right to left: G4P_MSPERM=3210 is the identity, 0123 reverses), to find
       * the order that matches the rasterizer's positions (GLES3.1 texture.multisample.samples_4.sample_position)
       */
      const char *perm = ctx->apple_usc ? g4p_opt(MSPERM) : NULL;
      if (perm && params.ms_index->bit_size == 32) {
         const uint32_t pv = (uint32_t)strtoul(perm, NULL, 16);
         params.ms_index = nir_iand_imm(b, nir_ushr(b, nir_imm_int(b, pv), nir_ishl_imm(b, nir_iand_imm(b, params.ms_index, 7), 2)), 15);
      }
      BITSET_CLEAR(tex_src_set, nir_tex_src_ms_index);
   }

   /* Shadow comparator. */
   nir_def *comparator = NULL;
   if (BITSET_TEST(tex_src_set, nir_tex_src_comparator)) {
      comparator = tex_srcs[nir_tex_src_comparator];

      if (proj)
         comparator = nir_fdiv(b, comparator, proj);

      BITSET_CLEAR(tex_src_set, nir_tex_src_comparator);
   }

   assert(BITSET_IS_EMPTY(tex_src_set));

   /*
    * apple-g4p (2026-12-01): textureQueryLod computed in the shader. The A8 encoder has no sample-information form:
    * pco's smp.coeffs was emitted as a plain sample, and its result vector did not even allocate (every Vulkan
    * glsl.texture_functions.query.texturequerylod.* fragment case: "register allocation failed", pipeline skipped).
    * lambda' = log2(rho), rho the larger length of the coordinate derivatives scaled by the view's base size
    * (isotropic, as apple_lower_txd_array / Rogue's lower_txd; cube: the face coordinates of the major axis); the level
    * is lambda' clamped by the sampler's min / max LOD (sampler word 0, 4.6 fixed point; quirk 51025's +0.5 of a
    * nearest mip filter taken off) and by the view's levels, rounded for a nearest mip filter (ceil(l + 0.5) - 1).
    */
   if (tex->op == nir_texop_lod && ctx->apple_usc && float_coords->bit_size == 32 &&
       (tex->sampler_dim == GLSL_SAMPLER_DIM_1D || tex->sampler_dim == GLSL_SAMPLER_DIM_2D ||
        tex->sampler_dim == GLSL_SAMPLER_DIM_3D || tex->sampler_dim == GLSL_SAMPLER_DIM_CUBE)) {
      const bool cube = tex->sampler_dim == GLSL_SAMPLER_DIM_CUBE;
      const unsigned nsp = tex->sampler_dim == GLSL_SAMPLER_DIM_1D ? 1 : tex->sampler_dim == GLSL_SAMPLER_DIM_2D ? 2 : 3;
      nir_def *c = nir_trim_vector(b, float_coords, nsp);
      if (cube) {
         /* the two minor components over the major one, halved: the face's [0, 1] coordinates up to a constant */
         nir_def *x = nir_channel(b, c, 0), *y = nir_channel(b, c, 1), *z = nir_channel(b, c, 2);
         nir_def *ax = nir_fabs(b, x), *ay = nir_fabs(b, y), *az = nir_fabs(b, z);
         nir_def *xmaj = nir_iand(b, nir_fge(b, ax, ay), nir_fge(b, ax, az));
         nir_def *ymaj = nir_iand(b, nir_inot(b, xmaj), nir_fge(b, ay, az));
         nir_def *ma = nir_bcsel(b, xmaj, ax, nir_bcsel(b, ymaj, ay, az));
         nir_def *sa = nir_bcsel(b, xmaj, y, x), *sb = nir_bcsel(b, nir_ior(b, xmaj, ymaj), z, y);
         nir_def *h = nir_fdiv(b, nir_imm_float(b, 0.5f), ma);
         c = nir_vec2(b, nir_fmul(b, sa, h), nir_fmul(b, sb, h));
      }
      const unsigned nd = cube ? 2 : nsp;
      data->common.uses.usclib = true;
      nir_def *size_comps = usclib_tex_state_size_m(b, tex_state, nir_channel(b, tex_meta, PCO_IMAGE_META_BUFFER_ELEMS),
                                                    nir_channel(b, tex_meta, PCO_IMAGE_META_LAYER_SIZE),
                                                    nir_imm_int(b, MAX2(nd, 2)), nir_imm_int(b, tex->sampler_dim),
                                                    nir_imm_bool(b, false), nir_imm_bool(b, false), nir_imm_int(b, 0));
      nir_def *size = nir_i2f32(b, nir_imax(b, nir_trim_vector(b, size_comps, nd), nir_imm_int(b, 1)));
      nir_def *dx = nir_fmul(b, nir_ddx(b, c), size), *dy = nir_fmul(b, nir_ddy(b, c), size);
      nir_def *rho2 = nir_fmax(b, nir_fdot(b, dx, dx), nir_fdot(b, dy, dy));
      /* a zero footprint: a large negative LOD (the test's bound is -maxSamplerLodBias), not -inf / NaN */
      nir_def *lambda = nir_fmax(b, nir_fmul_imm(b, nir_flog2(b, rho2), 0.5f), nir_imm_float(b, -1000.0f));
      nir_def *w0 = nir_channel(b, smp_state, 0), *w1 = nir_channel(b, smp_state, 1);
      lambda = nir_fadd(b, lambda, pco_apple_smp_lod_bias(b, w0));
      nir_def *mipf = nir_i2b(b, nir_iand_imm(b, w1, 1u << (40 - 32)));
      nir_def *minl = nir_ubitfield_extract_imm(b, w0, 13, 10);
      nir_def *maxl = nir_ior(b, nir_ushr_imm(b, w0, 23), nir_ishl_imm(b, nir_iand_imm(b, w1, 1), 9));
      nir_def *minf = nir_fmul_imm(b, nir_u2f32(b, minl), 1.0f / 64.0f /* 4.6 */);
      nir_def *maxf = nir_fmul_imm(b, nir_u2f32(b, maxl), 1.0f / 64.0f /* 4.6 */);
      if (PVR_HAS_QUIRK(ctx->dev_info, 51025)) {
         nir_def *bias = nir_bcsel(b, mipf, nir_imm_float(b, 0.0f), nir_imm_float(b, 0.5f));
         minf = nir_fmax(b, nir_fsub(b, minf, bias), nir_imm_float(b, 0.0f));
         maxf = nir_fmax(b, nir_fsub(b, maxf, bias), nir_imm_float(b, 0.0f));
      }
      nir_def *levels = usclib_tex_state_levels_m(b, tex_state, nir_channel(b, tex_meta, PCO_IMAGE_META_BUFFER_ELEMS));
      nir_def *last = nir_u2f32(b, nir_imax(b, nir_iadd_imm(b, levels, -1), nir_imm_int(b, 0)));
      nir_def *l = nir_fmin(b, nir_fmax(b, lambda, minf), maxf);
      l = nir_fmin(b, nir_fmax(b, l, nir_imm_float(b, 0.0f)), last);
      nir_def *ln = nir_fmin(b, nir_fmax(b, nir_fadd_imm(b, nir_fceil(b, nir_fadd_imm(b, l, 0.5f)), -1.0f),
                                         nir_imm_float(b, 0.0f)), last);
      nir_def *result = nir_vec2(b, nir_bcsel(b, mipf, l, ln), lambda);
      nir_def_rewrite_uses(&tex->def, result);
      return true;
   }

   /*
    * apple-g4p (2026-12-11): clamp to border emulated in ordinary samples (the A8 samples it as clamp to edge, its
    * border table is not known): result = P E + (1 - P) B, E the clamp-to-edge sample, B the border colour (meta
    * PCO_SAMPLER_META_APPLE_BORDER), P the product over the border axes of the in-range weight of the footprint at the
    * sampled level(s). P computed before the sample (only it is live across it), the blend after it in a branch.
    */
   const nir_alu_type bbase = nir_alu_type_get_base_type(tex->dest_type);
   nir_def *bfac = NULL;
   if (ctx->apple_usc && !g4p_opt(NOBORDEREMU) && !(pco_apple_extras_off & PCO_APPLE_EXTRA_BORDER) && !tex->is_shadow &&
       !(tex->backend_flags & (APPLE_GATHER | APPLE_BUF2D | APPLE_CUBEFACE)) && smp_desc_set != ~0u &&
       (tex->op == nir_texop_tex || tex->op == nir_texop_txb || tex->op == nir_texop_txl ||
        tex->op == nir_texop_txd) &&
       (orig_dim == GLSL_SAMPLER_DIM_1D || orig_dim == GLSL_SAMPLER_DIM_2D ||
        (orig_dim == GLSL_SAMPLER_DIM_3D && !tex->is_array)) && !use_int_coords &&
       float_coords && float_coords->bit_size == 32 && tex->def.bit_size == 32 &&
       (bbase == nir_type_float || bbase == nir_type_uint || bbase == nir_type_int)) {
      pco_apple_border_emitted++;
      pco_apple_extras_used |= PCO_APPLE_EXTRA_BORDER;
      nir_def *fmeta = nir_load_smp_meta_pco(b, 1, smp_elem, .desc_set = smp_desc_set, .binding = smp_binding,
                                             .component = PCO_SAMPLER_META_RSVD0);
      /* samplers with no axis in clamp-to-border mode: a branch, none of the rest (registers: the A8 has 32) */
      nir_push_if(b, nir_ine_imm(b, nir_iand_imm(b, fmeta, 0x1fu << PCO_SAMPLER_META_APPLE_BORDER_AXES_SHIFT), 0));
      /* a native 3D sample (APPLE_NATIVE): all three axes; a 3D one lowered to slices (APPLE_TEX3D): U and V */
      const bool is3d = orig_dim == GLSL_SAMPLER_DIM_3D;
      const unsigned nax = orig_dim == GLSL_SAMPLER_DIM_1D ? 1 : is3d ? 3 : 2;
      nir_def *size0 = usclib_tex_state_size_m(b, tex_state, nir_channel(b, tex_meta, PCO_IMAGE_META_BUFFER_ELEMS),
                                               nir_channel(b, tex_meta, PCO_IMAGE_META_LAYER_SIZE),
                                               nir_imm_int(b, is3d ? 3 : 2),
                                               nir_imm_int(b, is3d ? GLSL_SAMPLER_DIM_3D : GLSL_SAMPLER_DIM_2D),
                                               nir_imm_bool(b, false), nir_imm_bool(b, false), nir_imm_int(b, 0));
      data->common.uses.usclib = true;
      nir_def *n0[3], *t0[3];
      for (unsigned a = 0; a < nax; a++) {
         n0[a] = nir_u2f32(b, nir_umax(b, nir_channel(b, size0, a), nir_imm_int(b, 1)));
         t0[a] = nir_channel(b, float_coords, a);
         if (proj)
            t0[a] = nir_fdiv(b, t0[a], proj);
      }
      /*
       * the level of detail as the sampler takes it: the explicit one, else from the gradients (textureGrad) or the
       * fragment's derivatives (+ bias), scaled by the base size (isotropic, as textureQueryLod above); clamped by
       * the sampler's min / max LOD. Magnified (<= 0): the mag filter (meta RSVD0 bit 0), else the min filter (bit 1).
       */
      nir_def *lam = nir_imm_float(b, 0.0f);
      if (tex->op == nir_texop_txl && params.lod_replace) {
         lam = params.lod_replace;
      } else if (tex->op == nir_texop_txd ||
                 (b->shader->info.stage == MESA_SHADER_FRAGMENT &&
                  (tex->op == nir_texop_tex || tex->op == nir_texop_txb))) {
         nir_def *dxc[3], *dyc[3];
         for (unsigned a = 0; a < nax; a++) {
            nir_def *gx = tex->op == nir_texop_txd ? nir_channel(b, params.lod_ddx, a) : nir_ddx(b, t0[a]);
            nir_def *gy = tex->op == nir_texop_txd ? nir_channel(b, params.lod_ddy, a) : nir_ddy(b, t0[a]);
            dxc[a] = nir_fmul(b, gx, n0[a]);
            dyc[a] = nir_fmul(b, gy, n0[a]);
         }
         nir_def *dx = nir_vec(b, dxc, nax), *dy = nir_vec(b, dyc, nax);
         nir_def *rho2 = nir_fmax(b, nir_fdot(b, dx, dx), nir_fdot(b, dy, dy));
         lam = nir_fmax(b, nir_fmul_imm(b, nir_flog2(b, rho2), 0.5f), nir_imm_float(b, -1000.0f));
         if (tex->op == nir_texop_txb && params.lod_bias)
            lam = nir_fadd(b, lam, params.lod_bias);
      }
      nir_def *w0 = nir_channel(b, smp_state, 0), *w1 = nir_channel(b, smp_state, 1);
      lam = nir_fadd(b, lam, pco_apple_smp_lod_bias(b, w0));
      /* non_normalized_coords, bit 49 */
      nir_def *texels = nir_ine_imm(b, nir_iand_imm(b, w1, 1u << (49 - 32)), 0);
      nir_def *mipf = nir_i2b(b, nir_iand_imm(b, w1, 1u << (40 - 32)));
      nir_def *minf = nir_fmul_imm(b, nir_u2f32(b, nir_ubitfield_extract_imm(b, w0, 13, 10)), 1.0f / 64.0f);
      nir_def *maxf = nir_fmul_imm(b, nir_u2f32(b, nir_ior(b, nir_ushr_imm(b, w0, 23), nir_ishl_imm(b, nir_iand_imm(b, w1, 1), 9))),
                                   1.0f / 64.0f);
      if (PVR_HAS_QUIRK(ctx->dev_info, 51025)) {
         nir_def *bias = nir_bcsel(b, mipf, nir_imm_float(b, 0.0f), nir_imm_float(b, 0.5f));
         minf = nir_fmax(b, nir_fsub(b, minf, bias), nir_imm_float(b, 0.0f));
         maxf = nir_fmax(b, nir_fsub(b, maxf, bias), nir_imm_float(b, 0.0f));
      }
      lam = nir_fmin(b, nir_fmax(b, lam, minf), maxf);
      nir_def *linear = nir_ine_imm(b, nir_iand(b, fmeta, nir_bcsel(b, nir_fle_imm(b, lam, 0.0f), nir_imm_int(b, 1),
                                                                     nir_imm_int(b, 2))), 0);
      if (bbase != nir_type_float)
         linear = nir_imm_false(b);
      nir_def *levels = usclib_tex_state_levels_m(b, tex_state, nir_channel(b, tex_meta, PCO_IMAGE_META_BUFFER_ELEMS));
      nir_def *last = nir_u2f32(b, nir_imax(b, nir_iadd_imm(b, levels, -1), nir_imm_int(b, 0)));
      nir_def *lc = nir_fmin(b, nir_fmax(b, lam, nir_imm_float(b, 0.0f)), last);
      nir_def *dl = nir_ffloor(b, lc);
      nir_def *dn = nir_fmin(b, nir_fmax(b, nir_fadd_imm(b, nir_fceil(b, nir_fadd_imm(b, lc, 0.5f)), -1.0f),
                                         nir_imm_float(b, 0.0f)), last);
      nir_def *d0 = nir_bcsel(b, mipf, dl, dn);
      nir_def *d1 = nir_bcsel(b, mipf, nir_fmin(b, nir_fadd_imm(b, dl, 1.0f), last), dn);
      nir_def *fr = nir_bcsel(b, mipf, nir_fsub(b, lc, dl), nir_imm_float(b, 0.0f));
      /* the second level only between two (a linear mip filter, a fraction): a branch */
      nir_def *off = params.offset;
      nir_def *p0 = apple_border_level(b, d0, nax, n0, t0, off, fmeta, linear, texels);
      nir_push_if(b, nir_fneu_imm(b, fr, 0.0f));
      nir_def *p1 = apple_border_level(b, d1, nax, n0, t0, off, fmeta, linear, texels);
      nir_def *pm = nir_ffma(b, nir_fsub(b, p1, p0), fr, p0);
      nir_pop_if(b, NULL);
      nir_def *p = nir_if_phi(b, pm, p0);
      /* a null image (nullDescriptor: an all-zero state, no guard on the A8, pco_nir.c) returns what it returns */
      nir_def *null_img = nir_ieq_imm(b, nir_ior(b, nir_channel(b, tex_state, 0), nir_channel(b, tex_state, 1)), 0);
      p = nir_bcsel(b, null_img, nir_imm_float(b, 1.0f), p);
      nir_push_else(b, NULL);
      nir_def *one = nir_imm_float(b, 1.0f);
      nir_pop_if(b, NULL);
      bfac = nir_if_phi(b, p, one);
   }

   nir_def *result;
   nir_intrinsic_instr *smp;
   switch (tex->op) {
   case nir_texop_lod:
      params.sample_coeffs = true;
      smp = pco_emit_nir_smp(b, &params);
      result =
         lower_tex_query_lod(b, float_coords, &smp->def, &params, data, ctx);
      break;

   case nir_texop_txf:
   case nir_texop_txf_ms:
      params.nncoords = !use_int_coords;
      FALLTHROUGH;

   case nir_texop_tex:
   case nir_texop_txb:
   case nir_texop_txd:
   case nir_texop_txl:
      params.sample_components = tex->def.num_components;
      smp = pco_emit_nir_smp(b, &params);
      result = &smp->def;
      break;

   case nir_texop_tg4:
      params.sample_raw = true;
      params.sample_components = tex->component + 1;
      smp = pco_emit_nir_smp(b, &params);
      result = lower_tex_gather(b, tex, &smp->def);
      break;

   default:
      UNREACHABLE("");
   }

   nir_intrinsic_set_access(smp, (enum gl_access_qualifier)(tex->backend_flags & ~(APPLE_TEX3D | APPLE_BUF2D | APPLE_GATHER | APPLE_CUBEFACE | APPLE_FACEPATH)));

   /* apple-g4p (2026-12-01): a gather's texel centre outside a clamp-to-border axis (apple_gather_border_hit) */
   nir_def *border_hit = NULL, *border = NULL;
   if (ctx->apple_usc && (tex->backend_flags & APPLE_GATHER) && !(tex->backend_flags & APPLE_CUBEFACE) && tex->is_shadow && tex->op == nir_texop_txl &&
       smp_desc_set != ~0u && float_coords && float_coords->bit_size == 32 && result->bit_size == 32) {
      nir_def *axes = nir_load_smp_meta_pco(b, 1, smp_elem, .desc_set = smp_desc_set, .binding = smp_binding,
                                            .component = PCO_SAMPLER_META_RSVD0);
      border_hit = apple_gather_border_hit(b, float_coords, axes);
      border = nir_load_smp_meta_pco(b, 1, smp_elem, .desc_set = smp_desc_set, .binding = smp_binding,
                                     .component = PCO_SAMPLER_META_APPLE_BORDER);
   }

   if (tex->is_shadow) {
      /* a depth border: the border's first component is the texel the comparator is compared with */
      if (border_hit) {
         nir_def *comps[NIR_MAX_VEC_COMPONENTS];
         for (unsigned c = 0; c < result->num_components; c++)
            comps[c] = nir_bcsel(b, border_hit, border, nir_channel(b, result, c));
         result = nir_vec(b, comps, result->num_components);
      }
      nir_def *compare_op =
         nir_load_smp_meta_pco(b,
                               1,
                               smp_elem,
                               .desc_set = smp_desc_set,
                               .binding = smp_binding,
                               .component = PCO_SAMPLER_META_COMPARE_OP);

      /*
       * From the Vulkan 1.4.339 spec, 17.2.4. Depth Compare Operation:
       *
       * "If the image being sampled has an unsigned normalized fixed-point
       * format, then Dref is clamped to [0,1] before the compare operation."
       *
       * -> Clamp the comparator to the range 0.0 - 1.0 for unorm formats.
       */

      nir_def *pck_info = nir_channel(b, tex_meta, PCO_IMAGE_META_PCK_INFO);
      nir_def *is_unorm = nir_ubitfield_extract_imm(b, pck_info, 8, 1);
      is_unorm = nir_ine_imm(b, is_unorm, 0);

      comparator = nir_bcsel(b, is_unorm, nir_fsat(b, comparator), comparator);

      if (ctx->apple_usc) {
         result = apple_tex_shadow(b, result, comparator, compare_op);
         /*
          * apple-g4p (9.69): linear shadow filtering compares each texel, then filters (PCF); the compare above
          * filtered first (0 / 1 only). With a linear sampler (meta RSVD0, pvr_arch_sampler.c): four samples at the
          * texel centres around the coordinate at the sample's level (a linear sample at a centre is that texel),
          * each compared, blended by the bilinear weights. 2D / 2D arrays (and the cube faces lowered to them).
          */
         /*
          * not for a gather's texel-centre samples (APPLE_GATHER): a gather does not filter. 2026-12-22: also the 2D
          * samples taken as 3D at the view's slice (image_2d_view_of_3d, which Zink enables): every GL 2D shadow
          * sample, so the PCF never ran there (GLES3 texture.shadow.2d.* Warn, 0 / 1 results only). G4P_PCF2DONLY=1:
          * not (old).
          */
         if ((tex->sampler_dim == GLSL_SAMPLER_DIM_2D || (is_2d_view_of_3d && !g4p_opt(PCF2DONLY))) &&
             !use_int_coords &&
             !(tex->backend_flags & APPLE_GATHER) &&
             (tex->op == nir_texop_tex || tex->op == nir_texop_txb || tex->op == nir_texop_txl) &&
             params.coords->bit_size == 32) {
            nir_def *fmeta = nir_load_smp_meta_pco(b, 1, smp_elem, .desc_set = smp_desc_set, .binding = smp_binding,
                                                   .component = PCO_SAMPLER_META_RSVD0);
            nir_def *linear = nir_ine_imm(b, nir_iand_imm(b, fmeta, 3), 0);
            /*
             * 2026-12-18: the filter of the level of detail: magnified (<= 0) the mag filter (bit 0), else the min
             * filter (bit 1), as the 3D slices below. Either linear filtered every pixel (GLES3 shadow.2d_array
             * nearest_mipmap_nearest.*: min nearest, mag linear). G4P_SHADOWPCFANY=1: either (old).
             */
            nir_def *pcf_lam = NULL;
            if (!g4p_opt(SHADOWPCFANY)) {
               nir_def *lam = NULL;
               if (tex->op == nir_texop_txl && params.lod_replace) {
                  lam = params.lod_replace;
               } else if (b->shader->info.stage == MESA_SHADER_FRAGMENT) {
                  nir_def *size0 = usclib_tex_state_size_m(b, tex_state, nir_channel(b, tex_meta, PCO_IMAGE_META_BUFFER_ELEMS),
                                                           nir_channel(b, tex_meta, PCO_IMAGE_META_LAYER_SIZE),
                                                           nir_imm_int(b, 2), nir_imm_int(b, GLSL_SAMPLER_DIM_2D),
                                                           nir_imm_bool(b, false), nir_imm_bool(b, false), nir_imm_int(b, 0));
                  data->common.uses.usclib = true;
                  nir_def *dxc[2], *dyc[2];
                  for (unsigned a = 0; a < 2; a++) {
                     nir_def *n = nir_u2f32(b, nir_umax(b, nir_channel(b, size0, a), nir_imm_int(b, 1)));
                     nir_def *c = nir_channel(b, params.coords, a);
                     dxc[a] = nir_fmul(b, nir_ddx(b, c), n);
                     dyc[a] = nir_fmul(b, nir_ddy(b, c), n);
                  }
                  nir_def *dx = nir_vec(b, dxc, 2), *dy = nir_vec(b, dyc, 2);
                  nir_def *rho2 = nir_fmax(b, nir_fdot(b, dx, dx), nir_fdot(b, dy, dy));
                  lam = nir_fmax(b, nir_fmul_imm(b, nir_flog2(b, rho2), 0.5f), nir_imm_float(b, -1000.0f));
                  if (tex->op == nir_texop_txb && params.lod_bias)
                     lam = nir_fadd(b, lam, params.lod_bias);
               }
               if (lam && !g4p_opt(PCFLEVEL0)) {
                  /* 2026-12-22: lambda clamped to the sampler's [minLod, maxLod] (meta RSVD1 / RSVD2), as the filter
                   * choice and the level use it */
                  nir_def *minl = nir_load_smp_meta_pco(b, 1, smp_elem, .desc_set = smp_desc_set,
                                                        .binding = smp_binding, .component = PCO_SAMPLER_META_RSVD1);
                  nir_def *maxl = nir_load_smp_meta_pco(b, 1, smp_elem, .desc_set = smp_desc_set,
                                                        .binding = smp_binding, .component = PCO_SAMPLER_META_RSVD2);
                  lam = nir_fadd(b, lam, pco_apple_smp_lod_bias(b, nir_channel(b, smp_state, 0)));
                  lam = nir_fmin(b, nir_fmax(b, lam, minl), maxl);
               }
               if (lam) {
                  nir_def *bit = nir_bcsel(b, nir_fle_imm(b, lam, 0.0f), nir_imm_int(b, 1), nir_imm_int(b, 2));
                  linear = nir_ine_imm(b, nir_iand(b, fmeta, bit), 0);
               }
               pcf_lam = lam;
            }
            /*
             * 2026-12-22: the level(s) of the clamped lambda (implicit-LOD fragment samples took level 0, txl the
             * nearest level): MIPMAP_NEAREST level ceil(lambda + 1/2) - 1, MIPMAP_LINEAR (meta RSVD0 bit 9) the PCF at
             * floor(lambda) and the next level blended by the fraction; both clamped to the view's last level.
             * G4P_PCFLEVEL0=1: old (level 0 / txl rounded).
             */
            nir_def *lvl[2], *lvl_w = NULL;
            if (pcf_lam && !g4p_opt(PCFLEVEL0)) {
               nir_def *nlev = usclib_tex_state_levels_m(b, tex_state,
                                                          nir_channel(b, tex_meta, PCO_IMAGE_META_BUFFER_ELEMS));
               data->common.uses.usclib = true;
               nir_def *q = nir_u2f32(b, nir_usub_sat(b, nlev, nir_imm_int(b, 1)));
               nir_def *l0 = nir_fmax(b, pcf_lam, nir_imm_float(b, 0.0f));
               nir_def *mlin = nir_ine_imm(b, nir_iand_imm(b, fmeta, 1u << 9), 0);
               nir_def *dn = nir_fmax(b, nir_fadd_imm(b, nir_fceil(b, nir_fadd_imm(b, pcf_lam, 0.5f)), -1.0f),
                                      nir_imm_float(b, 0.0f));
               nir_def *d1 = nir_fmin(b, nir_ffloor(b, l0), q);
               /* integer clamps too (defensive: a NaN lambda passes fmin / fmax) */
               nir_def *qi = nir_usub_sat(b, nlev, nir_imm_int(b, 1));
               lvl[0] = nir_umin(b, nir_f2u32(b, nir_bcsel(b, mlin, d1, nir_fmin(b, dn, q))), qi);
               lvl[1] = nir_umin(b, nir_f2u32(b, nir_fmin(b, nir_fadd_imm(b, d1, 1.0f), q)), qi);
               lvl_w = nir_bcsel(b, nir_iand(b, mlin, nir_flt(b, d1, q)), nir_ffract(b, l0), nir_imm_float(b, 0.0f));
            } else {
               lvl[0] = params.lod_replace
                           ? nir_f2u32(b, nir_fmax(b, nir_fround_even(b, params.lod_replace), nir_imm_float(b, 0)))
                           : nir_imm_int(b, 0);
               lvl[1] = NULL;
            }
            nir_def *pcfl[2] = { NULL, NULL };
            for (unsigned li = 0; li < 2 && lvl[li]; li++) {
               nir_def *level = lvl[li];
               nir_def *size = usclib_tex_state_size_m(b, tex_state, nir_channel(b, tex_meta, PCO_IMAGE_META_BUFFER_ELEMS),
                                                       nir_channel(b, tex_meta, PCO_IMAGE_META_LAYER_SIZE),
                                                       nir_imm_int(b, 2), nir_imm_int(b, GLSL_SAMPLER_DIM_2D),
                                                       nir_imm_bool(b, false), nir_imm_bool(b, false), level);
               data->common.uses.usclib = true;
               nir_def *w = nir_u2f32(b, nir_umax(b, nir_channel(b, size, 0), nir_imm_int(b, 1)));
               nir_def *h = nir_u2f32(b, nir_umax(b, nir_channel(b, size, 1), nir_imm_int(b, 1)));
               nir_def *tu = nir_fadd_imm(b, nir_fmul(b, nir_channel(b, params.coords, 0), w), -0.5f);
               nir_def *tv = nir_fadd_imm(b, nir_fmul(b, nir_channel(b, params.coords, 1), h), -0.5f);
               nir_def *i0 = nir_ffloor(b, tu), *j0 = nir_ffloor(b, tv);
               nir_def *fu = nir_fsub(b, tu, i0), *fv = nir_fsub(b, tv, j0);
               nir_def *t[4];
               for (unsigned k = 0; k < 4; k++) {
                  pco_smp_params p = params;
                  nir_def *u = nir_fdiv(b, nir_fadd_imm(b, i0, (k & 1) + 0.5f), w);
                  nir_def *v = nir_fdiv(b, nir_fadd_imm(b, j0, (k >> 1) + 0.5f), h);
                  p.coords = nir_vector_insert_imm(b, nir_vector_insert_imm(b, params.coords, u, 0), v, 1);
                  if ((tex->backend_flags & APPLE_CUBEFACE) && apple_layer && params.addr_lo &&
                      !g4p_opt(NOCUBESEAMPCF)) {
                     nir_def *dface;
                     p.coords = apple_cube_seam_texel(b, p.coords, apple_layer, w, h, &dface);
                     nir_def *a64 = nir_iadd(b, nir_pack_64_2x32_split(b, params.addr_lo, params.addr_hi),
                                             nir_i2i64(b, nir_imul(b, dface, apple_layer_stride)));
                     p.addr_lo = nir_unpack_64_2x32_split_x(b, a64);
                     p.addr_hi = nir_unpack_64_2x32_split_y(b, a64);
                  }
                  p.lod_bias = NULL;
                  p.lod_ddx = p.lod_ddy = NULL;
                  p.lod_replace = nir_u2f32(b, level);
                  if (lvl_w) /* (else level 0 or the explicit one: the hardware's bias applies) */
                     p.lod_replace = nir_fsub(b, p.lod_replace, pco_apple_smp_lod_bias(b, nir_channel(b, smp_state, 0)));
                  p.sample_components = 1;
                  nir_intrinsic_instr *s4 = pco_emit_nir_smp(b, &p);
                  nir_intrinsic_set_access(s4, (enum gl_access_qualifier)(tex->backend_flags & ~(APPLE_TEX3D | APPLE_BUF2D | APPLE_GATHER | APPLE_CUBEFACE | APPLE_FACEPATH)));
                  t[k] = nir_channel(b, apple_tex_shadow(b, nir_channel(b, &s4->def, 0), comparator, compare_op), 0);
               }
               /* a nearest filter (blending only between levels): the texel the sample falls in, weights 0 / 1 */
            nir_def *nu = nir_b2f32(b, nir_fge_imm(b, fu, 0.5f)), *nv = nir_b2f32(b, nir_fge_imm(b, fv, 0.5f));
            fu = nir_bcsel(b, linear, fu, nu);
            fv = nir_bcsel(b, linear, fv, nv);
            nir_def *top = apple_lerp(b, t[0], t[1], fu), *bot = apple_lerp(b, t[2], t[3], fu);
               pcfl[li] = apple_lerp(b, top, bot, fv);
            }
            nir_def *pcf = lvl_w ? apple_lerp(b, pcfl[0], pcfl[1], lvl_w) : pcfl[0];
            /* MIPMAP_LINEAR between two levels: compare per level, also with a nearest filter */
            if (lvl_w)
               linear = nir_ior(b, linear, nir_fneu_imm(b, lvl_w, 0.0f));
            nir_def *comps[NIR_MAX_VEC_COMPONENTS];
            for (unsigned u = 0; u < result->num_components; u++)
               comps[u] = nir_bcsel(b, linear, pcf, nir_channel(b, result, u));
            result = nir_vec(b, comps, result->num_components);
         }
      } else
         result = lower_tex_shadow(b, result, comparator, compare_op);
   }

   /*
    * apple-g4p (2026-12-22): seamless colour filtering on cube faces (APPLE_CUBEFACE: cube arrays, and cubes the native
    * form does not take). The hardware filters each face layer on its own (clamp to edge), so a footprint crossing a
    * face edge read the edge texels twice instead of the neighbour face (GLES31 texture.filtering.cube_array linear /
    * mipmap). As the shadow PCF above: the level(s) of lambda (the explicit level pco_nir.c apple_lower_tex_cube made,
    * clamped to the sampler's [minLod, maxLod]), the mag / min filter of lambda, four texel-centre samples per level,
    * moved to the neighbour face off the edges (apple_cube_seam_texel), blended by the bilinear weights (0 / 1:
    * nearest), two levels blended for a linear mip filter. G4P_NOCUBESEAMCOLOR=1: the hardware's sample (old).
    */
   /*
    * fragment shaders only (the level of the derivatives; vertex samples at a level take the hardware's): a vertex
    * shader indexing an array of cube-array samplers spilled 450 temporaries and was refused (GLES31
    * opaque_type_indexing ... vertex.samplercubearray: Timeout)
    */
   if ((tex->backend_flags & APPLE_CUBEFACE) && !(tex->backend_flags & APPLE_GATHER) && !tex->is_shadow && apple_layer && params.addr_lo &&
       b->shader->info.stage == MESA_SHADER_FRAGMENT && !use_int_coords && params.coords->bit_size == 32 && smp_desc_set != ~0u &&
       (tex->op == nir_texop_tex || tex->op == nir_texop_txb || tex->op == nir_texop_txl) &&
       nir_alu_type_get_base_type(tex->dest_type) == nir_type_float && !g4p_opt(NOCUBESEAMCOLOR) &&
       !(pco_apple_extras_off & PCO_APPLE_EXTRA_CUBE_SEAMS)) {
      /* counted with the clamp-to-border emulations: a stage refused with them is compiled again without
       * (pvr_arch_pipeline.c, pco_apple_extras_off; the hardware's per-face sample there) */
      pco_apple_border_emitted++;
      pco_apple_extras_used |= PCO_APPLE_EXTRA_CUBE_SEAMS;
      nir_def *fmeta = nir_load_smp_meta_pco(b, 1, smp_elem, .desc_set = smp_desc_set, .binding = smp_binding,
                                             .component = PCO_SAMPLER_META_RSVD0);
      nir_def *minl = nir_load_smp_meta_pco(b, 1, smp_elem, .desc_set = smp_desc_set, .binding = smp_binding,
                                            .component = PCO_SAMPLER_META_RSVD1);
      nir_def *maxl = nir_load_smp_meta_pco(b, 1, smp_elem, .desc_set = smp_desc_set, .binding = smp_binding,
                                            .component = PCO_SAMPLER_META_RSVD2);
      nir_def *lam = params.lod_replace ? params.lod_replace : nir_imm_float(b, 0.0f);
      lam = nir_fadd(b, lam, pco_apple_smp_lod_bias(b, nir_channel(b, smp_state, 0)));
      lam = nir_fmin(b, nir_fmax(b, lam, minl), maxl);
      nir_def *linear = nir_ine_imm(b, nir_iand(b, fmeta, nir_bcsel(b, nir_fle_imm(b, lam, 0.0f), nir_imm_int(b, 1),
                                                                    nir_imm_int(b, 2))), 0);
      nir_def *nlev = usclib_tex_state_levels_m(b, tex_state, nir_channel(b, tex_meta, PCO_IMAGE_META_BUFFER_ELEMS));
      data->common.uses.usclib = true;
      nir_def *qi = nir_usub_sat(b, nlev, nir_imm_int(b, 1));
      nir_def *q = nir_u2f32(b, qi);
      nir_def *l0 = nir_fmax(b, lam, nir_imm_float(b, 0.0f));
      nir_def *mlin = nir_ine_imm(b, nir_iand_imm(b, fmeta, 1u << 9), 0);
      nir_def *dn = nir_fmax(b, nir_fadd_imm(b, nir_fceil(b, nir_fadd_imm(b, lam, 0.5f)), -1.0f), nir_imm_float(b, 0.0f));
      nir_def *d1 = nir_fmin(b, nir_ffloor(b, l0), q);
      nir_def *lvl[2];
      lvl[0] = nir_umin(b, nir_f2u32(b, nir_bcsel(b, mlin, d1, nir_fmin(b, dn, q))), qi);
      lvl[1] = nir_umin(b, nir_f2u32(b, nir_fmin(b, nir_fadd_imm(b, d1, 1.0f), q)), qi);
      nir_def *lvl_w = nir_bcsel(b, nir_iand(b, mlin, nir_flt(b, d1, q)), nir_ffract(b, l0), nir_imm_float(b, 0.0f));
      /*
       * the taps of both levels first (ALU only): the samples only where one leaves its face, the hardware's sample
       * (at the same explicit level) otherwise. Unconditional, a fragment shader indexing four cube-array samplers
       * spilled 450 temporaries (GLES31 opaque_type_indexing ... fragment.samplercubearray: refused, Timeout).
       */
      nir_def *w[2], *h[2], *i0[2], *j0[2], *fu[2], *fv[2];
      nir_def *off = nir_imm_false(b);
      for (unsigned li = 0; li < 2; li++) {
         nir_def *size = usclib_tex_state_size_m(b, tex_state, nir_channel(b, tex_meta, PCO_IMAGE_META_BUFFER_ELEMS),
                                                 nir_channel(b, tex_meta, PCO_IMAGE_META_LAYER_SIZE),
                                                 nir_imm_int(b, 2), nir_imm_int(b, GLSL_SAMPLER_DIM_2D),
                                                 nir_imm_bool(b, false), nir_imm_bool(b, false), lvl[li]);
         w[li] = nir_u2f32(b, nir_umax(b, nir_channel(b, size, 0), nir_imm_int(b, 1)));
         h[li] = nir_u2f32(b, nir_umax(b, nir_channel(b, size, 1), nir_imm_int(b, 1)));
         nir_def *tu = nir_fadd_imm(b, nir_fmul(b, nir_channel(b, params.coords, 0), w[li]), -0.5f);
         nir_def *tv = nir_fadd_imm(b, nir_fmul(b, nir_channel(b, params.coords, 1), h[li]), -0.5f);
         i0[li] = nir_ffloor(b, tu);
         j0[li] = nir_ffloor(b, tv);
         fu[li] = nir_fsub(b, tu, i0[li]);
         fv[li] = nir_fsub(b, tv, j0[li]);
         /* a tap off the face: i0 < 0 or i0 + 1 > w - 1 (either axis); NaN coordinates count as off (the seam
          * helper keeps them on their face) */
         nir_def *in = nir_iand(b, nir_iand(b, nir_fge_imm(b, i0[li], 0.0f), nir_fge(b, w[li], nir_fadd_imm(b, i0[li], 2.0f))),
                                nir_iand(b, nir_fge_imm(b, j0[li], 0.0f), nir_fge(b, h[li], nir_fadd_imm(b, j0[li], 2.0f))));
         off = nir_ior(b, off, nir_inot(b, in));
      }
      nir_def *hw = result;
      nir_push_if(b, off);
      nir_def *fl[2];
      for (unsigned li = 0; li < 2; li++) {
         nir_def *level = lvl[li];
         nir_def *t[4];
         for (unsigned k = 0; k < 4; k++) {
            pco_smp_params p = params;
            nir_def *u = nir_fdiv(b, nir_fadd_imm(b, i0[li], (k & 1) + 0.5f), w[li]);
            nir_def *v = nir_fdiv(b, nir_fadd_imm(b, j0[li], (k >> 1) + 0.5f), h[li]);
            p.coords = nir_vector_insert_imm(b, nir_vector_insert_imm(b, params.coords, u, 0), v, 1);
            nir_def *dface;
            p.coords = apple_cube_seam_texel(b, p.coords, apple_layer, w[li], h[li], &dface);
            nir_def *a64 = nir_iadd(b, nir_pack_64_2x32_split(b, params.addr_lo, params.addr_hi),
                                    nir_i2i64(b, nir_imul(b, dface, apple_layer_stride)));
            p.addr_lo = nir_unpack_64_2x32_split_x(b, a64);
            p.addr_hi = nir_unpack_64_2x32_split_y(b, a64);
            p.lod_bias = NULL;
            p.lod_ddx = p.lod_ddy = NULL;
            p.lod_replace = nir_fsub(b, nir_u2f32(b, level), pco_apple_smp_lod_bias(b, nir_channel(b, smp_state, 0)));
            p.sample_components = tex->def.num_components;
            nir_intrinsic_instr *s4 = pco_emit_nir_smp(b, &p);
            nir_intrinsic_set_access(s4, (enum gl_access_qualifier)(tex->backend_flags &
                                                                    ~(APPLE_TEX3D | APPLE_BUF2D | APPLE_GATHER | APPLE_CUBEFACE | APPLE_FACEPATH)));
            t[k] = &s4->def;
         }
         nir_def *nu = nir_b2f32(b, nir_fge_imm(b, fu[li], 0.5f)), *nv = nir_b2f32(b, nir_fge_imm(b, fv[li], 0.5f));
         nir_def *wu = nir_bcsel(b, linear, fu[li], nu), *wv = nir_bcsel(b, linear, fv[li], nv);
         fl[li] = apple_lerp(b, apple_lerp(b, t[0], t[1], wu), apple_lerp(b, t[2], t[3], wu), wv);
      }
      nir_def *seam = apple_lerp(b, fl[0], fl[1], lvl_w);
      nir_pop_if(b, NULL);
      result = nir_if_phi(b, seam, hw);
   }

   /*
    * apple-g4p (9.69): linear filtering between 3D slices (APPLE_TEX3D, pco_nir.c apple_lower_tex_3d): with a linear
    * sampler (meta RSVD0, pvr_arch_sampler.c), the slices floor(r d - 0.5) and the one after (clamped) sampled through
    * the address override and blended by the fraction; the nearest slice otherwise (GLES3 texture.filtering.3d)
    */
   if ((tex->backend_flags & APPLE_TEX3D) && tex3d_max && !tex->is_shadow && params.addr_lo &&
       (tex->op == nir_texop_tex || tex->op == nir_texop_txb || tex->op == nir_texop_txl) &&
       nir_alu_type_get_base_type(tex->dest_type) == nir_type_float) {
      nir_def *fmeta = nir_load_smp_meta_pco(b, 1, smp_elem, .desc_set = smp_desc_set, .binding = smp_binding,
                                             .component = PCO_SAMPLER_META_RSVD0);
      nir_def *linear = nir_ine_imm(b, nir_iand_imm(b, fmeta, 3), 0);
      nir_def *rr = nir_fadd_imm(b, float_array_index, -0.5f);
      nir_def *s0f = nir_ffloor(b, rr), *f = nir_fsub(b, rr, s0f);
      nir_def *s0 = nir_f2i32(b, s0f);
      nir_def *base_addr = usclib_tex_state_address(b, tex_state);
      nir_def *ls = nir_channel(b, tex_meta, PCO_IMAGE_META_LAYER_SIZE);
      nir_def *r2[2];
      for (unsigned k = 0; k < 2; k++) {
         nir_def *sl = apple_wrap_slice(b, nir_iadd_imm(b, s0, k), tex3d_max, tex3d_wrap);
         nir_def *a2 = nir_uadd64_32(b, nir_channel(b, base_addr, 0), nir_channel(b, base_addr, 1), nir_imul(b, sl, ls));
         pco_smp_params p = params;
         p.addr_lo = nir_channel(b, a2, 0);
         p.addr_hi = nir_channel(b, a2, 1);
         p.sample_components = tex->def.num_components;
         nir_intrinsic_instr *s2 = pco_emit_nir_smp(b, &p);
         nir_intrinsic_set_access(s2, (enum gl_access_qualifier)(tex->backend_flags & ~(APPLE_TEX3D | APPLE_BUF2D | APPLE_GATHER | APPLE_CUBEFACE | APPLE_FACEPATH)));
         r2[k] = &s2->def;
      }
      nir_def *blend = apple_lerp(b, r2[0], r2[1], f);
      result = nir_bcsel(b, linear, blend, result);
      data->common.uses.usclib = true;
   }

   /*
    * apple-g4p (9.69): 8 / 16-bit integer textures are sampled as UNORM on the A8 (pvr_arch_tex_state.c, the kind in
    * PCK_INFO bits 24..26): the value back to the integer, round(v (2^n - 1)), sign-extended for the signed kinds
    */
   const nir_alu_type base = nir_alu_type_get_base_type(tex->dest_type);
   if (ctx->apple_usc && (base == nir_type_uint || base == nir_type_int) &&
       result->bit_size == 32)
      result = apple_int_unorm_fixup(b, result, tex_meta);
   if (bfac) {
      nir_push_if(b, nir_fneu_imm(b, bfac, 1.0f));
      nir_def *comps[NIR_MAX_VEC_COMPONENTS];
      for (unsigned c = 0; c < result->num_components; c++) {
         nir_def *e = nir_channel(b, result, c);
         nir_def *bc = nir_load_smp_meta_pco(b, 1, smp_elem, .desc_set = smp_desc_set, .binding = smp_binding,
                                             .component = PCO_SAMPLER_META_APPLE_BORDER + c);
         comps[c] = bbase == nir_type_float ? nir_ffma(b, e, bfac, nir_fmul(b, bc, nir_fsub_imm(b, 1.0f, bfac))) : bc;
      }
      nir_def *blended = nir_vec(b, comps, result->num_components);
      nir_pop_if(b, NULL);
      result = nir_if_phi(b, blended, result);
   }
   nir_def_rewrite_uses(&tex->def, result);
   return true;
}

/**
 * \brief Texture lowering pass.
 *
 * \param[in,out] shader NIR shader.
 * \param[in,out] data Shader data.
 * \param[in] ctx PCO compiler context.
 * \return True if the pass made progress.
 */
bool pco_nir_lower_tex(nir_shader *shader, pco_data *data, pco_ctx *ctx)
{
   struct state state = {
      .data = data,
      .ctx = ctx,
   };

   return nir_shader_tex_pass(shader,
                              lower_tex,
                              nir_metadata_none,
                              &state);
}

static enum util_format_type nir_type_to_util_type(nir_alu_type nir_type)
{
   switch (nir_alu_type_get_base_type(nir_type)) {
   case nir_type_int:
      return UTIL_FORMAT_TYPE_SIGNED;

   case nir_type_uint:
      return UTIL_FORMAT_TYPE_UNSIGNED;

   case nir_type_float:
      return UTIL_FORMAT_TYPE_FLOAT;

   default:
      break;
   }

   UNREACHABLE("Unsupported nir_alu_type.");
}

static enum pipe_format nir_type_to_pipe_format(nir_alu_type nir_type,
                                                unsigned num_components)
{
   enum util_format_type format_type = nir_type_to_util_type(nir_type);
   unsigned bits = nir_alu_type_get_type_size(nir_type);
   bool pure_integer = format_type != UTIL_FORMAT_TYPE_FLOAT;

   return util_format_get_array(format_type,
                                bits,
                                num_components,
                                false,
                                pure_integer);
}

struct nonatomic_ctx {
   unsigned desc_set;
   unsigned binding;
   bool has_nonatomic_io;
};

static bool check_nonatomic_io(nir_builder *b,
                               nir_intrinsic_instr *intr,
                               void *cb_data)
{
   switch (intr->intrinsic) {
   case nir_intrinsic_image_deref_load:
   case nir_intrinsic_image_deref_store:
      break;

   default:
      return false;
   }

   struct nonatomic_ctx *ctx = cb_data;

   nir_scalar scalar = nir_scalar_resolved(intr->src[0].ssa, 0);
   unsigned desc_set = nir_scalar_as_uint(scalar);
   if (desc_set != ctx->desc_set)
      return false;

   scalar = nir_scalar_resolved(intr->src[0].ssa, 1);
   unsigned binding = nir_scalar_as_uint(scalar);
   if (binding != ctx->binding)
      return false;

   ctx->has_nonatomic_io = true;

   return false;
}

static bool
image_desc_has_nonatomic_io(nir_shader *shader, unsigned desc_set, unsigned binding)
{
   struct nonatomic_ctx ctx = {
      .desc_set = desc_set,
      .binding = binding,
      .has_nonatomic_io = false,
   };

   nir_shader_intrinsics_pass(shader,
                              check_nonatomic_io,
                              nir_metadata_none,
                              &ctx);

   return ctx.has_nonatomic_io;
}


/*
 * apple-g4p (9.69): the A8's image loads / stores as memory accesses: its images are linear (stride states), and no
 * A8 image write form is known (the sample with write data is not encoded). The texel's address is the state's base
 * + (y stride + x) bpp + layer * the layer stride (a tall state's R rows, else the meta byte stride); the data are
 * packed / unpacked per format in whole 32-bit words: formats of 4, 8 or 16 bytes a texel with channels of one size.
 */
static bool apple_image_format_ok(enum pipe_format f)
{
   const struct util_format_description *d = util_format_description(f);
   if (f == PIPE_FORMAT_NONE || !d || d->layout != UTIL_FORMAT_LAYOUT_PLAIN || d->block.bits % 32 ||
       d->block.bits > 128 || d->is_mixed || d->colorspace != UTIL_FORMAT_COLORSPACE_RGB)
      return false;
   const int c0 = util_format_get_first_non_void_channel(f);
   if (c0 < 0)
      return false;
   for (unsigned c = 0; c < d->nr_channels; c++)
      if (d->channel[c].size != d->channel[c0].size || d->channel[c].type != d->channel[c0].type ||
          d->channel[c].normalized != d->channel[c0].normalized)
         return false;
   return d->channel[c0].size == 8 || d->channel[c0].size == 16 || d->channel[c0].size == 32;
}

/* 2026-12-23: a 1- / 2-byte texel (pvr_apple_narrow_pipe()): its word's offset from its byte offset, and its bit */
static nir_def *apple_narrow_word(nir_builder *b, nir_def *off, nir_def **shift)
{
   *shift = nir_ishl_imm(b, nir_iand_imm(b, off, 3), 3);
   return nir_iand_imm(b, off, ~3u);
}

/* @value (nothing set above @mask) into the @mask bits at @shift of the word at @addr, the other bits untouched */
static void apple_narrow_store(nir_builder *b, nir_def *addr, nir_def *shift, nir_def *value, nir_def *mask)
{
   nir_global_atomic_2x32(b, 32, addr, nir_inot(b, nir_ishl(b, mask, shift)), .atomic_op = nir_atomic_op_iand);
   nir_global_atomic_2x32(b, 32, addr, nir_ishl(b, value, shift), .atomic_op = nir_atomic_op_ior);
}

static nir_def *apple_image_pack(nir_builder *b, enum pipe_format f, nir_def *v, unsigned *nwords)
{
   const struct util_format_description *d = util_format_description(f);
   const int c0 = util_format_get_first_non_void_channel(f);
   const unsigned size = d->channel[c0].size, n = d->nr_channels;
   const bool norm = d->channel[c0].normalized, sgn = d->channel[c0].type == UTIL_FORMAT_TYPE_SIGNED,
              flt = d->channel[c0].type == UTIL_FORMAT_TYPE_FLOAT;
   const unsigned bits[4] = { size, size, size, size };
   nir_def *c = nir_trim_vector(b, v, n);
   nir_def *words[4];
   *nwords = MAX2(d->block.bits / 32, 1); /* a wide R8 / R16 texel: its 32-bit slot (common/pvr_apple_wide.h) */
   if (size == 32) {
      for (unsigned i = 0; i < n; i++)
         words[i] = nir_channel(b, c, i);
      return nir_vec(b, words, *nwords);
   }
   if (flt) {
      nir_def *h[4];
      /* pack_half_2x16 (pco has no split form: GLES3.1 image_load_store rgba16f crashed in translation) */
      for (unsigned i = 0; i < n; i++)
         h[i] = nir_iand_imm(b, nir_pack_half_2x16(b, nir_vec2(b, nir_channel(b, v, i), nir_imm_float(b, 0))), 0xffff);
      c = nir_vec(b, h, n);
   } else if (norm) {
      c = sgn ? nir_format_float_to_snorm(b, c, bits) : nir_format_float_to_unorm(b, c, bits);
   }
   const unsigned per_word = 32 / size;
   for (unsigned w = 0; w < *nwords; w++) {
      const unsigned first = w * per_word, cnt = MIN2(per_word, n - first);
      words[w] = nir_format_pack_uint(b, nir_channels(b, c, BITFIELD_MASK(cnt) << first), bits, cnt);
   }
   return nir_vec(b, words, *nwords);
}

/*
 * apple-g4p (2026-12-01): apple_image_pack() for a formatless store: the format's memory form from the descriptor
 * (@info: the meta PCK_INFO word >> PVR_APPLE_FMTLESS_SHIFT, common/pvr_apple_wide.h), the data type from the shader
 * (@base). Every candidate packing is computed and the descriptor's is selected: no control flow. Returns 4 words
 * (those past the texel's are not stored).
 */
static nir_def *apple_image_pack_rt(nir_builder *b, nir_def *info, nir_def *v, nir_alu_type base)
{
   static const unsigned b8[4] = { 8, 8, 8, 8 }, b16[4] = { 16, 16, 16, 16 };
   nir_def *size = nir_ubitfield_extract_imm(b, info, 5, 2);
   nir_def *n1 = nir_ubitfield_extract_imm(b, info, 7, 2);
   nir_def *cls = nir_ubitfield_extract_imm(b, info, 9, 3);
   nir_def *zero = nir_imm_int(b, 0);
   nir_def *c[4];
   v = nir_pad_vector_imm_int(b, v, 0, 4);
   for (unsigned i = 0; i < 4; i++) /* the channels past the format's count: 0 (a wide slot's unused bytes) */
      c[i] = i ? nir_bcsel(b, nir_uge_imm(b, n1, i), nir_channel(b, v, i), zero) : nir_channel(b, v, 0);
   nir_def *vz = nir_vec(b, c, 4);
   nir_def *i16 = vz, *i8 = vz;
   if (base == nir_type_float) {
      nir_def *h[4];
      for (unsigned i = 0; i < 4; i++)
         h[i] = nir_iand_imm(b, nir_pack_half_2x16(b, nir_vec2(b, nir_channel(b, vz, i), nir_imm_float(b, 0))), 0xffff);
      nir_def *f16 = nir_vec(b, h, 4);
      /* unorm / snorm, 8 / 16 bits: one conversion, its range and factor selected (four of them ran out of registers) */
      nir_def *sn = nir_ieq_imm(b, cls, 2), *is16 = nir_ieq_imm(b, size, 2);
      nir_def *lo = nir_bcsel(b, sn, nir_imm_float(b, -1.0f), nir_imm_float(b, 0.0f));
      nir_def *factor = nir_bcsel(b, is16, nir_bcsel(b, sn, nir_imm_float(b, 32767.0f), nir_imm_float(b, 65535.0f)),
                                  nir_bcsel(b, sn, nir_imm_float(b, 127.0f), nir_imm_float(b, 255.0f)));
      nir_def *n = nir_f2i32(b, nir_fround_even(b, nir_fmul(b, nir_fmin(b, nir_fmax(b, vz, lo), nir_imm_float(b, 1.0f)),
                                                            factor)));
      i8 = n;
      i16 = nir_bcsel(b, nir_ieq_imm(b, cls, 0), f16, n);
   }
   nir_def *w16 = nir_vec4(b, nir_format_pack_uint(b, nir_channels(b, i16, 0x3), b16, 2),
                           nir_format_pack_uint(b, nir_channels(b, i16, 0xc), b16, 2), zero, zero);
   nir_def *w8 = nir_vec4(b, nir_format_pack_uint(b, i8, b8, 4), zero, zero, zero);
   return nir_bcsel(b, nir_ieq_imm(b, size, 3), vz, nir_bcsel(b, nir_ieq_imm(b, size, 2), w16, w8));
}

/* apple_image_unpack() for a formatless load: @words the texel's 4 words (those past it: anything), see above */
static nir_def *apple_image_unpack_rt(nir_builder *b, nir_def *info, nir_def *words, nir_alu_type base)
{
   nir_def *size = nir_ubitfield_extract_imm(b, info, 5, 2);
   nir_def *n1 = nir_ubitfield_extract_imm(b, info, 7, 2);
   nir_def *cls = nir_ubitfield_extract_imm(b, info, 9, 3);
   const bool flt = base == nir_type_float;
   nir_def *is16 = nir_ieq_imm(b, size, 2), *is32 = nir_ieq_imm(b, size, 3);
   nir_def *sgn = nir_ieq_imm(b, cls, flt ? 2 : 4);
   nir_def *up = nir_bcsel(b, is16, nir_imm_int(b, 16), nir_imm_int(b, 24));
   nir_def *inv = !flt ? NULL
                       : nir_bcsel(b, is16, nir_bcsel(b, sgn, nir_imm_float(b, 1.0f / 32767.0f), nir_imm_float(b, 1.0f / 65535.0f)),
                                   nir_bcsel(b, sgn, nir_imm_float(b, 1.0f / 127.0f), nir_imm_float(b, 1.0f / 255.0f)));
   nir_def *c[4];
   for (unsigned i = 0; i < 4; i++) {
      nir_def *w32 = nir_channel(b, words, i);
      /* the channel's 8 / 16 bits at the top of the word, then down with or without the sign */
      nir_def *top = nir_bcsel(b, is16, i % 2 ? nir_channel(b, words, i / 2) : nir_ishl_imm(b, nir_channel(b, words, i / 2), 16),
                               nir_ishl_imm(b, nir_channel(b, words, 0), 24 - 8 * i));
      nir_def *u = nir_ushr(b, top, up), *x = nir_bcsel(b, sgn, nir_ishr(b, top, up), u);
      if (flt) {
         nir_def *n = nir_fmax(b, nir_fmul(b, nir_i2f32(b, x), inv), nir_imm_float(b, -1.0f));
         x = nir_bcsel(b, nir_ieq_imm(b, cls, 0), nir_channel(b, nir_unpack_half_2x16(b, u), 0), n);
      }
      nir_def *v = nir_bcsel(b, is32, w32, x);
      /* the missing channels: 0, 0, 0, 1 */
      nir_def *dflt = i == 3 ? (flt ? nir_imm_float(b, 1.0f) : nir_imm_int(b, 1)) : nir_imm_int(b, 0);
      c[i] = i ? nir_bcsel(b, nir_uge_imm(b, n1, i), v, dflt) : v;
   }
   return nir_vec(b, c, 4);
}

static nir_def *apple_image_unpack(nir_builder *b, enum pipe_format f, nir_def *words)
{
   const struct util_format_description *d = util_format_description(f);
   const int c0 = util_format_get_first_non_void_channel(f);
   const unsigned size = d->channel[c0].size, n = d->nr_channels;
   const bool norm = d->channel[c0].normalized, sgn = d->channel[c0].type == UTIL_FORMAT_TYPE_SIGNED,
              flt = d->channel[c0].type == UTIL_FORMAT_TYPE_FLOAT;
   const unsigned bits[4] = { size, size, size, size };
   nir_def *c[4];
   const unsigned per_word = 32 / size;
   for (unsigned i = 0; i < n; i++) {
      nir_def *w = nir_channel(b, words, i / per_word);
      nir_def *x = size == 32 ? w : nir_ubitfield_extract_imm(b, w, (i % per_word) * size, size);
      if (size < 32 && !flt && sgn)
         x = nir_ibitfield_extract_imm(b, w, (i % per_word) * size, size);
      c[i] = x;
   }
   nir_def *r = nir_vec(b, c, n);
   if (size < 32 && flt) {
      for (unsigned i = 0; i < n; i++)
         c[i] = nir_channel(b, nir_unpack_half_2x16(b, c[i]), 0);
      r = nir_vec(b, c, n);
   } else if (size < 32 && norm) {
      r = sgn ? nir_format_snorm_to_float(b, r, bits) : nir_format_unorm_to_float(b, r, bits);
   }
   /* the missing channels: 0, 0, 0, 1 (float one or integer one) */
   nir_def *one = flt || norm ? nir_imm_float(b, 1.0f) : nir_imm_int(b, 1);
   for (unsigned i = n; i < 4; i++)
      c[i] = i == 3 ? one : nir_imm_int(b, 0);
   for (unsigned i = 0; i < n; i++)
      c[i] = nir_channel(b, r, i);
   return nir_vec(b, c, 4);
}
/* whether @instr is inside a loop */
static bool apple_instr_in_loop(nir_instr *instr)
{
   for (nir_cf_node *n = &instr->block->cf_node; n; n = n->parent)
      if (n->type == nir_cf_node_loop)
         return true;
   return false;
}

static bool
lower_image(nir_builder *b, nir_intrinsic_instr *intr, void *cb_data)
{
   struct state *state = cb_data;
   pco_data *data = state->data;
   pco_ctx *ctx = state->ctx;
   const struct pvr_device_info *dev_info = ctx->dev_info;

   b->cursor = nir_before_instr(&intr->instr);

   bool ia = false;
   nir_def *lod = NULL;
   switch (intr->intrinsic) {
   case nir_intrinsic_image_deref_load:
      lod = intr->src[3].ssa;
      break;

   case nir_intrinsic_image_deref_store:
      lod = intr->src[4].ssa;
      break;

   case nir_intrinsic_image_deref_size:
      lod = intr->src[1].ssa;
      break;

   case nir_intrinsic_image_deref_atomic:
   case nir_intrinsic_image_deref_atomic_swap:
      lod = nir_imm_int(b, 0);
      break;

   case nir_intrinsic_image_deref_input_attachment_load:
   case nir_intrinsic_image_deref_depth_input_attachment_load:
   case nir_intrinsic_image_deref_stencil_input_attachment_load:
      ia = true;
      lod = nir_imm_int(b, 0);
      break;

   default:
      return false;
   }

   enum glsl_sampler_dim image_dim = nir_intrinsic_image_dim(intr);
   bool is_array = nir_intrinsic_image_array(intr);
   enum pipe_format format = nir_intrinsic_format(intr);

   nir_scalar scalar = nir_scalar_resolved(intr->src[0].ssa, 0);
   unsigned desc_set = nir_scalar_as_uint(scalar);

   scalar = nir_scalar_resolved(intr->src[0].ssa, 1);
   unsigned binding = nir_scalar_as_uint(scalar);

   nir_def *elem = nir_channel(b, intr->src[0].ssa, 2);

   if (intr->intrinsic == nir_intrinsic_image_deref_size) {
      if (image_dim == GLSL_SAMPLER_DIM_BUF) {
         assert(intr->def.num_components == 1);
         nir_def *tex_meta = nir_load_tex_meta_pco(b,
                                                   PCO_IMAGE_META_COUNT,
                                                   elem,
                                                   .desc_set = desc_set,
                                                   .binding = binding);
         nir_def *buf_elems =
            nir_channel(b, tex_meta, PCO_IMAGE_META_BUFFER_ELEMS);
         nir_def_rewrite_uses(&intr->def, buf_elems);
         nir_instr_remove(&intr->instr);
         return true;
      }

      nir_def *tex_state = nir_load_tex_state_pco(b,
                                                  ROGUE_NUM_TEXSTATE_DWORDS,
                                                  elem,
                                                  .desc_set = desc_set,
                                                  .binding = binding);

      nir_def *num_comps = nir_imm_int(b, intr->def.num_components);
      nir_def *dim = nir_imm_int(b, image_dim);
      nir_def *is_array_ = nir_imm_bool(b, is_array);
      nir_def *is_image = nir_imm_bool(b, true);
      nir_def *size_comps;
      if (ctx->apple_usc) {
         /*
          * apple-g4p (2026-12-23): a linear image's layers / slices are in its meta word, as for textureSize
          * (imageSize of linear arrays and 3D images returned 1 for them; Vulkan image_robustness)
          */
         nir_def *tex_meta = nir_load_tex_meta_pco(b,
                                                   PCO_IMAGE_META_COUNT,
                                                   elem,
                                                   .desc_set = desc_set,
                                                   .binding = binding);
         size_comps = usclib_tex_state_size_m(b,
                                              tex_state,
                                              nir_channel(b, tex_meta, PCO_IMAGE_META_BUFFER_ELEMS),
                                              nir_channel(b, tex_meta, PCO_IMAGE_META_LAYER_SIZE),
                                              num_comps,
                                              dim,
                                              is_array_,
                                              is_image,
                                              lod);
      } else {
         size_comps = usclib_tex_state_size(b,
                                            tex_state,
                                            num_comps,
                                            dim,
                                            is_array_,
                                            is_image,
                                            lod);
      }

      data->common.uses.usclib = true;

      nir_def *image_size =
         nir_trim_vector(b, size_comps, intr->def.num_components);

      if (data->common.image_sliced_view_of_3d &&
          image_dim == GLSL_SAMPLER_DIM_3D) {
         nir_def *tex_meta = nir_load_tex_meta_pco(b,
                                                   PCO_IMAGE_META_COUNT,
                                                   elem,
                                                   .desc_set = desc_set,
                                                   .binding = binding);

         nir_def *z_slice_pck =
            nir_channel(b, tex_meta, PCO_IMAGE_META_Z_SLICE);
         nir_def *z_count =
            nir_ubitfield_extract_imm(b,
                                      z_slice_pck,
                                      PVR_SLICED_VIEW_COUNT_OFFSET,
                                      PVR_SLICED_VIEW_COUNT_LENGTH);
         image_size = nir_vector_insert_imm(b, image_size, z_count, 2);
      }

      nir_def_rewrite_uses(&intr->def, image_size);
      nir_instr_remove(&intr->instr);
      return true;
   }

   bool is_load = intr->intrinsic == nir_intrinsic_image_deref_load ||
      intr->intrinsic == nir_intrinsic_image_deref_input_attachment_load ||
      intr->intrinsic == nir_intrinsic_image_deref_depth_input_attachment_load ||
      intr->intrinsic == nir_intrinsic_image_deref_stencil_input_attachment_load;
   nir_alu_type type = nir_type_invalid;
   if (is_load)
      type = nir_intrinsic_dest_type(intr);
   else if (intr->intrinsic == nir_intrinsic_image_deref_store)
      type = nir_intrinsic_src_type(intr);

   bool msaa = image_dim == GLSL_SAMPLER_DIM_MS ||
               image_dim == GLSL_SAMPLER_DIM_SUBPASS_MS;

   nir_def *coords = intr->src[1].ssa;
   nir_def *sample_index = msaa ? intr->src[2].ssa : NULL;

   nir_def *write_data = intr->intrinsic == nir_intrinsic_image_deref_store
                            ? intr->src[3].ssa
                            : NULL;

   bool hw_array_support = false;
   bool hw_int_support =
      PCO_DEBUG(INT_SMP)
         ? PVR_HAS_FEATURE(dev_info, tpu_extended_integer_lookup)
         : false;

    if (data->common.image_sliced_view_of_3d &&
              image_dim == GLSL_SAMPLER_DIM_3D) {
      nir_def *tex_meta = nir_load_tex_meta_pco(b,
                                                PCO_IMAGE_META_COUNT,
                                                elem,
                                                .desc_set = desc_set,
                                                .binding = binding);

      nir_def *z_slice_pck = nir_channel(b, tex_meta, PCO_IMAGE_META_Z_SLICE);
      nir_def *z_offset =
         nir_ubitfield_extract_imm(b,
               z_slice_pck,
               PVR_SLICED_VIEW_OFFSET_OFFSET,
               PVR_SLICED_VIEW_OFFSET_LENGTH);

      nir_def *z = nir_channel(b, coords, 2);
      z = nir_iadd(b, z, z_offset);
      coords = nir_vector_insert_imm(b, coords, z, 2);
   }

   /*
    * apple-g4p (2026-12-01): a formatless store taken by the memory path below (apple_image_pack_rt()). Not inside a
    * loop of a compute program: on the phone the three robustness2 no_fmt_qual dontunroll .comp cases (1D / 3D,
    * the stores in a loop) lost the device ("compute job did not finish") while the unrolled ones and the vertex
    * dontunroll one passed; the formatted path's dontunroll storage_image .comp cases hang as well (fan-robust2
    * Crash). Not the stores: the loop body's time (below).
    */
   /*
    * 2026-12-22: formatless images in compute loops take the memory paths too (G4P_NOFMTLESSCSLOOP=1: not). The
    * hangs of 12-02 (robustness2 dontunroll 1D / 3D) were 2101 iterations of a 12.9 KB body past the kernel's 1 s,
    * gone with the compute if skips (pco_apple_cf.c enc_if)
    */
   const bool apple_cs_loop = b->shader->info.stage == MESA_SHADER_COMPUTE && apple_instr_in_loop(&intr->instr) &&
                              g4p_opt(NOFMTLESSCSLOOP);
   const bool apple_fmtless_mem =
      ctx->apple_usc && !msaa && write_data &&
      !apple_cs_loop &&
      format == PIPE_FORMAT_NONE &&
      (image_dim == GLSL_SAMPLER_DIM_2D || image_dim == GLSL_SAMPLER_DIM_3D || image_dim == GLSL_SAMPLER_DIM_CUBE ||
       image_dim == GLSL_SAMPLER_DIM_BUF || (image_dim == GLSL_SAMPLER_DIM_1D));
   /*
    * and a formatless load of a 1D image (its sample is refused on the A8), and since 2026-12-23 every vertex / compute
    * one: the sample encoded in most programs but read wrong texels (Vulkan image.load_store.without_format 2d / 3d /
    * cube, any format). G4P_NOFMTLESSLDMEM=1: 1D only. Fragment programs too since 2026-12-26 (image_robustness
    * no_fmt_qual 2d_array: the sample read wrong texels there as well). G4P_NOFMTLESSLDFS=1: they keep the sample.
    */
   const bool apple_fmtless_ld =
      ctx->apple_usc && !msaa && !apple_cs_loop &&
      intr->intrinsic == nir_intrinsic_image_deref_load && format == PIPE_FORMAT_NONE &&
      ((image_dim == GLSL_SAMPLER_DIM_1D) ||
       ((b->shader->info.stage != MESA_SHADER_FRAGMENT || !g4p_opt(NOFMTLESSLDFS)) && !g4p_opt(NOFMTLESSLDMEM) &&
        (image_dim == GLSL_SAMPLER_DIM_2D || image_dim == GLSL_SAMPLER_DIM_3D || image_dim == GLSL_SAMPLER_DIM_CUBE ||
         image_dim == GLSL_SAMPLER_DIM_BUF)));

   if (write_data) {
      assert(intr->num_components == 4);
      assert(write_data->num_components == 4);

      if (format != PIPE_FORMAT_NONE) {
         const struct util_format_description *desc =
            util_format_description(format);

         enum pipe_format data_format =
            nir_type_to_pipe_format(type, desc->nr_channels);

         if (format != data_format) {
            bool scale = false;
            bool roundzero = false;
            bool split = false;
            enum pco_pck_format pck_format =
               pco_pipe_to_pck_format(format, &scale, &roundzero, &split);

            if (pck_format != ~0) {
               if (split) {
                  nir_def *lower =
                     nir_pck_prog_pco(b,
                                      nir_channels(b, write_data, 0b0011),
                                      nir_imm_int(b, pck_format),
                                      .scale = scale,
                                      .roundzero = roundzero);
                  nir_def *upper =
                     nir_pck_prog_pco(b,
                                      nir_channels(b, write_data, 0b1100),
                                      nir_imm_int(b, pck_format),
                                      .scale = scale,
                                      .roundzero = roundzero);

                  write_data = nir_vec4(b,
                                        nir_channel(b, lower, 0),
                                        nir_channel(b, lower, 1),
                                        nir_channel(b, upper, 0),
                                        nir_channel(b, upper, 1));
               } else {
                  write_data = nir_pck_prog_pco(b,
                                                write_data,
                                                nir_imm_int(b, pck_format),
                                                .scale = scale,
                                                .roundzero = roundzero);
               }
            }
         }
      } else if (!apple_fmtless_mem) {
         /* Formatless write. */
         nir_def *tex_meta = nir_load_tex_meta_pco(b,
                                                   PCO_IMAGE_META_COUNT,
                                                   elem,
                                                   .desc_set = desc_set,
                                                   .binding = binding);

         nir_def *pck_info = nir_channel(b, tex_meta, PCO_IMAGE_META_PCK_INFO);
         nir_def *pck_format =
            nir_ubitfield_extract_imm(b,
                                      pck_info,
                                      PVR_PCK_INFO_FORMAT_OFFSET,
                                      PVR_PCK_INFO_FORMAT_LENGTH);
         nir_def *pck_skip = nir_ieq_imm(b, pck_format, PVR_PCK_FORMAT_INVALID);
         nir_def *pck_split =
            nir_ubitfield_extract_imm(b, pck_info, PVR_PCK_INFO_SPLIT_OFFSET, 1);
         pck_split = nir_ine_imm(b, pck_split, 0);
         nir_def *pck_scale =
            nir_ubitfield_extract_imm(b, pck_info, PVR_PCK_INFO_SCALE_OFFSET, 1);
         pck_scale = nir_ine_imm(b, pck_scale, 0);
         /* nir_def *pck_roundzero = nir_ubitfield_extract_imm(b, pck_info,
          * PVR_PCK_INFO_ROUNDZERO_OFFSET,
          * 1); */
         /* pck_roundzero = nir_ine_imm(b, pck_roundzero, 0); */

         /* TODO: ideally would like for only 4 regs to be used, since only one
          * of these code paths is going to be taken... look into conditional
          * execution instead
          */
         /* TODO: probably nicest to do this in uscgen? */

         nir_def *write_data_scale =
            nir_pck_prog_pco(b, write_data, pck_format, .scale = true);
         nir_def *write_data_noscale =
            nir_pck_prog_pco(b, write_data, pck_format, .scale = false);

         nir_def *split_lower_scale =
            nir_pck_prog_pco(b,
                             nir_channels(b, write_data, 0b0011),
                             pck_format,
                             .scale = true);
         nir_def *split_upper_scale =
            nir_pck_prog_pco(b,
                             nir_channels(b, write_data, 0b1100),
                             pck_format,
                             .scale = true);
         nir_def *write_data_split_scale =
            nir_vec4(b,
                     nir_channel(b, split_lower_scale, 0),
                     nir_channel(b, split_lower_scale, 1),
                     nir_channel(b, split_upper_scale, 0),
                     nir_channel(b, split_upper_scale, 1));

         nir_def *split_lower_noscale =
            nir_pck_prog_pco(b,
                             nir_channels(b, write_data, 0b0011),
                             pck_format,
                             .scale = false);
         nir_def *split_upper_noscale =
            nir_pck_prog_pco(b,
                             nir_channels(b, write_data, 0b1100),
                             pck_format,
                             .scale = false);
         nir_def *write_data_split_noscale =
            nir_vec4(b,
                     nir_channel(b, split_lower_noscale, 0),
                     nir_channel(b, split_lower_noscale, 1),
                     nir_channel(b, split_upper_noscale, 0),
                     nir_channel(b, split_upper_noscale, 1));

         nir_def *write_data_split = nir_bcsel(b,
                                               pck_scale,
                                               write_data_split_scale,
                                               write_data_split_noscale);

         nir_def *write_data_unsplit =
            nir_bcsel(b, pck_scale, write_data_scale, write_data_noscale);

         write_data = nir_bcsel(
            b,
            pck_skip,
            write_data,
            nir_bcsel(b, pck_split, write_data_split, write_data_unsplit));
      }
   }

   if (ia) {
      assert(!is_array);

      bool onchip = intr->src[0].ssa->num_components == 4;

      if (onchip) {
         unsigned ia_idx = nir_src_comp_as_uint(intr->src[0], 3);
         nir_def *loaded_ia = nir_load_output(b,
                                              intr->def.num_components,
                                              intr->def.bit_size,
                                              nir_imm_int(b, 0),
                                              .base = ia_idx,
                                              .component = 0,
                                              .dest_type = nir_intrinsic_dest_type(intr),
                                              .io_semantics.location = FRAG_RESULT_COLOR,
                                              .io_semantics.num_slots = 1/*,
                                              .io_semantics.fb_fetch_output = true*/);
         nir_def_rewrite_uses(&intr->def, loaded_ia);
         nir_instr_remove(&intr->instr);
         return true;
      }
   }

   nir_def *tex_state = nir_load_tex_state_pco(b,
                                               ROGUE_NUM_TEXSTATE_DWORDS,
                                               elem,
                                               .desc_set = desc_set,
                                               .binding = binding);

   unsigned num_coord_comps = nir_image_intrinsic_coord_components(intr);
   if (coords)
      coords = nir_trim_vector(b, coords, num_coord_comps);

   if (intr->intrinsic == nir_intrinsic_image_deref_atomic ||
       intr->intrinsic == nir_intrinsic_image_deref_atomic_swap) {
      nir_atomic_op atomic_op = nir_intrinsic_atomic_op(intr);

      assert(util_format_is_plain(format));

      /* xchg doesn't care about format/type. */
      assert(util_format_is_pure_integer(format) ||
             atomic_op == nir_atomic_op_xchg);

      assert(util_format_get_nr_components(format) == 1);
      assert(util_format_get_blockwidth(format) == 1);
      assert(util_format_get_blockheight(format) == 1);
      assert(util_format_get_blockdepth(format) == 1);
      assert(util_format_get_blocksize(format) == sizeof(uint32_t));

      if (image_dim == GLSL_SAMPLER_DIM_CUBE) {
         image_dim = GLSL_SAMPLER_DIM_2D;
         is_array = true;
      } else if (image_dim == GLSL_SAMPLER_DIM_BUF) {
         image_dim = GLSL_SAMPLER_DIM_1D;
      }

      nir_def *twiddled_offset = NULL;
      nir_def *array_index = NULL;
      /*
       * apple-g4p (2026-12-01): A8 storage images are linear (pvr_image.c: STORAGE is never twiddled), so the
       * atomics of layered / 3D images take the address the A8 image loads / stores use (below, apple_image_pack()):
       * (y * stride + x) * 4 + layer * layer bytes, the layer size from the meta word (bit 31: the A8's "tall" layer
       * count in rows). Rogue's twiddled offset plus the raw meta word as a byte stride put every layer past 0 far
       * outside the image (GLES3.1 image_load_store.{2d_array,cube,3d}.atomic.*: wrong results, 3D faults).
       * 2026-12-19: plain 2D images too: they are linear as well, and Rogue's twiddled offset put each atomic at
       * another pixel (GLES3.1 image_load_store.2d.atomic.*_result: pixel (1, 0) held pixel (0, 1)'s sum; the
       * return values passed). G4P_ATOM2DTWIDDLE=1: the twiddle path (old).
       */
      const bool plain2d = image_dim == GLSL_SAMPLER_DIM_2D && !is_array && !g4p_opt(ATOM2DTWIDDLE);
      if (ctx->apple_usc && (is_array || image_dim == GLSL_SAMPLER_DIM_3D || plain2d)) {
         nir_def *tm = nir_load_tex_meta_pco(b, PCO_IMAGE_META_COUNT, elem, .desc_set = desc_set,
                                             .binding = binding);
         /*
          * 1D arrays (x, layer): y = 0 and the layer from the second component, as the A8 image loads / stores (1D
          * views are 2D states of height 1). cs-v2 read a third component the coordinates do not have (Vulkan
          * robustness2 ...null_descriptor.samples_1.1d_array.comp hung).
          */
         const bool one_d = image_dim == GLSL_SAMPLER_DIM_1D;
         nir_def *x = nir_channel(b, coords, 0);
         nir_def *y = one_d ? nir_imm_int(b, 0) : nir_channel(b, coords, 1);
         nir_def *layer = plain2d ? nir_imm_int(b, 0) : nir_channel(b, coords, one_d ? 1 : 2);
         /*
          * the last layer from the meta word (usclib_tex_state_array_max_m, as the A8 samples): the A8's tall stride
          * state has no depth field, so Rogue's array_max read 0 there and clamped every layer to 0 (phone,
          * 2026-12-01: 3D atomics passed, 2D-array / cube atomics still failed).diff v1.
          */
         if (is_array)
            layer = nir_iclamp(b, layer, nir_imm_int(b, 0),
                               usclib_tex_state_array_max_m(b, tex_state,
                                                                 nir_channel(b, tm, PCO_IMAGE_META_BUFFER_ELEMS)));
         nir_def *stride = usclib_apple_tex_state_stride(b, tex_state); /* pixels */
         nir_def *layer_meta = nir_channel(b, tm, PCO_IMAGE_META_LAYER_SIZE);
         nir_def *tall = nir_ine_imm(b, nir_iand_imm(b, layer_meta, 0x80000000), 0);
         nir_def *layer_bytes = nir_bcsel(b, tall, nir_imul(b, nir_iand_imm(b, layer_meta, 0x7fffffff),
                                                             nir_imul_imm(b, stride, 4)),
                                          layer_meta);
         twiddled_offset = nir_iadd(b, nir_imul_imm(b, nir_iadd(b, nir_imul(b, y, stride), x), 4),
                                    nir_imul(b, layer, layer_bytes));
         is_array = false; /* the layer is in the offset */
         data->common.uses.usclib = true;
      }
      switch (twiddled_offset ? GLSL_SAMPLER_DIM_SUBPASS : image_dim) {
      case GLSL_SAMPLER_DIM_SUBPASS:
         break;

      case GLSL_SAMPLER_DIM_1D: {
         twiddled_offset = nir_channel(b, coords, 0);
         twiddled_offset =
            nir_imul_imm(b, twiddled_offset, util_format_get_blocksize(format));
         if (is_array)
            array_index = nir_channel(b, coords, 1);
         break;
      }

      case GLSL_SAMPLER_DIM_2D: {
         /* Calculate untwiddled offset. */
         nir_def *num_comps = nir_imm_int(b, 2);
         nir_def *dim = nir_imm_int(b, image_dim);
         nir_def *_is_array = nir_imm_bool(b, is_array);
         nir_def *is_image = nir_imm_bool(b, true);
         nir_def *size_comps = usclib_tex_state_size(b,
                                                     tex_state,
                                                     num_comps,
                                                     dim,
                                                     _is_array,
                                                     is_image,
                                                     lod);

         twiddled_offset = usclib_twiddle2d(b,
                                            nir_channels(b, coords, 0b11),
                                            nir_channels(b, size_comps, 0b11));
         data->common.uses.usclib = true;

         twiddled_offset =
            nir_imul_imm(b, twiddled_offset, util_format_get_blocksize(format));

         if (is_array)
            array_index = nir_channel(b, coords, 2);

         break;
      }

      case GLSL_SAMPLER_DIM_3D: {
         assert(!is_array);

         /* Calculate untwiddled offset. */
         nir_def *num_comps = nir_imm_int(b, 3);
         nir_def *dim = nir_imm_int(b, image_dim);
         nir_def *_is_array = nir_imm_bool(b, is_array);
         nir_def *is_image = nir_imm_bool(b, true);
         nir_def *size_comps = usclib_tex_state_size(b,
                                                     tex_state,
                                                     num_comps,
                                                     dim,
                                                     _is_array,
                                                     is_image,
                                                     lod);

         twiddled_offset = usclib_twiddle3d(b, coords, size_comps);
         data->common.uses.usclib = true;

         twiddled_offset =
            nir_imul_imm(b, twiddled_offset, util_format_get_blocksize(format));

         break;
      }

      default:
         UNREACHABLE("");
      }

      assert(twiddled_offset);

      if (is_array) {
         assert(array_index);
         nir_def *array_max = usclib_tex_state_array_max(b, tex_state);
         array_index = nir_iclamp(b, array_index, nir_imm_int(b, 0), array_max);

         nir_def *tex_meta = nir_load_tex_meta_pco(b,
                                                   PCO_IMAGE_META_COUNT,
                                                   elem,
                                                   .desc_set = desc_set,
                                                   .binding = binding);

         nir_def *array_stride =
            nir_channel(b, tex_meta, PCO_IMAGE_META_LAYER_SIZE);

         nir_def *array_offset = nir_imul(b, array_index, array_stride);
         twiddled_offset = nir_iadd(b, twiddled_offset, array_offset);
      }

      /* Offset the address by the co-ordinates. */
      nir_def *base_addr = usclib_tex_state_address(b, tex_state);
      nir_def *base_addr_lo = nir_channel(b, base_addr, 0);
      nir_def *base_addr_hi = nir_channel(b, base_addr, 1);

      nir_def *addr =
         nir_uadd64_32(b, base_addr_lo, base_addr_hi, twiddled_offset);

      nir_def *addr_lo = nir_channel(b, addr, 0);
      nir_def *addr_hi = nir_channel(b, addr, 1);

      if (intr->intrinsic == nir_intrinsic_image_deref_atomic_swap) {
         nir_def *compare = intr->src[3].ssa;
         nir_def *dma_data = intr->src[4].ssa;

         nir_def *addr_data = nir_vec4(b, addr_lo, addr_hi, compare, dma_data);

         nir_def *atomic_swap = nir_global_atomic_swap_pco(
            b,
            intr->num_components,
            addr_data,
            .access = nir_intrinsic_access(intr),
            .atomic_op = atomic_op);
         nir_def_rewrite_uses(&intr->def, atomic_swap);
         nir_instr_remove(&intr->instr);

         if (image_desc_has_nonatomic_io(b->shader, desc_set, binding))
            nir_dma_flush_pco(b, addr);

         return true;
      }

      nir_def *dma_data = intr->src[3].ssa;

      nir_def *addr_data = nir_vec3(b, addr_lo, addr_hi, dma_data);

      data->common.uses.usclib = true;

      nir_def *atomic =
         nir_global_atomic_pco(b,
                               intr->num_components,
                               addr_data,
                               .access = nir_intrinsic_access(intr),
                               .atomic_op = atomic_op);
      nir_def_rewrite_uses(&intr->def, atomic);
      nir_instr_remove(&intr->instr);

      if (image_desc_has_nonatomic_io(b->shader, desc_set, binding))
         nir_dma_flush_pco(b, addr);

      return true;
   }

   unsigned smp_desc = ia ? PCO_IA_SAMPLER : PCO_POINT_SAMPLER;
   nir_def *smp_state = nir_load_smp_state_pco(b,
                                               ROGUE_NUM_TEXSTATE_DWORDS,
                                               nir_imm_int(b, 0),
                                               .desc_set = smp_desc,
                                               .binding = smp_desc);

   /* Special case, override buffers to be 2D. */
   if (image_dim == GLSL_SAMPLER_DIM_BUF) {
      image_dim = GLSL_SAMPLER_DIM_2D;
      coords = nir_vec2(b,
                        nir_umod_imm(b, coords, 8192),
                        nir_udiv_imm(b, coords, 8192));
   }
   /* Special case; lower image cube to arrayed 2d textures. */
   else if (image_dim == GLSL_SAMPLER_DIM_CUBE) {
      image_dim = GLSL_SAMPLER_DIM_2D;
      is_array = true;
   } else if (ia) {
      nir_variable *pos = nir_get_variable_with_location(b->shader,
                                                         nir_var_shader_in,
                                                         VARYING_SLOT_POS,
                                                         glsl_vec4_type());
      pos->data.interpolation = INTERP_MODE_NOPERSPECTIVE;

      nir_def *frag_coords = nir_load_input(b,
                                            2,
                                            32,
                                            nir_imm_int(b, 0),
                                            .dest_type = nir_type_float32,
                                            .io_semantics = (nir_io_semantics){
                                               .location = VARYING_SLOT_POS,
                                               .num_slots = 1,
                                            });

      frag_coords = nir_f2i32(b, frag_coords);
      coords = nir_iadd(b, frag_coords, coords);

      nir_def *layer = nir_load_layer_id(b);

      /* Use the view index instead if we're in multiview. */
      if (data->common.multiview) {
         assert(data->fs.view_index_slot >= VARYING_SLOT_VAR0 &&
                data->fs.view_index_slot < VARYING_SLOT_MAX);
         const bool vi_float = data->fs.view_index_float;
         layer = nir_load_input(b,
                                1,
                                32,
                                nir_imm_int(b, 0),
                                .component = data->fs.view_index_frac,
                                .dest_type = vi_float ? nir_type_float32 : nir_type_uint32,
                                .io_semantics = (nir_io_semantics){
                                   .location = data->fs.view_index_slot,
                                   .num_slots = 1,
                                });
         if (vi_float)
            layer = nir_f2u32(b, layer);

         nir_variable *view_index_var =
            nir_get_variable_with_location(b->shader,
                                           nir_var_shader_in,
                                           data->fs.view_index_slot,
                                           vi_float ? glsl_float_type() : glsl_uint_type());

         view_index_var->data.interpolation = INTERP_MODE_FLAT;
      }

      coords = nir_pad_vector(b, coords, 3);
      coords = nir_vector_insert_imm(b, coords, layer, 2);
      is_array = true;
   } else if (data->common.image_2d_view_of_3d &&
              image_dim == GLSL_SAMPLER_DIM_2D && !is_array) {
      image_dim = GLSL_SAMPLER_DIM_3D;

      nir_def *tex_meta = nir_load_tex_meta_pco(b,
                                                PCO_IMAGE_META_COUNT,
                                                elem,
                                                .desc_set = desc_set,
                                                .binding = binding);

      nir_def *z_slice = nir_channel(b, tex_meta, PCO_IMAGE_META_Z_SLICE);

      coords = nir_pad_vector(b, coords, 3);
      coords = nir_vector_insert_imm(b, coords, z_slice, 2);
   }

   nir_def *float_coords;
   nir_def *int_coords;
   nir_def *float_array_index;
   nir_def *int_array_index;
   num_coord_comps = process_coords(b,
                                    is_array,
                                    false,
                                    coords,
                                    &float_coords,
                                    &int_coords,
                                    &float_array_index,
                                    &int_array_index);

   /*
    * apple-g4p (9.69): image loads / stores as memory accesses (apple_image_pack()); 1D images
    * too: their views are 2D states of height 1 (pvr_arch_tex_state.c), so y = 0 (a 1D sample was refused: Vulkan
    * synchronization *_read_image_vertex).
    */
   const enum pipe_format apple_fmt = nir_intrinsic_format(intr);
   /* 2026-11-29: R8 / R16 images too, as 32-bit slots (common/pvr_apple_wide.h, pvr_image.c apple_wide) */
   const bool apple_wide = pvr_apple_wide_pipe(apple_fmt);
   const bool apple_narrow = !apple_wide && pvr_apple_narrow_pipe(apple_fmt);
   if (ctx->apple_usc && !msaa && (apple_image_format_ok(apple_fmt) || apple_narrow || apple_wide) &&
       (intr->intrinsic == nir_intrinsic_image_deref_store || intr->intrinsic == nir_intrinsic_image_deref_load) &&
       (image_dim == GLSL_SAMPLER_DIM_2D || image_dim == GLSL_SAMPLER_DIM_3D ||
        (image_dim == GLSL_SAMPLER_DIM_1D))) {
      const unsigned bpp = pvr_apple_texel_bytes(apple_fmt, apple_wide);
      nir_def *tex_meta = nir_load_tex_meta_pco(b, PCO_IMAGE_META_COUNT, elem, .desc_set = desc_set,
                                                .binding = binding);
      nir_def *ic = int_coords;
      nir_def *x = nir_channel(b, ic, 0), *y = ic->num_components > 1 ? nir_channel(b, ic, 1) : nir_imm_int(b, 0);
      nir_def *layer = is_array ? int_array_index
                       : image_dim == GLSL_SAMPLER_DIM_3D && ic->num_components > 2 ? nir_channel(b, ic, 2)
                                                                                     : nir_imm_int(b, 0);
      nir_def *stride = usclib_apple_tex_state_stride(b, tex_state); /* pixels */
      nir_def *layer_meta = nir_channel(b, tex_meta, PCO_IMAGE_META_LAYER_SIZE);
      nir_def *tall = nir_ine_imm(b, nir_iand_imm(b, layer_meta, 0x80000000), 0);
      nir_def *layer_bytes = nir_bcsel(b, tall, nir_imul(b, nir_iand_imm(b, layer_meta, 0x7fffffff),
                                                          nir_imul_imm(b, stride, bpp)),
                                       layer_meta);
      nir_def *off = nir_iadd(b, nir_imul_imm(b, nir_iadd(b, nir_imul(b, y, stride), x), bpp),
                              nir_imul(b, layer, layer_bytes));
      nir_def *shift = NULL;
      if (apple_narrow)
         off = apple_narrow_word(b, off, &shift);
      nir_def *base = usclib_tex_state_address(b, tex_state);
      nir_def *addr = nir_uadd64_32(b, nir_channel(b, base, 0), nir_channel(b, base, 1), off);
      data->common.uses.usclib = true;
      if (intr->intrinsic == nir_intrinsic_image_deref_store) {
         unsigned nw;
         nir_def *words = apple_image_pack(b, apple_fmt, intr->src[3].ssa, &nw);
         if (apple_narrow)
            apple_narrow_store(b, addr, shift, nir_iand_imm(b, nir_channel(b, words, 0), BITFIELD_MASK(bpp * 8)),
                               nir_imm_int(b, BITFIELD_MASK(bpp * 8)));
         else
            nir_store_global_2x32(b, words, addr, .write_mask = BITFIELD_MASK(nw), .align_mul = 4);
      } else {
         nir_def *words = nir_load_global_2x32(b, MAX2(bpp / 4, 1), 32, addr, .align_mul = 4);
         if (apple_narrow)
            words = nir_ushr(b, words, shift);
         nir_def *v = apple_image_unpack(b, apple_fmt, words);
         nir_def_rewrite_uses(&intr->def, nir_trim_vector(b, v, intr->def.num_components));
      }
      nir_instr_remove(&intr->instr);
      return true;
   }

   /*
    * apple-g4p (2026-12-01): a formatless store as the memory store above, packed at run time from the format's
    * memory form in the descriptor (apple_image_pack_rt(), common/pvr_apple_wide.h); dropped for formats without one
    * (and for null descriptors: their meta is zero).prog, refused).
    */
   if (apple_fmtless_mem || apple_fmtless_ld) {
      assert(image_dim == GLSL_SAMPLER_DIM_2D || image_dim == GLSL_SAMPLER_DIM_3D || image_dim == GLSL_SAMPLER_DIM_1D);
      nir_def *tex_meta = nir_load_tex_meta_pco(b, PCO_IMAGE_META_COUNT, elem, .desc_set = desc_set,
                                                .binding = binding);
      nir_def *info = nir_ushr_imm(b, nir_channel(b, tex_meta, PCO_IMAGE_META_PCK_INFO), PVR_APPLE_FMTLESS_SHIFT);
      nir_def *bpp = nir_iand_imm(b, info, 0x1f);
      nir_def *ic = int_coords;
      nir_def *x = nir_channel(b, ic, 0), *y = ic->num_components > 1 ? nir_channel(b, ic, 1) : nir_imm_int(b, 0);
      nir_def *layer = is_array ? int_array_index
                       : image_dim == GLSL_SAMPLER_DIM_3D && ic->num_components > 2 ? nir_channel(b, ic, 2)
                                                                                     : nir_imm_int(b, 0);
      nir_def *stride = usclib_apple_tex_state_stride(b, tex_state); /* pixels */
      nir_def *layer_meta = nir_channel(b, tex_meta, PCO_IMAGE_META_LAYER_SIZE);
      nir_def *tall = nir_ine_imm(b, nir_iand_imm(b, layer_meta, 0x80000000), 0);
      nir_def *layer_bytes = nir_bcsel(b, tall, nir_imul(b, nir_iand_imm(b, layer_meta, 0x7fffffff),
                                                          nir_imul(b, stride, bpp)),
                                       layer_meta);
      nir_def *off = nir_iadd(b, nir_imul(b, nir_iadd(b, nir_imul(b, y, stride), x), bpp),
                              nir_imul(b, layer, layer_bytes));
      nir_def *base = usclib_tex_state_address(b, tex_state);
      data->common.uses.usclib = true;
      const bool narrow = !g4p_opt(NONARROWIMG);
      if (apple_fmtless_ld) {
         /* a 1- / 2-byte texel's word and bit (shift 0 for the others) */
         nir_def *shift = NULL;
         if (narrow)
            off = apple_narrow_word(b, off, &shift);
         /*
          * one word load each, a word past the texel's reading word 0 again; no memory form (and a null descriptor,
          * whose meta is zero: Zink has no null guard for images): no load, zeros
          */
         nir_def *zero4 = nir_imm_zero(b, 4, 32);
         nir_if *nif = nir_push_if(b, nir_ine_imm(b, bpp, 0));
         nir_def *nw = nir_ushr_imm(b, bpp, 2), *w[4];
         for (unsigned k = 0; k < 4; k++) {
            nir_def *o = k ? nir_iadd(b, off, nir_bcsel(b, nir_ult(b, nir_imm_int(b, k), nw), nir_imm_int(b, 4 * k),
                                                        nir_imm_int(b, 0)))
                           : off;
            w[k] = nir_load_global_2x32(b, 1, 32, nir_uadd64_32(b, nir_channel(b, base, 0), nir_channel(b, base, 1), o),
                                        .align_mul = 4);
         }
         if (shift)
            w[0] = nir_ushr(b, w[0], shift);
         nir_def *v = apple_image_unpack_rt(b, info, nir_vec(b, w, 4), nir_alu_type_get_base_type(type));
         nir_pop_if(b, nif);
         v = nir_if_phi(b, v, zero4);
         nir_def_rewrite_uses(&intr->def, nir_trim_vector(b, v, intr->def.num_components));
         nir_instr_remove(&intr->instr);
         return true;
      }
      nir_def *words = apple_image_pack_rt(b, info, intr->src[3].ssa, nir_alu_type_get_base_type(type));
      nir_if *wif = nir_push_if(b, narrow ? nir_uge_imm(b, bpp, 4) : nir_ine_imm(b, bpp, 0));
      {
         /* bpp / 4 words; a word past the texel's stores word 0 again at the texel (no control flow per word) */
         nir_def *nw = nir_ushr_imm(b, bpp, 2);
         for (unsigned w = 0; w < 4; w++) {
            nir_def *in = w ? nir_ult(b, nir_imm_int(b, w), nw) : NULL;
            nir_def *o = w ? nir_iadd(b, off, nir_bcsel(b, in, nir_imm_int(b, 4 * w), nir_imm_int(b, 0))) : off;
            nir_def *d = w ? nir_bcsel(b, in, nir_channel(b, words, w), nir_channel(b, words, 0))
                           : nir_channel(b, words, 0);
            nir_def *addr = nir_uadd64_32(b, nir_channel(b, base, 0), nir_channel(b, base, 1), o);
            nir_store_global_2x32(b, d, addr, .write_mask = 0x1, .align_mul = 4);
         }
      }
      if (narrow) {
         /* a 1- / 2-byte texel: all of it in here (live values before the branch cost the other formats spills) */
         nir_push_else(b, wif);
         nir_push_if(b, nir_ine_imm(b, bpp, 0));
         nir_def *shift;
         nir_def *word = apple_narrow_word(b, off, &shift);
         nir_def *addr = nir_uadd64_32(b, nir_channel(b, base, 0), nir_channel(b, base, 1), word);
         nir_def *mask = nir_iadd_imm(b, nir_ishl(b, nir_imm_int(b, 1), nir_ishl_imm(b, bpp, 3)), -1);
         apple_narrow_store(b, addr, shift, nir_iand(b, nir_channel(b, words, 0), mask), mask);
         nir_pop_if(b, NULL);
      }
      nir_pop_if(b, wif);
      nir_instr_remove(&intr->instr);
      return true;
   }

   pco_smp_params params = {
      .tex_state = tex_state,
      .smp_state = smp_state,

      .dest_type = type,

      .sampler_dim = image_dim,

      .nncoords = !hw_int_support,
      .coords = hw_int_support ? int_coords : float_coords,

      .ms_index = sample_index,

      .write_data = write_data,

      .lod_replace = lod,

      .sample_components = is_load ? intr->def.num_components : 0,
      .int_mode = hw_int_support,
   };

   if (is_array) {
      if (hw_array_support) {
         params.array_index = int_array_index;
         UNREACHABLE("Hardware support for array indexing not implemented");
      } else {
         nir_def *array_index = int_array_index;
         assert(array_index);

         nir_def *array_max = usclib_tex_state_array_max(b, tex_state);
         array_index = nir_iclamp(b, array_index, nir_imm_int(b, 0), array_max);

         nir_def *tex_meta = nir_load_tex_meta_pco(b,
                                                   PCO_IMAGE_META_COUNT,
                                                   elem,
                                                   .desc_set = desc_set,
                                                   .binding = binding);

         nir_def *array_stride =
            nir_channel(b, tex_meta, PCO_IMAGE_META_LAYER_SIZE);

         nir_def *array_offset = nir_imul(b, array_index, array_stride);

         nir_def *base_addr = usclib_tex_state_address(b, tex_state);
         nir_def *base_addr_lo = nir_channel(b, base_addr, 0);
         nir_def *base_addr_hi = nir_channel(b, base_addr, 1);

         nir_def *addr =
            nir_uadd64_32(b, base_addr_lo, base_addr_hi, array_offset);

         params.addr_lo = nir_channel(b, addr, 0);
         params.addr_hi = nir_channel(b, addr, 1);

         data->common.uses.usclib = true;
      }
   }

   nir_intrinsic_instr *smp = pco_emit_nir_smp(b, &params);

   nir_intrinsic_set_access(smp, nir_intrinsic_access(intr));

   if (is_load && ia && ctx->apple_usc &&
       (nir_alu_type_get_base_type(type) == nir_type_uint || nir_alu_type_get_base_type(type) == nir_type_int) &&
       smp->def.bit_size == 32) {
      /* 2026-12-01: input attachments of 8 / 16-bit integer formats: sampled as UNORM / raw words (ATTACHMENT states
       * take the workaround too), converted back as the texture path does */
      b->cursor = nir_after_instr(&smp->instr);
      nir_def *tm = nir_load_tex_meta_pco(b, PCO_IMAGE_META_COUNT, elem, .desc_set = desc_set, .binding = binding);
      nir_def *fixed = apple_int_unorm_fixup(b, &smp->def, tm);
      nir_def_rewrite_uses(&intr->def, fixed);
      nir_instr_remove(&intr->instr);
      return true;
   }
   if (is_load) {
      nir_def_rewrite_uses(&intr->def, &smp->def);
      nir_instr_remove(&intr->instr);
      return true;
   }

   nir_instr_remove(&intr->instr);
   return true;
}

bool pco_nir_lower_images(nir_shader *shader, pco_data *data, pco_ctx *ctx)
{
   struct state state = {
      .data = data,
      .ctx = ctx,
   };

   return nir_shader_intrinsics_pass(shader,
                                     lower_image,
                                     nir_metadata_none,
                                     &state);
}
