/*
 * Copyright © 2024 Imagination Technologies Ltd.
 *
 * SPDX-License-Identifier: MIT
 */

/**
 * \file pco_nir_pvfio.c
 *
 * \brief PCO NIR per-vertex/fragment input/output passes.
 */

#include "common/pvr_apple_mrt.h"
#include "common/pvr_apple_pack.h"
#include "compiler/glsl_types.h"
#include "compiler/shader_enums.h"
#include "nir.h"
#include "nir_builder.h"
#include "nir_format_convert.h"
#include "nir_xfb_info.h"
#include "pvr_iface.h"
#include "pco.h"
#include "pco_builder.h"
#include "pco_internal.h"
#include "util/macros.h"
#include "util/u_dynarray.h"

#include <assert.h>
#include <stdbool.h>
#include <stdio.h>
#include "common/pvr_apple_options.h"

/** Per-fragment output pass state. */
struct pfo_state {
   struct util_dynarray loads; /** List of fragment loads. */
   struct util_dynarray stores; /** List of fragment stores. */

   /* Src for depth feedback (NULL if unused). */
   nir_def *depth_feedback_src;

   /*
    * apple-g4p (2026-12-15): samples to drop, ORed into the discard feedback (lower_isp_fb): ~gl_SampleMask, the
    * alpha to coverage demote_samples (NULL if none)
    */
   nir_def *apple_drop;

   pco_fs_data *fs; /** Fragment-specific data. */
};

/** Per-vertex input pass state. */
struct pvi_state {
   nir_def *attribs[MAX_VERTEX_GENERIC_ATTRIBS]; /** Loaded vertex attribs. */
   pco_vs_data *vs; /** Vertex-specific data. */
};

/**
 * \brief Returns the GLSL base type equivalent of a pipe format.
 *
 * \param[in] format Pipe format.
 * \return The GLSL base type, or GLSL_TYPE_ERROR if unsupported/invalid.
 */
static inline enum glsl_base_type base_type_from_fmt(enum pipe_format format)
{
   const struct util_format_description *desc = util_format_description(format);
   int chan = util_format_get_first_non_void_channel(format);
   if (chan < 0)
      return GLSL_TYPE_ERROR;

   switch (desc->channel[chan].type) {
   case UTIL_FORMAT_TYPE_UNSIGNED:
      return GLSL_TYPE_UINT;

   case UTIL_FORMAT_TYPE_SIGNED:
      return GLSL_TYPE_INT;

   case UTIL_FORMAT_TYPE_FLOAT:
      return GLSL_TYPE_FLOAT;

   default:
      break;
   }

   return GLSL_TYPE_ERROR;
}

static enum pipe_format
to_pbe_format(nir_builder *b, enum pipe_format format, nir_def **input)
{
   switch (format) {
   case PIPE_FORMAT_B5G6R5_UNORM:
      return PIPE_FORMAT_R8G8B8_UNORM;

   case PIPE_FORMAT_A4R4G4B4_UNORM:
   case PIPE_FORMAT_B5G5R5A1_UNORM:
   case PIPE_FORMAT_B8G8R8A8_UNORM:
      return PIPE_FORMAT_R8G8B8A8_UNORM;

   case PIPE_FORMAT_R8G8B8A8_SRGB:
   case PIPE_FORMAT_B8G8R8A8_SRGB:
      if (input)
         *input = nir_fsat(b, *input);
      FALLTHROUGH;

   case PIPE_FORMAT_R10G10B10A2_UNORM:
      return PIPE_FORMAT_R16G16B16A16_FLOAT;

   case PIPE_FORMAT_R11G11B10_FLOAT:
      return PIPE_FORMAT_R16G16B16_FLOAT;

   /* For loadops. */
   case PIPE_FORMAT_Z32_FLOAT:
   case PIPE_FORMAT_Z32_FLOAT_S8X24_UINT:
   case PIPE_FORMAT_Z24_UNORM_S8_UINT:
   case PIPE_FORMAT_Z16_UNORM:
   case PIPE_FORMAT_Z24X8_UNORM:
      assert(b->shader->info.internal);
      return PIPE_FORMAT_R32_FLOAT;

   default:
      break;
   }

   return format;
}

static unsigned format_chans_per_dword(enum pipe_format format)
{
   const struct util_format_description *desc = util_format_description(format);
   unsigned accum_bits = 0;

   for (unsigned u = 0; u < desc->nr_channels; ++u) {
      /* Exactly one dword, great! */
      if (accum_bits == 32)
         return u;

      /* Went over, back off by one. */
      if (accum_bits > 32) {
         /* We don't support formats with channels > 1 dword. */
         assert(u > 1);
         return u - 1;
      }

      accum_bits += desc->channel[u].size;
   }

   /* Loop finished, all channels can fit. */
   return desc->nr_channels;
}

static nir_def *pack_to_format(nir_builder *b,
                               nir_def *input,
                               nir_alu_type src_type,
                               enum pipe_format format)
{
   const struct util_format_description *desc = util_format_description(format);

   nir_def *zero = nir_imm_int(b, 0);
   nir_def *one = nir_alu_type_get_base_type(src_type) == nir_type_float
                     ? nir_imm_float(b, 1.0f)
                     : nir_imm_int(b, 1);

   nir_def *input_comps[4];
   /* Populate any missing components .*/
   for (unsigned u = 0; u < ARRAY_SIZE(input_comps); ++u) {
      enum pipe_swizzle s = desc->swizzle[u];

      if (s <= PIPE_SWIZZLE_W)
         input_comps[u] = nir_channel(b, input, s);
      else if (s == PIPE_SWIZZLE_0)
         input_comps[u] = zero;
      else if (s == PIPE_SWIZZLE_1)
         input_comps[u] = one;
      else
         UNREACHABLE("");
   }

   unsigned format_bits = util_format_get_blocksizebits(format);
   unsigned format_dwords = DIV_ROUND_UP(format_bits, 32);
   nir_def *packed_comps[] = { zero, zero, zero, zero };

   /* Special case: no packing required. */
   if (util_format_get_max_channel_size(format) == 32)
      return nir_vec(b, input_comps, format_dwords);

   /* Special case: can't be packed with op, need bit-packing instead. */
   if (util_format_is_pure_integer(format)) {
      for (unsigned u = 0; u < desc->nr_channels; ++u) {
         unsigned dword = desc->channel[u].shift / 32;
         unsigned offset = desc->channel[u].shift % 32;
         unsigned size = desc->channel[u].size;

         packed_comps[dword] = nir_bitfield_insert_imm(b,
                                                       packed_comps[dword],
                                                       input_comps[u],
                                                       offset,
                                                       size);
      }

      return nir_vec(b, packed_comps, format_dwords);
   }

   unsigned chans_per_dword = format_chans_per_dword(format);
   unsigned chans_remaining = desc->nr_channels;
   input = nir_vec(b, input_comps, desc->nr_channels);
   for (unsigned u = 0; u < format_dwords; ++u) {
      unsigned chans_to_pack =
         chans_remaining > chans_per_dword ? chans_per_dword : chans_remaining;
      unsigned chans_packed = desc->nr_channels - chans_remaining;

      nir_def *input_chans =
         nir_channels(b, input, BITFIELD_RANGE(chans_packed, chans_to_pack));
      packed_comps[u] = nir_pack_pco(b, input_chans, .format = format);

      chans_remaining -= chans_to_pack;
   }

   assert(!chans_remaining);
   return nir_vec(b, packed_comps, format_dwords);
}

/*
 * apple-g4p (9.69): normalised / scaled integer channels (10:10:10:2, 16-bit snorm, ...) by bit extraction and
 * arithmetic: the A8 encoder has no form for pco's unpck of those formats (GLES3 vertex_arrays int2_10_10_10,
 * normalize.short). Float channels keep the unpck path. NULL when not applicable.
 */
static nir_def *apple_unpack_int_channels(nir_builder *b, nir_def *packed_comps[static 4], enum pipe_format format,
                                          nir_def *out[static 4])
{
   const struct util_format_description *desc = util_format_description(format);
   for (unsigned u = 0; u < desc->nr_channels; ++u)
      if (desc->channel[u].type != UTIL_FORMAT_TYPE_SIGNED && desc->channel[u].type != UTIL_FORMAT_TYPE_UNSIGNED)
         return NULL;
   for (unsigned u = 0; u < desc->nr_channels; ++u) {
      const unsigned dword = desc->channel[u].shift / 32, offset = desc->channel[u].shift % 32;
      const unsigned size = desc->channel[u].size;
      const bool sgn = desc->channel[u].type == UTIL_FORMAT_TYPE_SIGNED;
      nir_def *x = sgn ? nir_ibitfield_extract_imm(b, packed_comps[dword], offset, size)
                       : nir_ubitfield_extract_imm(b, packed_comps[dword], offset, size);
      if (desc->channel[u].pure_integer) {
         out[u] = x;
         continue;
      }
      nir_def *f = sgn ? nir_i2f32(b, x) : nir_u2f32(b, x);
      if (desc->channel[u].normalized) {
         const double maxv = sgn ? (double)((1u << (size - 1)) - 1) : (double)((1ull << size) - 1);
         f = nir_fmul_imm(b, f, 1.0 / maxv);
         if (sgn) /* -2^(n-1) maps to -1 too */
            f = nir_fmax(b, f, nir_imm_float(b, -1.0f));
      }
      out[u] = f;
   }
   return out[0];
}

static nir_def *unpack_from_format(nir_builder *b,
                                   nir_def *packed_comps[static 4],
                                   nir_alu_type dest_type,
                                   enum pipe_format format,
                                   unsigned components_needed);

static nir_def *unpack_from_format_apple(nir_builder *b,
                                         nir_def *packed_comps[static 4],
                                         nir_alu_type dest_type,
                                         enum pipe_format format,
                                         unsigned components_needed,
                                         bool apple);

static nir_def *unpack_from_format(nir_builder *b,
                                   nir_def *packed_comps[static 4],
                                   nir_alu_type dest_type,
                                   enum pipe_format format,
                                   unsigned components_needed)
{
   return unpack_from_format_apple(b, packed_comps, dest_type, format, components_needed, false);
}

static nir_def *unpack_from_format_apple(nir_builder *b,
                                         nir_def *packed_comps[static 4],
                                         nir_alu_type dest_type,
                                         enum pipe_format format,
                                         unsigned components_needed,
                                         bool apple)
{
   const struct util_format_description *desc = util_format_description(format);

   nir_def *unpacked_comps[4];

   unsigned format_bits = util_format_get_blocksizebits(format);
   unsigned format_dwords = DIV_ROUND_UP(format_bits, 32);

   /* Special case: no unpacking required. */
   if (util_format_get_max_channel_size(format) == 32) {
      for (unsigned u = 0; u < desc->nr_channels; ++u)
         unpacked_comps[u] = packed_comps[u];
   }

   else if (apple && !util_format_is_pure_integer(format) &&
            apple_unpack_int_channels(b, packed_comps, format, unpacked_comps)) {
      /* apple-g4p: normalised / scaled integer channels unpacked in arithmetic (above) */
   }

   /* Special case: can't be unpacked with op, need bit-unpacking instead. */
   else if (util_format_is_pure_integer(format)) {
      nir_def *(*nir_bitfield_extract_imm)(nir_builder *,
                                           nir_def *,
                                           uint32_t,
                                           uint32_t) =
         util_format_is_pure_uint(format) ? nir_ubitfield_extract_imm
                                          : nir_ibitfield_extract_imm;

      for (unsigned u = 0; u < desc->nr_channels; ++u) {
         unsigned dword = desc->channel[u].shift / 32;
         unsigned offset = desc->channel[u].shift % 32;
         unsigned size = desc->channel[u].size;

         unpacked_comps[u] =
            nir_bitfield_extract_imm(b, packed_comps[dword], offset, size);
      }
   }

   else {
      unsigned chans_per_dword = format_chans_per_dword(format);
      unsigned chans_remaining = desc->nr_channels;

      for (unsigned u = 0; u < format_dwords; ++u) {
         unsigned chans_to_unpack = chans_remaining > chans_per_dword
                                       ? chans_per_dword
                                       : chans_remaining;

         nir_def *unpacked = nir_unpack_pco(b,
                                            chans_to_unpack,
                                            packed_comps[u],
                                            .format = format);

         unsigned chans_unpacked = desc->nr_channels - chans_remaining;
         for (unsigned v = 0; v < chans_to_unpack; ++v)
            unpacked_comps[chans_unpacked + v] = nir_channel(b, unpacked, v);

         chans_remaining -= chans_to_unpack;
      }

      assert(!chans_remaining);
   }

   nir_def *zero = nir_imm_int(b, 0);
   nir_def *one = nir_alu_type_get_base_type(dest_type) == nir_type_float
                     ? nir_imm_float(b, 1.0f)
                     : nir_imm_int(b, 1);

   nir_def *output_comps[4];
   /* Populate any missing components .*/
   for (unsigned u = 0; u < ARRAY_SIZE(output_comps); ++u) {
      enum pipe_swizzle s = desc->swizzle[u];

      if (s <= PIPE_SWIZZLE_W)
         output_comps[u] = unpacked_comps[s];
      else if (s == PIPE_SWIZZLE_0)
         output_comps[u] = zero;
      else if (s == PIPE_SWIZZLE_1)
         output_comps[u] = one;
      else
         UNREACHABLE("");
   }

   return nir_vec(b, output_comps, components_needed);
}

static inline bool is_processed(nir_intrinsic_instr *intr)
{
   nir_alu_type type;

   if (nir_intrinsic_has_src_type(intr))
      type = nir_intrinsic_src_type(intr);
   else if (nir_intrinsic_has_dest_type(intr))
      type = nir_intrinsic_dest_type(intr);
   else
      return true;

   return nir_alu_type_get_base_type(type) == nir_type_invalid;
}

static bool lower_pfo_store(nir_builder *b,
                            nir_intrinsic_instr *intr,
                            struct pfo_state *state)
{
   /* Skip stores we've already processed. */
   if (is_processed(intr)) {
      util_dynarray_append(&state->stores, intr);
      return false;
   }

   nir_def *input = intr->src[0].ssa;
   nir_src *offset = &intr->src[1];
   assert(nir_src_as_uint(*offset) == 0);

   ASSERTED unsigned bit_size = input->bit_size;
   assert(bit_size == 32);

   unsigned component = nir_intrinsic_component(intr);
   assert(!component);

   struct nir_io_semantics io_semantics = nir_intrinsic_io_semantics(intr);
   gl_frag_result location = io_semantics.location;

   b->cursor = nir_before_instr(&intr->instr);

   enum pipe_format format = state->fs->output_formats[location];
   if (format == PIPE_FORMAT_NONE) {
      nir_instr_remove(&intr->instr);
      return true;
   }

   /* apple-g4p (9.67): the A8's PBE stores sRGB targets without encoding; the shader encodes */
   const bool apple_srgb = state->fs->apple && util_format_is_srgb(format);
   const enum pipe_format apple_orig = format; /* before to_pbe_format (565 -> RGB8) */
   format = to_pbe_format(b, format, &input);

   nir_alu_type src_type = nir_intrinsic_src_type(intr);
   nir_def *output;
   const struct util_format_description *pdesc = util_format_description(apple_orig);
   if (state->fs->apple && pdesc->block.bits == 16 && pdesc->nr_channels >= 3 && !util_format_is_pure_integer(format)) {
      /*
       * Apple A8 (9.67): 565 / 5551 / 4444 targets are packed by the fragment program (iOS's 565 background program;
       * the PBE does not convert to 5 / 6-bit fields) and stored raw (U16)
       */
      nir_def *chans[4];
      unsigned bits[4];
      for (unsigned i = 0; i < pdesc->nr_channels; ++i) {
         unsigned u = 0;
         while (u < 4 && pdesc->swizzle[u] != i)
            u++;
         bits[i] = pdesc->channel[i].size;
         chans[i] = u < 4 ? nir_channel(b, input, u) : nir_imm_float(b, 1.0f);
      }
      /*
       * in float arithmetic (exact below 2^24) and one f2u: the A8 encoder has no masked shifts in fragment programs;
       * channel i (from bit 0) = round(saturate(c) * (2^bits - 1)) * 2^shift
       */
      nir_def *acc = nir_imm_float(b, 0.0f);
      unsigned shift = 0;
      for (unsigned i = 0; i < pdesc->nr_channels; ++i) {
         const float max = (float)((1u << bits[i]) - 1);
         nir_def *q = nir_ffloor(b, nir_fadd_imm(b, nir_fmul_imm(b, nir_fsat(b, chans[i]), max), 0.5f));
         acc = nir_fadd(b, acc, nir_fmul_imm(b, q, (float)(1u << shift)));
         shift += bits[i];
      }
      output = nir_f2u32(b, acc);
   } else if (state->fs->apple && location >= FRAG_RESULT_DATA0 && location < FRAG_RESULT_DATA0 + 4 &&
              (state->fs->output_packed & BITFIELD_BIT(location - FRAG_RESULT_DATA0))) {
      /*
       * 2026-11-28 (common/pvr_apple_mrt.h): a multi-target render over 4 registers: this RGBA8 / BGRA8 target packed
       * into one raw register, the bytes in memory order: round(saturate(c) * 255) << 8 i, by integer multiplies and
       * adds (no masked shifts in fragment programs)
       */
      nir_def *acc = nir_imm_int(b, 0);
      if (apple_orig == PIPE_FORMAT_R11G11B10_FLOAT) {
         acc = pvr_apple_pack_11f11f10f(b, input);
      } else {
         unsigned shift = 0;
         for (unsigned i = 0; i < pdesc->nr_channels; ++i) {
            unsigned u = 0;
            while (u < 4 && pdesc->swizzle[u] != i)
               u++;
            nir_def *ch = u < 4 ? nir_channel(b, input, u) : nir_imm_float(b, 1.0f);
            /* sRGB targets: the colour channels encoded here (the A8's PBE stores them unconverted, 9.67) */
            if (util_format_is_srgb(apple_orig) && u < 3)
               ch = nir_format_linear_to_srgb(b, ch);
            /*
             * 2026-12-11: the single-target path hands the PBE f16 pairs, so a target rendered alone rounds from the
             * f16 value; quantised here too, multi-target renders match it bit for bit (output_location arrays highp)
             */
            if (!g4p_opt(PACK8F32))
               ch = nir_channel(b, nir_unpack_half_2x16(b, nir_pack_half_2x16(b, nir_vec2(b, ch, nir_imm_float(b, 0.0f)))), 0);
            const unsigned bits = pdesc->channel[i].size;
            const float max = (float)((1u << bits) - 1);
            nir_def *q = nir_f2u32(b, nir_ffloor(b, nir_fadd_imm(b, nir_fmul_imm(b, nir_fsat(b, ch), max), 0.5f)));
            acc = nir_iadd(b, acc, shift ? nir_imul_imm(b, q, 1u << shift) : q);
            shift += bits;
         }
      }
      output = acc;
   } else if (state->fs->apple && !util_format_is_pure_integer(format) &&
       util_format_get_max_channel_size(format) <= 16) {
      /*
       * Apple A8: 8/16-bit normalised and float targets take f16 pairs in two output registers (the PBE
       * converts, re/GPU-BRINGUP.md 9.08); constants fold to 32-bit immediates.
       */
      const struct util_format_description *desc = util_format_description(format);
      nir_def *c[4];
      for (unsigned u = 0; u < 4; ++u) {
         const enum pipe_swizzle sw = desc->swizzle[u];
         c[u] = sw <= PIPE_SWIZZLE_W ? nir_channel(b, input, sw)
                                     : nir_imm_float(b, sw == PIPE_SWIZZLE_1 ? 1.0f : 0.0f);
         if (apple_srgb && sw <= PIPE_SWIZZLE_Z)
            c[u] = nir_format_linear_to_srgb(b, c[u]);
      }

      nir_def *v = nir_vec(b, c, 4);
      bool is_const = true;
      for (unsigned u = 0; u < 4; ++u)
         is_const &= nir_scalar_is_const(nir_scalar_chase_movs(nir_get_scalar(c[u], 0)));
      if (desc->nr_channels <= 2) {
         /* one- and two-channel targets: one output register, R and G as an f16 pair (iOS clearfmt-r8 / rg8, 9.67) */
         output = nir_pack_half_2x16(b, nir_vec2(b, c[0], c[1])); /* pco has pack_half_2x16, not the split form */
      } else if (is_const) {
         nir_def *pairs[2] = { nir_pack_half_2x16_split(b, c[0], c[1]), nir_pack_half_2x16_split(b, c[2], c[3]) };
         output = nir_vec(b, pairs, 2); /* folds to two 32-bit immediates */
      } else {
         output = pack_to_format(b, v, src_type, PIPE_FORMAT_R16G16B16A16_FLOAT);
      }
   } else {
      output = pack_to_format(b, input, src_type, format);
   }

   /* Emit and track the new store. */
   nir_intrinsic_instr *store =
      nir_store_output(b,
                       output,
                       offset->ssa,
                       .base = nir_intrinsic_base(intr),
                       .write_mask = BITFIELD_MASK(output->num_components),
                       .src_type = nir_type_invalid | 32,
                       .component = component,
                       .io_semantics = io_semantics,
                       .io_xfb = nir_intrinsic_io_xfb(intr));

   util_dynarray_append(&state->stores, store);

   /* Update the type of the stored variable. */
   nir_variable *var =
      nir_find_variable_with_location(b->shader, nir_var_shader_out, location);
   assert(var);
   var->type = glsl_uvec_type(output->num_components);

   nir_instr_remove(&intr->instr);
   return true;
}

static bool lower_pfo_load(nir_builder *b,
                           nir_intrinsic_instr *intr,
                           struct pfo_state *state)
{
   /* Skip loads we've already processed. */
   if (is_processed(intr)) {
      util_dynarray_append(&state->loads, intr);
      return false;
   }

   unsigned base = nir_intrinsic_base(intr);

   nir_src *offset = &intr->src[0];
   assert(nir_src_as_uint(*offset) == 0);

   struct nir_io_semantics io_semantics = nir_intrinsic_io_semantics(intr);
   gl_frag_result location = io_semantics.location;

   enum pipe_format format;
   /* Special case for input attachments. */
   if (location == FRAG_RESULT_COLOR) {
      assert(base < ARRAY_SIZE(state->fs->ia_formats));
      format = state->fs->ia_formats[base];
   } else {
      assert(location >= FRAG_RESULT_DATA0);
      assert(!base);
      format = state->fs->output_formats[location];
   }

   nir_def *repl;
   if (format == PIPE_FORMAT_NONE)
      repl = nir_undef(b, intr->def.num_components, intr->def.bit_size);
   else {
      format = to_pbe_format(b, format, NULL);

      nir_def *packed_comps[4];
      for (unsigned c = 0; c < ARRAY_SIZE(packed_comps); ++c) {
         packed_comps[c] = nir_load_output(b,
                                           1,
                                           32,
                                           offset->ssa,
                                           .base = base,
                                           .component = c,
                                           .dest_type = nir_type_invalid | 32,
                                           .io_semantics = io_semantics);

         nir_intrinsic_instr *load = nir_def_as_intrinsic(packed_comps[c]);

         util_dynarray_append(&state->loads, load);
      }

      nir_alu_type dest_type = nir_intrinsic_dest_type(intr);
      /*
       * 2026-12-07: an on-chip input attachment (FRAG_RESULT_COLOR, its format in ia_formats) is the render target a
       * previous subpass stored, so a 16-bit packed one is read the same way (Vulkan renderpass*.formats.
       * r5g6b5_unorm_pack16.input.*: the f16 path read two registers of a one-register target, refused).
       * G4P_NOIAPACKED16=1: as before.
       */
      const bool ia = location == FRAG_RESULT_COLOR;
      const enum pipe_format ofmt =
         ia ? (g4p_opt(NOIAPACKED16) ? PIPE_FORMAT_NONE : state->fs->ia_formats[base])
            : state->fs->output_formats[location];
      const struct util_format_description *odesc = util_format_description(ofmt);
      const bool apple_packed16 = state->fs->apple && (location >= FRAG_RESULT_DATA0 || ia) && odesc &&
                                  ofmt != PIPE_FORMAT_NONE && odesc->block.bits == 16 && odesc->nr_channels >= 3 &&
                                  !util_format_is_pure_integer(ofmt);
      /*
       * 2026-12-18: a pack8 target of a multi-target render (lower_pfo_store: one raw register in the format's
       * layout) read back for blending or a colour mask (nir_lower_blend keeps masked channels from it): unpacked
       * here. Read as f16 pairs it took two registers, the second another target's (GLES3 draw_buffers_indexed
       * random.max_required_draw_buffers.12: RGBA8 with mask (0, 1, 1, 0), masked channels 0). G4P_NOPACK8LOAD=1: off.
       */
      const bool apple_pack8 =
         state->fs->apple && !g4p_opt(NOPACK8LOAD) && ofmt != PIPE_FORMAT_NONE &&
         (ia ? state->fs->ia_packed & BITFIELD_BIT(base)
             : location >= FRAG_RESULT_DATA0 && location < FRAG_RESULT_DATA0 + 4 &&
                  (state->fs->output_packed & BITFIELD_BIT(location - FRAG_RESULT_DATA0)));
      if (apple_pack8) {
         nir_def *w = packed_comps[0];
         nir_def *l[4] = { nir_imm_float(b, 0.0f), nir_imm_float(b, 0.0f), nir_imm_float(b, 0.0f),
                           nir_imm_float(b, 1.0f) };
         if (ofmt == PIPE_FORMAT_R11G11B10_FLOAT) {
            nir_def *rgb = nir_format_unpack_11f11f10f(b, w);
            for (unsigned u = 0; u < 3; ++u)
               l[u] = nir_channel(b, rgb, u);
         } else {
            unsigned shift = 0;
            for (unsigned i = 0; i < odesc->nr_channels; ++i) {
               const unsigned bits = odesc->channel[i].size;
               nir_def *field = shift ? nir_ushr(b, w, nir_imm_int(b, shift)) : w;
               if (shift + bits < 32)
                  field = nir_iand_imm(b, field, (1u << bits) - 1);
               nir_def *f = nir_fmul_imm(b, nir_u2f32(b, field), 1.0f / (float)((1u << bits) - 1));
               for (unsigned u = 0; u < 4; ++u)
                  if (odesc->swizzle[u] == i)
                     l[u] = f;
               shift += bits;
            }
            if (util_format_is_srgb(ofmt))
               for (unsigned u = 0; u < 3; ++u) /* stored sRGB-encoded by the shader (9.67) */
                  l[u] = nir_format_srgb_to_linear(b, l[u]);
         }
         repl = nir_vec(b, l, intr->def.num_components);
      } else if (apple_packed16) {
         /* 9.67: stored raw by the shader's packing: unorm fields of the first register (shifts / masks, no pck) */
         unsigned bits[4];
         for (unsigned i = 0; i < odesc->nr_channels; ++i)
            bits[i] = odesc->channel[i].size;
         /* the same in float: fields peeled from the top (floor(x / 2^shift)), exact for 16-bit values */
         nir_def *x = nir_u2f32(b, packed_comps[0]); /* the stored 16-bit value: upper bits zero */
         nir_def *fc[4];
         unsigned shift = 16;
         for (int i = odesc->nr_channels - 1; i >= 0; --i) {
            shift -= bits[i];
            nir_def *q = nir_ffloor(b, nir_fmul_imm(b, x, 1.0f / (float)(1u << shift)));
            x = nir_fsub(b, x, nir_fmul_imm(b, q, (float)(1u << shift)));
            fc[i] = nir_fmul_imm(b, q, 1.0f / (float)((1u << bits[i]) - 1));
         }
         nir_def *f = nir_vec(b, fc, odesc->nr_channels);
         nir_def *l[4] = { nir_imm_float(b, 0.0f), nir_imm_float(b, 0.0f), nir_imm_float(b, 0.0f),
                           nir_imm_float(b, 1.0f) };
         for (unsigned u = 0; u < 4; ++u)
            if (odesc->swizzle[u] < odesc->nr_channels)
               l[u] = nir_channel(b, f, odesc->swizzle[u]);
         repl = nir_vec(b, l, intr->def.num_components);
      } else if (state->fs->apple && !util_format_is_pure_integer(format) &&
          util_format_get_max_channel_size(format) <= 16) {
         /* Apple A8: the f16 pairs the stores write (lower_pfo_store), the channel order undone (9.60) */
         const struct util_format_description *desc = util_format_description(format);
         const unsigned nc = desc->nr_channels <= 2 ? 2 : 4; /* one register for one / two channels (9.67) */
         /* one register: unpack_half_2x16 directly (the R16G16 format path emits an op pco does not translate) */
         nir_def *c = nc == 2 ? nir_unpack_half_2x16(b, packed_comps[0])
                              : unpack_from_format(b, packed_comps, dest_type, PIPE_FORMAT_R16G16B16A16_FLOAT, nc);
         nir_def *l[4] = { nir_imm_float(b, 0.0f), nir_imm_float(b, 0.0f), nir_imm_float(b, 0.0f),
                           nir_imm_float(b, 1.0f) };
         for (unsigned u = 0; u < nc; ++u) {
            const enum pipe_swizzle sw = desc->swizzle[u];
            if (sw <= PIPE_SWIZZLE_W)
               l[sw] = nir_channel(b, c, u);
         }
         if (!ia && util_format_is_srgb(state->fs->output_formats[location]))
            for (unsigned u = 0; u < 3; ++u) /* 9.67: stored sRGB-encoded by the shader */
               l[u] = nir_format_srgb_to_linear(b, l[u]);
         /*
          * 2026-12-23: input attachments too (GLES3.1 blend_equation_advanced.srgb.*: 15, the encoded value blended),
          * rounded to the 8 bits the image holds and with 1.0 kept: the tile has the f16 of an approximate pow, so a
          * stored 1.0 read back as slightly less (Vulkan renderpass*.formats.*_srgb.input.*.store.self_dep_*)
          */
         if (ia && util_format_is_srgb(state->fs->ia_formats[base]))
            for (unsigned u = 0; u < 3; ++u) {
               nir_def *q = nir_ffloor(b, nir_fadd_imm(b, nir_fmul_imm(b, nir_fsat(b, l[u]), 255.0f), 0.5f));
               nir_def *lin = nir_format_srgb_to_linear(b, nir_fmul_imm(b, q, 1.0f / 255.0f));
               l[u] = nir_bcsel(b, nir_fge_imm(b, q, 255.0f), nir_imm_float(b, 1.0f), lin);
            }
         /*
          * 2026-12-16: the f16 registers hold what the previous draw's blend computed, unclamped (nir_lower_blend
          * clamps its inputs; the PBE clamps only the store to memory): a unorm / snorm target read back (blending's
          * dst, an input attachment) is clamped to its range here, as the stored value would be (GLES3 fragment_ops
          * interaction.basic_shader.* / random.*: a 1.15 alpha blended again). G4P_NODSTCLAMP=1: off.
          */
         if (!g4p_opt(NODSTCLAMP) && util_format_is_unorm(format)) {
            for (unsigned u = 0; u < nc; ++u)
               if (desc->swizzle[u] <= PIPE_SWIZZLE_W)
                  l[desc->swizzle[u]] = nir_fsat(b, l[desc->swizzle[u]]);
         } else if (!g4p_opt(NODSTCLAMP) && util_format_is_snorm(format)) {
            for (unsigned u = 0; u < nc; ++u)
               if (desc->swizzle[u] <= PIPE_SWIZZLE_W)
                  l[desc->swizzle[u]] = nir_fclamp(b, l[desc->swizzle[u]], nir_imm_float(b, -1.0f), nir_imm_float(b, 1.0f));
         }
         repl = nir_vec(b, l, intr->def.num_components);
      } else {
         repl = unpack_from_format(b,
                                   packed_comps,
                                   dest_type,
                                   format,
                                   intr->def.num_components);
      }
   }

   nir_def_rewrite_uses(&intr->def, repl);
   nir_instr_remove(&intr->instr);

   return true;
}

/**
 * \brief Lowers a PFO-related instruction.
 *
 * \param[in] b NIR builder.
 * \param[in] intr NIR intrinsic instruction.
 * \param[in] cb_data User callback data.
 * \return True if progress was made.
 */
static bool lower_pfo(nir_builder *b, nir_intrinsic_instr *intr, void *cb_data)
{
   struct pfo_state *state = cb_data;

   b->cursor = nir_before_instr(&intr->instr);

   switch (intr->intrinsic) {
   case nir_intrinsic_store_output: {
      nir_io_semantics sem = nir_intrinsic_io_semantics(intr);
      if (sem.location >= FRAG_RESULT_DATA0)
         return lower_pfo_store(b, intr, state);

      /*
       * apple-g4p (2026-12-15): gl_SampleMask: the samples it clears are dropped through the coverage feedback (the
       * A8's 6004 keeps the samples set in r0, probed on the phone); stores are in the last block
       * (nir_lower_io_to_temporaries). G4P_NOCOVMASK=1: ignored as before.
       */
      if (sem.location == FRAG_RESULT_SAMPLE_MASK && state->fs->apple && !g4p_opt(NOCOVMASK) &&
          intr->instr.block == nir_impl_last_block(b->impl)) {
         nir_def *drop = nir_inot(b, nir_u2u32(b, intr->src[0].ssa));
         state->apple_drop = state->apple_drop ? nir_ior(b, state->apple_drop, drop) : drop;
         nir_instr_remove(&intr->instr);
         return true;
      }

      if (sem.location == FRAG_RESULT_DEPTH) {
         assert(!state->depth_feedback_src);
         state->depth_feedback_src = intr->src[0].ssa;

         nir_instr_remove(&intr->instr);
         return true;
      }

      /*
       * 9.69: gl_SampleMask / stencil export are not lowered (upstream asserts here, which killed the Vulkan CTS
       * process); dropped with a warning: with one sample the mask matters only when it clears sample 0
       */
      mesa_logw_once("pco: fragment output %s not supported, ignored", gl_frag_result_name(sem.location));
      nir_instr_remove(&intr->instr);
      return true;
   }

   case nir_intrinsic_load_output:
      return lower_pfo_load(b, intr, state);

   /* apple-g4p (2026-12-15): alpha to coverage (pco_nir.c): its samples to drop */
   case nir_intrinsic_demote_samples:
      if (!state->fs->apple || intr->instr.block != nir_impl_last_block(b->impl))
         return false;
      {
         nir_def *drop = nir_u2u32(b, intr->src[0].ssa);
         state->apple_drop = state->apple_drop ? nir_ior(b, state->apple_drop, drop) : drop;
      }
      nir_instr_remove(&intr->instr);
      return true;

   default:
      break;
   }

   return false;
}

static inline void insert_sample_check(nir_builder *b, nir_def *sample_mask_out)
{
   nir_def *mask = nir_ishl(b, nir_imm_int(b, 1), nir_load_sample_id(b));
   mask = nir_iand(b, mask, nir_load_sample_mask_in(b));
   if (sample_mask_out)
      mask = nir_iand(b, mask, sample_mask_out);

   nir_discard_if(b, nir_ieq_imm(b, mask, 0));
}

static bool lower_sample_mask_out(nir_builder *b, nir_intrinsic_instr *intr, UNUSED void *cb_data)
{
   b->cursor = nir_before_instr(&intr->instr);

   if (intr->intrinsic != nir_intrinsic_store_output)
      return false;

   if (nir_intrinsic_io_semantics(intr).location != FRAG_RESULT_SAMPLE_MASK)
      return false;

   insert_sample_check(b, intr->src[0].ssa);
   nir_instr_remove(&intr->instr);

   return true;
}

bool pco_nir_lower_sample_mask_out(nir_shader *shader)
{
   bool progress = nir_shader_intrinsics_pass(shader, lower_sample_mask_out, nir_metadata_control_flow, NULL);
   if (progress)
      return true;

   /* If the sample check isn't present, then add one ourselves. */
   nir_builder b = nir_builder_at(
      nir_before_block(nir_start_block(nir_shader_get_entrypoint(shader))));

   insert_sample_check(&b, NULL);

   return true;
}

static bool shader_demotes(nir_shader *shader);

static bool lower_isp_fb(nir_builder *b, struct pfo_state *state)
{
   nir_shader *shader = b->shader;
   /*
    * apple-g4p (2026-12-11): Rogue feeds the interpolated depth back for programs with side effects; the A8 encoder
    * has no depth feedback in a program that also discards (pco_apple_frag.c apple_enc_depthf_group), which refused
    * every discarding program that writes memory (Vulkan terminate_invocation, frag_side_effects): the discard
    * feedback alone there. G4P_DISCDEPTHF=1: the depth too (refused, as before).
    */
   const bool apple_disc_only = state->fs->apple && shader_demotes(shader) && !g4p_opt(DISCDEPTHF);
   if (((shader->info.writes_memory && !apple_disc_only) || state->fs->z_replicate != ~0u) &&
       !state->depth_feedback_src) {
      nir_variable *var_pos = nir_get_variable_with_location(shader,
                                                             nir_var_shader_in,
                                                             VARYING_SLOT_POS,
                                                             glsl_vec4_type());
      var_pos->data.interpolation = INTERP_MODE_NOPERSPECTIVE;

      b->cursor = nir_before_block(
         nir_start_block(nir_shader_get_entrypoint(shader)));

      state->depth_feedback_src =
         nir_load_input(b,
                        1,
                        32,
                        nir_imm_int(b, 0),
                        .component = 2,
                        .dest_type = nir_type_float32,
                        .io_semantics = (nir_io_semantics){
                           .location = VARYING_SLOT_POS,
                           .num_slots = 1,
                        });
   }

   /* Insert isp feedback instruction before the first store,
    * or if there are no stores, at the end.
    */
   if (state->stores.size > 0)
      b->cursor = nir_before_instr(
         &(*(nir_intrinsic_instr **)util_dynarray_begin(&state->stores))->instr);
   else
      b->cursor = nir_after_block(
         nir_impl_last_block(nir_shader_get_entrypoint(shader)));

   nir_def *undef = nir_undef(b, 1, 32);

   nir_def *discard_cond = nir_is_helper_invocation(b, 1);
   /* 2026-12-02: Apple A8 (G4P_DEPTHF): the discard feedback only in programs that discard */
   if (state->fs->apple && !shader_demotes(shader))
      discard_cond = NULL;
   nir_def *killed = discard_cond;
   nir_def *mask_drop = NULL;
   /*
    * apple-g4p (2026-12-15): the A8's discard feedback takes the samples to keep (pco_apple_frag.c: r0 = ~cond), so
    * its condition is a 32-bit drop mask here: all samples when discarded, plus those gl_SampleMask, alpha to
    * coverage or the pipeline sample mask (fs meta) drop.
    */
   if (state->fs->apple && !g4p_opt(NOCOVMASK)) {
      nir_def *drop = state->apple_drop;
      if (discard_cond) {
         nir_def *all = nir_bcsel(b, discard_cond, nir_imm_int(b, ~0), nir_imm_int(b, 0));
         drop = drop ? nir_ior(b, drop, all) : all;
      }
      if (state->fs->uses.apple_sample_mask) {
         nir_def *smask = nir_ubitfield_extract_imm(b,
                                                    nir_load_fs_meta_pco(b),
                                                    PVR_FS_META_SAMPLE_MASK_OFFSET,
                                                    PVR_FS_META_SAMPLE_MASK_LENGTH);
         nir_def *sdrop = nir_inot(b, smask);
         drop = drop ? nir_ior(b, drop, sdrop) : sdrop;
         mask_drop = sdrop;
      }
      if (state->apple_drop)
         mask_drop = mask_drop ? nir_ior(b, mask_drop, state->apple_drop) : state->apple_drop;
      /* one feedback only with a depth (pco_apple_frag.c): a program that does not discard keeps its depth */
      if (state->depth_feedback_src && !shader_demotes(shader))
         drop = NULL;
      discard_cond = drop;
   }

   /* Drop depth writes and discard cond if early fragment tests. */
   if (shader->info.fs.early_fragment_tests) {
      state->depth_feedback_src = NULL;
      discard_cond = NULL;
   } else if (state->depth_feedback_src) {
      /* Clamp depth to [0..1] */
      state->depth_feedback_src = nir_fsat(b, state->depth_feedback_src);
   }

   /*
    * apple-g4p (2026-12-23): the A8 takes one feedback a program (discard first: the survivors are tested with the
    * interpolated depth; depth first: the discard is lost). A discarded fragment feeds back NaN instead, which no
    * compare mode passes, ALWAYS and a disabled depth test included (measured). Limit: it counts as a failed depth
    * test, so a stencil depth-fail operation runs for it. Coverage drops (alpha to coverage, gl_SampleMask, the
    * pipeline sample mask) of all four samples too (2026-12-26: multisample.a2c_with_a2one *_export_frag_depth);
    * partial ones are not applied, as in any program that writes depth. G4P_NODISCNAN=1: off (refused).
    */
   if (state->fs->apple && mask_drop && state->depth_feedback_src && !g4p_opt(NODISCNAN)) {
      nir_def *all = nir_ieq_imm(b, nir_iand_imm(b, mask_drop, 0xf), 0xf);
      killed = killed ? nir_ior(b, killed, all) : all;
   }
   if (state->fs->apple && killed && state->depth_feedback_src && !g4p_opt(NODISCNAN)) {
      state->depth_feedback_src =
         nir_bcsel(b, killed, nir_imm_int(b, 0x7fc00000), state->depth_feedback_src);
      discard_cond = NULL;
   }

   if (discard_cond || state->depth_feedback_src) {
      nir_isp_feedback_pco(b,
            discard_cond ? discard_cond : undef,
            state->depth_feedback_src ? state->depth_feedback_src : undef);
   }

   state->fs->uses.discard = !!discard_cond;
   state->fs->uses.depth_feedback = !!state->depth_feedback_src;

   return true;
}

static void cond_disable_frag_store(nir_builder *b,
                                    nir_intrinsic_instr *store,
                                    nir_def *cond)
{
   b->cursor = nir_before_instr(&store->instr);

   nir_src *input_src = &store->src[0];
   nir_def *input = input_src->ssa;
   nir_def *offset = store->src[1].ssa;

   struct nir_io_semantics io_semantics = nir_intrinsic_io_semantics(store);
   io_semantics.fb_fetch_output = true;

   nir_def *prev_input =
      nir_load_output(b,
                      input->num_components,
                      input->bit_size,
                      offset,
                      .base = nir_intrinsic_base(store),
                      .range = nir_intrinsic_range(store),
                      .component = nir_intrinsic_component(store),
                      .dest_type = nir_intrinsic_src_type(store),
                      .io_semantics = io_semantics);

   nir_src_rewrite(input_src,
                   nir_bcsel(b, cond, prev_input, input));
}

/* When early fragment testing is enabled, rather than using ISP feedback to
 * suppress pixel writes, use the accumulated discard conditions (via
 * is_helper_invocation) to disable the writes by selecting between the previous
 * framebuffer values and the ones being written instead.
 */
static bool handle_early_frag(nir_shader *shader, struct pfo_state *state)
{
   if (!state->stores.size)
      return false;

   nir_builder b = nir_builder_create(nir_shader_get_entrypoint(shader));
   b.cursor = nir_before_instr(
      &(*(nir_intrinsic_instr **)util_dynarray_begin(&state->stores))->instr);

   /* TODO: should this actually be emitted before every store rather than just
    * after the first one? is_helper_invocation result is position-dependent (on
    * discards)!
    */
   nir_def *is_helper = nir_is_helper_invocation(&b, 1);

   util_dynarray_foreach (&state->stores, nir_intrinsic_instr *, store) {
      cond_disable_frag_store(&b, *store, is_helper);
   }

   return true;
}

static bool sink_outputs(nir_shader *shader, struct pfo_state *state)
{
   bool progress = false;

   nir_instr *after_instr = nir_block_last_instr(
      nir_impl_last_block(nir_shader_get_entrypoint(shader)));

   util_dynarray_foreach (&state->stores, nir_intrinsic_instr *, store) {
      nir_instr *instr = &(*store)->instr;

      progress |= nir_instr_move(nir_after_instr(after_instr), instr);
      after_instr = instr;
   }

   return progress;
}

static bool z_replicate(nir_shader *shader, struct pfo_state *state)
{
   if (state->fs->z_replicate == ~0u)
      return false;

   /* apple-g4p (2026-12-07): already stored from gl_FragCoord.z (pvr_preprocess_shader_data) */
   if (state->fs->apple &&
       nir_find_variable_with_location(shader, nir_var_shader_out, state->fs->z_replicate))
      return false;

   assert(!nir_find_variable_with_location(shader,
                                           nir_var_shader_out,
                                           state->fs->z_replicate));

   nir_create_variable_with_location(shader,
                                     nir_var_shader_out,
                                     state->fs->z_replicate,
                                     glsl_float_type());

   nir_builder b = nir_builder_at(
      nir_after_block(nir_impl_last_block(nir_shader_get_entrypoint(shader))));
   /*
    * apple-g4p (2026-12-06): a shader that writes no depth (depth read-only input attachment, renderpass
    * self_dep ..._depth_read_only) was an assertion
    */
   if (!state->depth_feedback_src) {
      /*
       * the system values are allocated by now, so frag_coord cannot be read here: a stand-in (refused under
       * G4P_REFUSEPIPE) instead of the assertion
       */
      if (!pco_apple_refusal[0])
         snprintf(pco_apple_refusal, sizeof(pco_apple_refusal), "z replicate without a depth source");
      container_of(state->fs, pco_data, fs)->common.apple_stub = true;
      state->depth_feedback_src = nir_imm_float(&b, 0.0f);
   }
   nir_store_output(&b,
                    state->depth_feedback_src,
                    nir_imm_int(&b, 0),
                    .write_mask = 1,
                    .src_type = nir_type_invalid | 32,
                    .io_semantics = (nir_io_semantics){
                       .location = state->fs->z_replicate,
                       .num_slots = 1,
                    });

   return true;
}

/* whether a fragment shader demotes (discards) anywhere: only those get the A8's discard feedback */
static bool shader_demotes(nir_shader *shader)
{
   nir_foreach_function_impl (impl, shader) {
      nir_foreach_block (block, impl) {
         nir_foreach_instr (instr, block) {
            if (instr->type != nir_instr_type_intrinsic)
               continue;
            switch (nir_instr_as_intrinsic(instr)->intrinsic) {
            case nir_intrinsic_demote:
            case nir_intrinsic_demote_if:
            case nir_intrinsic_terminate:
            case nir_intrinsic_terminate_if:
               return true;
            default:
               break;
            }
         }
      }
   }
   return false;
}

static bool lower_demote_samples(nir_builder *b,
                                 nir_intrinsic_instr *intr,
                                 UNUSED void *cb_data)
{
   if (intr->intrinsic != nir_intrinsic_demote_samples)
      return false;

   b->cursor = nir_before_instr(&intr->instr);

   nir_def *to_keep = nir_u2u32(b, nir_inot(b, intr->src[0].ssa));
   insert_sample_check(b, to_keep);
   nir_instr_remove(&intr->instr);

   return true;
}

bool pco_nir_lower_alpha_to_coverage(nir_shader *shader)
{
   nir_builder b = nir_builder_create(nir_shader_get_entrypoint(shader));
   b.cursor =
      nir_before_block(nir_start_block(nir_shader_get_entrypoint(shader)));
   nir_def *a2c_enabled = nir_ine_imm(
      &b,
      nir_ubitfield_extract_imm(&b,
                                nir_load_fs_meta_pco(&b),
                                PVR_FS_META_ALPHA_TO_COVERAGE_OFFSET,
                                PVR_FS_META_ALPHA_TO_COVERAGE_LENGTH),
      0);

   nir_lower_alpha_to_coverage(shader, true, a2c_enabled);

   nir_shader_intrinsics_pass(shader,
                              lower_demote_samples,
                              nir_metadata_control_flow,
                              NULL);

   return true;
}

static bool lower_alpha_to_one(nir_builder *b,
                               nir_intrinsic_instr *intr,
                               UNUSED void *cb_data)
{
   if (intr->intrinsic != nir_intrinsic_store_output)
      return false;

   gl_frag_result location = nir_intrinsic_io_semantics(intr).location;
   if (!(location >= FRAG_RESULT_DATA0 && location < FRAG_RESULT_MAX))
      return false;

   nir_src *input_src = &intr->src[0];
   nir_def *input = input_src->ssa;
   nir_src *offset = &intr->src[1];
   assert(nir_src_as_uint(*offset) == 0);

   /* Skip color write that don't include alpha. */
   if (input->num_components != 4)
      return false;

   b->cursor = nir_before_instr(&intr->instr);

   nir_def *alpha_to_one_enabled =
      nir_ine_imm(b,
                  nir_ubitfield_extract_imm(b,
                                            nir_load_fs_meta_pco(b),
                                            PVR_FS_META_ALPHA_TO_ONE_OFFSET,
                                            PVR_FS_META_ALPHA_TO_ONE_LENGTH),
                  0);

   nir_def *alpha = nir_bcsel(b,
                              alpha_to_one_enabled,
                              nir_imm_float(b, 1.0f),
                              nir_channel(b, input, 3));

   nir_src_rewrite(input_src, nir_vector_insert_imm(b, input, alpha, 3));

   return true;
}

static bool lower_color_write_enable(nir_builder *b,
                                     nir_intrinsic_instr *intr,
                                     UNUSED void *cb_data)
{
   if (intr->intrinsic != nir_intrinsic_store_output)
      return false;

   gl_frag_result location = nir_intrinsic_io_semantics(intr).location;
   if (!(location >= FRAG_RESULT_DATA0 && location < FRAG_RESULT_MAX))
      return false;

   struct nir_io_semantics io_semantics = nir_intrinsic_io_semantics(intr);
   unsigned color_write_index = io_semantics.location - FRAG_RESULT_DATA0;

   b->cursor = nir_before_instr(&intr->instr);

   nir_def *color_write_disabled = nir_ieq_imm(
      b,
      nir_ubitfield_extract_imm(b,
                                nir_load_fs_meta_pco(b),
                                PVR_FS_META_COLOR_WRITE_ENABLE_OFFSET +
                                   color_write_index,
                                1u),
      0);

   cond_disable_frag_store(b, intr, color_write_disabled);
   return true;
}

/**
 * \brief Per-fragment output pass.
 *
 * \param[in,out] shader NIR shader.
 * \param[in,out] fs Fragment shader-specific data.
 * \return True if the pass made progress.
 */
bool pco_nir_pfo(nir_shader *shader, pco_fs_data *fs)
{
   assert(shader->info.stage == MESA_SHADER_FRAGMENT);

   nir_builder b = nir_builder_create(nir_shader_get_entrypoint(shader));
   b.cursor =
      nir_before_block(nir_start_block(nir_shader_get_entrypoint(shader)));

   struct pfo_state state = {
      .fs = fs,
   };

   state.loads = UTIL_DYNARRAY_INIT;
   state.stores = UTIL_DYNARRAY_INIT;

   bool progress = false;

   /* TODO: instead of doing multiple passes, probably better to just cache all
    * the stores
    */
   if (!shader->info.internal && !fs->apple) {
      progress |= nir_shader_intrinsics_pass(shader,
                                             lower_alpha_to_one,
                                             nir_metadata_control_flow,
                                             &state);
   }

   if (fs->meta_present.color_write_enable) {
      progress |= nir_shader_intrinsics_pass(shader,
                                             lower_color_write_enable,
                                             nir_metadata_control_flow,
                                             NULL);
   }

   progress |= nir_shader_intrinsics_pass(shader,
                                          lower_pfo,
                                          nir_metadata_control_flow,
                                          &state);

   /* TODO: Move this check and others to outside the pass to align with
    * rest of the codebase.
    */
   /*
    * Apple A8: discard feedback (9.48) and depth feedback (pco_apple.c enc_depthf_group; on the phone 2026-12-02: GLES3
    * shaders.fragdepth 3 -> 15 / 17).
    */
   /*
    * apple-g4p (2026-12-19): and programs that write memory without early_fragment_tests, as Rogue: their depth test
    * after the program (the interpolated depth fed back), or the hardware's early test skipped fragments whose side
    * effects GL / Vulkan require (GLES3.1 no_early_fragment_tests_depth: 496 of 1024 ran). G4P_NOMEMDEPTHF=1: old.
    */
   if (!shader->info.internal &&
       (!fs->apple || (!state.depth_feedback_src && shader_demotes(shader)) ||
        (state.depth_feedback_src) ||
        (shader->info.writes_memory && !shader->info.fs.early_fragment_tests && !g4p_opt(NOMEMDEPTHF)) ||
        (!g4p_opt(NOCOVMASK) && (state.apple_drop || fs->uses.apple_sample_mask))))
      progress |= lower_isp_fb(&b, &state);

   if (shader->info.fs.early_fragment_tests)
      progress |= handle_early_frag(shader, &state);

   progress |= sink_outputs(shader, &state);

   if (!shader->info.internal)
      progress |= z_replicate(shader, &state);

   util_dynarray_fini(&state.stores);
   util_dynarray_fini(&state.loads);

   return progress;
}

static bool lower_pvi(nir_builder *b, nir_intrinsic_instr *intr, void *cb_data)
{
   struct pvi_state *state = cb_data;

   if (intr->intrinsic != nir_intrinsic_load_input)
      return false;

   if (is_processed(intr))
      return false;

   unsigned start_comp = nir_intrinsic_component(intr);
   unsigned num_comps = intr->def.num_components;

   ASSERTED gl_vert_attrib location = nir_intrinsic_io_semantics(intr).location;
   assert(location >= VERT_ATTRIB_GENERIC0 &&
          location <= VERT_ATTRIB_GENERIC15);

   ASSERTED nir_src *offset = &intr->src[0];
   assert(nir_src_as_uint(*offset) == 0);

   nir_def *attrib = state->attribs[location - VERT_ATTRIB_GENERIC0];
   assert(attrib);

   b->cursor = nir_before_instr(&intr->instr);
   attrib = nir_channels(b, attrib, BITFIELD_RANGE(start_comp, num_comps));
   nir_def_rewrite_uses(&intr->def, attrib);
   nir_instr_remove(&intr->instr);
   return true;
}

/**
 * \brief Per-vertex input pass.
 *
 * \param[in,out] shader NIR shader.
 * \param[in,out] vs Vertex shader-specific data.
 * \return True if the pass made progress.
 */
bool pco_nir_pvi(nir_shader *shader, pco_vs_data *vs)
{
   assert(shader->info.stage == MESA_SHADER_VERTEX);

   struct pvi_state state = { .vs = vs };

   nir_builder b = nir_builder_at(
      nir_before_block(nir_start_block(nir_shader_get_entrypoint(shader))));
   for (unsigned u = 0; u < ARRAY_SIZE(state.attribs); ++u) {
      gl_vert_attrib location = u + VERT_ATTRIB_GENERIC0;
      enum pipe_format format = vs->attrib_formats[location];
      if (format == PIPE_FORMAT_NONE)
         continue;

      /* Update the type of the stored variable, remove any fractional vars. */
      nir_variable *var = NULL;
      nir_alu_type base_type = 0;
      nir_foreach_variable_with_modes_safe (iter_var,
                                            shader,
                                            nir_var_shader_in) {
         if (iter_var->data.location != location)
            continue;

         if (!base_type)
            base_type = nir_get_nir_type_for_glsl_type(iter_var->type);
#ifndef NDEBUG
         else
            assert(base_type == nir_get_nir_type_for_glsl_type(iter_var->type));
#endif /* NDEBUG */

         if (!iter_var->data.location_frac) {
            assert(!var);
            var = iter_var;
            continue;
         }

         exec_node_remove(&iter_var->node);
      }

      if (!var) {
         if (!base_type)
            continue;

         /* An attrib var was found but was fractional so we dropped it. */
         var = nir_variable_create(shader, nir_var_shader_in, NULL, NULL);
         var->data.location = location;
      }

      unsigned format_dwords =
         DIV_ROUND_UP(util_format_get_blocksize(format), sizeof(uint32_t));
      var->type = glsl_uvec_type(format_dwords);

      nir_def *packed_comps[4];
      for (unsigned c = 0; c < ARRAY_SIZE(packed_comps); ++c) {
         packed_comps[c] = nir_load_input(&b,
                                          1,
                                          32,
                                          nir_imm_int(&b, 0),
                                          .range = 1,
                                          .component = c,
                                          .dest_type = nir_type_invalid | 32,
                                          .io_semantics = (nir_io_semantics){
                                             .location = location,
                                             .num_slots = 1,
                                          });
      }

      state.attribs[u] =
         unpack_from_format_apple(&b, packed_comps, base_type, format, 4, vs->apple);
   }

   nir_shader_intrinsics_pass(shader,
                              lower_pvi,
                              nir_metadata_control_flow,
                              &state);

   return true;
}

/**
 * \brief Checks if the point size is written, saving the intrinsic if so.
 *
 * \param[in] b NIR builder.
 * \param[in] intr NIR intrinsic instruction.
 * \param[in] cb_data User callback data.
 * \return True if the instruction was lowered.
 */
static bool
find_psiz_write(nir_builder *b, nir_intrinsic_instr *intr, void *cb_data)
{
   if (intr->intrinsic != nir_intrinsic_store_output)
      return false;

   struct nir_io_semantics io_semantics = nir_intrinsic_io_semantics(intr);
   if (io_semantics.location == VARYING_SLOT_PSIZ) {
      nir_intrinsic_instr **psiz_write = cb_data;
      *psiz_write = intr;
   }

   return false;
}

static inline nir_xfb_output_info *
xfb_output_info_for_varying(const nir_shader *shader, gl_varying_slot location)
{
   if (!shader->xfb_info)
      return NULL;

   for (unsigned u = 0; u < shader->xfb_info->output_count; ++u)
      if (shader->xfb_info->outputs[u].location == location)
         return &shader->xfb_info->outputs[u];

   return NULL;
}

/**
 * \brief Vertex shader point size pass for xfb.
 *
 * \param[in,out] shader NIR shader.
 * \return True if the pass made progress.
 */
bool pco_nir_point_size_xfb(nir_shader *shader)
{
   assert(shader->info.stage == MESA_SHADER_VERTEX);

   nir_intrinsic_instr *psiz_write = NULL;
   nir_shader_intrinsics_pass(shader,
                              find_psiz_write,
                              nir_metadata_all,
                              &psiz_write);

   nir_function_impl *impl = nir_shader_get_entrypoint(shader);

   /* No point size written, nothing to do. */
   if (!psiz_write)
      return nir_no_progress(impl);

   nir_xfb_output_info *xfb_output_info =
      xfb_output_info_for_varying(shader, VARYING_SLOT_PSIZ);

   /* No xfb outputs using point size. */
   if (!xfb_output_info)
      return nir_no_progress(impl);

   /* Find unused varying slot to use and create the new variable. */
   gl_varying_slot clone_slot = VARYING_SLOT_VAR0;
   nir_foreach_shader_out_variable (var, shader) {
      clone_slot = MAX2(clone_slot, var->data.location + 1);
   }
   assert(clone_slot < VARYING_SLOT_MAX);

   nir_create_variable_with_location(shader,
                                     nir_var_shader_out,
                                     clone_slot,
                                     glsl_float_type());

   xfb_output_info->location = clone_slot;

   nir_builder b = nir_builder_at(
         nir_after_block(nir_impl_last_block(impl)));

   nir_store_output(&b,
         psiz_write->src[0].ssa,
         psiz_write->src[1].ssa,
         .base = 0,
         .range = 1,
         .write_mask = 1,
         .component = 0,
         .src_type = nir_type_float32,
         .io_semantics = (nir_io_semantics){
         .location = clone_slot,
         .num_slots = 1,
         });

   return nir_progress(true, impl, nir_metadata_control_flow);
}

/**
 * \brief Vertex shader point size pass.
 *
 * \param[in,out] shader NIR shader.
 * \return True if the pass made progress.
 */
bool pco_nir_point_size(nir_shader *shader)
{
   assert(shader->info.stage == MESA_SHADER_VERTEX);

   nir_intrinsic_instr *psiz_write = NULL;
   nir_shader_intrinsics_pass(shader,
                              find_psiz_write,
                              nir_metadata_all,
                              &psiz_write);

   /* Nothing to do if the shader already writes the point size. */
   if (psiz_write)
      return false;

   /* Create a point size variable if there isn't one. */
   nir_get_variable_with_location(shader,
                                  nir_var_shader_out,
                                  VARYING_SLOT_PSIZ,
                                  glsl_float_type());

   nir_function_impl *entrypoint = nir_shader_get_entrypoint(shader);
   /* Add a point size write. */
   nir_builder b = nir_builder_at(
      nir_after_block(nir_impl_last_block(entrypoint)));

   nir_store_output(&b,
                    nir_imm_float(&b, PVR_POINT_SIZE_RANGE_MIN),
                    nir_imm_int(&b, 0),
                    .base = 0,
                    .range = 1,
                    .write_mask = 1,
                    .component = 0,
                    .src_type = nir_type_float32,
                    .io_semantics = (nir_io_semantics){
                       .location = VARYING_SLOT_PSIZ,
                       .num_slots = 1,
                    });

   return nir_progress(true, entrypoint,
                nir_metadata_control_flow);
}

static bool lower_front_face(nir_builder *b, nir_intrinsic_instr *intr)
{
   nir_def *face_ccw = nir_load_face_ccw_pco(b);
   nir_def *front_face = nir_ieq_imm(b, face_ccw, 0);

   nir_def *ff_op = nir_load_front_face_op_pco(b);
   nir_def *ff_elems[] = {
      [PCO_FRONT_FACE_OP_NOP] = front_face,
      [PCO_FRONT_FACE_OP_SWAP] = nir_inot(b, front_face),
      [PCO_FRONT_FACE_OP_TRUE] = nir_imm_true(b),
   };

   nir_def *ff_selected =
      nir_select_from_ssa_def_array(b, ff_elems, ARRAY_SIZE(ff_elems), ff_op);
   nir_def_rewrite_uses(&intr->def, ff_selected);
   nir_instr_remove(&intr->instr);
   return true;
}

static bool lower_sample_mask_in(nir_builder *b, nir_intrinsic_instr *intr)
{
   nir_def *mask =
      nir_ubitfield_extract_imm(b,
                                nir_load_fs_meta_pco(b),
                                PVR_FS_META_SAMPLE_MASK_OFFSET,
                                PVR_FS_META_SAMPLE_MASK_LENGTH);
   mask = nir_iand(b, mask, nir_load_savmsk_vm_pco(b));
   nir_def_rewrite_uses(&intr->def, mask);
   nir_instr_remove(&intr->instr);
   return true;
}

static bool
lower_fs_intr(nir_builder *b, nir_intrinsic_instr *intr, void *cb_data)
{
   const bool apple = cb_data != NULL;
   b->cursor = nir_before_instr(&intr->instr);

   /*
    * Apple A8 (9.48): single sample, no vertex-mask read yet: every invocation is covered. 2026-12-19: on a
    * multisampled draw (the fragment meta word's sample-shading bit, set for programs reading the mask, pco_nir.c)
    * the samples the sample mask state lets through (GLES3.1 sample_mask_in.sample_mask.*: no bit outside
    * SAMPLE_MASK); G4P_NOMASKINMETA=1: 1 always.
    */
   if (apple && intr->intrinsic == nir_intrinsic_load_sample_mask_in) {
      nir_def *r = nir_imm_int(b, 1);
      if (!g4p_opt(NOMASKINMETA)) {
         nir_def *meta = nir_load_fs_meta_pco(b);
         nir_def *ms = nir_ubitfield_extract_imm(b, meta, PVR_FS_META_SAMPLE_SHADING, PVR_FS_META_SAMPLE_SHADING_LENGTH);
         nir_def *mask = nir_iand_imm(b,
                                      nir_ubitfield_extract_imm(b, meta, PVR_FS_META_SAMPLE_MASK_OFFSET,
                                                                PVR_FS_META_SAMPLE_MASK_LENGTH),
                                      0xf);
         r = nir_bcsel(b, nir_i2b(b, ms), mask, r);
      }
      nir_def_rewrite_uses(&intr->def, r);
      nir_instr_remove(&intr->instr);
      return true;
   }

   switch (intr->intrinsic) {
   case nir_intrinsic_load_front_face:
      return lower_front_face(b, intr);

   case nir_intrinsic_load_sample_mask_in:
      return lower_sample_mask_in(b, intr);

   /* Drop these, already handled by nir_lower_is_helper_invocation. */
   case nir_intrinsic_demote:
   case nir_intrinsic_demote_if:
      nir_instr_remove(&intr->instr);
      return true;

   default:
      break;
   }

   return false;
}

bool pco_nir_lower_fs_intrinsics(nir_shader *shader, bool apple)
{
   assert(shader->info.stage == MESA_SHADER_FRAGMENT);

   return nir_shader_intrinsics_pass(shader,
                                     lower_fs_intr,
                                     nir_metadata_control_flow,
                                     apple ? (void *)1 : NULL);
}

static bool
lower_vs_intr(nir_builder *b, nir_intrinsic_instr *intr, UNUSED void *cb_data)
{
   b->cursor = nir_before_instr(&intr->instr);

   switch (intr->intrinsic) {
   /* First vs base vertex is handled in the PDS, so they're equivalent. */
   case nir_intrinsic_load_first_vertex:
      nir_def_replace(&intr->def, nir_load_base_vertex(b));
      nir_instr_free(&intr->instr);
      return true;

   default:
      break;
   }

   return false;
}

bool pco_nir_lower_vs_intrinsics(nir_shader *shader)
{
   assert(shader->info.stage == MESA_SHADER_VERTEX);

   return nir_shader_intrinsics_pass(shader,
                                     lower_vs_intr,
                                     nir_metadata_control_flow,
                                     NULL);
}

void pco_nir_lower_clip_cull_vars(nir_shader *shader)
{
   unsigned clip_cull_comps = shader->info.clip_distance_array_size +
                              shader->info.cull_distance_array_size;
   if (!clip_cull_comps)
      return;

   /* Remove the old variables. */
   const gl_varying_slot clip_cull_locations[] = {
      VARYING_SLOT_CLIP_DIST0,
      VARYING_SLOT_CLIP_DIST1,
   };

   nir_variable *var;
   for (unsigned u = 0; u < ARRAY_SIZE(clip_cull_locations); ++u) {
      gl_varying_slot location = clip_cull_locations[u];
      while ((var = nir_find_variable_with_location(shader,
                                                    nir_var_shader_out,
                                                    location))) {
         exec_node_remove(&var->node);
      }
   }

   /* Create new variables. */
   nir_create_variable_with_location(shader,
                                     nir_var_shader_out,
                                     VARYING_SLOT_CLIP_DIST0,
                                     glsl_vec_type(MIN2(clip_cull_comps, 4)));

   if (clip_cull_comps > 4) {
      nir_create_variable_with_location(shader,
                                        nir_var_shader_out,
                                        VARYING_SLOT_CLIP_DIST1,
                                        glsl_vec_type(clip_cull_comps - 4));
   }
}

static bool
clone_clip_cull_stores(nir_builder *b, nir_intrinsic_instr *intr, void *data)
{
   if (intr->intrinsic != nir_intrinsic_store_deref)
      return false;

   nir_deref_instr *deref = nir_src_as_deref(intr->src[0]);
   if (deref->deref_type != nir_deref_type_array &&
       deref->deref_type != nir_deref_type_var)
      return false;

   nir_variable *var = nir_deref_instr_get_variable(deref);
   if (var->data.location != VARYING_SLOT_CLIP_DIST0 &&
       var->data.location != VARYING_SLOT_CLIP_DIST1)
      return false;

   b->cursor = nir_after_instr(&intr->instr);

   /* A geometry shader's rasterization VS (vulkan/poly) stores whole vectors
    * rather than the elements of a compact array.
    */
   if (deref->deref_type == nir_deref_type_var) {
      nir_variable *clone_var = data;
      const unsigned base =
         (var->data.location - VARYING_SLOT_CLIP_DIST0) * 4 +
         var->data.location_frac;

      if (!glsl_type_is_vector_or_scalar(var->type))
         return false;

      u_foreach_bit (c, nir_intrinsic_write_mask(intr)) {
         if (base + c < glsl_get_length(clone_var->type))
            nir_store_array_var_imm(b, clone_var, base + c,
                                    nir_channel(b, intr->src[1].ssa, c), 1);
      }

      return true;
   }

   unsigned var_index = var->data.location - VARYING_SLOT_CLIP_DIST0;
   nir_def *index =
      nir_iadd_imm(b, deref->arr.index.ssa, var->data.location_frac);
   index = nir_iadd_imm(b, index, var_index * 4);

   nir_variable *clone_var = data;
   nir_store_array_var(b, clone_var, index, intr->src[1].ssa, 1);

   return true;
}

static bool
swap_clip_cull_load(nir_builder *b, nir_intrinsic_instr *intr, void *cb_data)
{
   if (intr->intrinsic != nir_intrinsic_load_deref)
      return false;

   nir_deref_instr *deref = nir_src_as_deref(intr->src[0]);
   if (deref->deref_type != nir_deref_type_array)
      return false;

   nir_variable *var = nir_deref_instr_get_variable(deref);

   if (var->data.location != VARYING_SLOT_CLIP_DIST0 &&
       var->data.location != VARYING_SLOT_CLIP_DIST1)
      return false;

   b->cursor = nir_before_instr(&intr->instr);

   unsigned var_index = var->data.location - VARYING_SLOT_CLIP_DIST0;
   nir_def *index =
      nir_iadd_imm(b, deref->arr.index.ssa, var->data.location_frac);
   index = nir_iadd_imm(b, index, var_index * 4);

   nir_variable *clone_var = cb_data;
   nir_def *loaded_clone_var = nir_load_array_var(b, clone_var, index);
   nir_def_rewrite_uses(&intr->def, loaded_clone_var);
   nir_instr_remove(&intr->instr);
   return true;
}

bool pco_nir_link_clip_cull_vars(nir_shader *producer, nir_shader *consumer)
{
   if (producer->info.stage != MESA_SHADER_VERTEX ||
       (consumer && consumer->info.stage != MESA_SHADER_FRAGMENT)) {
      return false;
   }

   unsigned clip_cull_comps;
   if (consumer) {
      clip_cull_comps = consumer->info.clip_distance_array_size +
                        consumer->info.cull_distance_array_size;
   } else {
      clip_cull_comps = producer->info.clip_distance_array_size +
                        producer->info.cull_distance_array_size;
   }

   /* Skip if clip/cull comps aren't actually consumed. */
   if (!clip_cull_comps)
      return false;

   const glsl_type *clone_var_type =
      glsl_array_type(glsl_float_type(), clip_cull_comps, 0);

   /* Find unused varying slot to use and create the variables. */
   gl_varying_slot clone_slot = VARYING_SLOT_VAR0;
   nir_foreach_shader_out_variable (var, producer) {
      clone_slot = MAX2(clone_slot, var->data.location + 1);
   }
   assert(clone_slot < VARYING_SLOT_MAX);

   nir_variable *clone_var =
      nir_variable_create(producer, nir_var_shader_out, clone_var_type, NULL);
   clone_var->data.location = clone_slot;

   nir_shader_intrinsics_pass(producer,
                              clone_clip_cull_stores,
                              nir_metadata_control_flow,
                              clone_var);

   if (consumer) {
      clone_var =
         nir_variable_create(consumer, nir_var_shader_in, clone_var_type, NULL);
      clone_var->data.location = clone_slot;

      nir_shader_intrinsics_pass(consumer,
                                 swap_clip_cull_load,
                                 nir_metadata_control_flow,
                                 clone_var);
   } else {
      /* TODO: we do this in this manner because of the cloned clip/cull
       * array(s) being "scalarised" to one varying per element... there are
       * better ways.
       */
      unsigned output_count = 0;
      nir_xfb_info *xfb_info = producer->xfb_info;

      for (unsigned u = 0; u < xfb_info->output_count; ++u) {
         gl_varying_slot location = xfb_info->outputs[u].location;

         if (location != VARYING_SLOT_CLIP_DIST0 &&
             location != VARYING_SLOT_CLIP_DIST1) {
            ++output_count;
            continue;
         }

         output_count += util_bitcount(xfb_info->outputs[u].component_mask);
      }

      nir_xfb_info *xfb =
         rzalloc_size(producer, nir_xfb_info_size(output_count));
      memcpy(xfb, xfb_info, sizeof(*xfb));
      xfb->output_count = output_count;

      unsigned output = 0;
      for (unsigned u = 0; u < xfb_info->output_count; ++u) {
         gl_varying_slot location = xfb_info->outputs[u].location;

         if (location != VARYING_SLOT_CLIP_DIST0 &&
             location != VARYING_SLOT_CLIP_DIST1) {
            memcpy(&xfb->outputs[output++],
                   &xfb_info->outputs[u],
                   sizeof(*xfb->outputs));
            continue;
         }

         unsigned offset = (location - VARYING_SLOT_CLIP_DIST0) * 4;

         unsigned comp = 0;
         u_foreach_bit (b, xfb_info->outputs[u].component_mask) {
            xfb->outputs[output++] = (nir_xfb_output_info){
               .buffer = xfb_info->outputs[u].buffer,
               .offset = xfb_info->outputs[u].offset + comp,
               .location = clone_slot + offset + b,
               .high_16bits = xfb_info->outputs[u].high_16bits,
               .component_mask = 1,
               .component_offset = 0,
            };

            /* TODO: hardcoded size of 4 for now... might be ok overall since
             * clip/cull array types are fixed?
             */
            comp += 4;
         }
      }
      assert(output == output_count);

      ralloc_free(producer->xfb_info);
      producer->xfb_info = xfb;
   }

   return true;
}

static nir_def *alu_iter(nir_builder *b,
                         nir_def *coords,
                         unsigned component,
                         struct nir_io_semantics io_semantics)
{
   nir_def *coeffs = nir_load_fs_coeffs_pco(b,
                                            .component = component,
                                            .io_semantics = io_semantics);

   nir_def *result = nir_ffma_weak(b,
                                   nir_channel(b, coeffs, 1),
                                   nir_channel(b, coords, 1),
                                   nir_channel(b, coeffs, 2));
   result =
      nir_ffma_weak(b, nir_channel(b, coeffs, 0), nir_channel(b, coords, 0), result);

   return result;
}

static nir_def *fs_is_single_sampled_covmsk(nir_builder *b)
{
   nir_def *msaa_samples = nir_bit_count(
      b,
      nir_u2u32(b, nir_alpha_to_coverage(b, nir_imm_float(b, 1.0f))));

   return nir_ieq_imm(b, msaa_samples, 1);
}

static bool pco_nir_apple; /* set while lowering an A8 fragment shader */

static nir_def *fs_is_single_sampled_meta(nir_builder *b)
{
   /* apple-g4p: single-sampled (no MSAA on the A8 path yet, 9.60) */
   if (pco_nir_apple)
      return nir_imm_true(b);
   return nir_ieq_imm(
      b,
      nir_ubitfield_extract_imm(b,
                                nir_load_fs_meta_pco(b),
                                PVR_FS_META_SAMPLE_SHADING,
                                PVR_FS_META_SAMPLE_SHADING_LENGTH),
      0);
}

/* TODO: revisit */
static nir_def *fs_is_single_sampled(nir_builder *b)
{
   return b->shader->info.internal ? fs_is_single_sampled_covmsk(b)
                                   : fs_is_single_sampled_meta(b);
}

static bool
lower_sample_pos(nir_builder *b, nir_intrinsic_instr *intr, pco_fs_data *fs)
{
   pco_nir_apple = fs->apple;
   b->cursor = nir_before_instr(&intr->instr);

   nir_def *msaa_samples = nir_bit_count(
      b,
      nir_u2u32(b, nir_alpha_to_coverage(b, nir_imm_float(b, 1.0f))));

   nir_def *sample_id = intr->intrinsic == nir_intrinsic_load_sample_pos
                           ? nir_load_sample_id(b)
                           : intr->src[0].ssa;

   nir_def *dword_index =
      nir_ishr_imm(b, nir_iadd(b, msaa_samples, sample_id), 2);

   nir_def *packed_sample_location =
      nir_load_packed_sample_location_pco(b, dword_index);
   fs->uses.sample_locations = true;

   nir_def *byte_index = nir_iand_imm(b, sample_id, 0b11);

   packed_sample_location =
      nir_extract_u8(b, packed_sample_location, byte_index);

   nir_def *sample_location =
      nir_vec2(b,
               nir_ubitfield_extract_imm(b, packed_sample_location, 0, 4),
               nir_ubitfield_extract_imm(b, packed_sample_location, 4, 4));

   sample_location = nir_u2f32(b, sample_location);
   sample_location = nir_fdiv_imm(b, sample_location, 16.0f);
   sample_location = nir_bcsel(b,
                               fs_is_single_sampled(b),
                               nir_imm_vec2(b, 0.5f, 0.5f),
                               sample_location);

   nir_def_replace(&intr->def, sample_location);
   nir_instr_free(&intr->instr);

   return true;
}

static bool
lower_interp(nir_builder *b, nir_intrinsic_instr *intr, void *cb_data)
{
   pco_fs_data *fs = cb_data;
   b->cursor = nir_before_instr(&intr->instr);

   switch (intr->intrinsic) {
   case nir_intrinsic_load_sample_pos:
   case nir_intrinsic_load_sample_pos_from_id:
      return lower_sample_pos(b, intr, fs);

   case nir_intrinsic_load_interpolated_input:
      break;

   default:
      return false;
   }

   nir_intrinsic_instr *bary = nir_src_as_intrinsic(intr->src[0]);
   assert(bary);

   /* Skip cases that don't need handling. */
   if (bary->intrinsic != nir_intrinsic_load_barycentric_at_offset)
      return false;

   assert(nir_src_as_uint(intr->src[1]) == 0);

   nir_def *coords = nir_load_tile_coord_pco(b, 2);
   coords = nir_fadd(b, coords, bary->src[0].ssa);

   enum glsl_interp_mode interp_mode = nir_intrinsic_interp_mode(bary);
   nir_def *rhw = alu_iter(b,
                           coords,
                           3,
                           (struct nir_io_semantics){
                              .location = VARYING_SLOT_POS,
                              .num_slots = 1,
                           });

   nir_def *comps[4];
   for (unsigned u = 0; u < intr->def.num_components; ++u) {
      comps[u] = alu_iter(b, coords, u, nir_intrinsic_io_semantics(intr));
      if (interp_mode != INTERP_MODE_NOPERSPECTIVE)
         comps[u] = nir_fdiv(b, comps[u], rhw);
   }

   nir_def *repl = nir_vec(b, comps, intr->def.num_components);
   nir_def_replace(&intr->def, repl);
   nir_instr_free(&intr->instr);

   return true;
}

bool pco_nir_lower_interpolation(nir_shader *shader, pco_fs_data *fs)
{
   bool progress = false;

   progress |= nir_opt_barycentric(shader, true);
   progress |= nir_shader_intrinsics_pass(shader,
                                          lower_interp,
                                          nir_metadata_control_flow,
                                          fs);

   return progress;
}

static bool lower_load_view_index_fs(struct nir_builder *b,
                                     nir_intrinsic_instr *intr,
                                     void *cb_data)
{
   if (intr->intrinsic != nir_intrinsic_load_view_index)
      return false;

   nir_variable *view_index_var = cb_data;
   b->cursor = nir_before_instr(&intr->instr);
   nir_def *v = nir_load_var(b, view_index_var);
   if (glsl_type_is_float(view_index_var->type))
      v = nir_f2u32(b, v);
   nir_def_replace(&intr->def, v);
   nir_instr_free(&intr->instr);

   return true;
}

bool pco_nir_link_multiview(nir_shader *producer,
                            nir_shader *consumer,
                            pco_data *consumer_data,
                            bool apple)
{
   if (producer->info.stage != MESA_SHADER_VERTEX ||
       consumer->info.stage != MESA_SHADER_FRAGMENT ||
       !consumer_data->common.multiview) {
      return false;
   }

   /* Find unused varying slot for the view index. */
   gl_varying_slot view_index_slot = VARYING_SLOT_VAR0;
   nir_foreach_shader_out_variable (var, producer) {
      view_index_slot = MAX2(view_index_slot, var->data.location + 1);
   }
   assert(view_index_slot < VARYING_SLOT_MAX);
   consumer_data->fs.view_index_slot = view_index_slot;
   consumer_data->fs.view_index_frac = 0;
   /*
    * apple-g4p (2026-12-15): a flat float (exact for view indices): the A8 link splits flat integers into halves, and
    * the input attachment layer load added after linking read the slot's raw half, 0 (multiview input_attachments:
    * every view read layer 0). G4P_MVINTVIEW=1: a flat integer as before.
    */
   const bool vi_float = apple && !g4p_opt(MVINTVIEW);
   consumer_data->fs.view_index_float = vi_float;
   const struct glsl_type *vi_type = vi_float ? glsl_float_type() : glsl_uint_type();

   /* Create output variable in the producer. */
   nir_variable *view_index_var = nir_variable_create(producer,
                                                      nir_var_shader_out,
                                                      vi_type,
                                                      "view_index");
   view_index_var->data.location = view_index_slot;
   view_index_var->data.interpolation = INTERP_MODE_FLAT;
   view_index_var->data.always_active_io = true;

   /* Store view index in the producer. */
   nir_builder b = nir_builder_at(nir_after_block(
      nir_impl_last_block(nir_shader_get_entrypoint(producer))));
   nir_def *vi = nir_load_view_index(&b);
   nir_store_var(&b, view_index_var, vi_float ? nir_u2f32(&b, vi) : vi, 1);

   /* Create input variable in the consumer. */
   view_index_var = nir_variable_create(consumer,
                                        nir_var_shader_in,
                                        vi_type,
                                        "view_index");
   view_index_var->data.location = view_index_slot;
   view_index_var->data.interpolation = INTERP_MODE_FLAT;
   view_index_var->data.always_active_io = true;

   /* Lower view index loads in the consumer. */
   nir_shader_intrinsics_pass(consumer,
                              lower_load_view_index_fs,
                              nir_metadata_control_flow,
                              view_index_var);

   return true;
}
