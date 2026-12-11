/* SPDX-License-Identifier: MIT */
#ifndef PVR_APPLE_PACK_H
#define PVR_APPLE_PACK_H

#include "common/pvr_apple_options.h"
#include "nir/nir_builder.h"

/*
 * apple-g4p (2026-12-11): R11G11B10F's 32-bit word computed without masked shifts (the A8 encoder has none in fragment
 * programs; nir_format_pack_11f11f10f needs them): each channel's f16 bits (pack_half; negative and NaN to 0), the
 * same exponent bias as the 11 / 10-bit floats, without the low 4 (R, G) or 5 (B) mantissa bits, placed by float
 * multiplies and integer adds. For the packed target of a multi-target render (common/pvr_apple_mrt.h pack8).
 */
static inline nir_def *pvr_apple_pack_11f11f10f(nir_builder *b, nir_def *rgb)
{
   static const unsigned drop[3] = { 4, 4, 5 }, shift[3] = { 0, 11, 22 };
   nir_def *acc = nir_imm_int(b, 0);
   for (unsigned c = 0; c < 3; c++) {
      nir_def *v = nir_fmax(b, nir_channel(b, rgb, c), nir_imm_float(b, 0.0f));
      nir_def *h = nir_pack_half_2x16(b, nir_vec2(b, v, nir_imm_float(b, 0.0f)));
      nir_def *hf = nir_u2f32(b, h);
      nir_def *f = nir_ffloor(b, nir_fmul_imm(b, hf, 1.0f / (float)(1u << drop[c])));
      /*
       * placed by an exact float multiply (at most 11 significant bits) and one conversion: the integer shift is k
       * doubling adds on the A8 (enc_shl), 33 per target for G and B
       */
      nir_def *q = nir_f2u32(b, g4p_opt(PACK11FSHL) || !shift[c] ? f : nir_fmul_imm(b, f, (float)(1u << shift[c])));
      if (g4p_opt(PACK11FSHL) && shift[c])
         q = nir_imul_imm(b, q, 1u << shift[c]);
      acc = nir_iadd(b, acc, q);
   }
   return acc;
}

#endif
