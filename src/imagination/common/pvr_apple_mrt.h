/* SPDX-License-Identifier: MIT */
#ifndef PVR_APPLE_MRT_H
#define PVR_APPLE_MRT_H

#include <stdbool.h>
#include <stdlib.h>
#include "util/format/u_format.h"
#include "common/pvr_apple_options.h"

/*
 * apple-g4p (9.69): the output registers a colour target of a multi-target render takes on the A8, the rule of the
 * winsys's single-target table (pvr_g4p.c g4p_target_format()): 32-bit channels one raw register each; 8 / 16-bit
 * integers packed by the shader, one register (two for RGBA16); 2-byte packed formats one; other normalised / float
 * formats f16 pairs, one register for R / RG, two for more channels. 0: not in a multi-target render. The A8 stores
 * up to 8 registers per pixel (re/A8-GPU-MODEL.md section 12; 4 was a probe artifact, pvr_apple_out_regs_max()).
 */
/*
 * 2026-12-18: the output registers a pixel's targets may take: 8 (probe P5: the end of tile stores from r4+ once the
 * fragment and end-of-tile emits cover them; iOS emits up to 7, cap1218 d18-mrt-*). G4P_OUTREGS4=1: 4, as before.
 */
static inline unsigned pvr_apple_out_regs_max(void)
{
   return g4p_opt(OUTREGS4) ? 4u : 8u;
}

static inline unsigned pvr_apple_mrt_regs_pipe(enum pipe_format f)
{
   const struct util_format_description *d = util_format_description(f);
   if (!d || f == PIPE_FORMAT_NONE || (d->colorspace != UTIL_FORMAT_COLORSPACE_RGB && d->colorspace != UTIL_FORMAT_COLORSPACE_SRGB))
      return 0;
   const unsigned nc = d->nr_channels, bs = d->block.bits / 8;
   const bool all32 = d->channel[0].size == 32 && (nc < 2 || d->channel[1].size == 32);
   if (d->block.width != 1 || d->block.height != 1 || util_format_is_depth_or_stencil(f))
      return 0;
   if (all32)
      return nc == 3 ? 0 : nc;
   if (util_format_is_pure_integer(f))
      return bs <= 4 ? 1 : bs == 8 ? 2 : 0;
   if (bs == 2 && nc >= 3)
      return 1;
   return nc <= 2 ? 1 : 2;
}

/*
 * 2026-11-28: several 8-bit RGBA / BGRA UNORM targets over the 4 registers as f16 pairs (3 x RGBA8: 6): each packed by
 * the shader into one raw 32-bit register instead (stored as RGBA8UI's word, the bytes in the format's memory order),
 * when that fits. Only then (blending reads the f16-pair tile; such renders were refused before).
 */
static inline bool pvr_apple_mrt_pack8_fmt(enum pipe_format f)
{
   /* every 32-bit normalised / packed-float target the shader can pack itself (sRGB: the shader encodes on the A8) */
   return f == PIPE_FORMAT_R8G8B8A8_UNORM || f == PIPE_FORMAT_B8G8R8A8_UNORM || f == PIPE_FORMAT_R8G8B8A8_SRGB ||
          f == PIPE_FORMAT_B8G8R8A8_SRGB || f == PIPE_FORMAT_R10G10B10A2_UNORM ||
          (f == PIPE_FORMAT_R11G11B10_FLOAT && !g4p_opt(NOPACK11F)); /* 2026-12-11: common/pvr_apple_pack.h */
}

static inline bool pvr_apple_mrt_pack8(const enum pipe_format *f, unsigned n)
{
   if (n < 2)
      return false;
   unsigned wide = 0, packed = 0;
   for (unsigned i = 0; i < n; i++) {
      const unsigned r = pvr_apple_mrt_regs_pipe(f[i]);
      if (!r)
         return false;
      wide += r;
      packed += pvr_apple_mrt_pack8_fmt(f[i]) ? 1 : r;
   }
   return wide > pvr_apple_out_regs_max() && packed <= pvr_apple_out_regs_max();
}

/*
 * the pack8 decision of a fragment shader from its four colour slots' formats (pco_nir_pvfio.c, pco_apple.c): the
 * formatted slots from the first; with gaps allowed, every formatted slot (the render setup's compacted list).
 */
static inline bool pvr_apple_mrt_pack8_slots(const enum pipe_format *slot_fmt)
{
   enum pipe_format fl[4];
   unsigned nf = 0;
   for (unsigned i = 0; i < 4; i++) {
      if (slot_fmt[i] != PIPE_FORMAT_NONE)
         fl[nf++] = slot_fmt[i];
   }
   return pvr_apple_mrt_pack8(fl, nf);
}

#endif
