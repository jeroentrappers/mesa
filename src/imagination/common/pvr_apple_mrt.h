/* SPDX-License-Identifier: MIT */
#ifndef PVR_APPLE_MRT_H
#define PVR_APPLE_MRT_H

#include <stdbool.h>
#include <stdlib.h>
#include "util/format/u_format.h"

/*
 * apple-g4p (9.69): the output registers a colour target of a multi-target render takes on the A8, the rule of the
 * winsys's single-target table (pvr_g4p.c g4p_target_format()): 32-bit channels one raw register each; 8 / 16-bit
 * integers packed by the shader, one register (two for RGBA16); 2-byte packed formats one; other normalised / float
 * formats f16 pairs, one register for R / RG, two for more channels. 0: not in a multi-target render. The A8 stores
 * at most 4 registers per pixel (re/A8-GPU-MODEL.md section 12). G4P_NOMRTWIDE=1: only RGBA8 / BGRA8 and R32
 * (the forms proven on the device before).
 */
static inline unsigned pvr_apple_mrt_regs_pipe(enum pipe_format f)
{
   const struct util_format_description *d = util_format_description(f);
   if (!d || f == PIPE_FORMAT_NONE || (d->colorspace != UTIL_FORMAT_COLORSPACE_RGB && d->colorspace != UTIL_FORMAT_COLORSPACE_SRGB))
      return 0;
   const unsigned nc = d->nr_channels, bs = d->block.bits / 8;
   const bool all32 = d->channel[0].size == 32 && (nc < 2 || d->channel[1].size == 32);
   if (getenv("G4P_NOMRTWIDE")) {
      if (f == PIPE_FORMAT_R8G8B8A8_UNORM || f == PIPE_FORMAT_B8G8R8A8_UNORM)
         return 2;
      return f == PIPE_FORMAT_R32_FLOAT || f == PIPE_FORMAT_R32_UINT || f == PIPE_FORMAT_R32_SINT ? 1 : 0;
   }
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

#endif
