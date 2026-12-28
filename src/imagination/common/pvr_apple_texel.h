/* SPDX-License-Identifier: MIT */
#ifndef PVR_APPLE_TEXEL_H
#define PVR_APPLE_TEXEL_H

#include <stdbool.h>
#include <stdlib.h>
#include "util/format/u_format.h"
#include "common/pvr_apple_options.h"

/*
 * apple-g4p (2026-12-23): 1- and 2-byte texels (R8, RG8, R16) as storage images in their packed layout: a load picks the
 * texel out of its 32-bit word, a store clears its bits with an atomic and, then sets them with an atomic or (the
 * neighbours' texels in the word stay whole).
 */
static inline bool pvr_apple_narrow_pipe(enum pipe_format f)
{
   const struct util_format_description *d = f == PIPE_FORMAT_NONE ? NULL : util_format_description(f);
   if (!d || d->layout != UTIL_FORMAT_LAYOUT_PLAIN || d->is_mixed ||
       d->colorspace != UTIL_FORMAT_COLORSPACE_RGB || (d->block.bits != 8 && d->block.bits != 16))
      return false;
   for (unsigned c = 0; c < d->nr_channels; c++)
      if ((d->channel[c].size != 8 && d->channel[c].size != 16) || d->channel[c].size != d->channel[0].size ||
          d->channel[c].type != d->channel[0].type || d->channel[c].normalized != d->channel[0].normalized ||
          !(d->channel[c].normalized || d->channel[c].pure_integer || d->channel[c].type == UTIL_FORMAT_TYPE_FLOAT) ||
          d->swizzle[c] != PIPE_SWIZZLE_X + c)
         return false;
   return true;
}

/*
 * apple-g4p (2026-12-01): formatless storage-image stores (shaderStorageImageWriteWithoutFormat). Rogue packs the
 * texel with pck.prog and the format from the descriptor; the A8 has no form for it (every such program was refused:
 * Vulkan robustness2 no_fmt_qual, Zink's writeonly images without a format). The A8 stores texels as memory words
 * (pco_nir_tex.c apple_image_pack), so the descriptor carries the format's memory form in the image meta PCK_INFO
 * word (pvr_arch_tex_state.c) and the shader packs at run time: bits 0..4 the texel's bytes in memory (0: no memory
 * form, the store is dropped), 5..6 the channel size (1: 8, 2: 16, 3: 32 bits), 7..8 the channel count - 1,
 * 9..11 the class (0 float, 1 unorm, 2 snorm, 3 uint, 4 sint); shifted to PVR_APPLE_FMTLESS_SHIFT. The formats are
 * those of pco_nir_tex.c apple_image_format_ok() (whole 32-bit words, one channel size and type) plus the narrow ones,
 * in memory channel order.
 */
#define PVR_APPLE_FMTLESS_SHIFT 9U

static inline uint32_t pvr_apple_fmtless_info(enum pipe_format f)
{
   const struct util_format_description *d = f == PIPE_FORMAT_NONE ? NULL : util_format_description(f);
   if (!d || d->layout != UTIL_FORMAT_LAYOUT_PLAIN || d->is_mixed || d->colorspace != UTIL_FORMAT_COLORSPACE_RGB)
      return 0;
   const int c0 = util_format_get_first_non_void_channel(f);
   if (c0 != 0 || d->nr_channels < 1 || d->nr_channels > 4)
      return 0;
   for (unsigned c = 0; c < d->nr_channels; c++) {
      if (d->channel[c].size != d->channel[0].size || d->channel[c].type != d->channel[0].type ||
          d->channel[c].normalized != d->channel[0].normalized || d->channel[c].pure_integer != d->channel[0].pure_integer)
         return 0;
      if (d->swizzle[c] != PIPE_SWIZZLE_X + c) /* memory channel c is component c (no BGRA) */
         return 0;
   }
   const unsigned size = d->channel[0].size;
   if ((size != 8 && size != 16 && size != 32) || (!pvr_apple_narrow_pipe(f) && (d->block.bits % 32 || d->block.bits > 128)))
      return 0;
   unsigned cls;
   if (d->channel[0].type == UTIL_FORMAT_TYPE_FLOAT && size != 8)
      cls = 0;
   else if (d->channel[0].normalized && d->channel[0].type == UTIL_FORMAT_TYPE_UNSIGNED && size != 32)
      cls = 1;
   else if (d->channel[0].normalized && d->channel[0].type == UTIL_FORMAT_TYPE_SIGNED && size != 32)
      cls = 2;
   else if (d->channel[0].pure_integer && d->channel[0].type == UTIL_FORMAT_TYPE_UNSIGNED)
      cls = 3;
   else if (d->channel[0].pure_integer && d->channel[0].type == UTIL_FORMAT_TYPE_SIGNED)
      cls = 4;
   else
      return 0;
   const unsigned bytes = util_format_get_blocksize(f);
   const unsigned size_code = size == 8 ? 1 : size == 16 ? 2 : 3;
   return (bytes | size_code << 5 | (d->nr_channels - 1) << 7 | cls << 9) << PVR_APPLE_FMTLESS_SHIFT;
}

#endif
