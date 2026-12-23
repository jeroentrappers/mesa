/* SPDX-License-Identifier: MIT */
#ifndef PVR_APPLE_WIDE_H
#define PVR_APPLE_WIDE_H

#include <stdbool.h>
#include <stdlib.h>
#include "util/format/u_format.h"
#include "common/pvr_apple_options.h"

/*
 * apple-g4p (2026-11-29): "wide" storage images. The A8's image stores are memory stores of whole 32-bit words
 * (pco_nir_tex.c apple_image_pack: no A8 image write form is known, and no narrower store), so a 1- or 2-byte texel
 * could only be written by a read-modify-write that races with the neighbouring invocations' texels (CTS
 * synchronization* r8_unorm / r16_uint: refused). Optimal-tiled storage images of the R8 / R16 formats therefore give
 * each texel a 32-bit slot, its value in the slot's low bytes (the layout of an optimal image is the driver's):
 * shaders store / load the whole word, the texture unit samples the slot as the 32-bit format of the same channel
 * type (pvr_apple_wide_as(): R8 as RGBA8, R16 as RG16, red read, the rest ignored by the view's swizzle), the end of
 * tile stores 32 bits per pixel (pvr_g4p.c), and the CPU transfers address texels by the slot (apple_cpu_transfer).
 * Linear-tiled images keep their packed layout (the application addresses them): no storage for these formats there
 * (pvr_formats.c). Not R8G8: the pixel packing of its integer render targets is not proven.
 *
 * Opt-in,op.single_queue.fence.write_draw_read_image_fragment
 * .image_128x128_r8_unorm;
 *
 * The compiler cannot see an image's usage: every image the shader stores to / loads from as an image has storage
 * usage, so the format alone decides (pvr_apple_wide_pipe()).
 */
static inline enum pipe_format pvr_apple_wide_as(enum pipe_format f)
{
   return PIPE_FORMAT_NONE;
   switch (f) {
   case PIPE_FORMAT_R8_UNORM: return PIPE_FORMAT_R8G8B8A8_UNORM;
   case PIPE_FORMAT_R8_SNORM: return PIPE_FORMAT_R8G8B8A8_SNORM;
   case PIPE_FORMAT_R8_UINT: return PIPE_FORMAT_R8G8B8A8_UINT;
   case PIPE_FORMAT_R8_SINT: return PIPE_FORMAT_R8G8B8A8_SINT;
   case PIPE_FORMAT_R16_UNORM: return PIPE_FORMAT_R16G16_UNORM;
   case PIPE_FORMAT_R16_SNORM: return PIPE_FORMAT_R16G16_SNORM;
   case PIPE_FORMAT_R16_UINT: return PIPE_FORMAT_R16G16_UINT;
   case PIPE_FORMAT_R16_SINT: return PIPE_FORMAT_R16G16_SINT;
   case PIPE_FORMAT_R16_FLOAT: return PIPE_FORMAT_R16G16_FLOAT;
   default: return PIPE_FORMAT_NONE;
   }
}

static inline bool pvr_apple_wide_pipe(enum pipe_format f)
{
   return pvr_apple_wide_as(f) != PIPE_FORMAT_NONE;
}

/*
 * apple-g4p (2026-12-23): 1- and 2-byte texels (R8, RG8, R16) as storage images in their packed layout: a load picks the
 * texel out of its 32-bit word, a store clears its bits with an atomic and, then sets them with an atomic or (the
 * neighbours' texels in the word stay whole). G4P_NONARROWIMG=1: not offered.
 */
static inline bool pvr_apple_narrow_pipe(enum pipe_format f)
{
   const struct util_format_description *d = f == PIPE_FORMAT_NONE ? NULL : util_format_description(f);
   if (!d || g4p_opt(NONARROWIMG) || d->layout != UTIL_FORMAT_LAYOUT_PLAIN || d->is_mixed ||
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

/* the bytes a texel of format f takes in an image (wide: a 32-bit slot) */
static inline unsigned pvr_apple_texel_bytes(enum pipe_format f, bool wide)
{
   return wide && pvr_apple_wide_pipe(f) ? 4 : util_format_get_blocksize(f);
}

/*
 * apple-g4p (2026-12-01): formatless storage-image stores (shaderStorageImageWriteWithoutFormat). Rogue packs the
 * texel with pck.prog and the format from the descriptor; the A8 has no form for it (every such program was refused:
 * Vulkan robustness2 no_fmt_qual, Zink's writeonly images without a format). The A8 stores texels as memory words
 * (pco_nir_tex.c apple_image_pack), so the descriptor carries the format's memory form in the image meta PCK_INFO
 * word (pvr_arch_tex_state.c) and the shader packs at run time: bits 0..4 the texel's bytes in memory (0: no memory
 * form, the store is dropped), 5..6 the channel size (1: 8, 2: 16, 3: 32 bits), 7..8 the channel count - 1,
 * 9..11 the class (0 float, 1 unorm, 2 snorm, 3 uint, 4 sint); shifted to PVR_APPLE_FMTLESS_SHIFT. The formats are
 * those of pco_nir_tex.c apple_image_format_ok() (whole 32-bit words, one channel size and type) plus the wide ones,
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
   const bool wide = pvr_apple_wide_pipe(f);
   if ((size != 8 && size != 16 && size != 32) || (!wide && !pvr_apple_narrow_pipe(f) && (d->block.bits % 32 || d->block.bits > 128)))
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
   const unsigned bytes = pvr_apple_texel_bytes(f, true);
   const unsigned size_code = size == 8 ? 1 : size == 16 ? 2 : 3;
   return (bytes | size_code << 5 | (d->nr_channels - 1) << 7 | cls << 9) << PVR_APPLE_FMTLESS_SHIFT;
}

#endif
