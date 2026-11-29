/* SPDX-License-Identifier: MIT */
#ifndef PVR_APPLE_WIDE_H
#define PVR_APPLE_WIDE_H

#include <stdbool.h>
#include <stdlib.h>
#include "util/format/u_format.h"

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
 * Opt-in, G4P_WIDE=1 (2026-11-29): no CTS gain measured on its 73-case list (off 8 pass, on 7 + 1 flake), and a
 * render into a wide R8 target lost the device (synchronization.op.single_queue.fence.write_draw_read_image_fragment
 * .image_128x128_r8_unorm; G4P_NOWIDERT=1 avoids it).
 *
 * The compiler cannot see an image's usage: every image the shader stores to / loads from as an image has storage
 * usage, so the format alone decides (pvr_apple_wide_pipe()).
 */
static inline enum pipe_format pvr_apple_wide_as(enum pipe_format f)
{
   if (!getenv("G4P_WIDE") || getenv("G4P_NOWIDE"))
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

/* the bytes a texel of format f takes in an image (wide: a 32-bit slot) */
static inline unsigned pvr_apple_texel_bytes(enum pipe_format f, bool wide)
{
   return wide && pvr_apple_wide_pipe(f) ? 4 : util_format_get_blocksize(f);
}

#endif
