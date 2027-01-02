/*
 * Copyright © 2022 Imagination Technologies Ltd.
 *
 * Permission is hereby granted, free of charge, to any person obtaining a copy
 * of this software and associated documentation files (the "Software"), to deal
 * in the Software without restriction, including without limitation the rights
 * to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
 * copies of the Software, and to permit persons to whom the Software is
 * furnished to do so, subject to the following conditions:
 *
 * The above copyright notice and this permission notice (including the next
 * paragraph) shall be included in all copies or substantial portions of the
 * Software.
 *
 * THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
 * IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
 * FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
 * AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
 * LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
 * OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
 * SOFTWARE.
 */

#include <stdint.h>
#include <vulkan/vulkan.h>

#include "hwdef/rogue_hw_defs.h"
#include "pco/pco_common.h"
#include "pvr_csb.h"
#include "pvr_device.h"
#include "pvr_device_info.h"
#include "pvr_formats.h"
#include "pvr_physical_device.h"
#include "pvr_tex_state.h"
#include "common/pvr_apple_texel.h"
#include "util/log.h"
#include "util/macros.h"
#include "util/u_math.h"
#include "vk_format.h"
#include "vk_log.h"
#include "common/pvr_apple_options.h"

static enum ROGUE_TEXSTATE_SWIZ pvr_get_hw_swizzle(VkComponentSwizzle comp,
                                                   enum pipe_swizzle swz)
{
   switch (swz) {
   case PIPE_SWIZZLE_0:
      return ROGUE_TEXSTATE_SWIZ_SRC_ZERO;
   case PIPE_SWIZZLE_1:
      return ROGUE_TEXSTATE_SWIZ_SRC_ONE;
   case PIPE_SWIZZLE_X:
      return ROGUE_TEXSTATE_SWIZ_SRCCHAN_0;
   case PIPE_SWIZZLE_Y:
      return ROGUE_TEXSTATE_SWIZ_SRCCHAN_1;
   case PIPE_SWIZZLE_Z:
      return ROGUE_TEXSTATE_SWIZ_SRCCHAN_2;
   case PIPE_SWIZZLE_W:
      return ROGUE_TEXSTATE_SWIZ_SRCCHAN_3;
   case PIPE_SWIZZLE_NONE:
      if (comp == VK_COMPONENT_SWIZZLE_A)
         return ROGUE_TEXSTATE_SWIZ_SRC_ONE;
      else
         return ROGUE_TEXSTATE_SWIZ_SRC_ZERO;
   default:
      UNREACHABLE("Unknown enum pipe_swizzle");
   };
}

static enum ROGUE_TEXSTATE_FORMAT
pvr_chroma_swap_format(enum ROGUE_TEXSTATE_FORMAT format)
{
   switch (format) {
   case ROGUE_TEXSTATE_FORMAT_YUV420_2PLANE:
      return ROGUE_TEXSTATE_FORMAT_YVU420_2PLANE;
   case ROGUE_TEXSTATE_FORMAT_YUV420_3PLANE:
      return ROGUE_TEXSTATE_FORMAT_YVU420_3PLANE;
   case ROGUE_TEXSTATE_FORMAT_YVU420_2PLANE:
      return ROGUE_TEXSTATE_FORMAT_YUV420_2PLANE;
   case ROGUE_TEXSTATE_FORMAT_YVU420_3PLANE:
      return ROGUE_TEXSTATE_FORMAT_YUV420_3PLANE;
   default:
      UNREACHABLE("Unsupported format");
      return ROGUE_TEXSTATE_FORMAT_INVALID;
   }
}

static uint32_t setup_pck_info(VkFormat vk_format)
{
   enum pipe_format format = vk_format_to_pipe_format(vk_format);
   bool scale = false;
   bool roundzero = false;
   bool split = false;
   enum pco_pck_format pck_format =
      pco_pipe_to_pck_format(format, &scale, &roundzero, &split);

   /* Invalidate the format bits, but clear the rest so they can still be set.
    */
   if (pck_format == ~0)
      pck_format = PVR_PCK_FORMAT_INVALID;

   uint32_t pck_info = pck_format;
   if (split)
      pck_info |= PVR_PCK_INFO_SPLIT_BIT;

   if (scale)
      pck_info |= PVR_PCK_INFO_SCALE_BIT;

   if (roundzero)
      pck_info |= PVR_PCK_INFO_ROUNDZERO_BIT;

   if (util_format_is_unorm(format))
      pck_info |= PVR_PCK_INFO_UNORM_BIT;

   return pck_info;
}

/*
 * apple-g4p (9.69): 8 / 16-bit integer textures read wrong on the A8 (GLES3 texture.format.sized.2d.rgba8ui: the
 * TPU's integer formats; R32UI reads right): sampled as the UNORM format of the same layout, the shader turns the
 * value back into the integer (pco_nir_tex.c, the kind in PCK_INFO bits 24..26: 1 u8, 2 s8, 3 u16, 4 s16)
 */
static VkFormat pvr_apple_int_as_unorm(VkFormat f, uint32_t *kind)
{
   switch (f) {
   case VK_FORMAT_R8_UINT: *kind = 1; return VK_FORMAT_R8_UNORM;
   case VK_FORMAT_R8_SINT: *kind = 2; return VK_FORMAT_R8_UNORM;
   /*
    * 2026-12-18: stencil-only images too (GLES3.1 stencil_texturing.format.stencil_index8_*: usampler reads returned
    * 1 / 255's float bits for stencil 1); D24S8 / D32S8 stencil views read right already.
    */
   case VK_FORMAT_S8_UINT:
      *kind = 1;
      return VK_FORMAT_R8_UNORM;
   case VK_FORMAT_R8G8_UINT: *kind = 1; return VK_FORMAT_R8G8_UNORM;
   case VK_FORMAT_R8G8_SINT: *kind = 2; return VK_FORMAT_R8G8_UNORM;
   case VK_FORMAT_A8B8G8R8_UINT_PACK32: /* the same bytes (2026-12-22: sampled as fractions before) */
   case VK_FORMAT_R8G8B8A8_UINT: *kind = 1; return VK_FORMAT_R8G8B8A8_UNORM;
   case VK_FORMAT_A8B8G8R8_SINT_PACK32: /* the same bytes (2026-12-22: sampled as fractions before) */
   case VK_FORMAT_R8G8B8A8_SINT: *kind = 2; return VK_FORMAT_R8G8B8A8_UNORM;
   case VK_FORMAT_R16_UINT: *kind = 3; return VK_FORMAT_R16_UNORM;
   case VK_FORMAT_R16_SINT: *kind = 4; return VK_FORMAT_R16_UNORM;
   case VK_FORMAT_R16G16B16A16_UINT: *kind = 3; return VK_FORMAT_R16G16B16A16_UNORM;
   case VK_FORMAT_R16G16B16A16_SINT: *kind = 4; return VK_FORMAT_R16G16B16A16_UNORM;
   /*
    * raw 32-bit words, unpacked by the shader (kinds 5..7): the 16-bit UNORM rebuild lost low bits (GLES3.1
    * copy_image into rg16ui / rg16i: 61 of 66 failed) and RGB10A2UI has no rebuild (36 of 36 failed); R32UI reads
    * exact. 5 RG16UI, 6 RG16I, 7 RGB10A2UI.
    */
   case VK_FORMAT_R16G16_UINT: *kind = 5; return VK_FORMAT_R32_UINT; *kind = 3; return VK_FORMAT_R16G16_UNORM;
   case VK_FORMAT_R16G16_SINT: *kind = 6; return VK_FORMAT_R32_UINT; *kind = 4; return VK_FORMAT_R16G16_UNORM;
   case VK_FORMAT_A2B10G10R10_UINT_PACK32: *kind = 7; return VK_FORMAT_R32_UINT; *kind = 0; return f;
   /* 2027-01-02: the padded 10 / 12-bit packs: the value's top bits as 16-bit UNORM (pvr_arch_image.c planes too) */
   case VK_FORMAT_R10X6_UNORM_PACK16:
   case VK_FORMAT_R12X4_UNORM_PACK16: *kind = 0; return VK_FORMAT_R16_UNORM;
   case VK_FORMAT_R10X6G10X6_UNORM_2PACK16:
   case VK_FORMAT_R12X4G12X4_UNORM_2PACK16: *kind = 0; return VK_FORMAT_R16G16_UNORM;
   default: *kind = 0; return f;
   }
}

VkResult pvr_arch_pack_tex_state(struct pvr_device *device,
                                 const struct pvr_texture_state_info *info,
                                 struct pvr_image_descriptor *state)
{
   uint32_t apple_int_kind = 0;
   VkFormat apple_tex_format =
      /* 2026-12-01: input attachments (ATTACHMENT states) too, converted back in pco_nir_tex.c */
      device->ws->features.apple_usc &&
            (info->tex_state_type == PVR_TEXTURE_STATE_SAMPLE ||
             (info->tex_state_type == PVR_TEXTURE_STATE_ATTACHMENT))
         ? pvr_apple_int_as_unorm(info->format, &apple_int_kind)
         : info->format;
   /*
    * the raw kinds unpack the format's own channel order: a view swizzle other than the format's keeps the format,
    * except RG16UI / RG16I (kinds 5 / 6), whose lanes carry the swizzle in PCK_INFO (below, 2026-12-10: the
    * R16G16_UINT state the A8 cannot sample read 0xffff.. everywhere, Vulkan texture.swizzle r16g16_uint rrrr)
    */
   /*
    * 2026-12-16: a swizzle that keeps the format's channels in place and makes the others 0 / 1 keeps the raw kind
    * (the shader writes the constants, PCK_INFO bits 21 / 22 / 23 / 31 below): Zink's blits into fewer channels view
    * the source as (r, g, 0, 0), and the native RGB10A2UI / RG16 integer state the A8 cannot sample read saturated
    * values (GLES3 fbo.blit.conversion.rgb10_a2ui_to_* / rg16ui_to_* / rg16i_to_*: 12). The shader still unpacks
    * every lane from the word, so a constant lane reads the format's channel, not 0 / 1 (right for those blits,
    * which write fewer channels; writing the constants cost the 2 robustness2 1d.frag programs at the register
    * limit their registers: vkf-68).
    */
   if (apple_int_kind >= 7) {
      const uint8_t *fsw = vk_format_description(info->format)->swizzle;
      bool keep = info->swizzle[0] == fsw[0]; /* lane 0 carries the raw word */
      for (unsigned l = 0; l < 4 && keep; l++)
         keep = info->swizzle[l] == fsw[l] || info->swizzle[l] == PIPE_SWIZZLE_0 || info->swizzle[l] == PIPE_SWIZZLE_1;
      if (!keep && memcmp(fsw, info->swizzle, 4)) {
         apple_int_kind = 0;
         apple_tex_format = info->format;
      }
   }
   const struct pvr_device_info *dev_info = &device->pdevice->dev_info;
   const struct vk_format_ycbcr_info *ycbcr =
      vk_format_get_ycbcr_info(info->format);
   enum pvr_memlayout mem_layout;
   VkImageViewType iview_type;

   /*
    * apple-g4p (9.64): the A8's TPU takes Rogue's texture state (brkosebay's AGXMetalA8 captures; our 9.33 words
    * are its linear level-0 case): all formats, mip chains.33 words instead
    */

   /* apple-g4p (9.69): 1D views as 2D of height 1 (linear rows; the shaders' 1D ops are made 2D, pco_nir.c) */
   const bool apple_1d = device->ws->features.apple_usc &&
                         (info->type == VK_IMAGE_VIEW_TYPE_1D || info->type == VK_IMAGE_VIEW_TYPE_1D_ARRAY);
   if (info->type == VK_IMAGE_VIEW_TYPE_1D && !apple_1d &&
       info->mem_layout == PVR_MEMLAYOUT_LINEAR) {
      /* Change the memory layout to twiddled as there isn't a TEXSTATE_TEXTYPE
       * for 1D linear and 1D twiddled is equivalent.
       */
      mem_layout = PVR_MEMLAYOUT_TWIDDLED;
   } else {
      mem_layout = info->mem_layout;
   }

   if (g4p_opt(TEXDBG))
      mesa_loge("g4p: tex state: type %u format %u (as %u, kind %u) %ux%ux%u layout %u stride %u levels %u "
                "base %u type %u swz %u%u%u%u", info->tex_state_type, info->format, apple_tex_format, apple_int_kind,
                info->extent.width, info->extent.height, info->extent.depth, info->mem_layout, info->stride,
                info->mip_levels, info->base_level, info->type, info->swizzle[0], info->swizzle[1], info->swizzle[2],
                info->swizzle[3]);
   if (info->is_cube && info->tex_state_type != PVR_TEXTURE_STATE_SAMPLE)
      iview_type = VK_IMAGE_VIEW_TYPE_2D;
   else
      iview_type = info->type;
   if (apple_1d)
      iview_type = info->type == VK_IMAGE_VIEW_TYPE_1D ? VK_IMAGE_VIEW_TYPE_2D : VK_IMAGE_VIEW_TYPE_2D_ARRAY;
   /*
    * apple-g4p (9.69): cube and 3D views of the A8's linear images have no texture type (Rogue's are twiddled-only):
    * a 2D-array (stride) state, so the view exists (Zink crashed when vkCreateImageView failed: GLES3 cube
    * textures); sampling them as cubes / volumes is not supported yet (no such A8 sample form)
    */
   if (device->ws->features.apple_usc && mem_layout == PVR_MEMLAYOUT_LINEAR &&
       (iview_type == VK_IMAGE_VIEW_TYPE_CUBE || iview_type == VK_IMAGE_VIEW_TYPE_CUBE_ARRAY ||
        iview_type == VK_IMAGE_VIEW_TYPE_3D))
      iview_type = VK_IMAGE_VIEW_TYPE_2D_ARRAY;
   /*
    * apple-g4p (9.69): twiddled (compressed) cube views too: cube samples are face-layer samples by address override
    * (pco_nir.c apple_lower_tex_cube, pco_nir_tex.c), and that 2D sample on a CUBE-type state hung the GPU (GLES3.1
    * copy_image.compressed.*eac*.cubemap_to_cubemap); as a 2D-array state of the faces it reads its face
    */
   /* 2026-11-28 (default;c) */
   /*
    * 2026-11-28 test (G4P_DEPTHCUBEARRAY=1): depth cube views keep the faces' 2D-array state: their shadow samples have
    * no native A8 form (capture A8) and take the face-layer path, which needs that state (GLES3 texture.shadow.cube.*)
    */
   const bool apple_native_cube = device->ws->features.apple_usc &&
                                  mem_layout == PVR_MEMLAYOUT_TWIDDLED && iview_type == VK_IMAGE_VIEW_TYPE_CUBE &&
                                  /* 2026-12-01: default (GLES3 texture.shadow.cube 11 Fail -> 2 Pass + 6 Warn) */
                                  (!vk_format_has_depth(info->format) || info->apple_depth_cube_native);
   if (device->ws->features.apple_usc && mem_layout == PVR_MEMLAYOUT_TWIDDLED &&
       !(info->flags & PVR_TEXFLAGS_BUFFER) && !apple_native_cube &&
       (iview_type == VK_IMAGE_VIEW_TYPE_CUBE || iview_type == VK_IMAGE_VIEW_TYPE_CUBE_ARRAY))
      iview_type = VK_IMAGE_VIEW_TYPE_2D_ARRAY;

   pvr_csb_pack (&state->words[0], TEXSTATE_IMAGE_WORD0, word0) {
      if (mem_layout == PVR_MEMLAYOUT_LINEAR) {
         switch (iview_type) {
         case VK_IMAGE_VIEW_TYPE_2D:
         case VK_IMAGE_VIEW_TYPE_2D_ARRAY:
            word0.textype = ROGUE_TEXSTATE_TEXTYPE_STRIDE;
            break;

         default:
            return vk_error(device, VK_ERROR_FORMAT_NOT_SUPPORTED);
         }
      } else if (mem_layout == PVR_MEMLAYOUT_TWIDDLED) {
         switch (iview_type) {
         case VK_IMAGE_VIEW_TYPE_1D:
         case VK_IMAGE_VIEW_TYPE_1D_ARRAY:
            word0.textype = ROGUE_TEXSTATE_TEXTYPE_1D;
            break;

         case VK_IMAGE_VIEW_TYPE_2D:
         case VK_IMAGE_VIEW_TYPE_2D_ARRAY:
            word0.textype = ROGUE_TEXSTATE_TEXTYPE_2D;
            break;

         case VK_IMAGE_VIEW_TYPE_CUBE:
         case VK_IMAGE_VIEW_TYPE_CUBE_ARRAY:
            word0.textype = ROGUE_TEXSTATE_TEXTYPE_CUBE;
            break;

         default:
            return vk_error(device, VK_ERROR_FORMAT_NOT_SUPPORTED);
         }
      } else if (mem_layout == PVR_MEMLAYOUT_3DTWIDDLED) {
         switch (iview_type) {
         case VK_IMAGE_VIEW_TYPE_2D:
         case VK_IMAGE_VIEW_TYPE_2D_ARRAY:
         case VK_IMAGE_VIEW_TYPE_3D:
            word0.textype = ROGUE_TEXSTATE_TEXTYPE_3D;
            break;

         default:
            return vk_error(device, VK_ERROR_FORMAT_NOT_SUPPORTED);
         }
      } else {
         UNREACHABLE("Unknown memory layout");
      }

      /* When sampling from a combined D/S image, the TPU will default to only
       * the depth aspect.
       * The driver must select the correct single aspect format when sampling
       * to avoid this.
       */
      word0.texformat =
         pvr_arch_get_tex_format_aspect(apple_tex_format,
                                        /* 2026-12-18: an S8 view sampled as R8 UNORM: the colour format's entry */
                                        info->format == VK_FORMAT_S8_UINT && apple_tex_format != info->format
                                           ? VK_IMAGE_ASPECT_COLOR_BIT
                                           : info->aspect_mask);

      if (info->swap_chroma) {
         word0.texformat = pvr_chroma_swap_format(word0.texformat);
      }

      word0.smpcnt = util_logbase2(info->sample_count);
      /* 2026-12-10: RG16 integer as the raw word (kinds 5 / 6): lane 0 is the word, the shader applies the swizzle */
      word0.swiz0 = (apple_int_kind == 5 || apple_int_kind == 6)
                       ? pvr_get_hw_swizzle(VK_COMPONENT_SWIZZLE_R, PIPE_SWIZZLE_X)
                       : pvr_get_hw_swizzle(VK_COMPONENT_SWIZZLE_R, info->swizzle[0]);
      word0.swiz1 =
         pvr_get_hw_swizzle(VK_COMPONENT_SWIZZLE_G, info->swizzle[1]);
      word0.swiz2 =
         pvr_get_hw_swizzle(VK_COMPONENT_SWIZZLE_B, info->swizzle[2]);
      word0.swiz3 =
         pvr_get_hw_swizzle(VK_COMPONENT_SWIZZLE_A, info->swizzle[3]);

      /* Gamma */
      if (vk_format_is_srgb(info->format)) {
         /* Gamma for 2 Component Formats has to be handled differently. */
         if (vk_format_get_nr_components(info->format) == 2) {
            /* Enable Gamma only for Channel 0 if Channel 1 is an Alpha
             * Channel.
             */
            if (vk_format_has_alpha(info->format)) {
               word0.twocomp_gamma = ROGUE_TEXSTATE_TWOCOMP_GAMMA_R;
            } else {
               /* Otherwise Enable Gamma for both the Channels. */
               word0.twocomp_gamma = ROGUE_TEXSTATE_TWOCOMP_GAMMA_RG;

               /* If Channel 0 happens to be the Alpha Channel, the
                * ALPHA_MSB bit would not be set thereby disabling Gamma
                * for Channel 0.
                */
            }
         } else {
            word0.gamma = ROGUE_TEXSTATE_GAMMA_ON;
         }
      }

      word0.width = info->extent.width - 1;
      if (iview_type != VK_IMAGE_VIEW_TYPE_1D &&
          iview_type != VK_IMAGE_VIEW_TYPE_1D_ARRAY)
         word0.height = info->extent.height - 1;
   }

   if (ycbcr) {
      pvr_csb_pack (&state->words[1], TEXSTATE_YUV_IMAGE_WORD1, word1) {
         word1.chroma_interpolation_v = 0;
         word1.chroma_interpolation_u = 0;
         word1.stride = info->extent.width - 1;
         word1.texaddr = PVR_DEV_ADDR_OFFSET(info->addr, info->offset);
         word1.csc_coeff_index = info->csc_coeff_index;
      }
   } else if (mem_layout == PVR_MEMLAYOUT_LINEAR) {
      pvr_csb_pack (&state->words[1], TEXSTATE_STRIDE_IMAGE_WORD1, word1) {
         assert(info->stride > 0U);
         word1.stride = info->stride - 1U;
         word1.num_mip_levels = info->mip_levels;
         /* the A8 sets mipmaps_present only for a state of several levels (brkosebay, AGXMetalA8 captures) */
         word1.mipmaps_present = info->mipmaps_present && (!device->ws->features.apple_usc || info->mip_levels > 1);

         word1.texaddr = PVR_DEV_ADDR_OFFSET(info->addr, info->offset);

         /* the A8 leaves alpha_msb clear for 8-bit-per-channel RGBA formats (same captures) */
         /* ... except sRGB: gamma skips the channel alpha_msb does not name as alpha, red with it clear (9.67) */
         if (vk_format_is_alpha_on_msb(info->format) &&
             !(device->ws->features.apple_usc && !vk_format_is_srgb(info->format) &&
               vk_format_get_blocksize(info->format) == 4 &&
               vk_format_get_nr_components(info->format) == 4 &&
               util_format_get_component_bits(vk_format_to_pipe_format(info->format), UTIL_FORMAT_COLORSPACE_RGB, 3) == 8))
            word1.alpha_msb = true;

         if (!PVR_HAS_FEATURE(dev_info, tpu_extended_integer_lookup) &&
             !PVR_HAS_FEATURE(dev_info, tpu_image_state_v2)) {
            if (info->flags & PVR_TEXFLAGS_INDEX_LOOKUP ||
                info->flags & PVR_TEXFLAGS_BUFFER)
               word1.index_lookup = true;
         }

         if (info->flags & PVR_TEXFLAGS_BUFFER)
            word1.mipmaps_present = false;

         if (PVR_HAS_FEATURE(dev_info, tpu_image_state_v2) &&
             vk_format_is_compressed(info->format))
            word1.tpu_image_state_v2_compression_mode =
               ROGUE_TEXSTATE_COMPRESSION_MODE_TPU;
      }
   } else {
      pvr_csb_pack (&state->words[1], TEXSTATE_IMAGE_WORD1, word1) {
         word1.num_mip_levels = info->mip_levels;
         word1.mipmaps_present = info->mipmaps_present;
         word1.baselevel = info->base_level;

         if (iview_type == VK_IMAGE_VIEW_TYPE_3D ||
             /* 2d view of 3d */
             (iview_type == VK_IMAGE_VIEW_TYPE_2D &&
              mem_layout == PVR_MEMLAYOUT_3DTWIDDLED)) {
            if (info->extent.depth > 0)
               word1.depth = info->extent.depth - 1;
         } else {
            uint32_t array_layers = info->array_size;

            /* the A8 counts cubes for a cube view too (iOS: depth 0 for one cube, re/IOS-TEXSTATE-3D-CUBE.md) */
            if (iview_type == VK_IMAGE_VIEW_TYPE_CUBE_ARRAY || (apple_native_cube && iview_type == VK_IMAGE_VIEW_TYPE_CUBE))
               array_layers /= 6;

            if (array_layers > 0)
               word1.depth = array_layers - 1;
         }

         word1.texaddr = PVR_DEV_ADDR_OFFSET(info->addr, info->offset);

         if (!PVR_HAS_FEATURE(dev_info, tpu_extended_integer_lookup) &&
             !PVR_HAS_FEATURE(dev_info, tpu_image_state_v2)) {
            if (info->flags & PVR_TEXFLAGS_INDEX_LOOKUP ||
                info->flags & PVR_TEXFLAGS_BUFFER)
               word1.index_lookup = true;
         }

         if (info->flags & PVR_TEXFLAGS_BUFFER)
            word1.mipmaps_present = false;

         if (info->flags & PVR_TEXFLAGS_BORDER)
            word1.border = true;

         /* iOS clears it for rgba8 (as the stride branch): the native cube states */
         if (vk_format_is_alpha_on_msb(info->format) &&
             !((apple_native_cube || (device->ws->features.apple_usc && mem_layout == PVR_MEMLAYOUT_3DTWIDDLED)) &&
               !vk_format_is_srgb(info->format) && vk_format_get_blocksize(info->format) == 4 &&
               vk_format_get_nr_components(info->format) == 4))
            word1.alpha_msb = true;

         if (PVR_HAS_FEATURE(dev_info, tpu_image_state_v2) &&
             vk_format_is_compressed(info->format))
            word1.tpu_image_state_v2_compression_mode =
               ROGUE_TEXSTATE_COMPRESSION_MODE_TPU;
      }
   }

   state->meta[PCO_IMAGE_META_LAYER_SIZE] = info->layer_size;
   state->meta[PCO_IMAGE_META_BUFFER_ELEMS] = info->buffer_elems;
   /*
    * apple-g4p (9.69): stride states have no depth / layer count (usclib tex.cl, *_m queries): bit 31, the level count
    * (16..30) and the last layer, cube or slice (0..15) in the meta word buffer views use for their size
    * 2026-12-22: not for buffer views themselves (no PVR_TEXFLAGS_BUFFER on the A8: it means integer coordinates):
    * their element count was overwritten: textureSize 0x80010000, no bound, only the first 8192 elements reached
    */
   if (device->ws->features.apple_usc && mem_layout == PVR_MEMLAYOUT_LINEAR && !ycbcr &&
       !(info->flags & PVR_TEXFLAGS_BUFFER) && !info->buffer_elems) {
      uint32_t last;
      if (info->type == VK_IMAGE_VIEW_TYPE_3D)
         last = MAX2(info->extent.depth, 1) - 1;
      else if (info->type == VK_IMAGE_VIEW_TYPE_CUBE_ARRAY) /* the last face (cube samples are face layers, pco_nir.c) */
         last = MAX2(info->array_size, 1) - 1;
      else
         last = MAX2(info->array_size, 1) - 1;
      state->meta[PCO_IMAGE_META_BUFFER_ELEMS] = 1u << 31 | (info->mip_levels & 0x7fff) << 16 | (last & 0xffff);
   }
   state->meta[PCO_IMAGE_META_Z_SLICE] = info->z_slice;
   /*
    * apple-g4p (9.69): bits 27..30, the lanes that carry the format's data after the view swizzle (the others are
    * the swizzle's constants 0 / 1, which the UNORM sample returns as 0.0 / 1.0): the shader converts only those
    */
   uint32_t apple_data_lanes = 0;
   for (unsigned l = 0; l < 4; l++)
      if (info->swizzle[l] <= PIPE_SWIZZLE_W)
         apple_data_lanes |= 1u << l;
   state->meta[PCO_IMAGE_META_PCK_INFO] =
      setup_pck_info(info->format) | apple_int_kind << 24 | (apple_int_kind ? apple_data_lanes << 27 : 0);
   /*
    * 2026-12-10: kinds 5 / 6 (RG16 integer, sampled as the raw word, lane 0): the data lanes (bits 27..30) are the
    * swizzle's red / green lanes, and bits 21 / 22 / 23 / 31 per lane say green (data lane) or one (other lane; the
    * format's missing alpha is one, blue zero) (pco_nir_tex.c apple_int_unorm_fixup)
    */
   if (apple_int_kind == 5 || apple_int_kind == 6) {
      static const unsigned hi_pos[4] = { 21, 22, 23, 31 };
      uint32_t m = state->meta[PCO_IMAGE_META_PCK_INFO] & ~(0xfu << 27);
      for (unsigned l = 0; l < 4; l++) {
         const unsigned sw = info->swizzle[l];
         if (sw == PIPE_SWIZZLE_X || sw == PIPE_SWIZZLE_Y)
            m |= 1u << (27 + l);
         if (sw == PIPE_SWIZZLE_Y || sw == PIPE_SWIZZLE_W || sw == PIPE_SWIZZLE_1)
            m |= 1u << hi_pos[l];
      }
      state->meta[PCO_IMAGE_META_PCK_INFO] = m;
   }
   /* apple-g4p (2026-12-01): the memory form for formatless stores (common/pvr_apple_texel.h), bits 9..20 */
   if (device->ws->features.apple_usc && !ycbcr)
      state->meta[PCO_IMAGE_META_PCK_INFO] |= pvr_apple_fmtless_info(vk_format_to_pipe_format(info->format));
   if (g4p_opt(TEXDBG)) /* the state words as the iOS captures print them (tools/g4pisa/texcap.py) */
      mesa_loge("g4p: tex state type %d layout %d: %08x %08x %08x %08x meta %08x %08x", info->type, mem_layout,
                (uint32_t)state->words[0], (uint32_t)(state->words[0] >> 32), (uint32_t)state->words[1],
                (uint32_t)(state->words[1] >> 32), state->meta[PCO_IMAGE_META_LAYER_SIZE],
                state->meta[PCO_IMAGE_META_BUFFER_ELEMS]);

   return VK_SUCCESS;
}
