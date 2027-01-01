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

#include <assert.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <string.h>
#include <vulkan/vulkan.h>

#if defined(__aarch64__)
#include <arm_neon.h>
#endif
#include "pvr_g4p_meta.h"
#include "pvr_cmd_buffer.h"
#include "pvr_csb.h"
#include "pvr_csb_enum_helpers.h"
#include "pvr_device.h"
#include "pvr_formats.h"
#include "pvr_job_common.h"
#include "pvr_job_context.h"
#include "pvr_job_transfer.h"
#include "pvr_physical_device.h"
#include "pvr_tex_state.h"
#include "pvr_transfer_frag_store.h"
#include "pvr_types.h"
#include "pvr_usc.h"
#include "pvr_util.h"
#include "pvr_winsys.h"
#include "util/bitscan.h"
#include "util/list.h"
#include "util/macros.h"
#include "util/u_math.h"
#include "util/os_time.h"
#define XXH_INLINE_ALL
#include "util/xxhash.h"
#include "util/format/u_format.h"
#include "util/texcompress_astc.h"
#include "util/texcompress_etc.h"
#include "util/format_srgb.h"
#include "util/half_float.h"
#include "vk_format.h"
#include "vk_log.h"
#include "vk_sync.h"
#include "common/pvr_apple_options.h"

#define PVR_TRANSFER_MAX_PASSES 10U
#define PVR_TRANSFER_MAX_CLIP_RECTS 4U
#define PVR_TRANSFER_MAX_PREPARES_PER_SUBMIT 16U
#define PVR_TRANSFER_MAX_CUSTOM_RECTS 3U

/* Number of triangles sent to the TSP per raster. */
#define PVR_TRANSFER_NUM_LAYERS 1U

#define PVR_MAX_WIDTH 16384
#define PVR_MAX_HEIGHT 16384

#define PVR_MAX_CLIP_SIZE(dev_info) \
   (PVR_HAS_FEATURE(dev_info, screen_size8K) ? 8192U : 16384U)

enum pvr_paired_tiles {
   PVR_PAIRED_TILES_NONE,
   PVR_PAIRED_TILES_X,
   PVR_PAIRED_TILES_Y
};

struct pvr_transfer_wa_source {
   uint32_t src_offset;
   uint32_t mapping_count;
   struct pvr_rect_mapping mappings[PVR_TRANSFER_MAX_CUSTOM_MAPPINGS];
   bool extend_height;
};

struct pvr_transfer_pass {
   uint32_t dst_offset;

   uint32_t source_count;
   struct pvr_transfer_wa_source sources[PVR_TRANSFER_MAX_SOURCES];

   uint32_t clip_rects_count;
   VkRect2D clip_rects[PVR_TRANSFER_MAX_CLIP_RECTS];
};

/* Structure representing a layer iteration. */
struct pvr_transfer_custom_mapping {
   bool double_stride;
   uint32_t texel_unwind_src;
   uint32_t texel_unwind_dst;
   uint32_t texel_extend_src;
   uint32_t texel_extend_dst;
   uint32_t pass_count;
   struct pvr_transfer_pass passes[PVR_TRANSFER_MAX_PASSES];
   uint32_t max_clip_rects;
   int32_t max_clip_size;
};

struct pvr_transfer_3d_iteration {
   uint32_t texture_coords[12];
};

struct pvr_transfer_3d_state {
   struct pvr_winsys_transfer_regs regs;

   bool empty_dst;
   bool down_scale;
   /* Write all channels present in the dst from the USC even if those are
    * constants.
    */
   bool dont_force_pbe;

   /* The rate of the shader. */
   uint32_t msaa_multiplier;
   /* Top left corner of the render in ISP tiles. */
   uint32_t origin_x_in_tiles;
   /* Top left corner of the render in ISP tiles. */
   uint32_t origin_y_in_tiles;
   /* Width of the render in ISP tiles. */
   uint32_t width_in_tiles;
   /* Height of the render in ISP tiles. */
   uint32_t height_in_tiles;

   /* Width of a sample in registers (pixel partition width). */
   uint32_t usc_pixel_width;

   /* Properties of the USC shader. */
   struct pvr_tq_shader_properties shader_props;

   /* TODO: Use pvr_dev_addr_t of an offset type for these. */
   uint32_t pds_shader_task_offset;
   uint32_t tex_state_data_offset;
   uint32_t uni_tex_code_offset;

   uint32_t uniform_data_size;
   uint32_t tex_state_data_size;
   uint32_t usc_coeff_regs;

   /* Pointer into the common store. */
   uint32_t common_ptr;
   /* Pointer into the dynamic constant reg buffer. */
   uint32_t dynamic_const_reg_ptr;
   /* Pointer into the USC constant reg buffer. */
   uint32_t usc_const_reg_ptr;

   uint32_t pds_coeff_task_offset;
   uint32_t coeff_data_size;

   /* Number of temporary 32bit registers used by PDS. */
   uint32_t pds_temps;

   struct pvr_transfer_custom_mapping custom_mapping;
   uint32_t pass_idx;

   enum pvr_filter filter[PVR_TRANSFER_MAX_SOURCES];
   bool custom_filter;

   enum pvr_paired_tiles pair_tiles;
};

struct pvr_transfer_prep_data {
   struct pvr_winsys_transfer_cmd_flags flags;
   struct pvr_transfer_3d_state state;
};

struct pvr_transfer_submit {
   uint32_t prep_count;
   struct pvr_transfer_prep_data
      prep_array[PVR_TRANSFER_MAX_PREPARES_PER_SUBMIT];
};

static enum pvr_transfer_pbe_pixel_src pvr_pbe_src_format_raw(VkFormat format)
{
   uint32_t bpp = vk_format_get_blocksizebits(format);

   if (bpp <= 32U)
      return PVR_TRANSFER_PBE_PIXEL_SRC_RAW32;
   else if (bpp <= 64U)
      return PVR_TRANSFER_PBE_PIXEL_SRC_RAW64;

   return PVR_TRANSFER_PBE_PIXEL_SRC_RAW128;
}

static VkResult pvr_pbe_src_format_pick_depth(
   const VkFormat src_format,
   const VkFormat dst_format,
   enum pvr_transfer_pbe_pixel_src *const src_format_out)
{
   switch (dst_format) {
   case VK_FORMAT_D24_UNORM_S8_UINT:
      switch (src_format) {
      case VK_FORMAT_D24_UNORM_S8_UINT:
      case VK_FORMAT_X8_D24_UNORM_PACK32:
         *src_format_out = PVR_TRANSFER_PBE_PIXEL_SRC_DMRG_D24S8_D24S8;
         break;

      case VK_FORMAT_D32_SFLOAT:
         *src_format_out = PVR_TRANSFER_PBE_PIXEL_SRC_DMRG_D32_D24S8;
         break;

      default:
         return VK_ERROR_FORMAT_NOT_SUPPORTED;
      }
      break;

   case VK_FORMAT_D32_SFLOAT_S8_UINT:
      switch (src_format) {
      case VK_FORMAT_D32_SFLOAT:
      case VK_FORMAT_D32_SFLOAT_S8_UINT:
         *src_format_out = PVR_TRANSFER_PBE_PIXEL_SRC_DMRG_D32S8_D32S8;
         break;

      default:
         return VK_ERROR_FORMAT_NOT_SUPPORTED;
      }
      break;

   default:
      return VK_ERROR_FORMAT_NOT_SUPPORTED;
   }

   return VK_SUCCESS;
}

static VkResult pvr_pbe_src_format_pick_stencil(
   const VkFormat src_format,
   const VkFormat dst_format,
   enum pvr_transfer_pbe_pixel_src *const src_format_out)
{
   switch (dst_format) {
   case VK_FORMAT_D24_UNORM_S8_UINT:
      switch (src_format) {
      case VK_FORMAT_D24_UNORM_S8_UINT:
         *src_format_out = PVR_TRANSFER_PBE_PIXEL_SRC_SMRG_D24S8_D24S8;
         break;

      case VK_FORMAT_S8_UINT:
      case VK_FORMAT_D32_SFLOAT_S8_UINT:
         *src_format_out = PVR_TRANSFER_PBE_PIXEL_SRC_SMRG_S8_D24S8;
         break;

      default:
         return VK_ERROR_FORMAT_NOT_SUPPORTED;
      }
      break;

   case VK_FORMAT_D32_SFLOAT_S8_UINT:
      switch (src_format) {
      case VK_FORMAT_S8_UINT:
         *src_format_out = PVR_TRANSFER_PBE_PIXEL_SRC_SMRG_S8_D32S8;
         break;

      case VK_FORMAT_D24_UNORM_S8_UINT:
         *src_format_out = PVR_TRANSFER_PBE_PIXEL_SRC_SMRG_D24S8_D32S8;
         break;

      case VK_FORMAT_D32_SFLOAT_S8_UINT:
         *src_format_out = PVR_TRANSFER_PBE_PIXEL_SRC_SMRG_D32S8_D32S8;
         break;

      default:
         return VK_ERROR_FORMAT_NOT_SUPPORTED;
      }
      break;

   default:
      return VK_ERROR_FORMAT_NOT_SUPPORTED;
   }

   return VK_SUCCESS;
}

static inline unsigned vk_format_depth_width(VkFormat vk_format)
{
   const struct util_format_description *desc =
      vk_format_description(vk_format);
   assert(desc->colorspace == UTIL_FORMAT_COLORSPACE_ZS);

   unsigned depth_channel = desc->swizzle[0];
   if (depth_channel == PIPE_SWIZZLE_NONE)
      return 0;

   return desc->channel[depth_channel].size;
}

static VkResult
pvr_pbe_src_format_ds(const struct pvr_transfer_cmd_surface *src,
                      const enum pvr_filter filter,
                      const VkFormat dst_format,
                      const uint32_t flags,
                      const bool down_scale,
                      enum pvr_transfer_pbe_pixel_src *src_format_out)
{
   const VkFormat src_format = src->vk_format;

   const bool src_depth = vk_format_has_depth(src_format);
   const bool dst_depth = vk_format_has_depth(dst_format);
   const bool src_stencil = vk_format_has_stencil(src_format);
   const bool dst_stencil = vk_format_has_stencil(dst_format);
   const unsigned src_depth_width = vk_format_depth_width(src_format);
   const unsigned dst_depth_width = vk_format_depth_width(dst_format);

   if (flags & PVR_TRANSFER_CMD_FLAGS_DSMERGE) {
      /* Merging, so destination should always have both. */
      if (!dst_depth || !dst_stencil)
         return VK_ERROR_FORMAT_NOT_SUPPORTED;

      if (flags & PVR_TRANSFER_CMD_FLAGS_PICKD) {
         return pvr_pbe_src_format_pick_depth(src_format,
                                              dst_format,
                                              src_format_out);
      } else {
         return pvr_pbe_src_format_pick_stencil(src_format,
                                                dst_format,
                                                src_format_out);
      }
   }

   /* We can't invent channels out of nowhere. */
   if ((dst_depth && !src_depth) || (dst_stencil && !src_stencil))
      return VK_ERROR_FORMAT_NOT_SUPPORTED;

   if (src_depth_width == 24) {
      switch (dst_depth_width) {
      case 0:
         *src_format_out = PVR_TRANSFER_PBE_PIXEL_SRC_SWAP_LMSB;
         break;

      case 24:
         if (src_format == VK_FORMAT_X8_D24_UNORM_PACK32 &&
             dst_format == VK_FORMAT_D24_UNORM_S8_UINT) {
            *src_format_out = PVR_TRANSFER_PBE_PIXEL_SRC_CONV_S8D24_D24S8;
         } else if (filter == PVR_FILTER_LINEAR) {
            assert(src_format == dst_format);
            if (src_format == VK_FORMAT_X8_D24_UNORM_PACK32) {
               *src_format_out = PVR_TRANSFER_PBE_PIXEL_SRC_S8D24;
            } else {
               *src_format_out = PVR_TRANSFER_PBE_PIXEL_SRC_D24S8;
            }
         } else {
            *src_format_out = PVR_TRANSFER_PBE_PIXEL_SRC_RAW32;
         }
         break;

      case 32:
         if (dst_stencil)
            return VK_ERROR_FORMAT_NOT_SUPPORTED;

         *src_format_out = PVR_TRANSFER_PBE_PIXEL_SRC_CONV_D24_D32;
         break;

      default:
         return VK_ERROR_FORMAT_NOT_SUPPORTED;
      }
   } else if (src_depth_width == 32 && dst_depth_width == 24) {
      if (src_format != VK_FORMAT_D32_SFLOAT)
         return VK_ERROR_FORMAT_NOT_SUPPORTED;

      *src_format_out = PVR_TRANSFER_PBE_PIXEL_SRC_CONV_D32_D24S8;
   } else if (dst_depth_width == 16) {
      if (down_scale && dst_format == VK_FORMAT_D16_UNORM)
         *src_format_out = PVR_TRANSFER_PBE_PIXEL_SRC_U16NORM;
      else if (src_format == dst_format)
         *src_format_out = pvr_pbe_src_format_raw(dst_format);
      else
         *src_format_out = PVR_TRANSFER_PBE_PIXEL_SRC_U16NORM;
   } else if (src_depth_width == 16 && dst_depth_width == 24) {
      /* D16_UNORM results in a 0.0->1.0 float from the TPU, the same as D32 */
      *src_format_out = PVR_TRANSFER_PBE_PIXEL_SRC_CONV_D32_D24S8;
   } else {
      if (dst_depth && dst_stencil) {
         if (filter == PVR_FILTER_LINEAR) {
            *src_format_out = PVR_TRANSFER_PBE_PIXEL_SRC_D32S8;
         } else {
            *src_format_out = PVR_TRANSFER_PBE_PIXEL_SRC_RAW64;
         }
      } else {
         if (dst_depth_width == 32) {
            *src_format_out = PVR_TRANSFER_PBE_PIXEL_SRC_F32;
         } else {
            *src_format_out = PVR_TRANSFER_PBE_PIXEL_SRC_RAW32;
         }
      }
   }

   return VK_SUCCESS;
}

/**
 * How the PBE expects the output buffer for an RGBA space conversion.
 */
static VkResult
pvr_pbe_src_format_normal(VkFormat src_format,
                          VkFormat dst_format,
                          bool down_scale,
                          bool dont_force_pbe,
                          enum pvr_transfer_pbe_pixel_src *src_format_out)
{
   bool dst_signed = vk_format_is_sint(dst_format) ||
                     vk_format_is_snorm(dst_format);

   if (vk_format_is_int(dst_format)) {
      uint32_t red_width;
      bool src_signed;
      uint32_t count;

      if (!vk_format_is_int(src_format))
         return vk_error(NULL, VK_ERROR_FORMAT_NOT_SUPPORTED);

      src_signed = vk_format_is_sint(src_format);

      red_width = vk_format_get_component_bits(dst_format,
                                               UTIL_FORMAT_COLORSPACE_RGB,
                                               0);

      switch (red_width) {
      case 8:
         if (!src_signed && !dst_signed)
            *src_format_out = PVR_TRANSFER_PBE_PIXEL_SRC_UU8888;
         else if (src_signed && !dst_signed)
            *src_format_out = PVR_TRANSFER_PBE_PIXEL_SRC_SU8888;
         else if (!src_signed && dst_signed)
            *src_format_out = PVR_TRANSFER_PBE_PIXEL_SRC_US8888;
         else
            *src_format_out = PVR_TRANSFER_PBE_PIXEL_SRC_SS8888;

         break;

      case 10:
         switch (dst_format) {
         case VK_FORMAT_A2B10G10R10_UINT_PACK32:
            *src_format_out = src_signed ? PVR_TRANSFER_PBE_PIXEL_SRC_SU1010102
                                         : PVR_TRANSFER_PBE_PIXEL_SRC_UU1010102;
            break;

         case VK_FORMAT_A2R10G10B10_UINT_PACK32:
            *src_format_out = src_signed
                                 ? PVR_TRANSFER_PBE_PIXEL_SRC_RBSWAP_SU1010102
                                 : PVR_TRANSFER_PBE_PIXEL_SRC_RBSWAP_UU1010102;
            break;

         default:
            return vk_error(NULL, VK_ERROR_FORMAT_NOT_SUPPORTED);
         }
         break;

      case 16:
         if (!src_signed && !dst_signed)
            *src_format_out = PVR_TRANSFER_PBE_PIXEL_SRC_UU16U16;
         else if (src_signed && !dst_signed)
            *src_format_out = PVR_TRANSFER_PBE_PIXEL_SRC_SU16U16;
         else if (!src_signed && dst_signed)
            *src_format_out = PVR_TRANSFER_PBE_PIXEL_SRC_US16S16;
         else
            *src_format_out = PVR_TRANSFER_PBE_PIXEL_SRC_SS16S16;

         break;

      case 32:
         if (dont_force_pbe) {
            count = vk_format_get_blocksizebits(dst_format) / 32U;
         } else {
            count = pvr_vk_format_get_common_color_channel_count(src_format,
                                                                 dst_format);
         }

         if (!src_signed && !dst_signed) {
            *src_format_out = (count > 2U) ? PVR_TRANSFER_PBE_PIXEL_SRC_RAW128
                                           : PVR_TRANSFER_PBE_PIXEL_SRC_RAW64;
         } else if (src_signed && !dst_signed) {
            *src_format_out = (count > 2U) ? PVR_TRANSFER_PBE_PIXEL_SRC_S4XU32
                                           : PVR_TRANSFER_PBE_PIXEL_SRC_SU32U32;
         } else if (!src_signed && dst_signed) {
            *src_format_out = (count > 2U) ? PVR_TRANSFER_PBE_PIXEL_SRC_U4XS32
                                           : PVR_TRANSFER_PBE_PIXEL_SRC_US32S32;
         } else {
            *src_format_out = (count > 2U) ? PVR_TRANSFER_PBE_PIXEL_SRC_RAW128
                                           : PVR_TRANSFER_PBE_PIXEL_SRC_RAW64;
         }
         break;

      default:
         return vk_error(NULL, VK_ERROR_FORMAT_NOT_SUPPORTED);
      }

   } else if (vk_format_is_float(dst_format) ||
              pvr_vk_format_is_fully_normalized(dst_format)) {
      bool is_float = true;

      if (!vk_format_is_float(src_format) &&
          !pvr_vk_format_is_fully_normalized(src_format) &&
          !vk_format_is_block_compressed(src_format)) {
         return vk_error(NULL, VK_ERROR_FORMAT_NOT_SUPPORTED);
      }

      if (pvr_vk_format_is_fully_normalized(dst_format)) {
         uint32_t chan_width;

         is_float = false;

         /* Alpha only. */
         switch (dst_format) {
         case VK_FORMAT_D16_UNORM:
            chan_width = 16;
            break;

         default:
            chan_width =
               vk_format_get_component_bits(dst_format,
                                            UTIL_FORMAT_COLORSPACE_RGB,
                                            0U);
            break;
         }

         if (src_format == dst_format) {
            switch (chan_width) {
            case 16U:
               if (down_scale) {
                  *src_format_out = dst_signed
                                       ? PVR_TRANSFER_PBE_PIXEL_SRC_S16NORM
                                       : PVR_TRANSFER_PBE_PIXEL_SRC_U16NORM;
               } else {
                  *src_format_out = dst_signed
                                       ? PVR_TRANSFER_PBE_PIXEL_SRC_SS16S16
                                       : PVR_TRANSFER_PBE_PIXEL_SRC_UU16U16;
               }
               break;

            case 32U:
               *src_format_out = pvr_pbe_src_format_raw(dst_format);
               break;
            default:
               is_float = true;
               break;
            }
         } else {
            switch (chan_width) {
            case 16U:
               *src_format_out = dst_signed
                                    ? PVR_TRANSFER_PBE_PIXEL_SRC_S16NORM
                                    : PVR_TRANSFER_PBE_PIXEL_SRC_U16NORM;
               break;
            default:
               is_float = true;
               break;
            }
         }
      }

      if (is_float) {
         if (pvr_vk_format_has_32bit_component(dst_format)) {
            uint32_t count;

            if (dont_force_pbe) {
               count = vk_format_get_blocksizebits(dst_format) / 32U;
            } else {
               count = pvr_vk_format_get_common_color_channel_count(src_format,
                                                                    dst_format);
            }

            switch (count) {
            case 1U:
               *src_format_out = PVR_TRANSFER_PBE_PIXEL_SRC_F32;
               break;
            case 2U:
               *src_format_out = PVR_TRANSFER_PBE_PIXEL_SRC_F32X2;
               break;
            default:
               *src_format_out = PVR_TRANSFER_PBE_PIXEL_SRC_F32X4;
               break;
            }
         } else {
            if (dst_format == VK_FORMAT_B8G8R8A8_UNORM ||
                dst_format == VK_FORMAT_R8G8B8A8_UNORM ||
                dst_format == VK_FORMAT_A8B8G8R8_UNORM_PACK32) {
               *src_format_out = PVR_TRANSFER_PBE_PIXEL_SRC_F16_U8;
            } else {
               *src_format_out = PVR_TRANSFER_PBE_PIXEL_SRC_F16F16;
            }
         }
      }
   } else {
      return vk_error(NULL, VK_ERROR_FORMAT_NOT_SUPPORTED);
   }

   return VK_SUCCESS;
}

static inline uint32_t
pvr_get_blit_flags(const struct pvr_transfer_cmd *transfer_cmd)
{
   return transfer_cmd->flags & PVR_TRANSFER_CMD_FLAGS_FAST2D
             ? 0
             : transfer_cmd->flags;
}

static VkResult pvr_pbe_src_format(struct pvr_transfer_cmd *transfer_cmd,
                                   struct pvr_transfer_3d_state *state,
                                   struct pvr_tq_shader_properties *prop)
{
   struct pvr_tq_layer_properties *layer = &prop->layer_props;
   const enum pvr_filter filter = transfer_cmd->source_count
                                     ? transfer_cmd->sources[0].filter
                                     : PVR_FILTER_POINT;
   const uint32_t flags = transfer_cmd->flags;
   VkFormat dst_format = transfer_cmd->dst.vk_format;
   const struct pvr_transfer_cmd_surface *src;
   VkFormat src_format;
   bool down_scale;

   if (transfer_cmd->source_count > 0) {
      src = &transfer_cmd->sources[0].surface;
      down_scale = transfer_cmd->sources[0].resolve_op == PVR_RESOLVE_BLEND &&
                   transfer_cmd->sources[0].surface.sample_count > 1U &&
                   transfer_cmd->dst.sample_count <= 1U;
   } else {
      src = &transfer_cmd->dst;
      down_scale = false;
   }

   src_format = src->vk_format;

   /* This has to come before the rest as S8 for instance is integer and
    * signedness check fails on D24S8.
    */
   if (vk_format_is_depth_or_stencil(src_format) ||
       vk_format_is_depth_or_stencil(dst_format) ||
       flags & PVR_TRANSFER_CMD_FLAGS_DSMERGE) {
      return pvr_pbe_src_format_ds(src,
                                   filter,
                                   dst_format,
                                   flags,
                                   down_scale,
                                   &layer->pbe_format);
   }

   return pvr_pbe_src_format_normal(src_format,
                                    dst_format,
                                    down_scale,
                                    state->dont_force_pbe,
                                    &layer->pbe_format);
}

static inline void pvr_setup_hwbg_object(const struct pvr_device_info *dev_info,
                                         struct pvr_transfer_3d_state *state)
{
   struct pvr_winsys_transfer_regs *regs = &state->regs;

   pvr_csb_pack (&regs->pds_bgnd0_base, CR_PDS_BGRND0_BASE, reg) {
      reg.shader_addr = PVR_DEV_ADDR(state->pds_shader_task_offset);
      assert(pvr_dev_addr_is_aligned(
         reg.shader_addr,
         ROGUE_CR_PDS_BGRND0_BASE_SHADER_ADDR_ALIGNMENT));
      reg.texunicode_addr = PVR_DEV_ADDR(state->uni_tex_code_offset);
      assert(pvr_dev_addr_is_aligned(
         reg.texunicode_addr,
         ROGUE_CR_PDS_BGRND0_BASE_TEXUNICODE_ADDR_ALIGNMENT));
   }

   pvr_csb_pack (&regs->pds_bgnd1_base, CR_PDS_BGRND1_BASE, reg) {
      reg.texturedata_addr = PVR_DEV_ADDR(state->tex_state_data_offset);
      assert(pvr_dev_addr_is_aligned(
         reg.texturedata_addr,
         ROGUE_CR_PDS_BGRND1_BASE_TEXTUREDATA_ADDR_ALIGNMENT));
   }

   /* BGRND 2 not needed, background object PDS doesn't use uniform program. */

   pvr_csb_pack (&regs->pds_bgnd3_sizeinfo, CR_PDS_BGRND3_SIZEINFO, reg) {
      reg.usc_sharedsize =
         DIV_ROUND_UP(state->common_ptr,
                      ROGUE_CR_PDS_BGRND3_SIZEINFO_USC_SHAREDSIZE_UNIT_SIZE);

      assert(!(state->uniform_data_size &
               (ROGUE_CR_PDS_BGRND3_SIZEINFO_PDS_UNIFORMSIZE_UNIT_SIZE - 1)));
      reg.pds_uniformsize =
         state->uniform_data_size /
         ROGUE_CR_PDS_BGRND3_SIZEINFO_PDS_UNIFORMSIZE_UNIT_SIZE;

      assert(
         !(state->tex_state_data_size &
           (ROGUE_CR_PDS_BGRND3_SIZEINFO_PDS_TEXTURESTATESIZE_UNIT_SIZE - 1)));
      reg.pds_texturestatesize =
         state->tex_state_data_size /
         ROGUE_CR_PDS_BGRND3_SIZEINFO_PDS_TEXTURESTATESIZE_UNIT_SIZE;

      reg.pds_tempsize =
         DIV_ROUND_UP(state->pds_temps,
                      ROGUE_CR_PDS_BGRND3_SIZEINFO_PDS_TEMPSIZE_UNIT_SIZE);
   }
}

static inline bool
pvr_is_surface_aligned(pvr_dev_addr_t dev_addr, bool is_input, uint32_t bpp)
{
   /* 96 bpp is 32 bit granular. */
   if (bpp == 64U || bpp == 128U) {
      uint64_t mask = (uint64_t)((bpp >> 3U) - 1U);

      if ((dev_addr.addr & mask) != 0ULL)
         return false;
   }

   if (is_input) {
      if ((dev_addr.addr &
           (ROGUE_TEXSTATE_STRIDE_IMAGE_WORD1_TEXADDR_ALIGNMENT - 1U)) !=
          0ULL) {
         return false;
      }
   } else {
      if ((dev_addr.addr &
           (ROGUE_PBESTATE_STATE_WORD0_ADDRESS_LOW_ALIGNMENT - 1U)) != 0ULL) {
         return false;
      }
   }

   return true;
}

static inline VkResult
pvr_mem_layout_spec(const struct pvr_transfer_cmd_surface *surface,
                    uint32_t load,
                    bool is_input,
                    uint32_t *width_out,
                    uint32_t *height_out,
                    uint32_t *stride_out,
                    enum pvr_memlayout *mem_layout_out,
                    pvr_dev_addr_t *dev_addr_out)
{
   const uint32_t bpp = vk_format_get_blocksizebits(surface->vk_format);
   uint32_t unsigned_stride;

   *mem_layout_out = surface->mem_layout;
   *height_out = surface->height;
   *width_out = surface->width;
   *stride_out = surface->stride;
   *dev_addr_out = surface->dev_addr;

   if (surface->mem_layout != PVR_MEMLAYOUT_LINEAR &&
       !pvr_is_surface_aligned(*dev_addr_out, is_input, bpp)) {
      return vk_error(NULL, VK_ERROR_FORMAT_NOT_SUPPORTED);
   }

   switch (surface->mem_layout) {
   case PVR_MEMLAYOUT_LINEAR:
      if (surface->stride == 0U)
         return vk_error(NULL, VK_ERROR_FORMAT_NOT_SUPPORTED);

      unsigned_stride = *stride_out;

      if (!pvr_is_surface_aligned(*dev_addr_out, is_input, bpp))
         return vk_error(NULL, VK_ERROR_FORMAT_NOT_SUPPORTED);

      if (unsigned_stride < *width_out)
         return vk_error(NULL, VK_ERROR_FORMAT_NOT_SUPPORTED);

      if (!is_input) {
         if (unsigned_stride == 1U) {
            /* Change the setup to twiddling as that doesn't hit the stride
             * limit and twiddled == strided when 1px stride.
             */
            *mem_layout_out = PVR_MEMLAYOUT_TWIDDLED;
         }
      }

      *stride_out = unsigned_stride;
      break;

   case PVR_MEMLAYOUT_TWIDDLED:
   case PVR_MEMLAYOUT_3DTWIDDLED:
      /* Ignoring stride value for twiddled/tiled surface. */
      *stride_out = *width_out;
      break;

   default:
      return vk_error(NULL, VK_ERROR_FORMAT_NOT_SUPPORTED);
   }

   return VK_SUCCESS;
}

static VkResult
pvr_pbe_setup_codegen_defaults(const struct pvr_device_info *dev_info,
                               const struct pvr_transfer_cmd *transfer_cmd,
                               struct pvr_transfer_3d_state *state,
                               struct pvr_pbe_surf_params *surface_params,
                               struct pvr_pbe_render_params *render_params)
{
   const struct pvr_transfer_cmd_surface *dst = &transfer_cmd->dst;
   const uint8_t *swizzle;
   VkFormat format;
   VkResult result;

   switch (dst->vk_format) {
   case VK_FORMAT_D24_UNORM_S8_UINT:
   case VK_FORMAT_X8_D24_UNORM_PACK32:
      format = VK_FORMAT_R32_UINT;
      break;

   case VK_FORMAT_D32_SFLOAT_S8_UINT:
      format = VK_FORMAT_R32G32_UINT;
      break;

   default:
      format = dst->vk_format;
      break;
   }

   swizzle = pvr_get_format_swizzle(format);
   memcpy(surface_params->swizzle, swizzle, sizeof(surface_params->swizzle));

   pvr_arch_pbe_get_src_format_and_gamma(format,
                                         PVR_PBE_GAMMA_NONE,
                                         false,
                                         &surface_params->source_format,
                                         &surface_params->gamma);

   surface_params->is_normalized = pvr_vk_format_is_fully_normalized(format);
   surface_params->pbe_packmode = pvr_arch_get_pbe_packmode(format);
   surface_params->nr_components = vk_format_get_nr_components(format);

   result = pvr_mem_layout_spec(dst,
                                0U,
                                false,
                                &surface_params->width,
                                &surface_params->height,
                                &surface_params->stride,
                                &surface_params->mem_layout,
                                &surface_params->addr);
   if (result != VK_SUCCESS)
      return result;

   surface_params->z_only_render = false;
   surface_params->depth = dst->depth;
   surface_params->down_scale = state->down_scale;

   if (surface_params->mem_layout == PVR_MEMLAYOUT_3DTWIDDLED)
      render_params->slice = (uint32_t)MAX2(dst->z_position, 0.0f);
   else
      render_params->slice = 0U;

   uint32_t tile_size_x = PVR_GET_FEATURE_VALUE(dev_info, tile_size_x, 0U);
   uint32_t tile_size_y = PVR_GET_FEATURE_VALUE(dev_info, tile_size_y, 0U);

   /* If the rectangle happens to be empty / off-screen we clip away
    * everything.
    */
   if (state->empty_dst) {
      render_params->min_x_clip = 2U * tile_size_x;
      render_params->max_x_clip = 3U * tile_size_x;
      render_params->min_y_clip = 2U * tile_size_y;
      render_params->max_y_clip = 3U * tile_size_y;
      state->origin_x_in_tiles = 0U;
      state->origin_y_in_tiles = 0U;
      state->height_in_tiles = 1U;
      state->width_in_tiles = 1U;
   } else {
      const VkRect2D *scissor = &transfer_cmd->scissor;

      /* Clamp */
      render_params->min_x_clip =
         MAX2(MIN2(scissor->offset.x, (int32_t)surface_params->width), 0U);
      render_params->max_x_clip =
         MAX2(MIN2(scissor->offset.x + scissor->extent.width,
                   (int32_t)surface_params->width),
              0U) -
         1U;

      render_params->min_y_clip =
         MAX2(MIN2(scissor->offset.y, surface_params->height), 0U);
      render_params->max_y_clip =
         MAX2(MIN2(scissor->offset.y + scissor->extent.height,
                   surface_params->height),
              0U) -
         1U;

      if (state->custom_mapping.pass_count > 0U) {
         struct pvr_transfer_pass *pass =
            &state->custom_mapping.passes[state->pass_idx];

         render_params->min_x_clip = (uint32_t)pass->clip_rects[0U].offset.x;
         render_params->max_x_clip =
            (uint32_t)(pass->clip_rects[0U].offset.x +
                       pass->clip_rects[0U].extent.width) -
            1U;
         render_params->min_y_clip = (uint32_t)pass->clip_rects[0U].offset.y;
         render_params->max_y_clip =
            (uint32_t)(pass->clip_rects[0U].offset.y +
                       pass->clip_rects[0U].extent.height) -
            1U;
      }

      state->origin_x_in_tiles = render_params->min_x_clip / tile_size_x;
      state->origin_y_in_tiles = render_params->min_y_clip / tile_size_y;
      state->width_in_tiles =
         (render_params->max_x_clip + tile_size_x) / tile_size_x;
      state->height_in_tiles =
         (render_params->max_y_clip + tile_size_y) / tile_size_y;

      /* Be careful here as this isn't the same as ((max_x_clip -
       * min_x_clip) + tile_size_x) >> tile_size_x.
       */
      state->width_in_tiles -= state->origin_x_in_tiles;
      state->height_in_tiles -= state->origin_y_in_tiles;
   }

   render_params->source_start = PVR_PBE_STARTPOS_BIT0;
   render_params->mrt_index = 0U;

   return VK_SUCCESS;
}

static VkResult
pvr_pbe_setup_modify_defaults(const struct pvr_transfer_cmd_surface *dst,
                              struct pvr_transfer_3d_state *state,
                              uint32_t rt_idx,
                              struct pvr_pbe_surf_params *surf_params,
                              struct pvr_pbe_render_params *render_params)
{
   struct pvr_transfer_pass *pass;
   VkRect2D *clip_rect;

   render_params->mrt_index = rt_idx;

   assert(rt_idx > 0 && rt_idx <= PVR_TRANSFER_MAX_RENDER_TARGETS);

   if (state->custom_mapping.pass_count == 0)
      return vk_error(NULL, VK_ERROR_FORMAT_NOT_SUPPORTED);

   pass = &state->custom_mapping.passes[state->pass_idx];

   assert(rt_idx < PVR_TRANSFER_MAX_CUSTOM_RECTS);

   clip_rect = &pass->clip_rects[rt_idx];

   render_params->min_x_clip = (uint32_t)clip_rect->offset.x;
   render_params->max_x_clip =
      (uint32_t)clip_rect->offset.x + clip_rect->extent.width - 1U;
   render_params->min_y_clip = (uint32_t)clip_rect->offset.y;
   render_params->max_y_clip =
      (uint32_t)clip_rect->offset.y + clip_rect->extent.height - 1U;

   return VK_SUCCESS;
}

static uint32_t
pvr_pbe_get_pixel_size(enum pvr_transfer_pbe_pixel_src pixel_format)
{
   switch (pixel_format) {
   case PVR_TRANSFER_PBE_PIXEL_SRC_CONV_D24_D32:
   case PVR_TRANSFER_PBE_PIXEL_SRC_CONV_D32_D24S8:
   case PVR_TRANSFER_PBE_PIXEL_SRC_CONV_S8D24_D24S8:
   case PVR_TRANSFER_PBE_PIXEL_SRC_DMRG_D24S8_D24S8:
   case PVR_TRANSFER_PBE_PIXEL_SRC_DMRG_D32_D24S8:
   case PVR_TRANSFER_PBE_PIXEL_SRC_F16_U8:
   case PVR_TRANSFER_PBE_PIXEL_SRC_F32:
   case PVR_TRANSFER_PBE_PIXEL_SRC_RAW32:
   case PVR_TRANSFER_PBE_PIXEL_SRC_RBSWAP_SU1010102:
   case PVR_TRANSFER_PBE_PIXEL_SRC_RBSWAP_UU1010102:
   case PVR_TRANSFER_PBE_PIXEL_SRC_SMRG_D24S8_D24S8:
   case PVR_TRANSFER_PBE_PIXEL_SRC_SMRG_S8_D24S8:
   case PVR_TRANSFER_PBE_PIXEL_SRC_SS8888:
   case PVR_TRANSFER_PBE_PIXEL_SRC_SU1010102:
   case PVR_TRANSFER_PBE_PIXEL_SRC_SU8888:
   case PVR_TRANSFER_PBE_PIXEL_SRC_SWAP_LMSB:
   case PVR_TRANSFER_PBE_PIXEL_SRC_US8888:
   case PVR_TRANSFER_PBE_PIXEL_SRC_UU1010102:
   case PVR_TRANSFER_PBE_PIXEL_SRC_UU8888:
      return 1U;

   case PVR_TRANSFER_PBE_PIXEL_SRC_DMRG_D32S8_D32S8:
   case PVR_TRANSFER_PBE_PIXEL_SRC_F16F16:
   case PVR_TRANSFER_PBE_PIXEL_SRC_F32X2:
   case PVR_TRANSFER_PBE_PIXEL_SRC_MOV_BY45:
   case PVR_TRANSFER_PBE_PIXEL_SRC_RAW64:
   case PVR_TRANSFER_PBE_PIXEL_SRC_S16NORM:
   case PVR_TRANSFER_PBE_PIXEL_SRC_SMRG_D24S8_D32S8:
   case PVR_TRANSFER_PBE_PIXEL_SRC_SMRG_D32S8_D32S8:
   case PVR_TRANSFER_PBE_PIXEL_SRC_SMRG_S8_D32S8:
   case PVR_TRANSFER_PBE_PIXEL_SRC_SS16S16:
   case PVR_TRANSFER_PBE_PIXEL_SRC_SU16U16:
   case PVR_TRANSFER_PBE_PIXEL_SRC_SU32U32:
   case PVR_TRANSFER_PBE_PIXEL_SRC_U16NORM:
   case PVR_TRANSFER_PBE_PIXEL_SRC_US16S16:
   case PVR_TRANSFER_PBE_PIXEL_SRC_US32S32:
   case PVR_TRANSFER_PBE_PIXEL_SRC_UU16U16:
      return 2U;

   case PVR_TRANSFER_PBE_PIXEL_SRC_F32X4:
   case PVR_TRANSFER_PBE_PIXEL_SRC_RAW128:
   case PVR_TRANSFER_PBE_PIXEL_SRC_S4XU32:
   case PVR_TRANSFER_PBE_PIXEL_SRC_U4XS32:
      return 4U;

   case PVR_TRANSFER_PBE_PIXEL_SRC_NUM:
   default:
      break;
   }

   return 0U;
}

static void pvr_pbe_setup_swizzle(const struct pvr_transfer_cmd *transfer_cmd,
                                  struct pvr_transfer_3d_state *state,
                                  struct pvr_pbe_surf_params *surf_params)
{
   bool color_fill = !!(transfer_cmd->flags & PVR_TRANSFER_CMD_FLAGS_FILL);
   const struct pvr_transfer_cmd_surface *dst = &transfer_cmd->dst;

   const uint32_t pixel_size =
      pvr_pbe_get_pixel_size(state->shader_props.layer_props.pbe_format);

   state->usc_pixel_width = MAX2(pixel_size, 1U);

   switch (dst->vk_format) {
   case VK_FORMAT_X8_D24_UNORM_PACK32:
   case VK_FORMAT_D24_UNORM_S8_UINT:
   case VK_FORMAT_S8_UINT:
      surf_params->swizzle[0U] = PIPE_SWIZZLE_X;
      surf_params->swizzle[1U] = PIPE_SWIZZLE_0;
      surf_params->swizzle[2U] = PIPE_SWIZZLE_0;
      surf_params->swizzle[3U] = PIPE_SWIZZLE_0;
      break;

   case VK_FORMAT_D32_SFLOAT_S8_UINT:
      surf_params->swizzle[0U] = PIPE_SWIZZLE_X;
      surf_params->swizzle[1U] = PIPE_SWIZZLE_Y;
      surf_params->swizzle[2U] = PIPE_SWIZZLE_0;
      surf_params->swizzle[3U] = PIPE_SWIZZLE_0;
      break;

   default: {
      const uint32_t red_width =
         vk_format_get_component_bits(dst->vk_format,
                                      UTIL_FORMAT_COLORSPACE_RGB,
                                      0U);

      if (transfer_cmd->source_count > 0 &&
          vk_format_is_alpha(dst->vk_format)) {
         if (vk_format_has_alpha(transfer_cmd->sources[0].surface.vk_format)) {
            /* Modify the destination format swizzle to always source from
             * src0.
             */
            surf_params->swizzle[0U] = PIPE_SWIZZLE_X;
            surf_params->swizzle[1U] = PIPE_SWIZZLE_0;
            surf_params->swizzle[2U] = PIPE_SWIZZLE_0;
            surf_params->swizzle[3U] = PIPE_SWIZZLE_1;
            break;
         }

         /* Source format having no alpha channel still allocates 4 output
          * buffer registers.
          */
      }

      if (pvr_vk_format_is_fully_normalized(dst->vk_format)) {
         if (color_fill &&
             (dst->vk_format == VK_FORMAT_B8G8R8A8_UNORM ||
              dst->vk_format == VK_FORMAT_R8G8B8A8_UNORM ||
              dst->vk_format == VK_FORMAT_A8B8G8R8_UNORM_PACK32)) {
            surf_params->source_format =
               ROGUE_PBESTATE_SOURCE_FORMAT_8_PER_CHANNEL;
         } else if (state->shader_props.layer_props.pbe_format ==
                    PVR_TRANSFER_PBE_PIXEL_SRC_F16_U8) {
            surf_params->source_format =
               ROGUE_PBESTATE_SOURCE_FORMAT_8_PER_CHANNEL;
         } else if (red_width <= 8U) {
            surf_params->source_format =
               ROGUE_PBESTATE_SOURCE_FORMAT_F16_PER_CHANNEL;
         }
      } else if (red_width == 32U && !state->dont_force_pbe) {
         uint32_t count = 0U;

         for (uint32_t i = 0; i < transfer_cmd->source_count; i++) {
            VkFormat src_format = transfer_cmd->sources[i].surface.vk_format;
            uint32_t tmp;

            tmp = pvr_vk_format_get_common_color_channel_count(src_format,
                                                               dst->vk_format);

            count = MAX2(count, tmp);
         }

         switch (count) {
         case 1U:
            surf_params->swizzle[1U] = PIPE_SWIZZLE_0;
            FALLTHROUGH;
         case 2U:
            surf_params->swizzle[2U] = PIPE_SWIZZLE_0;
            FALLTHROUGH;
         case 3U:
            surf_params->swizzle[3U] = PIPE_SWIZZLE_1;
            break;

         case 4U:
         default:
            break;
         }
      }
      break;
   }
   }
}

/**
 * Calculates the required PBE byte mask based on the incoming transfer command.
 *
 * @param transfer_cmd  the transfer command
 * @return the bytemask (active high disable mask)
 */

static uint64_t pvr_pbe_byte_mask(const struct pvr_device_info *dev_info,
                                  const struct pvr_transfer_cmd *transfer_cmd)
{
   uint32_t flags = pvr_get_blit_flags(transfer_cmd);

   assert(PVR_HAS_ENHANCEMENT(dev_info, 42064));

   if (flags & PVR_TRANSFER_CMD_FLAGS_DSMERGE) {
      uint32_t mask = 0U;

      switch (transfer_cmd->dst.vk_format) {
      case VK_FORMAT_D32_SFLOAT_S8_UINT:
         mask = 0xF0F0F0F0U;
         break;
      case VK_FORMAT_D24_UNORM_S8_UINT:
         mask = 0x88888888U;
         break;
      default:
         break;
      }

      if ((flags & PVR_TRANSFER_CMD_FLAGS_PICKD) == 0U)
         mask = ~mask;

      return mask;
   }

   /* The mask is as it was inactive on cores without the ERN. This keeps the
    * firmware agnostic to the feature.
    */
   return 0U;
}

static VkResult pvr_pbe_setup_emit(const struct pvr_transfer_cmd *transfer_cmd,
                                   struct pvr_transfer_ctx *ctx,
                                   struct pvr_transfer_3d_state *state,
                                   uint32_t rt_count,
                                   uint32_t *pbe_setup_words)
{
   struct pvr_device *const device = ctx->device;
   const struct pvr_device_info *const dev_info = &device->pdevice->dev_info;

   struct pvr_winsys_transfer_regs *regs = &state->regs;
   struct pvr_pds_event_program program = {
      .emit_words = pbe_setup_words,
      .num_emit_word_pairs = rt_count,
   };
   struct pvr_pds_upload pds_upload;
   uint32_t staging_buffer_size;
   uint32_t *staging_buffer;
   pvr_dev_addr_t addr;
   VkResult result;

   /* Precondition, make sure to use a valid index for ctx->usc_eot_bos. */
   assert(rt_count <= ARRAY_SIZE(ctx->usc_eot_bos));
   assert(rt_count > 0U);

   addr.addr = ctx->usc_eot_bos[rt_count - 1U]->dev_addr.addr -
               device->heaps.usc_heap->base_addr.addr;

   pvr_pds_setup_doutu(&program.task_control,
                       addr.addr,
                       ctx->usc_eot_usc_temps[rt_count - 1U],
                       ROGUE_PDSINST_DOUTU_SAMPLE_RATE_INSTANCE,
                       false);

   pvr_pds_set_sizes_pixel_event(&program, dev_info);

   staging_buffer_size = PVR_DW_TO_BYTES(program.code_size + program.data_size);

   staging_buffer = vk_alloc(&device->vk.alloc,
                             staging_buffer_size,
                             8U,
                             VK_SYSTEM_ALLOCATION_SCOPE_COMMAND);
   if (!staging_buffer)
      return vk_error(device, VK_ERROR_OUT_OF_HOST_MEMORY);

   pvr_pds_generate_pixel_event_data_segment(&program,
                                             staging_buffer,
                                             dev_info);

   /* TODO: We can save some memory by generating a code segment for each
    * rt_count, which at the time of writing is a maximum of 3, in
    * pvr_setup_transfer_eot_shaders() when we setup the corresponding EOT
    * USC programs.
    */
   pvr_pds_generate_pixel_event_code_segment(&program,
                                             staging_buffer + program.data_size,
                                             dev_info);

   result = pvr_arch_cmd_buffer_upload_pds(
      transfer_cmd->cmd_buffer,
      staging_buffer,
      program.data_size,
      ROGUE_CR_EVENT_PIXEL_PDS_DATA_ADDR_ALIGNMENT,
      staging_buffer + program.data_size,
      program.code_size,
      ROGUE_CR_EVENT_PIXEL_PDS_CODE_ADDR_ALIGNMENT,
      ROGUE_CR_EVENT_PIXEL_PDS_DATA_ADDR_ALIGNMENT,
      &pds_upload);
   vk_free(&device->vk.alloc, staging_buffer);
   if (result != VK_SUCCESS)
      return result;

   pvr_csb_pack (&regs->event_pixel_pds_info, CR_EVENT_PIXEL_PDS_INFO, reg) {
      reg.temp_stride = 0U;
      reg.const_size =
         DIV_ROUND_UP(program.data_size,
                      ROGUE_CR_EVENT_PIXEL_PDS_INFO_CONST_SIZE_UNIT_SIZE);
      reg.usc_sr_size =
         DIV_ROUND_UP(rt_count * PVR_STATE_PBE_DWORDS,
                      ROGUE_CR_EVENT_PIXEL_PDS_INFO_USC_SR_SIZE_UNIT_SIZE);
   }

   pvr_csb_pack (&regs->event_pixel_pds_data, CR_EVENT_PIXEL_PDS_DATA, reg) {
      reg.addr = PVR_DEV_ADDR(pds_upload.data_offset);
   }

   pvr_csb_pack (&regs->event_pixel_pds_code, CR_EVENT_PIXEL_PDS_CODE, reg) {
      reg.addr = PVR_DEV_ADDR(pds_upload.code_offset);
   }

   return VK_SUCCESS;
}

static VkResult pvr_pbe_setup(const struct pvr_transfer_cmd *transfer_cmd,
                              struct pvr_transfer_ctx *ctx,
                              struct pvr_transfer_3d_state *state)
{
   struct pvr_device *const device = ctx->device;
   const struct pvr_device_info *const dev_info = &device->pdevice->dev_info;

   const struct pvr_transfer_cmd_surface *dst = &transfer_cmd->dst;
   uint32_t num_rts = vk_format_get_plane_count(dst->vk_format);
   uint32_t pbe_setup_words[PVR_TRANSFER_MAX_RENDER_TARGETS *
                            ROGUE_NUM_PBESTATE_STATE_WORDS];
   struct pvr_pbe_render_params render_params;
   struct pvr_pbe_surf_params surf_params;
   VkResult result;

   if (state->custom_mapping.pass_count > 0U)
      num_rts = state->custom_mapping.passes[state->pass_idx].clip_rects_count;

   if (PVR_HAS_FEATURE(dev_info, paired_tiles))
      state->pair_tiles = PVR_PAIRED_TILES_NONE;

   for (uint32_t i = 0U; i < num_rts; i++) {
      uint64_t *pbe_regs;
      uint32_t *pbe_words;

      /* Ensure the access into the pbe_wordx_mrty is made within its bounds. */
      assert(i * ROGUE_NUM_PBESTATE_REG_WORDS_FOR_TRANSFER <
             ARRAY_SIZE(state->regs.pbe_wordx_mrty));
      /* Ensure the access into pbe_setup_words is made within its bounds. */
      assert(i * ROGUE_NUM_PBESTATE_STATE_WORDS < ARRAY_SIZE(pbe_setup_words));

      pbe_regs =
         &state->regs
             .pbe_wordx_mrty[i * ROGUE_NUM_PBESTATE_REG_WORDS_FOR_TRANSFER];
      pbe_words = &pbe_setup_words[i * ROGUE_NUM_PBESTATE_STATE_WORDS];

      if (PVR_HAS_ENHANCEMENT(dev_info, 42064))
         pbe_regs[2U] = 0UL;

      if (i == 0U) {
         result = pvr_pbe_setup_codegen_defaults(dev_info,
                                                 transfer_cmd,
                                                 state,
                                                 &surf_params,
                                                 &render_params);
         if (result != VK_SUCCESS)
            return result;
      } else {
         result = pvr_pbe_setup_modify_defaults(dst,
                                                state,
                                                i,
                                                &surf_params,
                                                &render_params);
         if (result != VK_SUCCESS)
            return result;
      }

      pvr_pbe_setup_swizzle(transfer_cmd, state, &surf_params);

      pvr_arch_pbe_pack_state(dev_info,
                              &surf_params,
                              &render_params,
                              pbe_words,
                              pbe_regs);

      if (PVR_HAS_ENHANCEMENT(dev_info, 42064)) {
         uint64_t temp_reg;

         pvr_csb_pack (&temp_reg, PBESTATE_REG_WORD2, reg) {
            reg.sw_bytemask = pvr_pbe_byte_mask(dev_info, transfer_cmd);
         }

         pbe_regs[2U] |= temp_reg;
      }

      if (PVR_HAS_FEATURE(dev_info, paired_tiles)) {
         if (pbe_regs[2U] &
             (1ULL << ROGUE_PBESTATE_REG_WORD2_PAIR_TILES_SHIFT)) {
            if (transfer_cmd->dst.mem_layout == PVR_MEMLAYOUT_TWIDDLED)
               state->pair_tiles = PVR_PAIRED_TILES_Y;
            else
               state->pair_tiles = PVR_PAIRED_TILES_X;
         }
      }
   }

   result =
      pvr_pbe_setup_emit(transfer_cmd, ctx, state, num_rts, pbe_setup_words);
   if (result != VK_SUCCESS)
      return result;

   /* Adjust tile origin and width to include all emits. */
   if (state->custom_mapping.pass_count > 0U) {
      const uint32_t tile_size_x =
         PVR_GET_FEATURE_VALUE(dev_info, tile_size_x, 0U);
      const uint32_t tile_size_y =
         PVR_GET_FEATURE_VALUE(dev_info, tile_size_y, 0U);
      struct pvr_transfer_pass *pass =
         &state->custom_mapping.passes[state->pass_idx];
      VkOffset2D offset = { 0U, 0U };
      VkOffset2D end = { 0U, 0U };

      for (uint32_t i = 0U; i < pass->clip_rects_count; i++) {
         VkRect2D *rect = &pass->clip_rects[i];

         offset.x = MIN2(offset.x, rect->offset.x);
         offset.y = MIN2(offset.y, rect->offset.y);
         end.x = MAX2(end.x, rect->offset.x + rect->extent.width);
         end.y = MAX2(end.y, rect->offset.y + rect->extent.height);
      }

      state->origin_x_in_tiles = (uint32_t)offset.x / tile_size_x;
      state->origin_y_in_tiles = (uint32_t)offset.y / tile_size_y;
      state->width_in_tiles =
         DIV_ROUND_UP((uint32_t)end.x, tile_size_x) - state->origin_x_in_tiles;
      state->height_in_tiles =
         DIV_ROUND_UP((uint32_t)end.y, tile_size_y) - state->origin_y_in_tiles;
   }

   return VK_SUCCESS;
}

/**
 * Writes the ISP tile registers according to the MSAA state. Sets up the USC
 * pixel partition allocations and the number of tiles in flight.
 */
static VkResult pvr_isp_tiles(const struct pvr_device *device,
                              struct pvr_transfer_3d_state *state)
{
   const struct pvr_device_runtime_info *dev_runtime_info =
      &device->pdevice->dev_runtime_info;
   const struct pvr_device_info *dev_info = &device->pdevice->dev_info;
   const uint32_t isp_samples =
      PVR_GET_FEATURE_VALUE(dev_info, isp_samples_per_pixel, 1U);
   uint32_t origin_x = state->origin_x_in_tiles;
   uint32_t origin_y = state->origin_y_in_tiles;
   uint32_t width = state->width_in_tiles;
   uint32_t height = state->height_in_tiles;
   uint32_t isp_tiles_in_flight;

   /* msaa_multiplier is calculated by sample_count & ~1U. Given sample
    * count is always in powers of two, we can get the sample count from
    * msaa_multiplier using the following logic.
    */
   const uint32_t samples = MAX2(state->msaa_multiplier, 1U);

   /* isp_samples_per_pixel feature is also know as "2x/4x for free", when
    * this is present SAMPLES_PER_PIXEL is 2/4, otherwise 1. The following
    * logic should end up with these numbers:
    *
    * |---------------------------------|
    * | 4 SAMPLES / ISP PIXEL           |
    * |-----------------------+----+----|
    * |                  MSAA | X* | Y* |
    * |                    2X |  1 |  1 |
    * |                    4X |  1 |  1 |
    * |---------------------------------|
    * | 2 SAMPLES / ISP PIXEL           |
    * |-----------------------+----+----|
    * |                  MSAA | X* | Y* |
    * |                    2X |  1 |  1 |
    * |                    4X |  1 |  2 |
    * |                    8X |  2 |  2 |
    * |-----------------------+----+----|
    * |  1 SAMPLE / ISP PIXEL           |
    * |-----------------------+----+----|
    * |                  MSAA | X* | Y* |
    * |                    2X |  1 |  2 |
    * |                    4X |  2 |  2 |
    * |-----------------------+----+----|
    */

   origin_x <<= (state->msaa_multiplier >> (isp_samples + 1U)) & 1U;
   origin_y <<= ((state->msaa_multiplier >> (isp_samples + 1U)) |
                 (state->msaa_multiplier >> isp_samples)) &
                1U;
   width <<= (state->msaa_multiplier >> (isp_samples + 1U)) & 1U;
   height <<= ((state->msaa_multiplier >> (isp_samples + 1U)) |
               (state->msaa_multiplier >> isp_samples)) &
              1U;

   if (PVR_HAS_FEATURE(dev_info, paired_tiles) &&
       state->pair_tiles != PVR_PAIRED_TILES_NONE) {
      width = ALIGN_POT(width, 2U);
      height = ALIGN_POT(height, 2U);
   }

   pvr_csb_pack (&state->regs.isp_mtile_size, CR_ISP_MTILE_SIZE, reg) {
      reg.x = width;
      reg.y = height;
   }

   pvr_csb_pack (&state->regs.isp_render_origin, CR_ISP_RENDER_ORIGIN, reg) {
      reg.x = origin_x;
      reg.y = origin_y;
   }

   pvr_arch_setup_tiles_in_flight(dev_info,
                                  dev_runtime_info,
                                  pvr_cr_isp_aa_mode_type(samples),
                                  state->usc_pixel_width,
                                  state->pair_tiles != PVR_PAIRED_TILES_NONE,
                                  0,
                                  &isp_tiles_in_flight,
                                  &state->regs.usc_pixel_output_ctrl);

   pvr_csb_pack (&state->regs.isp_ctl, CR_ISP_CTL, reg) {
      reg.process_empty_tiles = true;

      if (PVR_HAS_FEATURE(dev_info, paired_tiles)) {
         if (state->pair_tiles == PVR_PAIRED_TILES_X) {
            reg.pair_tiles = true;
         } else if (state->pair_tiles == PVR_PAIRED_TILES_Y) {
            reg.pair_tiles = true;
            reg.pair_tiles_vert = true;
         }
      }
   }

   state->regs.isp_ctl |= isp_tiles_in_flight;

   return VK_SUCCESS;
}

static bool
pvr_int_pbe_pixel_changes_dst_rate(const struct pvr_device_info *dev_info,
                                   enum pvr_transfer_pbe_pixel_src pbe_format)
{
   /* We don't emulate rate change from the USC with the pbe_yuv feature. */
   if (!PVR_HAS_FEATURE(dev_info, pbe_yuv) &&
       (pbe_format == PVR_TRANSFER_PBE_PIXEL_SRC_Y_UV_INTERLEAVED ||
        pbe_format == PVR_TRANSFER_PBE_PIXEL_SRC_Y_U_V)) {
      return true;
   }

   return false;
}

/**
 * Number of DWORDs from the unified store that floating texture coefficients
 * take up.
 */
static void pvr_uv_space(const struct pvr_device_info *dev_info,
                         const struct pvr_transfer_cmd *transfer_cmd,
                         struct pvr_transfer_3d_state *state)
{
   const struct pvr_transfer_cmd_surface *dst = &transfer_cmd->dst;
   const VkRect2D *dst_rect = &transfer_cmd->scissor;

   /* This also avoids division by 0 in pvr_dma_texture_floats(). */
   if (state->custom_mapping.pass_count == 0U &&
       (dst_rect->extent.width == 0U || dst_rect->extent.height == 0U ||
        MAX2(dst_rect->offset.x, dst_rect->offset.x + dst_rect->extent.width) <
           0U ||
        MIN2(dst_rect->offset.x, dst_rect->offset.x + dst_rect->extent.width) >
           (int32_t)dst->width ||
        MAX2(dst_rect->offset.y, dst_rect->offset.y + dst_rect->extent.height) <
           0U ||
        MIN2(dst_rect->offset.y, dst_rect->offset.y + dst_rect->extent.height) >
           (int32_t)dst->height)) {
      state->empty_dst = true;
   } else {
      state->empty_dst = false;

      if (transfer_cmd->source_count > 0) {
         struct pvr_tq_layer_properties *layer =
            &state->shader_props.layer_props;

         const VkRect2D *src_rect =
            &transfer_cmd->sources[0U].mappings[0U].src_rect;
         const VkRect2D *dst_rect =
            &transfer_cmd->sources[0U].mappings[0U].dst_rect;
         int32_t dst_x1 = dst_rect->offset.x + dst_rect->extent.width;
         int32_t dst_y1 = dst_rect->offset.y + dst_rect->extent.height;
         int32_t src_x1 = src_rect->offset.x + src_rect->extent.width;
         int32_t src_y1 = src_rect->offset.y + src_rect->extent.height;

         assert(transfer_cmd->source_count == 1);

         if (state->filter[0U] > PVR_FILTER_POINT) {
            layer->layer_floats = PVR_INT_COORD_SET_FLOATS_4;
         } else if (src_rect->extent.width == 0U ||
                    src_rect->extent.height == 0U) {
            layer->layer_floats = PVR_INT_COORD_SET_FLOATS_0;
         } else if ((src_rect->offset.x * dst_x1 !=
                     src_x1 * dst_rect->offset.x) ||
                    (src_rect->offset.y * dst_y1 !=
                     src_y1 * dst_rect->offset.y) ||
                    (src_rect->extent.width != dst_rect->extent.width) ||
                    (src_rect->extent.height != dst_rect->extent.height) ||
                    transfer_cmd->sources[0U].mappings[0U].flip_x ||
                    transfer_cmd->sources[0U].mappings[0U].flip_y) {
            layer->layer_floats = PVR_INT_COORD_SET_FLOATS_4;
         } else {
            layer->layer_floats = PVR_INT_COORD_SET_FLOATS_0;
         }

         /* We have to adjust the rate. */
         if (layer->layer_floats != PVR_INT_COORD_SET_FLOATS_0 &&
             pvr_int_pbe_pixel_changes_dst_rate(dev_info, layer->pbe_format)) {
            layer->layer_floats = PVR_INT_COORD_SET_FLOATS_6;
         }
      }
   }
}

static uint32_t pvr_int_pbe_pixel_num_sampler_and_image_states(
   enum pvr_transfer_pbe_pixel_src pbe_format)
{
   switch (pbe_format) {
   case PVR_TRANSFER_PBE_PIXEL_SRC_Y_UV_INTERLEAVED:
   case PVR_TRANSFER_PBE_PIXEL_SRC_Y_U_V:
      return 1U;
   default:
      return pvr_pbe_pixel_num_loads(pbe_format);
   }
}

static VkResult pvr_sampler_state_for_surface(
   const struct pvr_device_info *dev_info,
   const struct pvr_transfer_cmd_surface *surface,
   enum pvr_filter filter,
   const struct pvr_tq_frag_sh_reg_layout *sh_reg_layout,
   uint32_t sampler,
   bool nn_coords,
   uint32_t *mem_ptr)
{
   uint64_t sampler_state[2U] = { 0UL, 0UL };

   pvr_csb_pack (&sampler_state[0U], TEXSTATE_SAMPLER_WORD0, reg) {
      reg.anisoctl = ROGUE_TEXSTATE_ANISOCTL_DISABLED;
      reg.minlod = ROGUE_TEXSTATE_CLAMP_MIN;
      reg.maxlod = ROGUE_TEXSTATE_CLAMP_MIN;
      reg.dadjust = ROGUE_TEXSTATE_DADJUST_MIN_UINT;

      if (filter == PVR_FILTER_DONTCARE || filter == PVR_FILTER_POINT) {
         reg.minfilter = ROGUE_TEXSTATE_FILTER_POINT;
         reg.magfilter = ROGUE_TEXSTATE_FILTER_POINT;
      } else if (filter == PVR_FILTER_LINEAR) {
         reg.minfilter = ROGUE_TEXSTATE_FILTER_LINEAR;
         reg.magfilter = ROGUE_TEXSTATE_FILTER_LINEAR;
      } else {
         assert(PVR_HAS_FEATURE(dev_info, tf_bicubic_filter));
         reg.minfilter = ROGUE_TEXSTATE_FILTER_BICUBIC;
         reg.magfilter = ROGUE_TEXSTATE_FILTER_BICUBIC;
      }

      reg.non_normalized_coords = nn_coords;

      reg.addrmode_u = ROGUE_TEXSTATE_ADDRMODE_CLAMP_TO_EDGE;
      reg.addrmode_v = ROGUE_TEXSTATE_ADDRMODE_CLAMP_TO_EDGE;

      if (surface->mem_layout == PVR_MEMLAYOUT_3DTWIDDLED)
         reg.addrmode_w = ROGUE_TEXSTATE_ADDRMODE_CLAMP_TO_EDGE;
   }

   assert(sampler < PVR_TRANSFER_MAX_IMAGES);

   assert(sampler <= sh_reg_layout->combined_image_samplers.count);
   mem_ptr += sh_reg_layout->combined_image_samplers.offsets[sampler].sampler;

   memcpy(mem_ptr, sampler_state, sizeof(sampler_state));

   return VK_SUCCESS;
}

static inline VkResult pvr_image_state_set_codegen_defaults(
   struct pvr_device *device,
   struct pvr_transfer_3d_state *state,
   const struct pvr_transfer_cmd_surface *surface,
   VkFormat dst_vk_format,
   uint32_t load,
   uint64_t *mem_ptr)
{
   struct pvr_tq_layer_properties *layer = &state->shader_props.layer_props;
   struct pvr_texture_state_info info = { 0U };
   struct pvr_image_descriptor image_state;
   VkResult result;

   switch (surface->vk_format) {
   /* ERN 46863 */
   case VK_FORMAT_D32_SFLOAT_S8_UINT:
      switch (layer->pbe_format) {
      case PVR_TRANSFER_PBE_PIXEL_SRC_RAW32:
      case PVR_TRANSFER_PBE_PIXEL_SRC_RAW64:
      case PVR_TRANSFER_PBE_PIXEL_SRC_SMRG_S8_D24S8:
      case PVR_TRANSFER_PBE_PIXEL_SRC_SMRG_D32S8_D32S8:
      case PVR_TRANSFER_PBE_PIXEL_SRC_DMRG_D32S8_D32S8:
      case PVR_TRANSFER_PBE_PIXEL_SRC_CONV_D32_D24S8:
      case PVR_TRANSFER_PBE_PIXEL_SRC_DMRG_D32_D24S8:
      case PVR_TRANSFER_PBE_PIXEL_SRC_D32S8:
         info.format = VK_FORMAT_R32G32_UINT;
         break;
      default:
         info.format = surface->vk_format;
         break;
      }
      break;

   case VK_FORMAT_D24_UNORM_S8_UINT:
   case VK_FORMAT_X8_D24_UNORM_PACK32:
      info.format = VK_FORMAT_R32_UINT;
      break;

   default:
      info.format = surface->vk_format;
      break;
   }

   info.flags = 0U;
   info.base_level = 0U;
   info.mip_levels = 1U;
   info.mipmaps_present = false;
   info.sample_count = MAX2(surface->sample_count, 1U);

   if (surface->mem_layout == PVR_MEMLAYOUT_3DTWIDDLED)
      info.extent.depth = surface->depth;
   else
      info.extent.depth = 0U;

   if (PVR_HAS_FEATURE(&device->pdevice->dev_info, tpu_array_textures))
      info.array_size = 0U;

   result = pvr_mem_layout_spec(surface,
                                load,
                                true,
                                &info.extent.width,
                                &info.extent.height,
                                &info.stride,
                                &info.mem_layout,
                                &info.addr);
   if (result != VK_SUCCESS)
      return result;

   if (state->custom_mapping.texel_extend_dst > 1U) {
      info.extent.width /= state->custom_mapping.texel_extend_dst;
      info.stride /= state->custom_mapping.texel_extend_dst;
   }

   info.tex_state_type = PVR_TEXTURE_STATE_SAMPLE;

   if (surface->vk_format == VK_FORMAT_S8_UINT &&
       (dst_vk_format == VK_FORMAT_D24_UNORM_S8_UINT ||
        dst_vk_format == VK_FORMAT_S8_UINT)) {
      info.swizzle[0U] = PIPE_SWIZZLE_X;
      info.swizzle[1U] = PIPE_SWIZZLE_0;
      info.swizzle[2U] = PIPE_SWIZZLE_0;
      info.swizzle[3U] = PIPE_SWIZZLE_0;
   } else if (surface->vk_format == VK_FORMAT_S8_UINT &&
              dst_vk_format == VK_FORMAT_D32_SFLOAT_S8_UINT) {
      info.swizzle[0U] = PIPE_SWIZZLE_X;
      info.swizzle[1U] = PIPE_SWIZZLE_0;
      info.swizzle[2U] = PIPE_SWIZZLE_0;
      info.swizzle[3U] = PIPE_SWIZZLE_1;
   } else if (surface->vk_format == VK_FORMAT_D32_SFLOAT_S8_UINT) {
      switch (dst_vk_format) {
      case VK_FORMAT_S8_UINT:
         info.swizzle[0U] = PIPE_SWIZZLE_Y;
         info.swizzle[1U] = PIPE_SWIZZLE_0;
         info.swizzle[2U] = PIPE_SWIZZLE_0;
         info.swizzle[3U] = PIPE_SWIZZLE_0;
         break;

      case VK_FORMAT_D24_UNORM_S8_UINT:
         info.swizzle[0U] = PIPE_SWIZZLE_Y;
         info.swizzle[1U] = PIPE_SWIZZLE_X;
         info.swizzle[2U] = PIPE_SWIZZLE_0;
         info.swizzle[3U] = PIPE_SWIZZLE_0;
         break;

      case VK_FORMAT_D32_SFLOAT_S8_UINT:
         info.swizzle[0U] = PIPE_SWIZZLE_X;
         info.swizzle[1U] = PIPE_SWIZZLE_Y;
         info.swizzle[2U] = PIPE_SWIZZLE_0;
         info.swizzle[3U] = PIPE_SWIZZLE_0;
         break;

      default:
         memcpy(info.swizzle,
                pvr_get_format_swizzle(info.format),
                sizeof(info.swizzle));
         break;
      }
   } else {
      memcpy(info.swizzle,
             pvr_get_format_swizzle(info.format),
             sizeof(info.swizzle));
   }

   if (info.extent.depth > 0U)
      info.type = VK_IMAGE_VIEW_TYPE_3D;
   else if (info.extent.height > 1U)
      info.type = VK_IMAGE_VIEW_TYPE_2D;
   else
      info.type = VK_IMAGE_VIEW_TYPE_1D;

   result = pvr_arch_pack_tex_state(device, &info, &image_state);
   if (result != VK_SUCCESS)
      return result;

   memcpy(mem_ptr, &image_state, sizeof(image_state) - (4 * sizeof(uint32_t)));

   return VK_SUCCESS;
}

static VkResult pvr_image_state_for_surface(
   const struct pvr_transfer_ctx *ctx,
   const struct pvr_transfer_cmd *transfer_cmd,
   const struct pvr_transfer_cmd_surface *surface,
   uint32_t load,
   uint32_t source,
   const struct pvr_tq_frag_sh_reg_layout *sh_reg_layout,
   struct pvr_transfer_3d_state *state,
   uint32_t uf_image,
   uint32_t *mem_ptr)
{
   uint32_t tex_state[ROGUE_MAXIMUM_IMAGE_STATE_SIZE] = { 0U };
   VkResult result;
   uint8_t offset;

   result = pvr_image_state_set_codegen_defaults(ctx->device,
                                                 state,
                                                 surface,
                                                 transfer_cmd->dst.vk_format,
                                                 load,
                                                 (uint64_t *)tex_state);
   if (result != VK_SUCCESS)
      return result;

   assert(uf_image < PVR_TRANSFER_MAX_IMAGES);

   /* Offset of the shared registers containing the hardware image state. */
   assert(uf_image < sh_reg_layout->combined_image_samplers.count);
   offset = sh_reg_layout->combined_image_samplers.offsets[uf_image].image;

   /* Copy the image state to the buffer which is loaded into the shared
    * registers.
    */
   memcpy(mem_ptr + offset, tex_state, sizeof(tex_state));

   return VK_SUCCESS;
}

/* Writes the texture state/sampler state into DMAed memory. */
static VkResult
pvr_sampler_image_state(struct pvr_transfer_ctx *ctx,
                        const struct pvr_transfer_cmd *transfer_cmd,
                        const struct pvr_tq_frag_sh_reg_layout *sh_reg_layout,
                        struct pvr_transfer_3d_state *state,
                        uint32_t *mem_ptr)
{
   if (!state->empty_dst) {
      uint32_t uf_sampler = 0U;
      uint32_t uf_image = 0U;

      for (uint32_t source = 0; source < transfer_cmd->source_count; source++) {
         struct pvr_tq_layer_properties *layer =
            &state->shader_props.layer_props;
         uint32_t max_load = pvr_pbe_pixel_num_loads(layer->pbe_format);

         for (uint32_t load = 0U; load < max_load; load++) {
            const struct pvr_transfer_cmd_surface *surface;
            enum pvr_filter filter;
            VkResult result;

            switch (layer->pbe_format) {
            case PVR_TRANSFER_PBE_PIXEL_SRC_SMRG_S8_D32S8:
            case PVR_TRANSFER_PBE_PIXEL_SRC_SMRG_D24S8_D32S8:
            case PVR_TRANSFER_PBE_PIXEL_SRC_SMRG_D32S8_D32S8:
            case PVR_TRANSFER_PBE_PIXEL_SRC_DMRG_D32S8_D32S8:
            case PVR_TRANSFER_PBE_PIXEL_SRC_SMRG_S8_D24S8:
            case PVR_TRANSFER_PBE_PIXEL_SRC_SMRG_D24S8_D24S8:
            case PVR_TRANSFER_PBE_PIXEL_SRC_DMRG_D24S8_D24S8:
            case PVR_TRANSFER_PBE_PIXEL_SRC_DMRG_D32_D24S8:
            case PVR_TRANSFER_PBE_PIXEL_SRC_F16F16:
            case PVR_TRANSFER_PBE_PIXEL_SRC_F16_U8:
               if (load > 0U) {
                  surface = &transfer_cmd->dst;
                  filter = transfer_cmd->sources[source].filter;
               } else {
                  surface = &transfer_cmd->sources[source].surface;
                  filter = state->filter[source];
               }
               break;

            case PVR_TRANSFER_PBE_PIXEL_SRC_Y_UV_INTERLEAVED:
            case PVR_TRANSFER_PBE_PIXEL_SRC_Y_U_V:
               surface = &transfer_cmd->sources[source].surface;
               filter = state->filter[source];
               break;

            default:
               surface = &transfer_cmd->sources[source + load].surface;
               filter = state->filter[source + load];
               break;
            }

            if (load < pvr_int_pbe_pixel_num_sampler_and_image_states(
                          layer->pbe_format)) {
               const struct pvr_device_info *dev_info =
                  &transfer_cmd->cmd_buffer->device->pdevice->dev_info;
               const bool nn_coords = state->shader_props.layer_props.linear ||
                                      !state->shader_props.iterated;

               result = pvr_sampler_state_for_surface(dev_info,
                                                      surface,
                                                      filter,
                                                      sh_reg_layout,
                                                      uf_sampler,
                                                      nn_coords,
                                                      mem_ptr);
               if (result != VK_SUCCESS)
                  return result;

               uf_sampler++;

               result = pvr_image_state_for_surface(ctx,
                                                    transfer_cmd,
                                                    surface,
                                                    load,
                                                    source,
                                                    sh_reg_layout,
                                                    state,
                                                    uf_image,
                                                    mem_ptr);
               if (result != VK_SUCCESS)
                  return result;

               uf_image++;
            }
         }
      }
   }

   return VK_SUCCESS;
}

/* The returned offset is in dwords. */
static inline uint32_t pvr_dynamic_const_reg_advance(
   const struct pvr_tq_frag_sh_reg_layout *sh_reg_layout,
   struct pvr_transfer_3d_state *state)
{
   const uint32_t offset = sh_reg_layout->dynamic_consts.offset;

   assert(state->dynamic_const_reg_ptr < sh_reg_layout->dynamic_consts.count);

   return offset + state->dynamic_const_reg_ptr++;
}

/** Scales coefficients for sampling. (non normalized). */
static inline void
pvr_dma_texture_floats(const struct pvr_transfer_cmd *transfer_cmd,
                       struct pvr_transfer_3d_state *state,
                       const struct pvr_tq_frag_sh_reg_layout *sh_reg_layout,
                       uint32_t *mem_ptr)

{
   if (transfer_cmd->source_count > 0) {
      struct pvr_tq_layer_properties *layer = &state->shader_props.layer_props;
      const struct pvr_rect_mapping *mapping =
         &transfer_cmd->sources[0].mappings[0U];
      VkRect2D src_rect = mapping->src_rect;
      VkRect2D dst_rect = mapping->dst_rect;

      switch (layer->layer_floats) {
      case PVR_INT_COORD_SET_FLOATS_0:
         break;

      case PVR_INT_COORD_SET_FLOATS_6:
      case PVR_INT_COORD_SET_FLOATS_4: {
         int32_t consts[2U] = { 0U, 0U };
         int32_t denom[2U] = { 0U, 0U };
         int32_t nums[2U] = { 0U, 0U };
         int32_t src_x, dst_x;
         int32_t src_y, dst_y;
         float offset = 0.0f;
         float tmp;

         dst_x = mapping->flip_x ? -(int32_t)dst_rect.extent.width
                                 : dst_rect.extent.width;
         dst_y = mapping->flip_y ? -(int32_t)dst_rect.extent.height
                                 : dst_rect.extent.height;
         src_x = src_rect.extent.width;
         src_y = src_rect.extent.height;

         nums[0U] = src_x;
         denom[0U] = dst_x;
         consts[0U] =
            mapping->flip_x
               ? src_rect.offset.x * dst_x -
                    src_x * (dst_rect.offset.x + dst_rect.extent.width)
               : src_rect.offset.x * dst_x - src_x * dst_rect.offset.x;
         nums[1U] = src_y;
         denom[1U] = dst_y;
         consts[1U] =
            mapping->flip_y
               ? src_rect.offset.y * dst_y -
                    src_y * (dst_rect.offset.y + dst_rect.extent.height)
               : src_rect.offset.y * dst_y - src_y * dst_rect.offset.y;

         for (uint32_t i = 0U; i < 2U; i++) {
            tmp = (float)(nums[i]) / (float)(denom[i]);
            mem_ptr[pvr_dynamic_const_reg_advance(sh_reg_layout, state)] =
               fui(tmp);

            tmp = ((float)(consts[i]) + (i == 1U ? offset : 0.0f)) /
                  (float)(denom[i]);
            mem_ptr[pvr_dynamic_const_reg_advance(sh_reg_layout, state)] =
               fui(tmp);
         }

         if (layer->layer_floats == PVR_INT_COORD_SET_FLOATS_6) {
            tmp = (float)MIN2(dst_rect.offset.x, dst_rect.offset.x + dst_x);
            mem_ptr[pvr_dynamic_const_reg_advance(sh_reg_layout, state)] =
               fui(tmp);

            tmp = (float)MIN2(dst_rect.offset.y, dst_rect.offset.y + dst_y);
            mem_ptr[pvr_dynamic_const_reg_advance(sh_reg_layout, state)] =
               fui(tmp);
         }
         break;
      }

      default:
         UNREACHABLE("Unknown COORD_SET_FLOATS.");
         break;
      }
   }
}

static bool pvr_int_pbe_pixel_requires_usc_filter(
   const struct pvr_device_info *dev_info,
   enum pvr_transfer_pbe_pixel_src pixel_format)
{
   switch (pixel_format) {
   case PVR_TRANSFER_PBE_PIXEL_SRC_SMRG_D24S8_D24S8:
   case PVR_TRANSFER_PBE_PIXEL_SRC_DMRG_D24S8_D24S8:
   case PVR_TRANSFER_PBE_PIXEL_SRC_U16NORM:
   case PVR_TRANSFER_PBE_PIXEL_SRC_S16NORM:
   case PVR_TRANSFER_PBE_PIXEL_SRC_F32:
   case PVR_TRANSFER_PBE_PIXEL_SRC_F32X2:
   case PVR_TRANSFER_PBE_PIXEL_SRC_F32X4:
      return true;
   case PVR_TRANSFER_PBE_PIXEL_SRC_F16F16:
      return !PVR_HAS_FEATURE(dev_info, pbe_filterable_f16);
   default:
      return false;
   }
}

/**
 * Sets up the MSAA related bits in the operation
 *
 * TPU sample count is read directly from transfer_cmd in the TPU code. An MSAA
 * src can be read from sample rate or instance rate shaders as long as the
 * sample count is set on the TPU. If a layer is single sample we expect the
 * same sample replicated in full rate shaders. If the layer is multi sample,
 * instance rate shaders are used to emulate the filter or to select the
 * specified sample. The sample number is static in the programs.
 */
static VkResult pvr_msaa_state(const struct pvr_device_info *dev_info,
                               const struct pvr_transfer_cmd *transfer_cmd,
                               struct pvr_transfer_3d_state *state,
                               uint32_t source)
{
   struct pvr_tq_shader_properties *shader_props = &state->shader_props;
   struct pvr_tq_layer_properties *layer = &shader_props->layer_props;
   struct pvr_winsys_transfer_regs *const regs = &state->regs;
   uint32_t src_sample_count =
      transfer_cmd->sources[source].surface.sample_count & ~1U;
   uint32_t dst_sample_count = transfer_cmd->dst.sample_count & ~1U;
   uint32_t bsample_count = 0U;

   shader_props->full_rate = false;
   state->msaa_multiplier = 1U;
   state->down_scale = false;

   /* clang-format off */
   pvr_csb_pack (&regs->isp_aa, CR_ISP_AA, reg);
   /* clang-format on */

   layer->sample_count = 1U;
   layer->resolve_op = PVR_RESOLVE_BLEND;

   bsample_count |= src_sample_count | dst_sample_count;

   if (bsample_count > PVR_GET_FEATURE_VALUE(dev_info, max_multisample, 0U))
      return vk_error(transfer_cmd->cmd_buffer, VK_ERROR_FORMAT_NOT_SUPPORTED);

   /* Shouldn't get two distinct bits set (implies different sample counts).
    * The reason being the rate at which the shader runs has to match.
    */
   if ((bsample_count & (bsample_count - 1U)) != 0U)
      return vk_error(transfer_cmd->cmd_buffer, VK_ERROR_FORMAT_NOT_SUPPORTED);

   if (src_sample_count == 0U && dst_sample_count == 0U) {
      /* S -> S (no MSAA involved). */
      layer->msaa = false;
   } else if (src_sample_count != 0U && dst_sample_count == 0U) {
      /* M -> S (resolve). */
      layer->resolve_op = transfer_cmd->sources[source].resolve_op;

      if ((uint32_t)layer->resolve_op >=
          (src_sample_count + (uint32_t)PVR_RESOLVE_SAMPLE0)) {
         return vk_error(transfer_cmd->cmd_buffer,
                         VK_ERROR_FORMAT_NOT_SUPPORTED);
      }

      layer->msaa = true;

      switch (layer->resolve_op) {
      case PVR_RESOLVE_MIN:
      case PVR_RESOLVE_MAX:
         switch (transfer_cmd->sources[source].surface.vk_format) {
         case VK_FORMAT_D32_SFLOAT:
         case VK_FORMAT_D16_UNORM:
         case VK_FORMAT_S8_UINT:
         case VK_FORMAT_D24_UNORM_S8_UINT:
         case VK_FORMAT_X8_D24_UNORM_PACK32:
            if (transfer_cmd->sources[source].surface.vk_format !=
                transfer_cmd->dst.vk_format) {
               return vk_error(transfer_cmd->cmd_buffer,
                               VK_ERROR_FORMAT_NOT_SUPPORTED);
            }
            break;

         default:
            return vk_error(transfer_cmd->cmd_buffer,
                            VK_ERROR_FORMAT_NOT_SUPPORTED);
         }

         /* Instance rate. */
         layer->sample_count = src_sample_count;
         state->shader_props.full_rate = false;
         break;

      case PVR_RESOLVE_BLEND:
         if (pvr_int_pbe_pixel_requires_usc_filter(dev_info,
                                                   layer->pbe_format)) {
            /* Instance rate. */
            layer->sample_count = src_sample_count;
            state->shader_props.full_rate = false;
         } else {
            /* Sample rate. */
            state->shader_props.full_rate = true;
            state->msaa_multiplier = src_sample_count;
            state->down_scale = true;

            pvr_csb_pack (&regs->isp_aa, CR_ISP_AA, reg) {
               reg.mode = pvr_cr_isp_aa_mode_type(src_sample_count);
            }
         }
         break;

      default:
         /* Shader doesn't have to know the number of samples. It's enough
          * if the TPU knows, and the shader sets the right sno (given to the
          * shader in resolve_op).
          */
         state->shader_props.full_rate = false;
         break;
      }
   } else {
      state->msaa_multiplier = dst_sample_count;

      pvr_csb_pack (&regs->isp_aa, CR_ISP_AA, reg) {
         reg.mode = pvr_cr_isp_aa_mode_type(dst_sample_count);
      }

      if (src_sample_count == 0U && dst_sample_count != 0U) {
         /* S -> M (replicate samples) */
         layer->msaa = false;
         state->shader_props.full_rate = !state->shader_props.iterated;
      } else {
         /* M -> M (sample to sample) */
         layer->msaa = true;
         state->shader_props.full_rate = true;
      }
   }

   return VK_SUCCESS;
}

static bool pvr_requires_usc_linear_filter(VkFormat format)
{
   switch (format) {
   case VK_FORMAT_R32_SFLOAT:
   case VK_FORMAT_R32G32_SFLOAT:
   case VK_FORMAT_R32G32B32_SFLOAT:
   case VK_FORMAT_R32G32B32A32_SFLOAT:
   case VK_FORMAT_D32_SFLOAT:
   case VK_FORMAT_D24_UNORM_S8_UINT:
   case VK_FORMAT_X8_D24_UNORM_PACK32:
   case VK_FORMAT_D32_SFLOAT_S8_UINT:
      return true;
   default:
      return false;
   }
}

static inline bool
pvr_int_pbe_usc_linear_filter(enum pvr_transfer_pbe_pixel_src pbe_format,
                              bool sample,
                              bool msaa,
                              bool full_rate)
{
   if (sample || msaa || full_rate)
      return false;

   switch (pbe_format) {
   case PVR_TRANSFER_PBE_PIXEL_SRC_D24S8:
   case PVR_TRANSFER_PBE_PIXEL_SRC_S8D24:
   case PVR_TRANSFER_PBE_PIXEL_SRC_D32S8:
   case PVR_TRANSFER_PBE_PIXEL_SRC_F32:
   case PVR_TRANSFER_PBE_PIXEL_SRC_F32X2:
   case PVR_TRANSFER_PBE_PIXEL_SRC_F32X4:
      return true;
   default:
      return false;
   }
}

static inline bool pvr_pick_component_needed(
   const struct pvr_transfer_custom_mapping *custom_mapping)
{
   return custom_mapping->pass_count > 0U &&
          custom_mapping->texel_extend_dst > 1U &&
          custom_mapping->texel_extend_src <= 1U;
}

/** Writes the shader related constants into the DMA space. */
static void
pvr_write_usc_constants(const struct pvr_tq_frag_sh_reg_layout *sh_reg_layout,
                        uint32_t *dma_space)
{
   const uint32_t reg = sh_reg_layout->driver_total;
   const uint32_t consts_count =
      sh_reg_layout->compiler_out.usc_constants.count;

   /* If not we likely need to write more consts. */
   assert(consts_count == sh_reg_layout->compiler_out_total);

   /* Append the usc consts after the driver allocated regs. */
   for (uint32_t i = 0U; i < consts_count; i++)
      dma_space[reg + i] = sh_reg_layout->compiler_out.usc_constants.values[i];
}

static inline void
pvr_dma_texel_unwind(struct pvr_transfer_3d_state *state,
                     const struct pvr_tq_frag_sh_reg_layout *sh_reg_layout,
                     uint32_t *mem_ptr)

{
   const uint32_t coord_sample_mask =
      state->custom_mapping.texel_extend_dst - 1U;

   mem_ptr[pvr_dynamic_const_reg_advance(sh_reg_layout, state)] =
      coord_sample_mask;
   mem_ptr[pvr_dynamic_const_reg_advance(sh_reg_layout, state)] =
      state->custom_mapping.texel_unwind_dst;
}

/** Writes the Uniform/Texture state data segments + the UniTex code. */
static inline VkResult
pvr_pds_unitex(const struct pvr_device_info *dev_info,
               struct pvr_transfer_ctx *ctx,
               const struct pvr_transfer_cmd *transfer_cmd,
               struct pvr_pds_pixel_shader_sa_program *program,
               struct pvr_transfer_prep_data *prep_data)
{
   struct pvr_pds_upload *unitex_code =
      &ctx->pds_unitex_code[program->num_texture_dma_kicks]
                           [program->num_uniform_dma_kicks];
   struct pvr_transfer_3d_state *state = &prep_data->state;
   struct pvr_suballoc_bo *pvr_bo;
   VkResult result;
   void *map;

   /* Uniform program is not used. */
   assert(program->num_uniform_dma_kicks == 0U);

   if (program->num_texture_dma_kicks == 0U) {
      state->uniform_data_size = 0U;
      state->tex_state_data_size = 0U;
      state->tex_state_data_offset = 0U;
      state->uni_tex_code_offset = 0U;

      return VK_SUCCESS;
   }

   pvr_pds_set_sizes_pixel_shader_sa_uniform_data(program, dev_info);
   assert(program->data_size == 0U);
   state->uniform_data_size = 0U;

   pvr_pds_set_sizes_pixel_shader_sa_texture_data(program, dev_info);
   state->tex_state_data_size =
      ALIGN_POT(program->data_size,
                ROGUE_TA_STATE_PDS_SIZEINFO1_PDS_TEXTURESTATESIZE_UNIT_SIZE);

   result =
      pvr_arch_cmd_buffer_alloc_mem(transfer_cmd->cmd_buffer,
                                    ctx->device->heaps.pds_heap,
                                    PVR_DW_TO_BYTES(state->tex_state_data_size),
                                    &pvr_bo);
   if (result != VK_SUCCESS)
      return result;

   state->tex_state_data_offset =
      pvr_bo->dev_addr.addr - ctx->device->heaps.pds_heap->base_addr.addr;

   map = pvr_bo_suballoc_get_map_addr(pvr_bo);
   pvr_pds_generate_pixel_shader_sa_texture_state_data(program, map, dev_info);

   /* Save the dev_addr and size in the 3D state. */
   state->uni_tex_code_offset = unitex_code->code_offset;
   state->pds_temps = program->temps_used;

   return VK_SUCCESS;
}

/** Converts a float in range 0 to 1 to an N-bit fixed-point integer. */
static uint32_t pvr_float_to_ufixed(float value, uint32_t bits)
{
   uint32_t max = (1U << bits) - 1U;

   /* NaN and Inf and overflow. */
   if (util_is_inf_or_nan(value) || value >= 1.0f)
      return max;
   else if (value < 0.0f)
      return 0U;

   /* Normalise. */
   value = value * (float)max;

   /* Cast to double so that we can accurately represent the sum for N > 23. */
   return (uint32_t)floor((double)value + 0.5f);
}

/** Converts a float in range -1 to 1 to a signed N-bit fixed-point integer. */
static uint32_t pvr_float_to_sfixed(float value, uint32_t N)
{
   int32_t max = (1 << (N - 1)) - 1;
   int32_t min = 0 - (1 << (N - 1));
   union fi x;

   /* NaN and Inf and overflow. */
   if (util_is_inf_or_nan(value) || value >= 1.0f)
      return (uint32_t)max;
   else if (value == 0.0f)
      return 0U;
   else if (value <= -1.0f)
      return (uint32_t)min;

   /* Normalise. */
   value *= (float)max;

   /* Cast to double so that we can accurately represent the sum for N > 23. */
   if (value > 0.0f)
      x.i = (int32_t)floor((double)value + 0.5f);
   else
      x.i = (int32_t)floor((double)value - 0.5f);

   return x.ui;
}

/** Convert a value in IEEE single precision format to 16-bit floating point
 * format.
 */
/* TODO: See if we can use _mesa_float_to_float16_rtz_slow() instead. */
static uint16_t pvr_float_to_f16(float value, bool round_to_even)
{
   uint32_t input_value;
   uint32_t exponent;
   uint32_t mantissa;
   uint16_t output;

   /* 0.0f can be exactly expressed in binary using IEEE float format. */
   if (value == 0.0f)
      return 0U;

   if (value < 0U) {
      output = 0x8000;
      value = -value;
   } else {
      output = 0U;
   }

   /* 2^16 * (2 - 1/1024) = highest f16 representable value. */
   value = MIN2(value, 131008);
   input_value = fui(value);

   /* Extract the exponent and mantissa. */
   exponent = util_get_float32_exponent(value) + 15;
   mantissa = input_value & ((1 << 23) - 1);

   /* If the exponent is outside the supported range then denormalise the
    * mantissa.
    */
   if ((int32_t)exponent <= 0) {
      uint32_t shift;

      mantissa |= (1 << 23);
      exponent = input_value >> 23;
      shift = -14 + 127 - exponent;

      if (shift < 24)
         mantissa >>= shift;
      else
         mantissa = 0;
   } else {
      output = (uint16_t)(output | ((exponent << 10) & 0x7C00));
   }

   output = (uint16_t)(output | (((mantissa >> 13) << 0) & 0x03FF));

   if (round_to_even) {
      /* Round to nearest even. */
      if ((((int)value) % 2 != 0) && (((1 << 13) - 1) & mantissa))
         output++;
   } else {
      /* Round to nearest. */
      if (mantissa & (1 << 12))
         output++;
   }

   return output;
}

static VkResult pvr_pack_clear_color(VkFormat format,
                                     const union fi color[static 4],
                                     uint32_t pkd_color[static 4])
{
   const uint32_t red_width =
      vk_format_get_component_bits(format, UTIL_FORMAT_COLORSPACE_RGB, 0U);
   uint32_t pbe_pack_mode = pvr_arch_get_pbe_packmode(format);
   const bool pbe_norm = pvr_vk_format_is_fully_normalized(format);

   /* TODO: Use PBE Accum format NOT PBE pack format! */
   if (vk_format_is_srgb(format))
      pbe_pack_mode = ROGUE_PBESTATE_PACKMODE_F16F16F16F16;

   if (pbe_pack_mode == ROGUE_PBESTATE_PACKMODE_INVALID)
      return vk_error(NULL, VK_ERROR_FORMAT_NOT_SUPPORTED);

   /* Set packed color based on PBE pack mode and PBE norm. */
   switch (pbe_pack_mode) {
   case ROGUE_PBESTATE_PACKMODE_U8U8U8U8:
   case ROGUE_PBESTATE_PACKMODE_A8R3G3B2:
      if (pbe_norm) {
         pkd_color[0] = pvr_float_to_ufixed(color[0].f, 8) & 0xFFU;
         pkd_color[0] |= (pvr_float_to_ufixed(color[1].f, 8) & 0xFFU) << 8;
         pkd_color[0] |= (pvr_float_to_ufixed(color[2].f, 8) & 0xFFU) << 16;
         pkd_color[0] |= (pvr_float_to_ufixed(color[3].f, 8) & 0xFFU) << 24;
      } else {
         pkd_color[0] = color[0].ui & 0xFFU;
         pkd_color[0] |= (color[1].ui & 0xFFU) << 8;
         pkd_color[0] |= (color[2].ui & 0xFFU) << 16;
         pkd_color[0] |= (color[3].ui & 0xFFU) << 24;
      }
      break;

   case ROGUE_PBESTATE_PACKMODE_S8S8S8S8:
   case ROGUE_PBESTATE_PACKMODE_X8U8S8S8:
   case ROGUE_PBESTATE_PACKMODE_X8S8S8U8:
      if (pbe_norm) {
         pkd_color[0] = (uint32_t)pvr_float_to_f16(color[0].f, false);
         pkd_color[0] |= (uint32_t)pvr_float_to_f16(color[1].f, false) << 16;
         pkd_color[1] = (uint32_t)pvr_float_to_f16(color[2].f, false);
         pkd_color[1] |= (uint32_t)pvr_float_to_f16(color[3].f, false) << 16;
      } else {
         pkd_color[0] = color[0].ui & 0xFFU;
         pkd_color[0] |= (color[1].ui & 0xFFU) << 8;
         pkd_color[0] |= (color[2].ui & 0xFFU) << 16;
         pkd_color[0] |= (color[3].ui & 0xFFU) << 24;
      }
      break;

   case ROGUE_PBESTATE_PACKMODE_U16U16U16U16:
      if (pbe_norm) {
         pkd_color[0] = pvr_float_to_ufixed(color[0].f, 16) & 0xFFFFU;
         pkd_color[0] |= (pvr_float_to_ufixed(color[1].f, 16) & 0xFFFFU) << 16;
         pkd_color[1] = pvr_float_to_ufixed(color[2].f, 16) & 0xFFFFU;
         pkd_color[1] |= (pvr_float_to_ufixed(color[3].f, 16) & 0xFFFFU) << 16;
      } else {
         pkd_color[0] = color[0].ui & 0xFFFFU;
         pkd_color[0] |= (color[1].ui & 0xFFFFU) << 16;
         pkd_color[1] = color[2].ui & 0xFFFFU;
         pkd_color[1] |= (color[3].ui & 0xFFFFU) << 16;
      }
      break;

   case ROGUE_PBESTATE_PACKMODE_S16S16S16S16:
      if (pbe_norm) {
         pkd_color[0] = pvr_float_to_sfixed(color[0].f, 16) & 0xFFFFU;
         pkd_color[0] |= (pvr_float_to_sfixed(color[1].f, 16) & 0xFFFFU) << 16;
         pkd_color[1] = (pvr_float_to_sfixed(color[2].f, 16) & 0xFFFFU);
         pkd_color[1] |= (pvr_float_to_sfixed(color[3].f, 16) & 0xFFFFU) << 16;
      } else {
         pkd_color[0] = color[0].ui & 0xFFFFU;
         pkd_color[0] |= (color[1].ui & 0xFFFFU) << 16;
         pkd_color[1] = color[2].ui & 0xFFFFU;
         pkd_color[1] |= (color[3].ui & 0xFFFFU) << 16;
      }
      break;

   case ROGUE_PBESTATE_PACKMODE_A2_XRBIAS_U10U10U10:
   case ROGUE_PBESTATE_PACKMODE_ARGBV16_XR10:
   case ROGUE_PBESTATE_PACKMODE_F16F16F16F16:
   case ROGUE_PBESTATE_PACKMODE_A2R10B10G10:
   case ROGUE_PBESTATE_PACKMODE_A4R4G4B4:
   case ROGUE_PBESTATE_PACKMODE_A1R5G5B5:
   case ROGUE_PBESTATE_PACKMODE_R5G5B5A1:
   case ROGUE_PBESTATE_PACKMODE_R5G6B5:
      if (red_width > 0) {
         pkd_color[0] = (uint32_t)pvr_float_to_f16(color[0].f, false);
         pkd_color[0] |= (uint32_t)pvr_float_to_f16(color[1].f, false) << 16;
         pkd_color[1] = (uint32_t)pvr_float_to_f16(color[2].f, false);
         pkd_color[1] |= (uint32_t)pvr_float_to_f16(color[3].f, false) << 16;
      } else {
         /* Swizzle only uses first channel for alpha formats. */
         pkd_color[0] = (uint32_t)pvr_float_to_f16(color[3].f, false);
      }
      break;

   case ROGUE_PBESTATE_PACKMODE_U32U32U32U32:
      pkd_color[0] = color[0].ui;
      pkd_color[1] = color[1].ui;
      pkd_color[2] = color[2].ui;
      pkd_color[3] = color[3].ui;
      break;

   case ROGUE_PBESTATE_PACKMODE_S32S32S32S32:
      pkd_color[0] = (uint32_t)color[0].i;
      pkd_color[1] = (uint32_t)color[1].i;
      pkd_color[2] = (uint32_t)color[2].i;
      pkd_color[3] = (uint32_t)color[3].i;
      break;

   case ROGUE_PBESTATE_PACKMODE_F32F32F32F32:
      memcpy(pkd_color, &color[0].f, 4U * sizeof(float));
      break;

   case ROGUE_PBESTATE_PACKMODE_R10B10G10A2:
      if (pbe_norm) {
         pkd_color[0] = pvr_float_to_ufixed(color[0].f, 10) & 0xFFU;
         pkd_color[0] |= (pvr_float_to_ufixed(color[1].f, 10) & 0xFFU) << 10;
         pkd_color[0] |= (pvr_float_to_ufixed(color[2].f, 10) & 0xFFU) << 20;
         pkd_color[0] |= (pvr_float_to_ufixed(color[3].f, 2) & 0xFFU) << 30;
      } else if (format == VK_FORMAT_A2R10G10B10_UINT_PACK32) {
         pkd_color[0] = color[2].ui & 0x3FFU;
         pkd_color[0] |= (color[1].ui & 0x3FFU) << 10;
         pkd_color[0] |= (color[0].ui & 0x3FFU) << 20;
         pkd_color[0] |= (color[3].ui & 0x3U) << 30;
      } else {
         pkd_color[0] = color[0].ui & 0x3FFU;
         pkd_color[0] |= (color[1].ui & 0x3FFU) << 10;
         pkd_color[0] |= (color[2].ui & 0x3FFU) << 20;
         pkd_color[0] |= (color[3].ui & 0x3U) << 30;
      }

      break;

   case ROGUE_PBESTATE_PACKMODE_A2F10F10F10:
   case ROGUE_PBESTATE_PACKMODE_F10F10F10A2:
      pkd_color[0] = pvr_float_to_sfixed(color[0].f, 10) & 0xFFU;
      pkd_color[0] |= (pvr_float_to_sfixed(color[1].f, 10) & 0xFFU) << 10;
      pkd_color[0] |= (pvr_float_to_sfixed(color[2].f, 10) & 0xFFU) << 20;
      pkd_color[0] |= (pvr_float_to_sfixed(color[3].f, 2) & 0xFFU) << 30;
      break;

   case ROGUE_PBESTATE_PACKMODE_U8U8U8:
   case ROGUE_PBESTATE_PACKMODE_R5SG5SB6:
      if (pbe_norm) {
         pkd_color[0] = pvr_float_to_ufixed(color[0].f, 8) & 0xFFU;
         pkd_color[0] |= (pvr_float_to_ufixed(color[1].f, 8) & 0xFFU) << 8;
         pkd_color[0] |= (pvr_float_to_ufixed(color[2].f, 8) & 0xFFU) << 16;
      } else {
         pkd_color[0] = color[0].ui & 0xFFU;
         pkd_color[0] |= (color[1].ui & 0xFFU) << 8;
         pkd_color[0] |= (color[2].ui & 0xFFU) << 16;
      }
      break;

   case ROGUE_PBESTATE_PACKMODE_S8S8S8:
   case ROGUE_PBESTATE_PACKMODE_B6G5SR5S:
      if (pbe_norm) {
         pkd_color[0] = pvr_float_to_sfixed(color[0].f, 8) & 0xFFU;
         pkd_color[0] |= (pvr_float_to_sfixed(color[1].f, 8) & 0xFFU) << 8;
         pkd_color[0] |= (pvr_float_to_sfixed(color[2].f, 8) & 0xFFU) << 16;
      } else {
         pkd_color[0] = color[0].ui & 0xFFU;
         pkd_color[0] |= (color[1].ui & 0xFFU) << 8;
         pkd_color[0] |= (color[2].ui & 0xFFU) << 16;
      }
      break;

   case ROGUE_PBESTATE_PACKMODE_U16U16U16:
      if (pbe_norm) {
         pkd_color[0] = pvr_float_to_ufixed(color[0].f, 16) & 0xFFFFU;
         pkd_color[0] |= (pvr_float_to_ufixed(color[1].f, 16) & 0xFFFFU) << 16;
         pkd_color[1] = (pvr_float_to_ufixed(color[2].f, 16) & 0xFFFFU);
      } else {
         pkd_color[0] = color[0].ui & 0xFFFFU;
         pkd_color[0] |= (color[1].ui & 0xFFFFU) << 16;
         pkd_color[1] = color[2].ui & 0xFFFFU;
      }
      break;

   case ROGUE_PBESTATE_PACKMODE_S16S16S16:
      if (pbe_norm) {
         pkd_color[0] = pvr_float_to_sfixed(color[0].f, 16) & 0xFFFFU;
         pkd_color[0] |= (pvr_float_to_sfixed(color[1].f, 16) & 0xFFFFU) << 16;
         pkd_color[1] = pvr_float_to_sfixed(color[2].f, 16) & 0xFFFFU;
      } else {
         pkd_color[0] = color[0].ui & 0xFFFFU;
         pkd_color[0] |= (color[1].ui & 0xFFFFU) << 16;
         pkd_color[1] = color[2].ui & 0xFFFFU;
      }
      break;

   case ROGUE_PBESTATE_PACKMODE_F16F16F16:
   case ROGUE_PBESTATE_PACKMODE_F11F11F10:
   case ROGUE_PBESTATE_PACKMODE_F10F11F11:
   case ROGUE_PBESTATE_PACKMODE_SE9995:
      pkd_color[0] = (uint32_t)pvr_float_to_f16(color[0].f, true);
      pkd_color[0] |= (uint32_t)pvr_float_to_f16(color[1].f, true) << 16;
      pkd_color[1] = (uint32_t)pvr_float_to_f16(color[2].f, true);
      break;

   case ROGUE_PBESTATE_PACKMODE_U32U32U32:
      pkd_color[0] = color[0].ui;
      pkd_color[1] = color[1].ui;
      pkd_color[2] = color[2].ui;
      break;

   case ROGUE_PBESTATE_PACKMODE_S32S32S32:
      pkd_color[0] = (uint32_t)color[0].i;
      pkd_color[1] = (uint32_t)color[1].i;
      pkd_color[2] = (uint32_t)color[2].i;
      break;

   case ROGUE_PBESTATE_PACKMODE_X24G8X32:
   case ROGUE_PBESTATE_PACKMODE_U8X24:
      pkd_color[1] = (color[1].ui & 0xFFU) << 24;
      break;

   case ROGUE_PBESTATE_PACKMODE_F32F32F32:
      memcpy(pkd_color, &color[0].f, 3U * sizeof(float));
      break;

   case ROGUE_PBESTATE_PACKMODE_U8U8:
      if (pbe_norm) {
         pkd_color[0] = (uint32_t)pvr_float_to_f16(color[0].f, false);
         pkd_color[0] |= (uint32_t)pvr_float_to_f16(color[1].f, false) << 16;
      } else {
         pkd_color[0] = color[0].ui & 0xFFU;
         pkd_color[0] |= (color[1].ui & 0xFFU) << 8;
      }
      break;

   case ROGUE_PBESTATE_PACKMODE_S8S8:
      if (pbe_norm) {
         pkd_color[0] = (uint32_t)pvr_float_to_f16(color[0].f, false);
         pkd_color[0] |= (uint32_t)pvr_float_to_f16(color[1].f, false) << 16;
      } else {
         pkd_color[0] = color[0].ui & 0xFFU;
         pkd_color[0] |= (color[1].ui & 0xFFU) << 8;
         pkd_color[0] |= (color[2].ui & 0xFFU) << 16;
         pkd_color[0] |= (color[3].ui & 0xFFU) << 24;
      }
      break;

   case ROGUE_PBESTATE_PACKMODE_U16U16:
      if (pbe_norm) {
         pkd_color[0] = pvr_float_to_ufixed(color[0].f, 16) & 0xFFFFU;
         pkd_color[0] |= (pvr_float_to_ufixed(color[1].f, 16) & 0xFFFFU) << 16;
      } else {
         pkd_color[0] = color[0].ui & 0xFFFFU;
         pkd_color[0] |= (color[1].ui & 0xFFFFU) << 16;
      }
      break;

   case ROGUE_PBESTATE_PACKMODE_S16S16:
      if (pbe_norm) {
         pkd_color[0] = pvr_float_to_sfixed(color[0].f, 16) & 0xFFFFU;
         pkd_color[0] |= (pvr_float_to_sfixed(color[1].f, 16) & 0xFFFFU) << 16;
      } else {
         pkd_color[0] = color[0].ui & 0xFFFFU;
         pkd_color[0] |= (color[1].ui & 0xFFFFU) << 16;
      }
      break;

   case ROGUE_PBESTATE_PACKMODE_F16F16:
      pkd_color[0] = (uint32_t)pvr_float_to_f16(color[0].f, true);
      pkd_color[0] |= (uint32_t)pvr_float_to_f16(color[1].f, true) << 16;
      break;

   case ROGUE_PBESTATE_PACKMODE_U32U32:
      pkd_color[0] = color[0].ui;
      pkd_color[1] = color[1].ui;
      break;

   case ROGUE_PBESTATE_PACKMODE_S32S32:
      pkd_color[0] = (uint32_t)color[0].i;
      pkd_color[1] = (uint32_t)color[1].i;
      break;

   case ROGUE_PBESTATE_PACKMODE_X24U8F32:
   case ROGUE_PBESTATE_PACKMODE_X24X8F32:
      memcpy(pkd_color, &color[0].f, 1U * sizeof(float));
      pkd_color[1] = color[1].ui & 0xFFU;
      break;

   case ROGUE_PBESTATE_PACKMODE_F32F32:
      memcpy(pkd_color, &color[0].f, 2U * sizeof(float));
      break;

   case ROGUE_PBESTATE_PACKMODE_ST8U24:
      pkd_color[0] = pvr_float_to_ufixed(color[0].f, 24) & 0xFFFFFFU;
      pkd_color[0] |= color[1].ui << 24;
      break;

   case ROGUE_PBESTATE_PACKMODE_U8:
      if (format == VK_FORMAT_S8_UINT)
         pkd_color[0] = color[1].ui & 0xFFU;
      else if (pbe_norm)
         pkd_color[0] = (uint32_t)pvr_float_to_f16(color[0].f, false);
      else
         pkd_color[0] = color[0].ui & 0xFFU;

      break;

   case ROGUE_PBESTATE_PACKMODE_S8:
      if (pbe_norm)
         pkd_color[0] = (uint32_t)pvr_float_to_f16(color[0].f, false);
      else
         pkd_color[0] = color[0].ui & 0xFFU;
      break;

   case ROGUE_PBESTATE_PACKMODE_U16:
      if (pbe_norm)
         pkd_color[0] = pvr_float_to_ufixed(color[0].f, 16) & 0xFFFFU;
      else
         pkd_color[0] = color[0].ui & 0xFFFFU;
      break;

   case ROGUE_PBESTATE_PACKMODE_S16:
      if (pbe_norm)
         pkd_color[0] = pvr_float_to_sfixed(color[0].f, 16) & 0xFFFFU;
      else
         pkd_color[0] = color[0].ui & 0xFFFFU;
      break;

   case ROGUE_PBESTATE_PACKMODE_F16:
      pkd_color[0] = (uint32_t)pvr_float_to_f16(color[0].f, true);
      break;

   /* U32 */
   case ROGUE_PBESTATE_PACKMODE_U32:
      if (format == VK_FORMAT_X8_D24_UNORM_PACK32) {
         pkd_color[0] = pvr_float_to_ufixed(color[0].f, 24) & 0xFFFFFFU;
      } else if (format == VK_FORMAT_D24_UNORM_S8_UINT) {
         pkd_color[0] = pvr_float_to_ufixed(color[0].f, 24) & 0xFFFFFFU;
         pkd_color[0] |= (color[1].ui & 0xFFU) << 24;
      } else if (format == VK_FORMAT_A2B10G10R10_UINT_PACK32) {
         pkd_color[0] = color[0].ui & 0x3FFU;
         pkd_color[0] |= (color[1].ui & 0x3FFU) << 10;
         pkd_color[0] |= (color[2].ui & 0x3FFU) << 20;
         pkd_color[0] |= (color[3].ui & 0x3U) << 30;
      } else {
         pkd_color[0] = color[0].ui;
      }
      break;

   /* U24ST8 */
   case ROGUE_PBESTATE_PACKMODE_U24ST8:
      pkd_color[1] = (color[1].ui & 0xFFU) << 24;
      pkd_color[1] |= pvr_float_to_ufixed(color[0].f, 24) & 0xFFFFFFU;
      break;

   /* S32 */
   case ROGUE_PBESTATE_PACKMODE_S32:
      pkd_color[0] = (uint32_t)color[0].i;
      break;

   /* F32 */
   case ROGUE_PBESTATE_PACKMODE_F32:
      memcpy(pkd_color, &color[0].f, sizeof(float));
      break;

   /* X8U24 */
   case ROGUE_PBESTATE_PACKMODE_X8U24:
      pkd_color[0] = pvr_float_to_ufixed(color[0].f, 24) & 0xFFFFFFU;
      break;

   default:
      break;
   }

   return VK_SUCCESS;
}

static VkResult
pvr_isp_scan_direction(struct pvr_transfer_cmd *transfer_cmd,
                       bool custom_mapping,
                       enum ROGUE_CR_DIR_TYPE *const dir_type_out)
{
   pvr_dev_addr_t dst_dev_addr = transfer_cmd->dst.dev_addr;
   bool backwards_in_x = false;
   bool backwards_in_y = false;
   bool done_dest_rect = false;
   VkRect2D dst_rect;
   int32_t dst_x1;
   int32_t dst_y1;

   for (uint32_t i = 0; i < transfer_cmd->source_count; i++) {
      struct pvr_transfer_cmd_source *src = &transfer_cmd->sources[i];
      pvr_dev_addr_t src_dev_addr = src->surface.dev_addr;

      if (src_dev_addr.addr == dst_dev_addr.addr && !custom_mapping) {
         VkRect2D *src_rect = &src->mappings[0].src_rect;
         int32_t src_x1 = src_rect->offset.x + src_rect->extent.width;
         int32_t src_y1 = src_rect->offset.y + src_rect->extent.height;

         if (!done_dest_rect) {
            dst_rect = src->mappings[0].dst_rect;

            dst_x1 = dst_rect.offset.x + dst_rect.extent.width;
            dst_y1 = dst_rect.offset.y + dst_rect.extent.height;

            done_dest_rect = true;
         }

         if ((dst_rect.offset.x < src_x1 && dst_x1 > src_rect->offset.x) &&
             (dst_rect.offset.y < src_y1 && dst_y1 > src_rect->offset.y)) {
            if (src_rect->extent.width != dst_rect.extent.width ||
                src_rect->extent.height != dst_rect.extent.height) {
               /* Scaling is not possible. */
               return vk_error(NULL, VK_ERROR_FORMAT_NOT_SUPPORTED);
            }

            /* Direction is to the right. */
            backwards_in_x = dst_rect.offset.x > src_rect->offset.x;

            /* Direction is to the bottom. */
            backwards_in_y = dst_rect.offset.y > src_rect->offset.y;
         }
      }
   }

   if (backwards_in_x) {
      if (backwards_in_y)
         *dir_type_out = ROGUE_CR_DIR_TYPE_BR2TL;
      else
         *dir_type_out = ROGUE_CR_DIR_TYPE_TR2BL;
   } else {
      if (backwards_in_y)
         *dir_type_out = ROGUE_CR_DIR_TYPE_BL2TR;
      else
         *dir_type_out = ROGUE_CR_DIR_TYPE_TL2BR;
   }

   return VK_SUCCESS;
}

static VkResult pvr_3d_copy_blit_core(struct pvr_transfer_ctx *ctx,
                                      struct pvr_transfer_cmd *transfer_cmd,
                                      struct pvr_transfer_prep_data *prep_data,
                                      uint32_t pass_idx,
                                      bool *finished_out)
{
   struct pvr_transfer_3d_state *const state = &prep_data->state;
   struct pvr_winsys_transfer_regs *const regs = &state->regs;
   struct pvr_device *const device = ctx->device;
   const struct pvr_device_info *const dev_info = &device->pdevice->dev_info;

   VkResult result;

   *finished_out = true;

   state->common_ptr = 0U;
   state->dynamic_const_reg_ptr = 0U;
   state->usc_const_reg_ptr = 0U;

   if ((transfer_cmd->flags & PVR_TRANSFER_CMD_FLAGS_FILL) != 0U) {
      uint32_t packed_color[4U] = { 0U };

      if (transfer_cmd->source_count != 0U)
         return vk_error(device, VK_ERROR_FORMAT_NOT_SUPPORTED);

      if (vk_format_is_compressed(transfer_cmd->dst.vk_format))
         return vk_error(device, VK_ERROR_FORMAT_NOT_SUPPORTED);

      /* No shader. */
      state->pds_temps = 0U;
      state->uniform_data_size = 0U;
      state->tex_state_data_size = 0U;

      /* No background enabled. */
      /* clang-format off */
      pvr_csb_pack (&regs->isp_bgobjvals, CR_ISP_BGOBJVALS, reg);
      /* clang-format on */
      pvr_csb_pack (&regs->isp_aa, CR_ISP_AA, reg) {
         reg.mode = pvr_cr_isp_aa_mode_type(transfer_cmd->dst.sample_count);
      }

      result = pvr_pack_clear_color(transfer_cmd->dst.vk_format,
                                    transfer_cmd->clear_color,
                                    packed_color);
      if (result != VK_SUCCESS)
         return result;

      pvr_csb_pack (&regs->usc_clear_register0, CR_USC_CLEAR_REGISTER, reg) {
         reg.val = packed_color[0U];
      }

      pvr_csb_pack (&regs->usc_clear_register1, CR_USC_CLEAR_REGISTER, reg) {
         reg.val = packed_color[1U];
      }

      pvr_csb_pack (&regs->usc_clear_register2, CR_USC_CLEAR_REGISTER, reg) {
         reg.val = packed_color[2U];
      }

      pvr_csb_pack (&regs->usc_clear_register3, CR_USC_CLEAR_REGISTER, reg) {
         reg.val = packed_color[3U];
      }

      state->msaa_multiplier = transfer_cmd->dst.sample_count & ~1U;
      state->pds_shader_task_offset = 0U;
      state->uni_tex_code_offset = 0U;
      state->tex_state_data_offset = 0U;
   } else if (transfer_cmd->source_count > 0U) {
      const struct pvr_tq_frag_sh_reg_layout nop_sh_reg_layout = {
         /* TODO: Setting this to 1 so that we don't try to pvr_bo_alloc() with
          * zero size. The device will ignore the PDS program if USC_SHAREDSIZE
          * is zero and in the case of the nop shader we're expecting it to be
          * zero. See if we can safely pass PVR_DEV_ADDR_INVALID for the unitex
          * program.
          */
         .driver_total = 1,
      };
      const struct pvr_tq_frag_sh_reg_layout *sh_reg_layout;
      struct pvr_pds_pixel_shader_sa_program unitex_prog = { 0U };
      uint32_t tex_state_dma_size_dw;
      struct pvr_suballoc_bo *pvr_bo;
      uint32_t *dma_space;

      result = pvr_pbe_src_format(transfer_cmd, state, &state->shader_props);
      if (result != VK_SUCCESS)
         return result;

      pvr_uv_space(dev_info, transfer_cmd, state);

      state->shader_props.iterated = false;

      state->shader_props.layer_props.sample =
         transfer_cmd->sources[0].surface.mem_layout ==
         PVR_MEMLAYOUT_3DTWIDDLED;

      result = pvr_msaa_state(dev_info, transfer_cmd, state, 0);
      if (result != VK_SUCCESS)
         return result;

      state->shader_props.pick_component =
         pvr_pick_component_needed(&state->custom_mapping);

      if (state->filter[0] == PVR_FILTER_LINEAR &&
          pvr_requires_usc_linear_filter(
             transfer_cmd->sources[0].surface.vk_format)) {
         if (pvr_int_pbe_usc_linear_filter(
                state->shader_props.layer_props.pbe_format,
                state->shader_props.layer_props.sample,
                state->shader_props.layer_props.msaa,
                state->shader_props.full_rate)) {
            state->shader_props.layer_props.linear = true;
         } else {
            mesa_logw("Transfer: F32 linear filter not supported.");
         }
      }

      if (state->empty_dst) {
         sh_reg_layout = &nop_sh_reg_layout;
         state->pds_shader_task_offset = device->nop_program.pds.data_offset;
      } else {
         pvr_dev_addr_t kick_usc_pds_dev_addr;

         result =
            pvr_transfer_frag_store_get_shader_info(device,
                                                    &ctx->frag_store,
                                                    &state->shader_props,
                                                    &kick_usc_pds_dev_addr,
                                                    &sh_reg_layout);
         if (result != VK_SUCCESS)
            return result;

         assert(kick_usc_pds_dev_addr.addr <= UINT32_MAX);
         state->pds_shader_task_offset = (uint32_t)kick_usc_pds_dev_addr.addr;
      }

      unitex_prog.kick_usc = false;
      unitex_prog.clear = false;

      tex_state_dma_size_dw =
         sh_reg_layout->driver_total + sh_reg_layout->compiler_out_total;

      unitex_prog.num_texture_dma_kicks = 1U;
      unitex_prog.num_uniform_dma_kicks = 0U;

      result =
         pvr_arch_cmd_buffer_alloc_mem(transfer_cmd->cmd_buffer,
                                       device->heaps.general_heap,
                                       PVR_DW_TO_BYTES(tex_state_dma_size_dw),
                                       &pvr_bo);
      if (result != VK_SUCCESS)
         return result;

      dma_space = (uint32_t *)pvr_bo_suballoc_get_map_addr(pvr_bo);

      result = pvr_sampler_image_state(ctx,
                                       transfer_cmd,
                                       sh_reg_layout,
                                       state,
                                       dma_space);
      if (result != VK_SUCCESS)
         return result;

      pvr_dma_texture_floats(transfer_cmd, state, sh_reg_layout, dma_space);

      if (transfer_cmd->sources[0].surface.mem_layout ==
          PVR_MEMLAYOUT_3DTWIDDLED) {
         dma_space[pvr_dynamic_const_reg_advance(sh_reg_layout, state)] =
            fui(transfer_cmd->sources[0].surface.z_position);
      }

      pvr_write_usc_constants(sh_reg_layout, dma_space);

      if (pvr_pick_component_needed(&state->custom_mapping))
         pvr_dma_texel_unwind(state, sh_reg_layout, dma_space);

      pvr_pds_encode_dma_burst(unitex_prog.texture_dma_control,
                               unitex_prog.texture_dma_address,
                               state->common_ptr,
                               tex_state_dma_size_dw,
                               pvr_bo->dev_addr.addr,
                               true,
                               dev_info);

      state->common_ptr += tex_state_dma_size_dw;

      result =
         pvr_pds_unitex(dev_info, ctx, transfer_cmd, &unitex_prog, prep_data);
      if (result != VK_SUCCESS)
         return result;

      pvr_csb_pack (&regs->isp_bgobjvals, CR_ISP_BGOBJVALS, reg) {
         reg.enablebgtag = true;
      }
   } else {
      /* No shader. */
      state->pds_temps = 0U;
      state->uniform_data_size = 0U;
      state->tex_state_data_size = 0U;

      /* No background enabled. */
      /* clang-format off */
      pvr_csb_pack (&regs->isp_bgobjvals, CR_ISP_BGOBJVALS, reg);
      /* clang-format on */
      pvr_csb_pack (&regs->isp_aa, CR_ISP_AA, reg) {
         reg.mode = pvr_cr_isp_aa_mode_type(transfer_cmd->dst.sample_count);
      }
      state->msaa_multiplier = transfer_cmd->dst.sample_count & ~1U;
      state->pds_shader_task_offset = 0U;
      state->uni_tex_code_offset = 0U;
      state->tex_state_data_offset = 0U;

      result = pvr_pbe_src_format(transfer_cmd, state, &state->shader_props);
      if (result != VK_SUCCESS)
         return result;
   }

   pvr_setup_hwbg_object(dev_info, state);

   pvr_csb_pack (&regs->isp_render, CR_ISP_RENDER, reg) {
      reg.mode_type = ROGUE_CR_ISP_RENDER_MODE_TYPE_FAST_SCALE;

      result = pvr_isp_scan_direction(transfer_cmd,
                                      state->custom_mapping.pass_count,
                                      &reg.dir_type);
      if (result != VK_SUCCESS)
         return result;
   }

   /* Set up pixel event handling. */
   result = pvr_pbe_setup(transfer_cmd, ctx, state);
   if (result != VK_SUCCESS)
      return result;

   result = pvr_isp_tiles(device, state);
   if (result != VK_SUCCESS)
      return result;

   if (PVR_HAS_FEATURE(&device->pdevice->dev_info, gpu_multicore_support)) {
      pvr_csb_pack (&regs->frag_screen, CR_FRAG_SCREEN, reg) {
         reg.xmax = transfer_cmd->dst.width - 1;
         reg.ymax = transfer_cmd->dst.height - 1;
      }
   }

   if ((pass_idx + 1U) < state->custom_mapping.pass_count)
      *finished_out = false;

   return VK_SUCCESS;
}

static VkResult
pvr_pbe_src_format_f2d(uint32_t merge_flags,
                       struct pvr_transfer_cmd_source *src,
                       VkFormat dst_format,
                       bool down_scale,
                       bool dont_force_pbe,
                       enum pvr_transfer_pbe_pixel_src *pixel_format_out)
{
   VkFormat src_format = src->surface.vk_format;

   /* This has to come before the rest as S8 for instance is integer and
    * signedsess check fails on D24S8.
    */
   if (vk_format_is_depth_or_stencil(src_format) ||
       vk_format_is_depth_or_stencil(dst_format) ||
       merge_flags & PVR_TRANSFER_CMD_FLAGS_DSMERGE) {
      return pvr_pbe_src_format_ds(&src->surface,
                                   src->filter,
                                   dst_format,
                                   merge_flags,
                                   down_scale,
                                   pixel_format_out);
   }

   return pvr_pbe_src_format_normal(src_format,
                                    dst_format,
                                    down_scale,
                                    dont_force_pbe,
                                    pixel_format_out);
}

/** Writes the coefficient loading PDS task. */
static inline VkResult
pvr_pds_coeff_task(struct pvr_transfer_ctx *ctx,
                   const struct pvr_transfer_cmd *transfer_cmd,
                   const bool sample_3d,
                   struct pvr_transfer_prep_data *prep_data)
{
   struct pvr_transfer_3d_state *state = &prep_data->state;
   struct pvr_pds_coeff_loading_program program = { 0U };
   struct pvr_suballoc_bo *pvr_bo;
   VkResult result;

   program.num_fpu_iterators = 1U;

   pvr_csb_pack (&program.FPU_iterators[0U],
                 PDSINST_DOUT_FIELDS_DOUTI_SRC,
                 reg) {
      if (sample_3d)
         reg.size = ROGUE_PDSINST_DOUTI_SIZE_3D;
      else
         reg.size = ROGUE_PDSINST_DOUTI_SIZE_2D;

      reg.perspective = false;

      /* Varying wrap on the TSP means that the TSP chooses the shorter path
       * out of the normal and the wrapping path i.e. chooses between u0->u1
       * and u1->1.0 == 0.0 -> u0. We don't need this behavior.
       */
      /*
       * if RHW ever needed offset SRC_F32 to the first U in 16 bit units
       * l0 U    <= offs 0
       * l0 V
       * l1 U    <= offs 4
       * ...
       */
      reg.shademodel = ROGUE_PDSINST_DOUTI_SHADEMODEL_GOURUAD;
      reg.f32_offset = 0U;
   }

   if (sample_3d)
      state->usc_coeff_regs = 12U;
   else
      state->usc_coeff_regs = 8U;

   pvr_pds_set_sizes_coeff_loading(&program);

   result = pvr_arch_cmd_buffer_alloc_mem(
      transfer_cmd->cmd_buffer,
      ctx->device->heaps.pds_heap,
      PVR_DW_TO_BYTES(program.data_size + program.code_size),
      &pvr_bo);
   if (result != VK_SUCCESS)
      return result;

   state->pds_coeff_task_offset =
      pvr_bo->dev_addr.addr - ctx->device->heaps.pds_heap->base_addr.addr;

   pvr_pds_generate_coeff_loading_program(&program,
                                          pvr_bo_suballoc_get_map_addr(pvr_bo));

   state->coeff_data_size = program.data_size;
   state->pds_temps = program.temps_used;

   return VK_SUCCESS;
}

#define X 0U
#define Y 1U
#define Z 2U

static void pvr_tsp_floats(const struct pvr_device_info *dev_info,
                           VkRect2D *rect,
                           const float recips[3U],
                           bool custom_filter,
                           bool z_present,
                           float z_value,
                           struct pvr_transfer_3d_iteration *layer)
{
#define U0 0U
#define U1 1U
#define V0 2U
#define V1 3U

   const uint32_t indices[8U] = { U0, V0, U0, V1, U1, V1, U1, V0 };
   float delta[2U] = { 0.0f, 0.0f };
   int32_t non_normalized[4U];
   uint32_t src_flipped[2U];
   uint32_t normalized[4U];
   int32_t src_span[2U];

   non_normalized[U0] = rect->offset.x;
   non_normalized[U1] = rect->offset.x + rect->extent.width;
   non_normalized[V0] = rect->offset.y;
   non_normalized[V1] = rect->offset.y + rect->extent.height;

   /* Filter adjust. */
   src_span[X] = rect->extent.width;
   src_flipped[X] = src_span[X] > 0U ? 0U : 1U;
   src_span[Y] = rect->extent.height;
   src_flipped[Y] = src_span[Y] > 0U ? 0U : 1U;
   /*
    * | X  | Y  | srcFlipX | srcFlipY |
    * +----+----+----------+----------|
    * | X  | Y  | 0        | 0        |
    * | -X | Y  | 1        | 0        |
    * | X  | -Y | 0        | 1        |
    * | -X | -Y | 1        | 1        |
    */
   for (uint32_t i = X; i <= Y; i++) {
      if (custom_filter) {
         if (src_flipped[i] != 0U)
            delta[i] += 0.25;
         else
            delta[i] -= 0.25;
      }
   }

   /* Normalize. */
   for (uint32_t i = 0U; i < ARRAY_SIZE(normalized); i++) {
      uint32_t tmp;
      float ftmp;

      ftmp = (float)non_normalized[i] + delta[i >> 1U];
      ftmp *= recips[i >> 1U];

      tmp = fui(ftmp);
      if (!PVR_HAS_FEATURE(dev_info, simple_internal_parameter_format))
         tmp = XXH_rotl32(tmp, 1U);

      normalized[i] = tmp;
   }

   /* Apply indices. */
   for (uint32_t i = 0U; i < 8U; i++)
      layer->texture_coords[i] = normalized[indices[i]];

   if (z_present) {
      uint32_t tmp = fui(z_value * recips[2U]);

      if (!PVR_HAS_FEATURE(dev_info, simple_internal_parameter_format))
         tmp = XXH_rotl32(tmp, 1U);

      for (uint32_t i = 8U; i < 12U; i++)
         layer->texture_coords[i] = tmp;
   }

#undef U0
#undef U1
#undef V0
#undef V1
}

static void
pvr_isp_prim_block_tsp_vertex_block(const struct pvr_device_info *dev_info,
                                    const struct pvr_transfer_cmd_source *src,
                                    struct pvr_rect_mapping *mappings,
                                    bool custom_filter,
                                    uint32_t num_mappings,
                                    uint32_t mapping_offset,
                                    uint32_t tsp_comp_format_in_dw,
                                    uint32_t **const cs_ptr_out)
{
   struct pvr_transfer_3d_iteration layer;
   uint32_t *cs_ptr = *cs_ptr_out;

   /*  |<-32b->|
    *  +-------+-----
    *  |  RHW  |    | X num_isp_vertices
    *  +-------+--  |
    *  |  U    | |  |
    *  |  V    | | X PVR_TRANSFER_NUM_LAYERS
    *  +-------+-----
    *
    * RHW is not there any more in the Transfer. The comment still explains
    * where it should go if ever needed.
    */
   for (uint32_t i = mapping_offset; i < mapping_offset + num_mappings; i++) {
      bool z_present = src->surface.mem_layout == PVR_MEMLAYOUT_3DTWIDDLED;
      const float recips[3U] = {
         [X] = 1.0f / (float)src->surface.width,
         [Y] = 1.0f / (float)src->surface.height,
         [Z] = z_present ? 1.0f / (float)src->surface.depth : 0.0f,
      };
      float z_pos = (src->filter < PVR_FILTER_LINEAR)
                       ? floor(src->surface.z_position) + 0.5f
                       : src->surface.z_position;

      pvr_tsp_floats(dev_info,
                     &mappings[i].src_rect,
                     recips,
                     custom_filter,
                     z_present,
                     z_pos,
                     &layer);

      /* We request UVs from TSP for ISP triangle:
       *  0 u 1
       *  +---,
       * v|  /|
       *  | / |
       * 2'/--'3
       */
      for (uint32_t j = 0U; j < PVR_TRANSFER_NUM_LAYERS; j++) {
         *cs_ptr++ = layer.texture_coords[0U];
         *cs_ptr++ = layer.texture_coords[1U];
      }

      if (z_present) {
         *cs_ptr++ = layer.texture_coords[8U];
         *cs_ptr++ = 0U;
      }

      for (uint32_t j = 0U; j < PVR_TRANSFER_NUM_LAYERS; j++) {
         *cs_ptr++ = layer.texture_coords[6U];
         *cs_ptr++ = layer.texture_coords[7U];
      }

      if (z_present) {
         *cs_ptr++ = layer.texture_coords[11U];
         *cs_ptr++ = 0U;
      }

      for (uint32_t j = 0U; j < PVR_TRANSFER_NUM_LAYERS; j++) {
         *cs_ptr++ = layer.texture_coords[2U];
         *cs_ptr++ = layer.texture_coords[3U];
      }

      if (z_present) {
         *cs_ptr++ = layer.texture_coords[9U];
         *cs_ptr++ = 0U;
      }

      for (uint32_t j = 0U; j < PVR_TRANSFER_NUM_LAYERS; j++) {
         *cs_ptr++ = layer.texture_coords[4U];
         *cs_ptr++ = layer.texture_coords[5U];
      }

      if (z_present) {
         *cs_ptr++ = layer.texture_coords[10U];
         *cs_ptr++ = 0U;
      }
   }

   if (!PVR_HAS_FEATURE(dev_info, simple_internal_parameter_format)) {
      /* Skipped optional primitive id. */
      for (uint32_t i = 0U; i < tsp_comp_format_in_dw; i++)
         *cs_ptr++ = 0x88888888U;
   } else {
      /* Align back to 64 bits. */
      if (((uintptr_t)cs_ptr & 7U) != 0U)
         cs_ptr++;
   }

   *cs_ptr_out = cs_ptr;
}

#undef X
#undef Y
#undef Z

static void pvr_isp_prim_block_pds_state(const struct pvr_device_info *dev_info,
                                         struct pvr_transfer_ctx *ctx,
                                         struct pvr_transfer_3d_state *state,
                                         uint32_t **const cs_ptr_out)
{
   uint32_t *cs_ptr = *cs_ptr_out;

   pvr_csb_pack (cs_ptr, TA_STATE_PDS_SHADERBASE, shader_base) {
      shader_base.addr = PVR_DEV_ADDR(state->pds_shader_task_offset);
   }
   cs_ptr++;

   pvr_csb_pack (cs_ptr, TA_STATE_PDS_TEXUNICODEBASE, tex_base) {
      tex_base.addr = PVR_DEV_ADDR(state->uni_tex_code_offset);
   }
   cs_ptr++;

   pvr_csb_pack (cs_ptr, TA_STATE_PDS_SIZEINFO1, info1) {
      info1.pds_uniformsize =
         state->uniform_data_size /
         ROGUE_TA_STATE_PDS_SIZEINFO1_PDS_UNIFORMSIZE_UNIT_SIZE;

      info1.pds_texturestatesize =
         state->tex_state_data_size /
         ROGUE_TA_STATE_PDS_SIZEINFO1_PDS_TEXTURESTATESIZE_UNIT_SIZE;

      info1.pds_varyingsize =
         state->coeff_data_size /
         ROGUE_TA_STATE_PDS_SIZEINFO1_PDS_VARYINGSIZE_UNIT_SIZE;

      info1.usc_varyingsize =
         ALIGN_POT(state->usc_coeff_regs,
                   ROGUE_TA_STATE_PDS_SIZEINFO1_USC_VARYINGSIZE_UNIT_SIZE) /
         ROGUE_TA_STATE_PDS_SIZEINFO1_USC_VARYINGSIZE_UNIT_SIZE;

      info1.pds_tempsize =
         ALIGN_POT(state->pds_temps,
                   ROGUE_TA_STATE_PDS_SIZEINFO1_PDS_TEMPSIZE_UNIT_SIZE) /
         ROGUE_TA_STATE_PDS_SIZEINFO1_PDS_TEMPSIZE_UNIT_SIZE;
   }
   cs_ptr++;

   pvr_csb_pack (cs_ptr, TA_STATE_PDS_VARYINGBASE, base) {
      base.addr = PVR_DEV_ADDR(state->pds_coeff_task_offset);
   }
   cs_ptr++;

   pvr_csb_pack (cs_ptr, TA_STATE_PDS_TEXTUREDATABASE, base) {
      base.addr = PVR_DEV_ADDR(state->tex_state_data_offset);
   }
   cs_ptr++;

   /* PDS uniform program not used. */
   pvr_csb_pack (cs_ptr, TA_STATE_PDS_UNIFORMDATABASE, base) {
      base.addr = PVR_DEV_ADDR(0U);
   }
   cs_ptr++;

   pvr_csb_pack (cs_ptr, TA_STATE_PDS_SIZEINFO2, info) {
      info.usc_sharedsize =
         ALIGN_POT(state->common_ptr,
                   ROGUE_TA_STATE_PDS_SIZEINFO2_USC_SHAREDSIZE_UNIT_SIZE) /
         ROGUE_TA_STATE_PDS_SIZEINFO2_USC_SHAREDSIZE_UNIT_SIZE;
      info.pds_tri_merge_disable = !PVR_HAS_ENHANCEMENT(dev_info, 42307);
      info.pds_batchnum = 0U;
   }
   cs_ptr++;

   /* Get back to 64 bits boundary. */
   if (PVR_HAS_FEATURE(dev_info, simple_internal_parameter_format))
      cs_ptr++;

   *cs_ptr_out = cs_ptr;
}

static void pvr_isp_prim_block_isp_state(const struct pvr_device_info *dev_info,
                                         UNUSED uint32_t tsp_comp_format_in_dw,
                                         uint32_t tsp_data_size_in_bytes,
                                         uint32_t num_isp_vertices,
                                         bool read_bgnd,
                                         uint32_t **const cs_ptr_out)
{
   const bool has_simple_internal_parameter_format_v2 =
      PVR_HAS_FEATURE(dev_info, simple_internal_parameter_format_v2);
   uint32_t *cs_ptr = *cs_ptr_out;

   if (has_simple_internal_parameter_format_v2) {
      const uint32_t tsp_data_per_vrx_in_bytes =
         tsp_data_size_in_bytes / num_isp_vertices;

      pvr_csb_pack ((uint64_t *)cs_ptr,
                    IPF_VERTEX_FORMAT_WORD_SIPF2,
                    vert_fmt) {
         vert_fmt.vf_isp_state_size =
            pvr_cmd_length(TA_STATE_ISPCTL) + pvr_cmd_length(TA_STATE_ISPA);

         vert_fmt.vf_tsp_vtx_raw = true;
         vert_fmt.vf_isp_vtx_raw = true;

         vert_fmt.vf_varying_vertex_bits = tsp_data_per_vrx_in_bytes * 8U;
         vert_fmt.vf_primitive_total = (num_isp_vertices / 2U) - 1U;
         vert_fmt.vf_vertex_total = num_isp_vertices - 1U;
      }
      cs_ptr += pvr_cmd_length(IPF_VERTEX_FORMAT_WORD_SIPF2);
   }

   /* ISP state words. */

   /* clang-format off */
   pvr_csb_pack (cs_ptr, TA_STATE_ISPCTL, ispctl);
   /* clang-format on */
   cs_ptr += pvr_cmd_length(TA_STATE_ISPCTL);

   pvr_csb_pack (cs_ptr, TA_STATE_ISPA, ispa) {
      ispa.objtype = ROGUE_TA_OBJTYPE_TRIANGLE;
      ispa.passtype = read_bgnd ? ROGUE_TA_PASSTYPE_TRANSLUCENT
                                : ROGUE_TA_PASSTYPE_OPAQUE;
      ispa.dcmpmode = ROGUE_TA_CMPMODE_ALWAYS;
      ispa.dwritedisable = true;
   }
   cs_ptr += pvr_cmd_length(TA_STATE_ISPA);

   if (has_simple_internal_parameter_format_v2) {
      *cs_ptr_out = cs_ptr;
      return;
   }

   /* How many bytes the TSP compression format needs? */
   pvr_csb_pack (cs_ptr, IPF_COMPRESSION_SIZE_WORD, word) {
      word.cs_isp_comp_table_size = 0U;
      word.cs_tsp_comp_format_size = tsp_comp_format_in_dw;
      word.cs_tsp_comp_table_size = 0U;
      word.cs_tsp_comp_vertex_size = tsp_data_size_in_bytes / num_isp_vertices;
   }
   cs_ptr += pvr_cmd_length(IPF_COMPRESSION_SIZE_WORD);

   /* ISP vertex compression. */
   pvr_csb_pack (cs_ptr, IPF_ISP_COMPRESSION_WORD_0, word0) {
      word0.cf_isp_comp_fmt_x0 = ROGUE_IPF_COMPRESSION_FORMAT_RAW_BYTE;
      word0.cf_isp_comp_fmt_x1 = ROGUE_IPF_COMPRESSION_FORMAT_RAW_BYTE;
      word0.cf_isp_comp_fmt_x2 = ROGUE_IPF_COMPRESSION_FORMAT_RAW_BYTE;
      word0.cf_isp_comp_fmt_y0 = ROGUE_IPF_COMPRESSION_FORMAT_RAW_BYTE;
      word0.cf_isp_comp_fmt_y1 = ROGUE_IPF_COMPRESSION_FORMAT_RAW_BYTE;
      word0.cf_isp_comp_fmt_y2 = ROGUE_IPF_COMPRESSION_FORMAT_RAW_BYTE;
      word0.cf_isp_comp_fmt_z0 = ROGUE_IPF_COMPRESSION_FORMAT_RAW_BYTE;
      word0.cf_isp_comp_fmt_z1 = ROGUE_IPF_COMPRESSION_FORMAT_RAW_BYTE;
   }
   cs_ptr += pvr_cmd_length(IPF_ISP_COMPRESSION_WORD_0);

   pvr_csb_pack (cs_ptr, IPF_ISP_COMPRESSION_WORD_1, word1) {
      word1.vf_prim_msaa = 0U;
      word1.vf_prim_id_pres = 0U;
      word1.vf_vertex_clipped = 0U;
      word1.vf_vertex_total = num_isp_vertices - 1U;
      word1.cf_isp_comp_fmt_z3 = ROGUE_IPF_COMPRESSION_FORMAT_RAW_BYTE;
      word1.cf_isp_comp_fmt_z2 = ROGUE_IPF_COMPRESSION_FORMAT_RAW_BYTE;
   }
   cs_ptr += pvr_cmd_length(IPF_ISP_COMPRESSION_WORD_1);

   *cs_ptr_out = cs_ptr;
}

static void
pvr_isp_prim_block_index_block(const struct pvr_device_info *dev_info,
                               uint32_t num_mappings,
                               uint32_t **const cs_ptr_out)
{
   uint32_t *cs_ptr = *cs_ptr_out;

   if (PVR_HAS_FEATURE(dev_info, simple_internal_parameter_format)) {
      for (uint32_t i = 0U; i < DIV_ROUND_UP(num_mappings, 2U); i++) {
         const uint32_t idx = i * 8U;

         pvr_csb_pack ((uint64_t *)cs_ptr,
                       IPF_INDEX_DATA_WORDS_SIPF,
                       idx_data_word) {
            idx_data_word.ix_triangle3_index_2 = idx + 5U;
            idx_data_word.ix_triangle3_index_1 = idx + 6U;
            idx_data_word.ix_triangle3_index_0 = idx + 7U;

            idx_data_word.ix_triangle2_index_2 = idx + 6U;
            idx_data_word.ix_triangle2_index_1 = idx + 5U;
            idx_data_word.ix_triangle2_index_0 = idx + 4U;

            idx_data_word.ix_triangle1_index_2 = idx + 1U;
            idx_data_word.ix_triangle1_index_1 = idx + 2U;
            idx_data_word.ix_triangle1_index_0 = idx + 3U;

            idx_data_word.ix_triangle0_index_2 = idx + 2U;
            idx_data_word.ix_triangle0_index_1 = idx + 1U;
            idx_data_word.ix_triangle0_index_0 = idx + 0U;
         }
         cs_ptr += pvr_cmd_length(IPF_INDEX_DATA_WORDS_SIPF);
      }

      *cs_ptr_out = cs_ptr;
      return;
   }

   for (uint32_t i = 0U, j = 0U; i < num_mappings; i++, j += 4U) {
      if ((i & 1U) == 0U) {
         pvr_csb_pack (cs_ptr, IPF_INDEX_DATA, word) {
            word.ix_index0_0 = j;
            word.ix_index0_1 = j + 1U;
            word.ix_index0_2 = j + 2U;
            word.ix_index1_0 = j + 3U;
         }
         cs_ptr += pvr_cmd_length(IPF_INDEX_DATA);

         /* Don't increment cs_ptr here. IPF_INDEX_DATA is patched in the
          * else part and then cs_ptr is incremented.
          */
         pvr_csb_pack (cs_ptr, IPF_INDEX_DATA, word) {
            word.ix_index0_0 = j + 2U;
            word.ix_index0_1 = j + 1U;
         }
      } else {
         uint32_t tmp;

         pvr_csb_pack (&tmp, IPF_INDEX_DATA, word) {
            word.ix_index0_2 = j;
            word.ix_index1_0 = j + 1U;
         }
         *cs_ptr |= tmp;
         cs_ptr += pvr_cmd_length(IPF_INDEX_DATA);

         pvr_csb_pack (cs_ptr, IPF_INDEX_DATA, word) {
            word.ix_index0_0 = j + 2U;
            word.ix_index0_1 = j + 3U;
            word.ix_index0_2 = j + 2U;
            word.ix_index1_0 = j + 1U;
         }
         cs_ptr += pvr_cmd_length(IPF_INDEX_DATA);
      }
   }

   /* The last pass didn't ++. */
   if ((num_mappings & 1U) != 0U)
      cs_ptr++;

   *cs_ptr_out = cs_ptr;
}

/* Calculates a 24 bit fixed point (biased) representation of a signed integer.
 */
static inline VkResult
pvr_int32_to_isp_xy_vtx(const struct pvr_device_info *dev_info,
                        int32_t val,
                        bool bias,
                        uint32_t *word_out)
{
   if (PVR_HAS_FEATURE(dev_info, simple_internal_parameter_format)) {
      const uint32_t max_fractional = ROGUE_IPF_ISP_VERTEX_XY_SIPF_FRAC_MAX_VAL;
      const uint32_t max_integer = ROGUE_IPF_ISP_VERTEX_XY_SIPF_INTEGER_MAX_VAL;

      uint32_t fractional;
      uint32_t integer;

      if (bias)
         val += ROGUE_IPF_ISP_VERTEX_XY_BIAS_VALUE_SIPF;

      if (val < 0 || val > max_integer + 1) {
         mesa_loge("ISP vertex xy value out of range.");
         return vk_error(NULL, VK_ERROR_UNKNOWN);
      }

      if (val <= max_integer) {
         integer = val;
         fractional = 0;
      } else if (val == max_integer + 1) {
         /* The integer field is 13 bits long so the max value is
          * 2 ^ 13 - 1 = 8191. For 8k support we need to handle 8192 so we set
          * all fractional bits to get as close as possible. The best we can do
          * is: 0x1FFF.F = 8191.9375 ≈ 8192 .
          */
         integer = max_integer;
         fractional = max_fractional;
      }

      pvr_csb_pack (word_out, IPF_ISP_VERTEX_XY_SIPF, word) {
         word.integer = integer;
         word.frac = fractional;
      }

      return VK_SUCCESS;
   }

   val += ROGUE_IPF_ISP_VERTEX_XY_BIAS_VALUE;

   if (((uint32_t)val & 0x7fff8000U) != 0U)
      return vk_error(NULL, VK_ERROR_UNKNOWN);

   pvr_csb_pack (word_out, IPF_ISP_VERTEX_XY, word) {
      word.sign = val < 0;
      word.integer = val;
   }

   return VK_SUCCESS;
}

static VkResult
pvr_isp_prim_block_isp_vertices(const struct pvr_device_info *dev_info,
                                struct pvr_transfer_3d_state *state,
                                struct pvr_rect_mapping *mappings,
                                uint32_t num_mappings,
                                uint32_t mapping_offset,
                                uint32_t **const cs_ptr_out)
{
   uint32_t *cs_ptr = *cs_ptr_out;
   bool bias = true;
   uint32_t i;

   if (PVR_HAS_FEATURE(dev_info, screen_size8K))
      bias = state->width_in_tiles <= 256U && state->height_in_tiles <= 256U;

   for (i = mapping_offset; i < mapping_offset + num_mappings; i++) {
      uint32_t bottom = 0U;
      uint32_t right = 0U;
      uint32_t left = 0U;
      uint32_t top = 0U;
      VkResult result;

      /* ISP vertex data (X, Y, Z). */
      result = pvr_int32_to_isp_xy_vtx(dev_info,
                                       mappings[i].dst_rect.offset.y,
                                       bias,
                                       &top);
      if (result != VK_SUCCESS)
         return result;

      result = pvr_int32_to_isp_xy_vtx(dev_info,
                                       mappings[i].dst_rect.offset.y +
                                          mappings[i].dst_rect.extent.height,
                                       bias,
                                       &bottom);
      if (result != VK_SUCCESS)
         return result;

      result = pvr_int32_to_isp_xy_vtx(dev_info,
                                       mappings[i].dst_rect.offset.x,
                                       bias,
                                       &left);
      if (result != VK_SUCCESS)
         return result;

      result = pvr_int32_to_isp_xy_vtx(dev_info,
                                       mappings[i].dst_rect.offset.x +
                                          mappings[i].dst_rect.extent.width,
                                       bias,
                                       &right);
      if (result != VK_SUCCESS)
         return result;

      if (PVR_HAS_FEATURE(dev_info, simple_internal_parameter_format)) {
         pvr_csb_pack ((uint64_t *)cs_ptr, IPF_ISP_VERTEX_WORD_SIPF, word) {
            word.y = top;
            word.x = left;
         }
         cs_ptr += pvr_cmd_length(IPF_ISP_VERTEX_WORD_SIPF);

         pvr_csb_pack ((uint64_t *)cs_ptr, IPF_ISP_VERTEX_WORD_SIPF, word) {
            word.y = top;
            word.x = right;
         }
         cs_ptr += pvr_cmd_length(IPF_ISP_VERTEX_WORD_SIPF);

         pvr_csb_pack ((uint64_t *)cs_ptr, IPF_ISP_VERTEX_WORD_SIPF, word) {
            word.y = bottom;
            word.x = left;
         }
         cs_ptr += pvr_cmd_length(IPF_ISP_VERTEX_WORD_SIPF);

         pvr_csb_pack ((uint64_t *)cs_ptr, IPF_ISP_VERTEX_WORD_SIPF, word) {
            word.y = bottom;
            word.x = right;
         }
         cs_ptr += pvr_cmd_length(IPF_ISP_VERTEX_WORD_SIPF);

         continue;
      }

      /* ISP vertices 0 and 1. */
      pvr_csb_pack (cs_ptr, IPF_ISP_VERTEX_WORD_0, word0) {
         word0.x0 = left;
         word0.y0 = top & 0xFF;
      }
      cs_ptr++;

      pvr_csb_pack (cs_ptr, IPF_ISP_VERTEX_WORD_1, word1) {
         word1.y0 = top >> ROGUE_IPF_ISP_VERTEX_WORD_1_Y0_SHIFT;
      }
      cs_ptr++;

      pvr_csb_pack (cs_ptr, IPF_ISP_VERTEX_WORD_2, word2) {
         word2.x1 = right & 0xFFFF;
         word2.z0 = 0U;
      }
      cs_ptr++;

      pvr_csb_pack (cs_ptr, IPF_ISP_VERTEX_WORD_3, word3) {
         word3.x1 = right >> ROGUE_IPF_ISP_VERTEX_WORD_3_X1_SHIFT;
         word3.y1 = top;
      }
      cs_ptr++;

      pvr_csb_pack (cs_ptr, IPF_ISP_VERTEX_WORD_4, word4) {
         word4.z1 = 0U;
      }
      cs_ptr++;

      /* ISP vertices 2 and 3. */
      pvr_csb_pack (cs_ptr, IPF_ISP_VERTEX_WORD_0, word0) {
         word0.x0 = left;
         word0.y0 = bottom & 0xFF;
      }
      cs_ptr++;

      pvr_csb_pack (cs_ptr, IPF_ISP_VERTEX_WORD_1, word1) {
         word1.y0 = bottom >> ROGUE_IPF_ISP_VERTEX_WORD_1_Y0_SHIFT;
      }
      cs_ptr++;

      pvr_csb_pack (cs_ptr, IPF_ISP_VERTEX_WORD_2, word2) {
         word2.x1 = right & 0xFFFF;
         word2.z0 = 0U;
      }
      cs_ptr++;

      pvr_csb_pack (cs_ptr, IPF_ISP_VERTEX_WORD_3, word3) {
         word3.x1 = right >> ROGUE_IPF_ISP_VERTEX_WORD_3_X1_SHIFT;
         word3.y1 = bottom;
      }
      cs_ptr++;

      pvr_csb_pack (cs_ptr, IPF_ISP_VERTEX_WORD_4, word4) {
         word4.z1 = 0U;
      }
      cs_ptr++;
   }
   *cs_ptr_out = cs_ptr;

   return VK_SUCCESS;
}

static uint32_t
pvr_isp_primitive_block_size(const struct pvr_device_info *dev_info,
                             const struct pvr_transfer_cmd_source *src,
                             uint32_t num_mappings)
{
   uint32_t num_isp_vertices = num_mappings * 4U;
   uint32_t num_tsp_vertices_per_isp_vertex;
   uint32_t isp_vertex_data_size_dw;
   bool color_fill = (src == NULL);
   uint32_t tsp_comp_format_dw;
   uint32_t isp_state_size_dw;
   uint32_t pds_state_size_dw;
   uint32_t idx_data_size_dw;
   uint32_t tsp_data_size;
   uint32_t stream_size;

   if (color_fill) {
      num_tsp_vertices_per_isp_vertex = 0U;
   } else {
      num_tsp_vertices_per_isp_vertex =
         src->surface.mem_layout == PVR_MEMLAYOUT_3DTWIDDLED ? 4U : 2U;
   }

   tsp_data_size = PVR_DW_TO_BYTES(num_isp_vertices * PVR_TRANSFER_NUM_LAYERS *
                                   num_tsp_vertices_per_isp_vertex);

   if (PVR_HAS_FEATURE(dev_info, simple_internal_parameter_format)) {
      /* An XYZ vertex is 16/16/32 bits => 8 bytes. */
      isp_vertex_data_size_dw = num_isp_vertices * 2U;

      /* Round to even for 64 bit boundary. */
      idx_data_size_dw = ALIGN_POT(num_mappings, 2U);
      tsp_comp_format_dw = 0U;
      isp_state_size_dw = 4U;
      pds_state_size_dw = 8U;
   } else {
      tsp_comp_format_dw = color_fill ? 0U : PVR_TRANSFER_NUM_LAYERS;

      if (!color_fill) {
         if (src->surface.mem_layout == PVR_MEMLAYOUT_3DTWIDDLED)
            tsp_comp_format_dw *= 2U;
      }

      /* An XYZ vertex is 24/24/32 bits => 10 bytes with last padded to 4 byte
       * burst align.
       */
      isp_vertex_data_size_dw = DIV_ROUND_UP(num_isp_vertices * 10U, 4U);

      /* 4 triangles fit in 3 dw: t0t0t0t1_t1t1t2t2_t2t3t3t3. */
      idx_data_size_dw = num_mappings + DIV_ROUND_UP(num_mappings, 2U);
      isp_state_size_dw = 5U;
      pds_state_size_dw = 7U;
   }

   stream_size =
      tsp_data_size + PVR_DW_TO_BYTES(idx_data_size_dw + tsp_comp_format_dw +
                                      isp_vertex_data_size_dw +
                                      isp_state_size_dw + pds_state_size_dw);

   return stream_size;
}

static VkResult
pvr_isp_primitive_block(const struct pvr_device_info *dev_info,
                        struct pvr_transfer_ctx *ctx,
                        const struct pvr_transfer_cmd *transfer_cmd,
                        struct pvr_transfer_prep_data *prep_data,
                        const struct pvr_transfer_cmd_source *src,
                        bool custom_filter,
                        struct pvr_rect_mapping *mappings,
                        uint32_t num_mappings,
                        uint32_t mapping_offset,
                        bool read_bgnd,
                        uint32_t *cs_start_offset,
                        uint32_t **cs_ptr_out)
{
   struct pvr_transfer_3d_state *state = &prep_data->state;
   uint32_t num_isp_vertices = num_mappings * 4U;
   uint32_t num_tsp_vertices_per_isp_vert;
   uint32_t tsp_data_size_in_bytes;
   uint32_t tsp_comp_format_in_dw;
   bool color_fill = src == NULL;
   uint32_t stream_size_in_bytes;
   uint32_t *cs_ptr_start;
   VkResult result;

   if (color_fill) {
      num_tsp_vertices_per_isp_vert = 0U;
   } else {
      num_tsp_vertices_per_isp_vert =
         src->surface.mem_layout == PVR_MEMLAYOUT_3DTWIDDLED ? 4U : 2U;
   }

   tsp_data_size_in_bytes =
      PVR_DW_TO_BYTES(num_isp_vertices * PVR_TRANSFER_NUM_LAYERS *
                      num_tsp_vertices_per_isp_vert);

   if (PVR_HAS_FEATURE(dev_info, simple_internal_parameter_format)) {
      tsp_comp_format_in_dw = 0U;
   } else {
      tsp_comp_format_in_dw = color_fill ? 0U : PVR_TRANSFER_NUM_LAYERS;

      if (!color_fill && src->surface.mem_layout == PVR_MEMLAYOUT_3DTWIDDLED)
         tsp_comp_format_in_dw *= 2U;
   }

   stream_size_in_bytes =
      pvr_isp_primitive_block_size(dev_info, src, num_mappings);

   cs_ptr_start = *cs_ptr_out;

   if (PVR_HAS_FEATURE(dev_info, simple_internal_parameter_format)) {
      /* This includes:
       *    Vertex formats.
       *    ISP state words.
       */
      pvr_isp_prim_block_isp_state(dev_info,
                                   tsp_comp_format_in_dw,
                                   tsp_data_size_in_bytes,
                                   num_isp_vertices,
                                   read_bgnd,
                                   cs_ptr_out);

      /* This include:
       *    Index data / point pitch.
       */
      pvr_isp_prim_block_index_block(dev_info, num_mappings, cs_ptr_out);

      result = pvr_isp_prim_block_isp_vertices(dev_info,
                                               state,
                                               mappings,
                                               num_mappings,
                                               mapping_offset,
                                               cs_ptr_out);
      if (result != VK_SUCCESS)
         return result;

      pvr_isp_prim_block_pds_state(dev_info, ctx, state, cs_ptr_out);

      if (!color_fill) {
         /* This includes:
          *    TSP vertex formats.
          */
         pvr_isp_prim_block_tsp_vertex_block(dev_info,
                                             src,
                                             mappings,
                                             custom_filter,
                                             num_mappings,
                                             mapping_offset,
                                             tsp_comp_format_in_dw,
                                             cs_ptr_out);
      }

      *cs_start_offset = 0;
   } else {
      if (!color_fill) {
         /* This includes:
          *    Compressed TSP vertex data & tables.
          *    Primitive id.
          *    TSP compression formats.
          */
         pvr_isp_prim_block_tsp_vertex_block(dev_info,
                                             src,
                                             mappings,
                                             custom_filter,
                                             num_mappings,
                                             mapping_offset,
                                             tsp_comp_format_in_dw,
                                             cs_ptr_out);
      }

      pvr_isp_prim_block_pds_state(dev_info, ctx, state, cs_ptr_out);

      /* Point the CS_PRIM_BASE here. */
      *cs_start_offset = (*cs_ptr_out - cs_ptr_start) * sizeof(cs_ptr_start[0]);

      /* This includes:
       *    ISP state words.
       *    Compression size word.
       *    ISP compression and vertex formats.
       */
      pvr_isp_prim_block_isp_state(dev_info,
                                   tsp_comp_format_in_dw,
                                   tsp_data_size_in_bytes,
                                   num_isp_vertices,
                                   read_bgnd,
                                   cs_ptr_out);

      pvr_isp_prim_block_index_block(dev_info, num_mappings, cs_ptr_out);

      result = pvr_isp_prim_block_isp_vertices(dev_info,
                                               state,
                                               mappings,
                                               num_mappings,
                                               mapping_offset,
                                               cs_ptr_out);
      if (result != VK_SUCCESS)
         return result;
   }

   assert((*cs_ptr_out - cs_ptr_start) * sizeof(cs_ptr_start[0]) ==
          stream_size_in_bytes);

   return VK_SUCCESS;
}

static inline uint32_t
pvr_transfer_prim_blocks_per_alloc(const struct pvr_device_info *dev_info)
{
   uint32_t ret = PVR_DW_TO_BYTES(ROGUE_IPF_CONTROL_STREAM_SIZE_DWORDS);

   if (PVR_HAS_FEATURE(dev_info, simple_internal_parameter_format))
      return ret / sizeof(uint64_t) / 2U;

   return ret / sizeof(uint32_t) / 2U - 1U;
}

static inline uint32_t
pvr_transfer_max_quads_per_pb(const struct pvr_device_info *dev_info)
{
   return PVR_HAS_FEATURE(dev_info, simple_internal_parameter_format) ? 4U
                                                                      : 16U;
}

static inline uint8_t *pvr_isp_ctrl_stream_sipf_write_aligned(uint8_t *stream,
                                                              uint32_t data,
                                                              uint32_t size)
{
   const uint32_t offset = (uintptr_t)stream & 0x3U;
   uint32_t *aligned_stream = (uint32_t *)(stream - offset);
   const uint32_t current_data = *aligned_stream & ((1U << (offset * 8U)) - 1U);

   assert(size > 0 && size <= 4U);

   *aligned_stream = current_data | data << (offset * 8U);

   if (offset + size > 4U) {
      aligned_stream++;
      *aligned_stream = data >> ((4U - offset) * 8);
   }

   return stream + size;
}

/**
 * Writes ISP ctrl stream.
 *
 * We change sampler/texture state when we process a new TQ source. The
 * primitive block contains the shader pointers, but we supply the primitive
 * blocks with shaders from here.
 */
static VkResult pvr_isp_ctrl_stream(const struct pvr_device_info *dev_info,
                                    struct pvr_transfer_ctx *ctx,
                                    struct pvr_transfer_cmd *transfer_cmd,
                                    struct pvr_transfer_prep_data *prep_data)
{
   const uint32_t max_mappings_per_pb = pvr_transfer_max_quads_per_pb(dev_info);
   bool fill_blit = (transfer_cmd->flags & PVR_TRANSFER_CMD_FLAGS_FILL) != 0U;
   uint32_t free_ctrl_stream_words = ROGUE_IPF_CONTROL_STREAM_SIZE_DWORDS;
   struct pvr_transfer_3d_state *const state = &prep_data->state;
   struct pvr_winsys_transfer_regs *const regs = &state->regs;
   struct pvr_transfer_pass *pass = NULL;
   uint32_t flags = transfer_cmd->flags;
   struct pvr_suballoc_bo *pvr_cs_bo;
   pvr_dev_addr_t stream_base_vaddr;
   uint32_t num_prim_blks = 0U;
   uint32_t prim_blk_size = 0U;
   uint32_t region_arrays_size;
   uint32_t num_region_arrays;
   uint32_t total_stream_size;
   bool was_linked = false;
   uint32_t rem_mappings;
   uint32_t num_sources;
   uint32_t *blk_cs_ptr;
   uint32_t *cs_ptr;
   uint32_t source;
   VkResult result;

   if (state->custom_mapping.pass_count > 0U) {
      pass = &state->custom_mapping.passes[state->pass_idx];

      num_sources = pass->source_count;

      for (source = 0; source < num_sources; source++) {
         uint32_t num_mappings = pass->sources[source].mapping_count;

         while (num_mappings > 0U) {
            if (fill_blit) {
               prim_blk_size += pvr_isp_primitive_block_size(
                  dev_info,
                  NULL,
                  MIN2(max_mappings_per_pb, num_mappings));
            }

            if (transfer_cmd->source_count > 0) {
               prim_blk_size += pvr_isp_primitive_block_size(
                  dev_info,
                  &transfer_cmd->sources[source],
                  MIN2(max_mappings_per_pb, num_mappings));
            }

            num_mappings -= MIN2(max_mappings_per_pb, num_mappings);
            num_prim_blks++;
         }
      }
   } else {
      num_sources = fill_blit ? 1U : transfer_cmd->source_count;

      if (fill_blit) {
         num_prim_blks = 1U;
         prim_blk_size +=
            pvr_isp_primitive_block_size(dev_info,
                                         NULL,
                                         MIN2(max_mappings_per_pb, 1U));

         /* Fill blits can also have a source; fallthrough to handle. */
      }

      for (source = 0; source < transfer_cmd->source_count; source++) {
         uint32_t num_mappings = transfer_cmd->sources[source].mapping_count;

         while (num_mappings > 0U) {
            prim_blk_size += pvr_isp_primitive_block_size(
               dev_info,
               &transfer_cmd->sources[source],
               MIN2(max_mappings_per_pb, num_mappings));

            num_mappings -= MIN2(max_mappings_per_pb, num_mappings);
            num_prim_blks++;
         }
      }
   }

   num_region_arrays =
      (num_prim_blks + (pvr_transfer_prim_blocks_per_alloc(dev_info) - 1U)) /
      pvr_transfer_prim_blocks_per_alloc(dev_info);
   region_arrays_size = ROGUE_IPF_CONTROL_STREAM_SIZE_DWORDS *
                        sizeof(uint32_t) * num_region_arrays;
   total_stream_size = region_arrays_size + prim_blk_size;

   /* Allocate space for IPF control stream. */
   result = pvr_arch_cmd_buffer_alloc_mem(transfer_cmd->cmd_buffer,
                                          ctx->device->heaps.transfer_frag_heap,
                                          total_stream_size,
                                          &pvr_cs_bo);
   if (result != VK_SUCCESS)
      return result;

   stream_base_vaddr =
      PVR_DEV_ADDR(pvr_cs_bo->dev_addr.addr -
                   ctx->device->heaps.transfer_frag_heap->base_addr.addr);

   cs_ptr = pvr_bo_suballoc_get_map_addr(pvr_cs_bo);
   blk_cs_ptr = cs_ptr + region_arrays_size / sizeof(uint32_t);

   source = 0;
   while (source < num_sources) {
      if (fill_blit)
         rem_mappings = pass ? pass->sources[source].mapping_count : 1U;
      else
         rem_mappings = transfer_cmd->sources[source].mapping_count;

      if ((transfer_cmd->source_count > 0 || fill_blit) && rem_mappings != 0U) {
         struct pvr_pds_pixel_shader_sa_program unitex_pds_prog = { 0U };
         struct pvr_transfer_cmd_source *src = &transfer_cmd->sources[source];
         struct pvr_rect_mapping fill_mapping;
         uint32_t mapping_offset = 0U;
         bool read_bgnd = false;

         if (fill_blit) {
            uint32_t packed_color[4U] = { 0U };

            if (vk_format_is_compressed(transfer_cmd->dst.vk_format)) {
               return vk_error(transfer_cmd->cmd_buffer,
                               VK_ERROR_FORMAT_NOT_SUPPORTED);
            }

            state->pds_shader_task_offset = 0U;
            state->uni_tex_code_offset = 0U;
            state->tex_state_data_offset = 0U;
            state->common_ptr = 0U;

            result = pvr_pack_clear_color(transfer_cmd->dst.vk_format,
                                          transfer_cmd->clear_color,
                                          packed_color);
            if (result != VK_SUCCESS)
               return result;

            fill_mapping.dst_rect = transfer_cmd->scissor;

            pvr_csb_pack (&regs->usc_clear_register0,
                          CR_USC_CLEAR_REGISTER,
                          reg) {
               reg.val = packed_color[0U];
            }

            pvr_csb_pack (&regs->usc_clear_register1,
                          CR_USC_CLEAR_REGISTER,
                          reg) {
               reg.val = packed_color[1U];
            }

            pvr_csb_pack (&regs->usc_clear_register2,
                          CR_USC_CLEAR_REGISTER,
                          reg) {
               reg.val = packed_color[2U];
            }

            pvr_csb_pack (&regs->usc_clear_register3,
                          CR_USC_CLEAR_REGISTER,
                          reg) {
               reg.val = packed_color[3U];
            }

            state->pds_shader_task_offset =
               transfer_cmd->cmd_buffer->device->nop_program.pds.data_offset;

            unitex_pds_prog.kick_usc = false;
            unitex_pds_prog.clear = false;
         } else {
            const bool down_scale = transfer_cmd->sources[source].resolve_op ==
                                       PVR_RESOLVE_BLEND &&
                                    src->surface.sample_count > 1U &&
                                    transfer_cmd->dst.sample_count <= 1U;
            struct pvr_tq_shader_properties *shader_props =
               &state->shader_props;
            struct pvr_tq_layer_properties *layer = &shader_props->layer_props;
            const struct pvr_tq_frag_sh_reg_layout *sh_reg_layout;
            enum pvr_transfer_pbe_pixel_src pbe_src_format;
            struct pvr_suballoc_bo *pvr_bo;
            uint32_t tex_state_dma_size;
            pvr_dev_addr_t dev_offset;

            /* Reset the shared register bank ptrs each src implies new texture
             * state (Note that we don't change texture state per prim block).
             */
            state->common_ptr = 0U;
            state->usc_const_reg_ptr = 0U;
            /* We don't use state->dynamic_const_reg_ptr here. */

            if (flags & PVR_TRANSFER_CMD_FLAGS_DSMERGE)
               read_bgnd = true;

            result = pvr_pbe_src_format_f2d(flags,
                                            src,
                                            transfer_cmd->dst.vk_format,
                                            down_scale,
                                            state->dont_force_pbe,
                                            &pbe_src_format);
            if (result != VK_SUCCESS)
               return result;

            memset(shader_props, 0U, sizeof(*shader_props));

            layer->pbe_format = pbe_src_format;
            layer->sample =
               (src->surface.mem_layout == PVR_MEMLAYOUT_3DTWIDDLED);
            shader_props->iterated = true;

            shader_props->pick_component =
               pvr_pick_component_needed(&state->custom_mapping);

            result = pvr_msaa_state(dev_info, transfer_cmd, state, source);
            if (result != VK_SUCCESS)
               return result;

            if (state->filter[source] == PVR_FILTER_LINEAR &&
                pvr_requires_usc_linear_filter(src->surface.vk_format)) {
               if (pvr_int_pbe_usc_linear_filter(layer->pbe_format,
                                                 layer->sample,
                                                 layer->msaa,
                                                 shader_props->full_rate)) {
                  layer->linear = true;
               } else {
                  mesa_logw("Transfer: F32 linear filter not supported.");
               }
            }

            result = pvr_transfer_frag_store_get_shader_info(
               transfer_cmd->cmd_buffer->device,
               &ctx->frag_store,
               shader_props,
               &dev_offset,
               &sh_reg_layout);
            if (result != VK_SUCCESS)
               return result;

            assert(dev_offset.addr <= UINT32_MAX);
            prep_data->state.pds_shader_task_offset = (uint32_t)dev_offset.addr;

            result =
               pvr_pds_coeff_task(ctx, transfer_cmd, layer->sample, prep_data);
            if (result != VK_SUCCESS)
               return result;

            unitex_pds_prog.kick_usc = false;
            unitex_pds_prog.clear = false;

            tex_state_dma_size =
               sh_reg_layout->driver_total + sh_reg_layout->compiler_out_total;

            unitex_pds_prog.num_texture_dma_kicks = 1U;
            unitex_pds_prog.num_uniform_dma_kicks = 0U;

            /* Allocate memory for DMA. */
            result =
               pvr_arch_cmd_buffer_alloc_mem(transfer_cmd->cmd_buffer,
                                             ctx->device->heaps.general_heap,
                                             tex_state_dma_size << 2U,
                                             &pvr_bo);
            if (result != VK_SUCCESS)
               return result;

            result = pvr_sampler_state_for_surface(
               dev_info,
               &transfer_cmd->sources[source].surface,
               state->filter[source],
               sh_reg_layout,
               0U,
               layer->linear,
               pvr_bo_suballoc_get_map_addr(pvr_bo));
            if (result != VK_SUCCESS)
               return result;

            result = pvr_image_state_for_surface(
               ctx,
               transfer_cmd,
               &transfer_cmd->sources[source].surface,
               0U,
               source,
               sh_reg_layout,
               state,
               0U,
               pvr_bo_suballoc_get_map_addr(pvr_bo));
            if (result != VK_SUCCESS)
               return result;

            pvr_pds_encode_dma_burst(unitex_pds_prog.texture_dma_control,
                                     unitex_pds_prog.texture_dma_address,
                                     state->common_ptr,
                                     tex_state_dma_size,
                                     pvr_bo->dev_addr.addr,
                                     true,
                                     dev_info);

            state->common_ptr += tex_state_dma_size;

            pvr_write_usc_constants(sh_reg_layout,
                                    pvr_bo_suballoc_get_map_addr(pvr_bo));

            if (pvr_pick_component_needed(&state->custom_mapping)) {
               pvr_dma_texel_unwind(state,
                                    sh_reg_layout,
                                    pvr_bo_suballoc_get_map_addr(pvr_bo));
            }
         }

         result = pvr_pds_unitex(dev_info,
                                 ctx,
                                 transfer_cmd,
                                 &unitex_pds_prog,
                                 prep_data);
         if (result != VK_SUCCESS)
            return result;

         while (rem_mappings > 0U) {
            const uint32_t min_free_ctrl_stream_words =
               PVR_HAS_FEATURE(dev_info, simple_internal_parameter_format) ? 2
                                                                           : 3;
            const uint32_t num_mappings =
               MIN2(max_mappings_per_pb, rem_mappings);
            struct pvr_rect_mapping *mappings = NULL;
            uint32_t stream_start_offset = 0U;
            pvr_dev_addr_t prim_blk_addr;

            if (free_ctrl_stream_words < min_free_ctrl_stream_words) {
               pvr_dev_addr_t next_region_array_vaddr = stream_base_vaddr;

               num_region_arrays++;
               next_region_array_vaddr.addr +=
                  num_region_arrays *
                  PVR_DW_TO_BYTES(ROGUE_IPF_CONTROL_STREAM_SIZE_DWORDS);

               if (PVR_HAS_FEATURE(dev_info,
                                   simple_internal_parameter_format_v2)) {
                  uint32_t link_addr;

                  pvr_csb_pack (&link_addr,
                                IPF_CONTROL_STREAM_LINK_SIPF2,
                                control_stream) {
                     control_stream.cs_ctrl_type =
                        ROGUE_IPF_CS_CTRL_TYPE_SIPF2_LINK;
                     control_stream.cs_link.addr = next_region_array_vaddr.addr;
                  }

                  pvr_isp_ctrl_stream_sipf_write_aligned(
                     (uint8_t *)cs_ptr,
                     link_addr,
                     PVR_DW_TO_BYTES(
                        pvr_cmd_length(IPF_CONTROL_STREAM_LINK_SIPF2)));
               } else {
                  pvr_csb_pack (cs_ptr, IPF_CONTROL_STREAM, control_stream) {
                     control_stream.cs_type = ROGUE_IPF_CS_TYPE_LINK;
                     control_stream.cs_link.addr = next_region_array_vaddr.addr;
                  }
               }

               cs_ptr =
                  (uint32_t *)pvr_bo_suballoc_get_map_addr(pvr_cs_bo) +
                  num_region_arrays * ROGUE_IPF_CONTROL_STREAM_SIZE_DWORDS;
               free_ctrl_stream_words = ROGUE_IPF_CONTROL_STREAM_SIZE_DWORDS;

               was_linked = PVR_HAS_FEATURE(dev_info, ipf_creq_pf);
            }

            if (fill_blit)
               mappings = pass ? pass->sources[source].mappings : &fill_mapping;
            else
               mappings = transfer_cmd->sources[source].mappings;

            prim_blk_addr = stream_base_vaddr;
            prim_blk_addr.addr +=
               (uintptr_t)blk_cs_ptr -
               (uintptr_t)pvr_bo_suballoc_get_map_addr(pvr_cs_bo);

            result = pvr_isp_primitive_block(dev_info,
                                             ctx,
                                             transfer_cmd,
                                             prep_data,
                                             fill_blit ? NULL : src,
                                             state->custom_filter,
                                             mappings,
                                             num_mappings,
                                             mapping_offset,
                                             read_bgnd,
                                             &stream_start_offset,
                                             &blk_cs_ptr);
            if (result != VK_SUCCESS)
               return result;

            prim_blk_addr.addr += stream_start_offset;

            if (PVR_HAS_FEATURE(dev_info,
                                simple_internal_parameter_format_v2)) {
               uint8_t *cs_byte_ptr = (uint8_t *)cs_ptr;
               uint32_t tmp;

               /* This part of the control stream is byte granular. */

               pvr_csb_pack (&tmp, IPF_PRIMITIVE_HEADER_SIPF2, prim_header) {
                  prim_header.cs_prim_base_size = 1;
                  prim_header.cs_mask_num_bytes = 1;
                  prim_header.cs_valid_tile0 = true;
               }
               cs_byte_ptr =
                  pvr_isp_ctrl_stream_sipf_write_aligned(cs_byte_ptr, tmp, 1);

               pvr_csb_pack (&tmp, IPF_PRIMITIVE_BASE_SIPF2, word) {
                  word.cs_prim_base = prim_blk_addr;
               }
               cs_byte_ptr =
                  pvr_isp_ctrl_stream_sipf_write_aligned(cs_byte_ptr, tmp, 4);

               /* IPF_BYTE_BASED_MASK_ONE_BYTE_WORD_0_SIPF2 since
                * IPF_PRIMITIVE_HEADER_SIPF2.cs_mask_num_bytes == 1.
                */
               pvr_csb_pack (&tmp,
                             IPF_BYTE_BASED_MASK_ONE_BYTE_WORD_0_SIPF2,
                             mask) {
                  switch (num_mappings) {
                  case 4:
                     mask.cs_mask_one_byte_tile0_7 = true;
                     mask.cs_mask_one_byte_tile0_6 = true;
                     FALLTHROUGH;
                  case 3:
                     mask.cs_mask_one_byte_tile0_5 = true;
                     mask.cs_mask_one_byte_tile0_4 = true;
                     FALLTHROUGH;
                  case 2:
                     mask.cs_mask_one_byte_tile0_3 = true;
                     mask.cs_mask_one_byte_tile0_2 = true;
                     FALLTHROUGH;
                  case 1:
                     mask.cs_mask_one_byte_tile0_1 = true;
                     mask.cs_mask_one_byte_tile0_0 = true;
                     break;
                  default:
                     /* Unreachable since we clamped the value earlier so
                      * reaching this is an implementation error.
                      */
                     UNREACHABLE("num_mapping exceeded max_mappings_per_pb");
                     break;
                  }
               }
               /* Only 1 byte since there's only 1 valid tile within the single
                * IPF_BYTE_BASED_MASK_ONE_BYTE_WORD_0_SIPF2 mask.
                * ROGUE_IPF_PRIMITIVE_HEADER_SIPF2.cs_valid_tile0 == true.
                */
               cs_byte_ptr =
                  pvr_isp_ctrl_stream_sipf_write_aligned(cs_byte_ptr, tmp, 1);

               cs_ptr = (uint32_t *)cs_byte_ptr;

               free_ctrl_stream_words -= 2;
            } else {
               pvr_csb_pack (cs_ptr, IPF_PRIMITIVE_FORMAT, word) {
                  word.cs_type = ROGUE_IPF_CS_TYPE_PRIM;
                  word.cs_isp_state_read = true;
                  word.cs_isp_state_size = 2U;
                  word.cs_prim_total = 2U * num_mappings - 1U;
                  word.cs_mask_fmt = ROGUE_IPF_CS_MASK_FMT_FULL;
                  word.cs_prim_base_pres = true;
               }
               cs_ptr += pvr_cmd_length(IPF_PRIMITIVE_FORMAT);

               pvr_csb_pack (cs_ptr, IPF_PRIMITIVE_BASE, word) {
                  word.cs_prim_base = prim_blk_addr;
               }
               cs_ptr += pvr_cmd_length(IPF_PRIMITIVE_BASE);

               free_ctrl_stream_words -= 2;
            }

            rem_mappings -= num_mappings;
            mapping_offset += num_mappings;
         }
      }

      source++;

      /* A fill blit may also have sources for normal blits. */
      if (fill_blit && transfer_cmd->source_count > 0) {
         /* Fill blit count for custom mapping equals source blit count. While
          * normal blits use only one fill blit.
          */
         if (state->custom_mapping.pass_count == 0 || source >= num_sources) {
            fill_blit = false;
            source = 0;
         }
      }
   }

   if (PVR_HAS_FEATURE(dev_info, ipf_creq_pf))
      assert((num_region_arrays > 1) == was_linked);

   if (PVR_HAS_FEATURE(dev_info, simple_internal_parameter_format_v2)) {
      uint8_t *cs_byte_ptr = (uint8_t *)cs_ptr;
      uint32_t tmp;

      /* clang-format off */
      pvr_csb_pack (&tmp, IPF_CONTROL_STREAM_TERMINATE_SIPF2, term);
      /* clang-format on */

      cs_byte_ptr = pvr_isp_ctrl_stream_sipf_write_aligned(cs_byte_ptr, tmp, 1);

      cs_ptr = (uint32_t *)cs_byte_ptr;
   } else {
      pvr_csb_pack (cs_ptr, IPF_CONTROL_STREAM, word) {
         word.cs_type = ROGUE_IPF_CS_TYPE_TERM;
      }
      cs_ptr += pvr_cmd_length(IPF_CONTROL_STREAM);
   }

   pvr_csb_pack (&regs->isp_mtile_base, CR_ISP_MTILE_BASE, reg) {
      reg.addr =
         PVR_DEV_ADDR(pvr_cs_bo->dev_addr.addr -
                      ctx->device->heaps.transfer_frag_heap->base_addr.addr);
   }

   pvr_csb_pack (&regs->isp_render, CR_ISP_RENDER, reg) {
      reg.mode_type = ROGUE_CR_ISP_RENDER_MODE_TYPE_FAST_2D;
   }

   if (PVR_HAS_FEATURE(dev_info, simple_internal_parameter_format_v2) &&
       PVR_HAS_FEATURE(dev_info, ipf_creq_pf)) {
      pvr_csb_pack (&regs->isp_rgn, CR_ISP_RGN_SIPF, isp_rgn) {
         /* Bit 0 in CR_ISP_RGN.cs_size_ipf_creq_pf is used to indicate the
          * presence of a link.
          */
         isp_rgn.cs_size_ipf_creq_pf = was_linked;
      }
   } else {
      /* clang-format off */
      pvr_csb_pack(&regs->isp_rgn, CR_ISP_RGN, isp_rgn);
      /* clang-format on */
   }

   return VK_SUCCESS;
}

static void pvr_transfer_set_filter(struct pvr_transfer_cmd *transfer_cmd,
                                    struct pvr_transfer_3d_state *state)
{
   for (uint32_t i = 0; i < transfer_cmd->source_count; i++) {
      VkRect2D *src = &transfer_cmd->sources[i].mappings[0U].src_rect;
      VkRect2D *dst = &transfer_cmd->sources[i].mappings[0U].dst_rect;

      /* If no scaling is applied to the copy region, we can use point
       * filtering.
       */
      if (!state->custom_filter && (src->extent.width == dst->extent.width) &&
          (src->extent.height == dst->extent.height))
         state->filter[i] = PVR_FILTER_POINT;
      else
         state->filter[i] = transfer_cmd->sources[i].filter;
   }
}

/** Generates hw resources to kick a 3D clip blit. */
static VkResult pvr_3d_clip_blit(struct pvr_transfer_ctx *ctx,
                                 struct pvr_transfer_cmd *transfer_cmd,
                                 struct pvr_transfer_prep_data *prep_data,
                                 uint32_t pass_idx,
                                 bool *finished_out)
{
   struct pvr_transfer_3d_state *state = &prep_data->state;
   uint32_t texel_unwind_src = state->custom_mapping.texel_unwind_src;
   struct pvr_transfer_cmd bg_cmd = { 0U };
   uint32_t control_reg;
   VkResult result;

   state->dont_force_pbe = false;
   bg_cmd.scissor = transfer_cmd->scissor;
   bg_cmd.cmd_buffer = transfer_cmd->cmd_buffer;
   bg_cmd.flags = transfer_cmd->flags;
   bg_cmd.flags &=
      ~(PVR_TRANSFER_CMD_FLAGS_FAST2D | PVR_TRANSFER_CMD_FLAGS_FILL |
        PVR_TRANSFER_CMD_FLAGS_DSMERGE | PVR_TRANSFER_CMD_FLAGS_PICKD);

   bg_cmd.source_count = state->custom_mapping.pass_count > 0U ? 0 : 1;
   if (bg_cmd.source_count > 0) {
      struct pvr_transfer_cmd_source *src = &bg_cmd.sources[0];

      src->mappings[0U].src_rect = transfer_cmd->scissor;
      src->mappings[0U].dst_rect = transfer_cmd->scissor;
      src->resolve_op = PVR_RESOLVE_BLEND;
      src->surface = transfer_cmd->dst;
   }

   state->filter[0] = PVR_FILTER_DONTCARE;
   bg_cmd.dst = transfer_cmd->dst;
   state->custom_mapping.texel_unwind_src =
      state->custom_mapping.texel_unwind_dst;

   result =
      pvr_3d_copy_blit_core(ctx, &bg_cmd, prep_data, pass_idx, finished_out);
   if (result != VK_SUCCESS)
      return result;

   /* If the destination has 4 channels and the source has at most 2, we still
    * need all 4 channels from the USC into the PBE.
    */
   state->dont_force_pbe = true;
   state->custom_mapping.texel_unwind_src = texel_unwind_src;

   /* We need the viewport mask, otherwise all pixels would be disabled. */
   pvr_csb_pack (&control_reg, CR_ISP_BGOBJVALS, reg) {
      reg.mask = true;
   }
   state->regs.isp_bgobjvals |= control_reg;

   pvr_transfer_set_filter(transfer_cmd, state);
   result = pvr_isp_ctrl_stream(&ctx->device->pdevice->dev_info,
                                ctx,
                                transfer_cmd,
                                prep_data);
   if (result != VK_SUCCESS)
      return result;

   /* In case of resolve M -> S, the accumulation is read from and written to a
    * single sampled surface. Make sure that we are resolving and we have the
    * right number of tiles.
    */
   if (state->down_scale) {
      uint64_t tmp;

      pvr_csb_pack (&tmp, CR_PBE_WORD0_MRT0, reg) {
         reg.downscale = true;
      }
      state->regs.pbe_wordx_mrty[0U] |= tmp;

      result = pvr_isp_tiles(ctx->device, state);
      if (result != VK_SUCCESS)
         return result;
   }

   return VK_SUCCESS;
}

static bool pvr_texel_unwind(uint32_t bpp,
                             pvr_dev_addr_t dev_addr,
                             bool is_input,
                             uint32_t texel_extend,
                             uint32_t *texel_unwind_out)
{
   uint32_t texel_unwind = 0U;

   for (uint32_t i = 0U; i < 16U; i++) {
      if (pvr_is_surface_aligned(dev_addr, is_input, bpp)) {
         break;
      } else {
         if (i == 15U) {
            return false;
         } else {
            dev_addr.addr -= (bpp / texel_extend) / 8U;
            texel_unwind++;
         }
      }
   }

   *texel_unwind_out = texel_unwind;

   return true;
}

static bool pvr_is_identity_mapping(const struct pvr_rect_mapping *mapping)
{
   return (mapping->src_rect.offset.x == mapping->dst_rect.offset.x &&
           mapping->src_rect.offset.y == mapping->dst_rect.offset.y &&
           mapping->src_rect.extent.width == mapping->dst_rect.extent.width &&
           mapping->src_rect.extent.height == mapping->dst_rect.extent.height);
}

static inline bool pvr_is_pbe_stride_aligned(const uint32_t stride)
{
   if (stride == 1U)
      return true;

   return ((stride & (ROGUE_PBESTATE_REG_WORD0_LINESTRIDE_UNIT_SIZE - 1U)) ==
           0x0U);
}

static struct pvr_transfer_pass *
pvr_create_pass(struct pvr_transfer_custom_mapping *custom_mapping,
                uint32_t dst_offset)
{
   struct pvr_transfer_pass *pass;

   assert(custom_mapping->pass_count < PVR_TRANSFER_MAX_PASSES);

   pass = &custom_mapping->passes[custom_mapping->pass_count];
   pass->clip_rects_count = 0U;
   pass->dst_offset = dst_offset;
   pass->source_count = 0U;

   custom_mapping->pass_count++;

   return pass;
}

/* Acquire pass with given offset. If one doesn't exist, create new. */
static struct pvr_transfer_pass *
pvr_acquire_pass(struct pvr_transfer_custom_mapping *custom_mapping,
                 uint32_t dst_offset)
{
   for (uint32_t i = 0U; i < custom_mapping->pass_count; i++) {
      if (custom_mapping->passes[i].dst_offset == dst_offset)
         return &custom_mapping->passes[i];
   }

   return pvr_create_pass(custom_mapping, dst_offset);
}

static struct pvr_transfer_wa_source *
pvr_create_source(struct pvr_transfer_pass *pass,
                  uint32_t src_offset,
                  bool extend_height)
{
   struct pvr_transfer_wa_source *src;

   assert(pass->source_count < ARRAY_SIZE(pass->sources));

   src = &pass->sources[pass->source_count];
   src->mapping_count = 0U;
   src->extend_height = extend_height;

   pass->source_count++;

   return src;
}

/* Acquire source with given offset. If one doesn't exist, create new. */
static struct pvr_transfer_wa_source *
pvr_acquire_source(struct pvr_transfer_pass *pass,
                   uint32_t src_offset,
                   bool extend_height)
{
   for (uint32_t i = 0U; i < pass->source_count; i++) {
      if (pass->sources[i].src_offset == src_offset &&
          pass->sources[i].extend_height == extend_height)
         return &pass->sources[i];
   }

   return pvr_create_source(pass, src_offset, extend_height);
}

static void pvr_remove_source(struct pvr_transfer_pass *pass, uint32_t idx)
{
   assert(idx < pass->source_count);

   for (uint32_t i = idx; i < (pass->source_count - 1U); i++)
      pass->sources[i] = pass->sources[i + 1U];

   pass->source_count--;
}

static void pvr_remove_mapping(struct pvr_transfer_wa_source *src, uint32_t idx)
{
   assert(idx < src->mapping_count);

   for (uint32_t i = idx; i < (src->mapping_count - 1U); i++)
      src->mappings[i] = src->mappings[i + 1U];

   src->mapping_count--;
}

static struct pvr_rect_mapping *
pvr_create_mapping(struct pvr_transfer_wa_source *src)
{
   assert(src->mapping_count < ARRAY_SIZE(src->mappings));

   return &src->mappings[src->mapping_count++];
}

/**
 * If PBE can't write to surfaces with odd stride, the stride of
 * destination surface is doubled to make it even. Height of the surface is
 * halved. The source surface is not resized. Each half of the modified
 * destination surface samples every second row from the source surface. This
 * only works with nearest filtering.
 */
static bool pvr_double_stride(struct pvr_transfer_pass *pass, uint32_t stride)
{
   struct pvr_rect_mapping *mappings = pass->sources[0].mappings;
   uint32_t new_mapping = 0;

   if (stride == 1U)
      return false;

   if (mappings[0U].dst_rect.extent.height == 1U &&
       pass->sources[0].mapping_count == 1U) {
      /* Only one mapping required if height is 1. */
      if ((mappings[0U].dst_rect.offset.y & 1U) != 0U) {
         mappings[0U].dst_rect.offset.x += (int32_t)stride;
         mappings[0U].dst_rect.offset.y /= 2U;
         mappings[0U].dst_rect.extent.height =
            (mappings[0U].dst_rect.extent.height + 1U) / 2U;
      } else {
         mappings[0U].dst_rect.extent.height =
            (mappings[0U].dst_rect.offset.y +
             mappings[0U].dst_rect.extent.height + 1U) /
               2U -
            mappings[0U].dst_rect.offset.y;
         mappings[0U].dst_rect.offset.y /= 2U;
      }

      return true;
   }

   for (uint32_t i = 0; i < pass->sources[0].mapping_count; i++) {
      struct pvr_rect_mapping *mapping_a = &mappings[i];
      struct pvr_rect_mapping *mapping_b =
         &mappings[pass->sources[0].mapping_count + new_mapping];

      int32_t a_src_rect_y0 = mapping_a->src_rect.offset.y;
      int32_t a_src_rect_y1 = a_src_rect_y0 + mapping_a->src_rect.extent.height;
      int32_t a_dst_rect_y0 = mapping_a->dst_rect.offset.y;
      int32_t a_dst_rect_y1 = a_dst_rect_y0 + mapping_a->dst_rect.extent.height;

      int32_t b_src_rect_y0 = a_src_rect_y0;
      int32_t b_src_rect_y1 = a_src_rect_y1;
      int32_t b_dst_rect_y0 = a_dst_rect_y0;
      int32_t b_dst_rect_y1 = a_dst_rect_y1;

      const bool dst_starts_odd_row = !!(a_dst_rect_y0 & 1);
      const bool dst_ends_odd_row = !!(a_dst_rect_y1 & 1);
      const bool src_starts_odd_row = !!(a_src_rect_y0 & 1);
      const bool src_ends_odd_row = !!(a_src_rect_y1 & 1);

      assert(pass->sources[0].mapping_count + new_mapping <
             ARRAY_SIZE(pass->sources[0].mappings));
      *mapping_b = *mapping_a;

      a_src_rect_y0 = ALIGN_POT(a_src_rect_y0, 2);
      if (dst_starts_odd_row && !src_starts_odd_row)
         a_src_rect_y0++;
      else if (!dst_starts_odd_row && src_starts_odd_row)
         a_src_rect_y0--;

      a_src_rect_y1 = ALIGN_POT(a_src_rect_y1, 2);
      if (dst_ends_odd_row && !src_ends_odd_row)
         a_src_rect_y1++;
      else if (!dst_ends_odd_row && src_ends_odd_row)
         a_src_rect_y1--;

      b_src_rect_y0 = ALIGN_POT(b_src_rect_y0, 2);
      if (dst_starts_odd_row && src_starts_odd_row)
         b_src_rect_y0--;
      else if (!dst_starts_odd_row && !src_starts_odd_row)
         b_src_rect_y0++;

      b_src_rect_y1 = ALIGN_POT(b_src_rect_y1, 2);
      if (dst_ends_odd_row && src_ends_odd_row)
         b_src_rect_y1--;
      else if (!dst_ends_odd_row && !src_ends_odd_row)
         b_src_rect_y1++;

      /* Destination rectangles. */
      a_dst_rect_y0 /= 2;
      if (dst_starts_odd_row)
         a_dst_rect_y0++;

      a_dst_rect_y1 = (a_dst_rect_y1 + 1) / 2;

      mapping_b->dst_rect.offset.x += stride;
      b_dst_rect_y0 /= 2;
      b_dst_rect_y1 /= 2;

      mapping_a->src_rect.offset.y = a_src_rect_y0;
      mapping_a->src_rect.extent.height = a_src_rect_y1 - a_src_rect_y0;

      mapping_a->dst_rect.offset.y = a_dst_rect_y0;
      mapping_a->dst_rect.extent.height = a_dst_rect_y1 - a_dst_rect_y0;

      mapping_b->src_rect.offset.y = b_src_rect_y0;
      mapping_b->src_rect.extent.height = b_src_rect_y1 - b_src_rect_y0;

      mapping_b->dst_rect.offset.y = b_dst_rect_y0;
      mapping_b->dst_rect.extent.height = b_dst_rect_y1 - b_dst_rect_y0;

      if (!mapping_a->src_rect.extent.width ||
          !mapping_a->src_rect.extent.height) {
         *mapping_a = *mapping_b;
      } else if (mapping_b->src_rect.extent.width &&
                 mapping_b->src_rect.extent.height) {
         new_mapping++;
      }
   }

   pass->sources[0].mapping_count++;

   return true;
}

static void pvr_split_rect(uint32_t stride,
                           uint32_t height,
                           uint32_t texel_unwind,
                           VkRect2D *rect_a,
                           VkRect2D *rect_b)
{
   rect_a->offset.x = 0;
   rect_a->extent.width = stride - texel_unwind;
   rect_a->offset.y = 0;
   rect_a->extent.height = height;

   rect_b->offset.x = (int32_t)stride - texel_unwind;
   rect_b->extent.width = texel_unwind;
   rect_b->offset.y = 0;
   rect_b->extent.height = height;
}

static bool pvr_rect_width_covered_by(const VkRect2D *rect_a,
                                      const VkRect2D *rect_b)
{
   return (rect_b->offset.x <= rect_a->offset.x &&
           (rect_b->offset.x + rect_b->extent.width) >=
              (rect_a->offset.x + rect_a->extent.width));
}

static void pvr_unwind_rects(uint32_t width,
                             uint32_t height,
                             uint32_t texel_unwind,
                             bool input,
                             struct pvr_transfer_pass *pass)
{
   struct pvr_transfer_wa_source *const source = &pass->sources[0];
   struct pvr_rect_mapping *const mappings = source->mappings;
   const uint32_t num_mappings = source->mapping_count;
   VkRect2D rect_a, rect_b;

   if (texel_unwind == 0)
      return;

   pvr_split_rect(width, height, texel_unwind, &rect_a, &rect_b);

   for (uint32_t i = 0; i < num_mappings; i++) {
      VkRect2D *const old_rect = input ? &mappings[i].src_rect
                                       : &mappings[i].dst_rect;

      if (height == 1) {
         old_rect->offset.x += texel_unwind;
      } else if (width == 1) {
         old_rect->offset.y += texel_unwind;
      } else if (pvr_rect_width_covered_by(old_rect, &rect_a)) {
         old_rect->offset.x += texel_unwind;
      } else if (pvr_rect_width_covered_by(old_rect, &rect_b)) {
         old_rect->offset.x = texel_unwind - width + old_rect->offset.x;
         old_rect->offset.y++;
      } else {
         /* Mapping requires split. */
         const uint32_t new_mapping = source->mapping_count++;

         VkRect2D *const new_rect = input ? &mappings[new_mapping].src_rect
                                          : &mappings[new_mapping].dst_rect;

         VkRect2D *const new_rect_opp = input ? &mappings[new_mapping].dst_rect
                                              : &mappings[new_mapping].src_rect;
         VkRect2D *const old_rect_opp = input ? &mappings[i].dst_rect
                                              : &mappings[i].src_rect;

         const uint32_t split_point = width - texel_unwind;
         const uint32_t split_width =
            old_rect->offset.x + old_rect->extent.width - split_point;

         assert(new_mapping < ARRAY_SIZE(source->mappings));
         mappings[new_mapping] = mappings[i];

         old_rect_opp->extent.width -= split_width;
         new_rect_opp->extent.width = split_width;
         new_rect_opp->offset.x =
            old_rect_opp->offset.x + old_rect_opp->extent.width;

         old_rect->offset.x += texel_unwind;
         old_rect->extent.width = width - old_rect->offset.x;

         new_rect->offset.x = 0;
         new_rect->offset.y++;
         new_rect->extent.width = split_width;
      }
   }
}

/**
 * Assign clip rects to rectangle mappings. TDM can only do two PBE clip
 * rects per screen.
 */
static void
pvr_map_clip_rects(struct pvr_transfer_custom_mapping *custom_mapping)
{
   for (uint32_t i = 0U; i < custom_mapping->pass_count; i++) {
      struct pvr_transfer_pass *pass = &custom_mapping->passes[i];

      pass->clip_rects_count = 0U;

      for (uint32_t s = 0U; s < pass->source_count; s++) {
         struct pvr_transfer_wa_source *src = &pass->sources[s];

         for (uint32_t j = 0U; j < src->mapping_count; j++) {
            struct pvr_rect_mapping *mappings = src->mappings;
            VkRect2D *clip_rects = pass->clip_rects;
            bool merged = false;

            /* Try merge adjacent clip rects. */
            for (uint32_t k = 0U; k < pass->clip_rects_count; k++) {
               if (clip_rects[k].offset.y == mappings[j].dst_rect.offset.y &&
                   clip_rects[k].extent.height ==
                      mappings[j].dst_rect.extent.height &&
                   clip_rects[k].offset.x + clip_rects[k].extent.width ==
                      mappings[j].dst_rect.offset.x) {
                  clip_rects[k].extent.width +=
                     mappings[j].dst_rect.extent.width;
                  merged = true;
                  break;
               }

               if (clip_rects[k].offset.y == mappings[j].dst_rect.offset.y &&
                   clip_rects[k].extent.height ==
                      mappings[j].dst_rect.extent.height &&
                   clip_rects[k].offset.x ==
                      mappings[j].dst_rect.offset.x +
                         mappings[j].dst_rect.extent.width) {
                  clip_rects[k].offset.x = mappings[j].dst_rect.offset.x;
                  clip_rects[k].extent.width +=
                     mappings[j].dst_rect.extent.width;
                  merged = true;
                  break;
               }

               if (clip_rects[k].offset.x == mappings[j].dst_rect.offset.x &&
                   clip_rects[k].extent.width ==
                      mappings[j].dst_rect.extent.width &&
                   clip_rects[k].offset.y + clip_rects[k].extent.height ==
                      mappings[j].dst_rect.offset.y) {
                  clip_rects[k].extent.height +=
                     mappings[j].dst_rect.extent.height;
                  merged = true;
                  break;
               }

               if (clip_rects[k].offset.x == mappings[j].dst_rect.offset.x &&
                   clip_rects[k].extent.width ==
                      mappings[j].dst_rect.extent.width &&
                   clip_rects[k].offset.y ==
                      mappings[j].dst_rect.offset.y +
                         mappings[j].dst_rect.extent.height) {
                  clip_rects[k].extent.height +=
                     mappings[j].dst_rect.extent.height;
                  clip_rects[k].offset.y = mappings[j].dst_rect.offset.y;
                  merged = true;
                  break;
               }
            }

            if (merged)
               continue;

            /* Create new pass if needed, TDM can only have 2 clip rects. */
            if (pass->clip_rects_count >= custom_mapping->max_clip_rects) {
               struct pvr_transfer_pass *new_pass =
                  pvr_create_pass(custom_mapping, pass->dst_offset);
               struct pvr_transfer_wa_source *new_source =
                  pvr_create_source(new_pass,
                                    src->src_offset,
                                    src->extend_height);
               struct pvr_rect_mapping *new_mapping =
                  pvr_create_mapping(new_source);

               new_pass->clip_rects_count = 1U;
               *new_mapping = src->mappings[j];

               pvr_remove_mapping(src, j);

               if (src->mapping_count == 0) {
                  pvr_remove_source(pass, s);
                  s--;
               } else {
                  /* Redo - mapping was replaced. */
                  j--;
               }
            } else {
               pass->clip_rects[pass->clip_rects_count] =
                  src->mappings[j].dst_rect;

               pass->clip_rects_count++;

               assert(pass->clip_rects_count <= ARRAY_SIZE(pass->clip_rects));
            }
         }
      }
   }
}

static bool pvr_extend_height(const VkRect2D *rect,
                              const uint32_t height,
                              const uint32_t unwind_src)
{
   if (rect->offset.x >= (int32_t)unwind_src)
      return false;

   return (rect->offset.y > (int32_t)height) ||
          ((rect->offset.y + rect->extent.height) > (int32_t)height);
}

static void
pvr_generate_custom_mapping(uint32_t src_stride,
                            uint32_t src_width,
                            uint32_t src_height,
                            uint32_t dst_stride,
                            uint32_t dst_width,
                            uint32_t dst_height,
                            enum pvr_memlayout dst_mem_layout,
                            struct pvr_transfer_custom_mapping *custom_mapping)
{
   src_stride *= custom_mapping->texel_extend_src;
   src_width *= custom_mapping->texel_extend_src;
   dst_stride *= custom_mapping->texel_extend_dst;
   dst_width *= custom_mapping->texel_extend_dst;

   if (custom_mapping->texel_unwind_src > 0U) {
      pvr_unwind_rects(src_stride,
                       src_height,
                       custom_mapping->texel_unwind_src,
                       true,
                       &custom_mapping->passes[0U]);
   }

   if (custom_mapping->double_stride) {
      custom_mapping->double_stride =
         pvr_double_stride(&custom_mapping->passes[0U], dst_stride);

      dst_stride *= 2U;
   }

   pvr_unwind_rects(dst_stride,
                    dst_height,
                    custom_mapping->texel_unwind_dst,
                    false,
                    &custom_mapping->passes[0U]);

   pvr_map_clip_rects(custom_mapping);

   /* If the last row of the source mapping is sampled, height of the surface
    * can only be increased if the new area contains a valid region. Some blits
    * are split to two sources.
    */
   if (custom_mapping->texel_unwind_src > 0U) {
      for (uint32_t i = 0; i < custom_mapping->pass_count; i++) {
         struct pvr_transfer_pass *pass = &custom_mapping->passes[i];

         for (uint32_t j = 0; j < pass->source_count; j++) {
            struct pvr_transfer_wa_source *src = &pass->sources[j];

            for (uint32_t k = 0; k < src->mapping_count; k++) {
               VkRect2D *src_rect = &src->mappings[k].src_rect;
               bool extend_height =
                  pvr_extend_height(src_rect,
                                    src_height,
                                    custom_mapping->texel_unwind_src);

               if (src->mapping_count == 1) {
                  src->extend_height = extend_height;
               } else if (!src->extend_height && extend_height) {
                  struct pvr_transfer_wa_source *new_src =
                     pvr_acquire_source(pass, src->src_offset, extend_height);

                  new_src->mappings[new_src->mapping_count] = src->mappings[k];
                  new_src->src_offset = src->src_offset;

                  for (uint32_t l = k + 1; l < src->mapping_count; l++)
                     src->mappings[l - 1] = src->mappings[l];

                  new_src->mapping_count++;
                  src->mapping_count--;
                  k--;
               }
            }
         }
      }
   }
}

static bool
pvr_get_custom_mapping(const struct pvr_device_info *dev_info,
                       const struct pvr_transfer_cmd *transfer_cmd,
                       uint32_t max_clip_rects,
                       struct pvr_transfer_custom_mapping *custom_mapping)
{
   const uint32_t dst_bpp =
      vk_format_get_blocksizebits(transfer_cmd->dst.vk_format);
   const struct pvr_transfer_cmd_source *src = NULL;
   struct pvr_transfer_pass *pass;
   bool ret;

   custom_mapping->max_clip_rects = max_clip_rects;
   custom_mapping->texel_unwind_src = 0U;
   custom_mapping->texel_unwind_dst = 0U;
   custom_mapping->texel_extend_src = 1U;
   custom_mapping->texel_extend_dst = 1U;
   custom_mapping->pass_count = 0U;

   if (transfer_cmd->source_count > 1)
      return false;

   custom_mapping->max_clip_size = PVR_MAX_CLIP_SIZE(dev_info);

   ret = pvr_texel_unwind(dst_bpp,
                          transfer_cmd->dst.dev_addr,
                          false,
                          1U,
                          &custom_mapping->texel_unwind_dst);
   if (!ret) {
      custom_mapping->texel_extend_dst = dst_bpp / 8U;
      if (transfer_cmd->source_count > 0) {
         if (transfer_cmd->sources[0].surface.mem_layout ==
             PVR_MEMLAYOUT_LINEAR) {
            custom_mapping->texel_extend_src = custom_mapping->texel_extend_dst;
         } else if (transfer_cmd->sources[0].surface.mem_layout ==
                       PVR_MEMLAYOUT_TWIDDLED &&
                    transfer_cmd->sources[0].surface.height == 1U) {
            custom_mapping->texel_extend_src = custom_mapping->texel_extend_dst;
         }
      }

      ret = pvr_texel_unwind(dst_bpp,
                             transfer_cmd->dst.dev_addr,
                             false,
                             custom_mapping->texel_extend_dst,
                             &custom_mapping->texel_unwind_dst);
      if (!ret)
         return false;
   }

   if (transfer_cmd->source_count > 0) {
      src = &transfer_cmd->sources[0];
      const uint32_t src_bpp =
         vk_format_get_blocksizebits(src->surface.vk_format);

      ret = pvr_is_surface_aligned(src->surface.dev_addr, true, src_bpp);

      if (!ret && (src->surface.mem_layout == PVR_MEMLAYOUT_LINEAR ||
                   src->surface.height == 1U)) {
         ret = pvr_texel_unwind(src_bpp,
                                src->surface.dev_addr,
                                true,
                                custom_mapping->texel_extend_src,
                                &custom_mapping->texel_unwind_src);
      }

      if (!ret) {
         custom_mapping->texel_extend_src = dst_bpp / 8U;
         custom_mapping->texel_extend_dst = custom_mapping->texel_extend_src;

         ret = pvr_texel_unwind(src_bpp,
                                src->surface.dev_addr,
                                true,
                                custom_mapping->texel_extend_src,
                                &custom_mapping->texel_unwind_src);
      }

      if (!ret)
         return false;
   }

   VkRect2D rect = transfer_cmd->scissor;
   assert(
      (rect.offset.x + rect.extent.width) <= custom_mapping->max_clip_size &&
      (rect.offset.y + rect.extent.height) <= custom_mapping->max_clip_size);

   /* Texel extend only works with strided memory layout, because pixel width is
    * changed. Texel unwind only works with strided memory layout. 1D blits are
    * allowed.
    */
   if (src && src->surface.height > 1U &&
       (custom_mapping->texel_extend_src > 1U ||
        custom_mapping->texel_unwind_src > 0U) &&
       src->surface.mem_layout != PVR_MEMLAYOUT_LINEAR) {
      return false;
   }

   /* Texel extend only works with strided memory layout, because pixel width is
    * changed. Texel unwind only works with strided memory layout. 1D blits are
    * allowed.
    */
   if ((custom_mapping->texel_extend_dst > 1U ||
        custom_mapping->texel_unwind_dst > 0U) &&
       transfer_cmd->dst.mem_layout != PVR_MEMLAYOUT_LINEAR &&
       transfer_cmd->dst.height > 1U) {
      return false;
   }

   if (transfer_cmd->dst.mem_layout == PVR_MEMLAYOUT_LINEAR) {
      custom_mapping->double_stride = !pvr_is_pbe_stride_aligned(
         transfer_cmd->dst.stride * custom_mapping->texel_extend_dst);
   }

   if (custom_mapping->texel_unwind_src > 0U ||
       custom_mapping->texel_unwind_dst > 0U || custom_mapping->double_stride) {
      struct pvr_transfer_wa_source *wa_src;
      struct pvr_rect_mapping *mapping;

      pass = pvr_acquire_pass(custom_mapping, 0U);
      wa_src = pvr_create_source(pass, 0U, false);
      mapping = pvr_create_mapping(wa_src);

      if (transfer_cmd->source_count > 0) {
         *mapping = src->mappings[0U];
      } else {
         mapping->src_rect = transfer_cmd->scissor;
         mapping->dst_rect = transfer_cmd->scissor;
      }
   } else {
      return false;
   }

   if (custom_mapping->texel_extend_src > 1U ||
       custom_mapping->texel_extend_dst > 1U) {
      pass->sources[0].mappings[0U].src_rect.offset.x *=
         (int32_t)custom_mapping->texel_extend_dst;
      pass->sources[0].mappings[0U].src_rect.extent.width *=
         (int32_t)custom_mapping->texel_extend_dst;
      pass->sources[0].mappings[0U].dst_rect.offset.x *=
         (int32_t)custom_mapping->texel_extend_dst;
      pass->sources[0].mappings[0U].dst_rect.extent.width *=
         (int32_t)custom_mapping->texel_extend_dst;
   }

   if (transfer_cmd->source_count > 0) {
      pvr_generate_custom_mapping(transfer_cmd->sources[0].surface.stride,
                                  transfer_cmd->sources[0].surface.width,
                                  transfer_cmd->sources[0].surface.height,
                                  transfer_cmd->dst.stride,
                                  transfer_cmd->dst.width,
                                  transfer_cmd->dst.height,
                                  transfer_cmd->dst.mem_layout,
                                  custom_mapping);
   } else {
      pvr_generate_custom_mapping(0U,
                                  0U,
                                  0U,
                                  transfer_cmd->dst.stride,
                                  transfer_cmd->dst.width,
                                  transfer_cmd->dst.height,
                                  transfer_cmd->dst.mem_layout,
                                  custom_mapping);
   }

   return true;
}

static void pvr_pbe_extend_rect(uint32_t texel_extend, VkRect2D *rect)
{
   rect->offset.x *= texel_extend;
   rect->extent.width *= texel_extend;
}

static void pvr_pbe_rect_intersect(VkRect2D *rect_a, VkRect2D *rect_b)
{
   rect_a->extent.width = MIN2(rect_a->offset.x + rect_a->extent.width,
                               rect_b->offset.x + rect_b->extent.width) -
                          MAX2(rect_a->offset.x, rect_b->offset.x);
   rect_a->offset.x = MAX2(rect_a->offset.x, rect_b->offset.x);
   rect_a->extent.height = MIN2(rect_a->offset.y + rect_a->extent.height,
                                rect_b->offset.y + rect_b->extent.height) -
                           MAX2(rect_a->offset.y, rect_b->offset.y);
   rect_a->offset.y = MAX2(rect_a->offset.y, rect_b->offset.y);
}

static VkFormat pvr_texel_extend_src_format(VkFormat vk_format)
{
   uint32_t bpp = vk_format_get_blocksizebits(vk_format);
   VkFormat ext_format;

   switch (bpp) {
   case 16:
      ext_format = VK_FORMAT_R8G8_UINT;
      break;
   case 32:
      ext_format = VK_FORMAT_R8G8B8A8_UINT;
      break;
   case 48:
      ext_format = VK_FORMAT_R16G16B16_UINT;
      break;
   default:
      ext_format = VK_FORMAT_R8_UINT;
      break;
   }

   return ext_format;
}

static void
pvr_modify_command(struct pvr_transfer_custom_mapping *custom_mapping,
                   uint32_t pass_idx,
                   struct pvr_transfer_cmd *transfer_cmd)
{
   struct pvr_transfer_pass *pass = &custom_mapping->passes[pass_idx];
   uint32_t bpp;

   if (custom_mapping->texel_extend_src > 1U) {
      struct pvr_rect_mapping *mapping = &transfer_cmd->sources[0].mappings[0];

      pvr_pbe_extend_rect(custom_mapping->texel_extend_src, &mapping->dst_rect);
      pvr_pbe_extend_rect(custom_mapping->texel_extend_src, &mapping->src_rect);

      transfer_cmd->dst.vk_format = VK_FORMAT_R8_UINT;
      transfer_cmd->dst.width *= custom_mapping->texel_extend_src;
      transfer_cmd->dst.stride *= custom_mapping->texel_extend_src;
      transfer_cmd->sources[0].surface.vk_format = VK_FORMAT_R8_UINT;
      transfer_cmd->sources[0].surface.width *=
         custom_mapping->texel_extend_src;
      transfer_cmd->sources[0].surface.stride *=
         custom_mapping->texel_extend_src;
   } else if (custom_mapping->texel_extend_dst > 1U) {
      VkRect2D max_clip = {
         .offset = { 0, 0 },
         .extent = { custom_mapping->max_clip_size,
                     custom_mapping->max_clip_size },
      };

      pvr_pbe_extend_rect(custom_mapping->texel_extend_dst,
                          &transfer_cmd->scissor);

      pvr_pbe_rect_intersect(&transfer_cmd->scissor, &max_clip);

      if (transfer_cmd->source_count > 0) {
         transfer_cmd->sources[0].surface.width *=
            custom_mapping->texel_extend_dst;
         transfer_cmd->sources[0].surface.stride *=
            custom_mapping->texel_extend_dst;

         transfer_cmd->sources[0].surface.vk_format =
            pvr_texel_extend_src_format(
               transfer_cmd->sources[0].surface.vk_format);
      }

      transfer_cmd->dst.vk_format = VK_FORMAT_R8_UINT;
      transfer_cmd->dst.width *= custom_mapping->texel_extend_dst;
      transfer_cmd->dst.stride *= custom_mapping->texel_extend_dst;
   }

   if (custom_mapping->double_stride) {
      transfer_cmd->dst.width *= 2U;
      transfer_cmd->dst.stride *= 2U;
   }

   if (custom_mapping->texel_unwind_src > 0U) {
      if (transfer_cmd->sources[0].surface.height == 1U) {
         transfer_cmd->sources[0].surface.width +=
            custom_mapping->texel_unwind_src;
         transfer_cmd->sources[0].surface.stride +=
            custom_mapping->texel_unwind_src;
      } else if (transfer_cmd->sources[0].surface.stride == 1U) {
         transfer_cmd->sources[0].surface.height +=
            custom_mapping->texel_unwind_src;
      } else {
         /* Increase source width by texel unwind. If texel unwind is less than
          * the distance between width and stride. The blit can be done with one
          * rectangle mapping, but the width of the surface needs be to
          * increased in case we sample from the area between width and stride.
          */
         transfer_cmd->sources[0].surface.width =
            MIN2(transfer_cmd->sources[0].surface.width +
                    custom_mapping->texel_unwind_src,
                 transfer_cmd->sources[0].surface.stride);
      }
   }

   for (uint32_t i = 0U; i < pass->source_count; i++) {
      struct pvr_transfer_wa_source *src = &pass->sources[i];

      if (i > 0)
         transfer_cmd->sources[i] = transfer_cmd->sources[0];

      transfer_cmd->sources[i].mapping_count = src->mapping_count;
      for (uint32_t j = 0U; j < transfer_cmd->sources[i].mapping_count; j++)
         transfer_cmd->sources[i].mappings[j] = src->mappings[j];

      if (src->extend_height)
         transfer_cmd->sources[i].surface.height += 1U;

      transfer_cmd->sources[i].surface.width =
         MIN2(PVR_MAX_WIDTH, transfer_cmd->sources[i].surface.width);
      transfer_cmd->sources[i].surface.height =
         MIN2(PVR_MAX_WIDTH, transfer_cmd->sources[i].surface.height);
      transfer_cmd->sources[i].surface.stride =
         MIN2(PVR_MAX_WIDTH, transfer_cmd->sources[i].surface.stride);
   }

   if (transfer_cmd->dst.height == 1U) {
      transfer_cmd->dst.width =
         transfer_cmd->dst.stride + custom_mapping->texel_unwind_dst;
      transfer_cmd->dst.mem_layout = PVR_MEMLAYOUT_TWIDDLED;
   }

   if (transfer_cmd->dst.mem_layout == PVR_MEMLAYOUT_TWIDDLED) {
      transfer_cmd->dst.width =
         MIN2((uint32_t)custom_mapping->max_clip_size, transfer_cmd->dst.width);
      transfer_cmd->dst.height = MIN2((uint32_t)custom_mapping->max_clip_size,
                                      transfer_cmd->dst.height);
   } else {
      transfer_cmd->dst.width = MIN2(PVR_MAX_WIDTH, transfer_cmd->dst.width);
   }

   if (transfer_cmd->source_count > 0) {
      for (uint32_t i = 0; i < pass->source_count; i++) {
         struct pvr_transfer_cmd_source *src = &transfer_cmd->sources[i];

         bpp = vk_format_get_blocksizebits(src->surface.vk_format);

         src->surface.dev_addr.addr -=
            custom_mapping->texel_unwind_src * bpp / 8U;
         src->surface.dev_addr.addr += MAX2(src->surface.sample_count, 1U) *
                                       pass->sources[i].src_offset * bpp / 8U;
      }
   }

   bpp = vk_format_get_blocksizebits(transfer_cmd->dst.vk_format);
   transfer_cmd->dst.dev_addr.addr -=
      custom_mapping->texel_unwind_dst * bpp / 8U;
   transfer_cmd->dst.dev_addr.addr +=
      MAX2(transfer_cmd->dst.sample_count, 1U) * pass->dst_offset * bpp / 8U;

   if (transfer_cmd->source_count > 0)
      transfer_cmd->source_count = pass->source_count;
}

/* Route a copy_blit (FastScale HW) to a clip_blit (Fast2D HW).
 * Destination rectangle can be specified in dst_rect, or NULL to use existing.
 */
static VkResult pvr_reroute_to_clip(struct pvr_transfer_ctx *ctx,
                                    const struct pvr_transfer_cmd *transfer_cmd,
                                    const struct VkRect2D *dst_rect,
                                    struct pvr_transfer_prep_data *prep_data,
                                    uint32_t pass_idx,
                                    bool *finished_out)
{
   struct pvr_transfer_cmd clip_transfer_cmd;

   clip_transfer_cmd = *transfer_cmd;
   clip_transfer_cmd.flags |= PVR_TRANSFER_CMD_FLAGS_FAST2D;

   if (transfer_cmd->source_count <= 1U) {
      if (dst_rect)
         clip_transfer_cmd.scissor = *dst_rect;

      return pvr_3d_clip_blit(ctx,
                              &clip_transfer_cmd,
                              prep_data,
                              pass_idx,
                              finished_out);
   }

   return vk_error(ctx->device, VK_ERROR_FORMAT_NOT_SUPPORTED);
}

static VkResult pvr_3d_copy_blit(struct pvr_transfer_ctx *ctx,
                                 struct pvr_transfer_cmd *transfer_cmd,
                                 struct pvr_transfer_prep_data *prep_data,
                                 uint32_t pass_idx,
                                 bool *finished_out)
{
   const struct pvr_device_info *const dev_info =
      &ctx->device->pdevice->dev_info;

   struct pvr_transfer_3d_state *state = &prep_data->state;
   struct pvr_transfer_cmd *active_cmd = transfer_cmd;
   struct pvr_transfer_cmd int_cmd;
   VkResult result;

   state->dont_force_pbe = false;
   state->pass_idx = pass_idx;

   pvr_transfer_set_filter(transfer_cmd, state);

   if (transfer_cmd->source_count == 1U) {
      struct pvr_transfer_cmd_source *src = &transfer_cmd->sources[0];

      /* Try to work out a condition to map pixel formats to RAW. That is only
       * possible if we don't perform any kind of 2D operation on the blit as we
       * don't know the actual pixel values - i.e. it has to be point sampled -
       * scaling doesn't matter as long as point sampled.
       */
      if (src->surface.vk_format == transfer_cmd->dst.vk_format &&
          state->filter[0] == PVR_FILTER_POINT &&
          src->surface.sample_count <= transfer_cmd->dst.sample_count &&
          (transfer_cmd->flags & PVR_TRANSFER_CMD_FLAGS_DSMERGE) == 0U) {
         uint32_t bpp;

         int_cmd = *transfer_cmd;
         active_cmd = &int_cmd;
         bpp = vk_format_get_blocksizebits(int_cmd.dst.vk_format);

         if (bpp > 0U) {
            switch (bpp) {
            case 8U:
               int_cmd.sources[0].surface.vk_format = VK_FORMAT_R8_UINT;
               break;
            case 16U:
               int_cmd.sources[0].surface.vk_format = VK_FORMAT_R8G8_UINT;
               break;
            case 24U:
               int_cmd.sources[0].surface.vk_format = VK_FORMAT_R8G8B8_UINT;
               break;
            case 32U:
               int_cmd.sources[0].surface.vk_format = VK_FORMAT_R32_UINT;
               break;
            case 48U:
               int_cmd.sources[0].surface.vk_format = VK_FORMAT_R16G16B16_UINT;
               break;
            case 64U:
               int_cmd.sources[0].surface.vk_format = VK_FORMAT_R32G32_UINT;
               break;
            case 96U:
               int_cmd.sources[0].surface.vk_format = VK_FORMAT_R32G32B32_UINT;
               break;
            case 128U:
               int_cmd.sources[0].surface.vk_format =
                  VK_FORMAT_R32G32B32A32_UINT;
               break;
            default:
               active_cmd = transfer_cmd;
               break;
            }
         }

         int_cmd.dst.vk_format = int_cmd.sources[0].surface.vk_format;
      }
   }

   if (pass_idx == 0U) {
      pvr_get_custom_mapping(dev_info, active_cmd, 3U, &state->custom_mapping);

      if (state->custom_mapping.texel_extend_src > 1U)
         state->custom_mapping.texel_extend_dst = 1U;
   }

   if (state->custom_mapping.pass_count > 0U) {
      struct pvr_transfer_pass *pass = &state->custom_mapping.passes[pass_idx];

      if (active_cmd != &int_cmd) {
         int_cmd = *active_cmd;
         active_cmd = &int_cmd;
      }

      state->custom_filter = true;

      pvr_modify_command(&state->custom_mapping, pass_idx, active_cmd);

      if (state->custom_mapping.double_stride ||
          pass->sources[0].mapping_count > 1U || pass->source_count > 1U) {
         result =
            pvr_3d_clip_blit(ctx, active_cmd, prep_data, pass_idx, finished_out);
      } else {
         struct pvr_rect_mapping *mappings = &pass->sources[0].mappings[0U];

         mappings[0U].src_rect.offset.x /=
            MAX2(1U, state->custom_mapping.texel_extend_dst);
         mappings[0U].src_rect.extent.width /=
            MAX2(1U, state->custom_mapping.texel_extend_dst);

         if (int_cmd.source_count > 0) {
            for (uint32_t i = 0U; i < pass->sources[0].mapping_count; i++)
               active_cmd->sources[0].mappings[i] = mappings[i];
         }

         active_cmd->scissor = mappings[0U].dst_rect;

         result = pvr_3d_copy_blit_core(ctx,
                                        active_cmd,
                                        prep_data,
                                        pass_idx,
                                        finished_out);
      }

      return result;
   }

   /* Route DS merge blits to Clip blit. Background object is used to preserve
    * the unmerged channel.
    */
   if ((transfer_cmd->flags & PVR_TRANSFER_CMD_FLAGS_DSMERGE) != 0U) {
      /* PBE byte mask could be used for DS merge with FastScale. Clearing the
       * other channel on a DS merge requires Clip blit.
       */
      if (!PVR_HAS_ENHANCEMENT(dev_info, 42064) ||
          ((transfer_cmd->flags & PVR_TRANSFER_CMD_FLAGS_FILL) != 0U)) {
         return pvr_reroute_to_clip(ctx,
                                    active_cmd,
                                    &active_cmd->scissor,
                                    prep_data,
                                    pass_idx,
                                    finished_out);
      }
   }

   return pvr_3d_copy_blit_core(ctx,
                                active_cmd,
                                prep_data,
                                pass_idx,
                                finished_out);
}

/* TODO: This should be generated in csbgen. */
#define TEXSTATE_STRIDE_IMAGE_WORD1_TEXADDR_MASK \
   BITFIELD64_RANGE(2, (53 - 16) + 1)

static bool pvr_validate_source_addr(pvr_dev_addr_t addr)
{
   if (!pvr_dev_addr_is_aligned(
          addr,
          ROGUE_TEXSTATE_STRIDE_IMAGE_WORD1_TEXADDR_ALIGNMENT)) {
      return false;
   }

   if (addr.addr & ~TEXSTATE_STRIDE_IMAGE_WORD1_TEXADDR_MASK)
      return false;

   return true;
}

static bool pvr_supports_texel_unwind(struct pvr_transfer_cmd *transfer_cmd)
{
   struct pvr_transfer_cmd_surface *dst = &transfer_cmd->dst;

   if (transfer_cmd->source_count > 1)
      return false;

   if (transfer_cmd->source_count) {
      struct pvr_transfer_cmd_surface *src = &transfer_cmd->sources[0].surface;

      if (src->height == 1) {
         if (src->mem_layout != PVR_MEMLAYOUT_LINEAR &&
             src->mem_layout != PVR_MEMLAYOUT_TWIDDLED &&
             src->mem_layout != PVR_MEMLAYOUT_3DTWIDDLED) {
            return false;
         }
      } else if (src->mem_layout == PVR_MEMLAYOUT_TWIDDLED ||
                 src->mem_layout == PVR_MEMLAYOUT_3DTWIDDLED) {
         if (!pvr_validate_source_addr(src->dev_addr))
            return false;
      } else {
         if (src->mem_layout != PVR_MEMLAYOUT_LINEAR)
            return false;
      }
   }

   if (dst->mem_layout != PVR_MEMLAYOUT_LINEAR &&
       dst->mem_layout != PVR_MEMLAYOUT_TWIDDLED) {
      return false;
   }

   return true;
}

static bool pvr_3d_validate_addr(struct pvr_transfer_cmd *transfer_cmd)
{
   if (!pvr_supports_texel_unwind(transfer_cmd)) {
      return pvr_dev_addr_is_aligned(
         transfer_cmd->dst.dev_addr,
         ROGUE_PBESTATE_STATE_WORD0_ADDRESS_LOW_ALIGNMENT);
   }

   return true;
}

static void
pvr_submit_info_stream_init(struct pvr_transfer_ctx *ctx,
                            struct pvr_transfer_prep_data *prep_data,
                            struct pvr_winsys_transfer_cmd *cmd)
{
   const struct pvr_winsys_transfer_regs *const regs = &prep_data->state.regs;
   const struct pvr_physical_device *const pdevice = ctx->device->pdevice;
   const struct pvr_device_info *const dev_info = &pdevice->dev_info;

   uint32_t *stream_ptr = (uint32_t *)cmd->fw_stream;
   uint32_t *stream_len_ptr = stream_ptr;

   /* Leave space for stream header. */
   stream_ptr += pvr_cmd_length(KMD_STREAM_HDR);

   memcpy(stream_ptr, &regs->pds_bgnd0_base, sizeof(regs->pds_bgnd0_base));
   stream_ptr += pvr_cmd_length(CR_PDS_BGRND0_BASE);

   memcpy(stream_ptr, &regs->pds_bgnd1_base, sizeof(regs->pds_bgnd1_base));
   stream_ptr += pvr_cmd_length(CR_PDS_BGRND1_BASE);

   memcpy(stream_ptr,
          &regs->pds_bgnd3_sizeinfo,
          sizeof(regs->pds_bgnd3_sizeinfo));
   stream_ptr += pvr_cmd_length(CR_PDS_BGRND3_SIZEINFO);

   memcpy(stream_ptr, &regs->isp_mtile_base, sizeof(regs->isp_mtile_base));
   stream_ptr += pvr_cmd_length(CR_ISP_MTILE_BASE);

   STATIC_ASSERT(ARRAY_SIZE(regs->pbe_wordx_mrty) == 9U);
   STATIC_ASSERT(sizeof(regs->pbe_wordx_mrty[0]) == sizeof(uint64_t));
   memcpy(stream_ptr, regs->pbe_wordx_mrty, sizeof(regs->pbe_wordx_mrty));
   stream_ptr += 9U * 2U;

   *stream_ptr = regs->isp_bgobjvals;
   stream_ptr += pvr_cmd_length(CR_ISP_BGOBJVALS);

   *stream_ptr = regs->usc_pixel_output_ctrl;
   stream_ptr += pvr_cmd_length(CR_USC_PIXEL_OUTPUT_CTRL);

   *stream_ptr = regs->usc_clear_register0;
   stream_ptr += pvr_cmd_length(CR_USC_CLEAR_REGISTER);

   *stream_ptr = regs->usc_clear_register1;
   stream_ptr += pvr_cmd_length(CR_USC_CLEAR_REGISTER);

   *stream_ptr = regs->usc_clear_register2;
   stream_ptr += pvr_cmd_length(CR_USC_CLEAR_REGISTER);

   *stream_ptr = regs->usc_clear_register3;
   stream_ptr += pvr_cmd_length(CR_USC_CLEAR_REGISTER);

   *stream_ptr = regs->isp_mtile_size;
   stream_ptr += pvr_cmd_length(CR_ISP_MTILE_SIZE);

   *stream_ptr = regs->isp_render_origin;
   stream_ptr += pvr_cmd_length(CR_ISP_RENDER_ORIGIN);

   *stream_ptr = regs->isp_ctl;
   stream_ptr += pvr_cmd_length(CR_ISP_CTL);

   *stream_ptr = regs->isp_aa;
   stream_ptr += pvr_cmd_length(CR_ISP_AA);

   *stream_ptr = regs->event_pixel_pds_info;
   stream_ptr += pvr_cmd_length(CR_EVENT_PIXEL_PDS_INFO);

   *stream_ptr = regs->event_pixel_pds_code;
   stream_ptr += pvr_cmd_length(CR_EVENT_PIXEL_PDS_CODE);

   *stream_ptr = regs->event_pixel_pds_data;
   stream_ptr += pvr_cmd_length(CR_EVENT_PIXEL_PDS_DATA);

   *stream_ptr = regs->isp_render;
   stream_ptr += pvr_cmd_length(CR_ISP_RENDER);

   *stream_ptr = regs->isp_rgn;
   stream_ptr++;

   if (PVR_HAS_FEATURE(dev_info, gpu_multicore_support)) {
      *stream_ptr = regs->frag_screen;
      stream_ptr++;
   }

   cmd->fw_stream_len = (uint8_t *)stream_ptr - (uint8_t *)cmd->fw_stream;
   assert(cmd->fw_stream_len <= ARRAY_SIZE(cmd->fw_stream));

   pvr_csb_pack ((uint64_t *)stream_len_ptr, KMD_STREAM_HDR, value) {
      value.length = cmd->fw_stream_len;
   }
}

static void
pvr_submit_info_flags_init(const struct pvr_device_info *const dev_info,
                           const struct pvr_transfer_prep_data *const prep_data,
                           struct pvr_winsys_transfer_cmd_flags *flags)
{
   *flags = prep_data->flags;
   flags->use_single_core = PVR_HAS_FEATURE(dev_info, gpu_multicore_support);
}

static void pvr_transfer_job_ws_submit_info_init(
   struct pvr_transfer_ctx *ctx,
   struct pvr_transfer_submit *submit,
   struct vk_sync *wait,
   struct pvr_winsys_transfer_submit_info *submit_info)
{
   const struct pvr_device *const device = ctx->device;
   const struct pvr_device_info *const dev_info = &device->pdevice->dev_info;

   submit_info->frame_num = device->global_queue_present_count;
   submit_info->job_num = device->global_cmd_buffer_submit_count;
   submit_info->wait = wait;
   submit_info->cmd_count = submit->prep_count;

   for (uint32_t i = 0U; i < submit->prep_count; i++) {
      struct pvr_winsys_transfer_cmd *const cmd = &submit_info->cmds[i];
      struct pvr_transfer_prep_data *prep_data = &submit->prep_array[i];

      pvr_submit_info_stream_init(ctx, prep_data, cmd);
      pvr_submit_info_flags_init(dev_info, prep_data, &cmd->flags);
   }
}

static VkResult pvr_submit_transfer(struct pvr_transfer_ctx *ctx,
                                    struct pvr_transfer_submit *submit,
                                    struct vk_sync *wait,
                                    struct vk_sync *signal_sync)
{
   struct pvr_winsys_transfer_submit_info submit_info;

   pvr_transfer_job_ws_submit_info_init(ctx, submit, wait, &submit_info);

   return ctx->device->ws->ops->transfer_submit(ctx->ws_ctx,
                                                &submit_info,
                                                &ctx->device->pdevice->dev_info,
                                                signal_sync);
}

static VkResult pvr_queue_transfer(struct pvr_transfer_ctx *ctx,
                                   struct pvr_transfer_cmd *transfer_cmd,
                                   struct vk_sync *wait,
                                   struct vk_sync *signal_sync)
{
   struct pvr_transfer_prep_data *prep_data = NULL;
   struct pvr_transfer_prep_data *prev_prep_data;
   struct pvr_transfer_submit submit = { 0U };
   bool finished = false;
   uint32_t pass = 0U;
   VkResult result;

   /* Transfer queue might decide to do a blit in multiple passes. When the
    * prepare doesn't set the finished flag this code will keep calling the
    * prepare with increasing pass. If queued transfers are submitted from
    * here we submit them straight away. That's why we only need a single
    * prepare for the blit rather then one for each pass. Otherwise we insert
    * each prepare into the prepare array. When the client does blit batching
    * and we split the blit into multiple passes each pass in each queued
    * transfer adds one more prepare. Thus the prepare array after 2
    * pvr_queue_transfer calls might look like:
    *
    * +------+------++-------+-------+-------+
    * |B0/P0 |B0/P1 || B1/P0 | B1/P1 | B1/P2 |
    * +------+------++-------+-------+-------+
    * F           S/U F                    S/U
    *
    * Bn/Pm : nth blit (queue transfer call) / mth prepare
    * F     : fence point
    * S/U   : update / server sync update point
    */

   while (!finished) {
      prev_prep_data = prep_data;
      prep_data = &submit.prep_array[submit.prep_count++];

      /* Clear down the memory before we write to this prep. */
      memset(prep_data, 0U, sizeof(*prep_data));

      if (pass == 0U) {
         if (!pvr_3d_validate_addr(transfer_cmd))
            return vk_error(ctx->device, VK_ERROR_FEATURE_NOT_PRESENT);
      } else {
         /* Transfer queue workarounds could use more than one pass with 3D
          * path.
          */
         prep_data->state = prev_prep_data->state;
      }

      if (transfer_cmd->flags & PVR_TRANSFER_CMD_FLAGS_FAST2D) {
         result =
            pvr_3d_clip_blit(ctx, transfer_cmd, prep_data, pass, &finished);
      } else {
         result =
            pvr_3d_copy_blit(ctx, transfer_cmd, prep_data, pass, &finished);
      }
      if (result != VK_SUCCESS)
         return result;

      /* Submit if we have finished the blit or if we are out of prepares. */
      if (finished || submit.prep_count == ARRAY_SIZE(submit.prep_array)) {
         result = pvr_submit_transfer(ctx,
                                      &submit,
                                      wait,
                                      finished ? signal_sync : NULL);
         if (result != VK_SUCCESS)
            return result;

         /* Check if we need to reset prep_count. */
         if (submit.prep_count == ARRAY_SIZE(submit.prep_array))
            submit.prep_count = 0U;
      }

      pass++;
   }

   return VK_SUCCESS;
}

/*
 * apple-g4p (9.69): transfer commands run on the CPU (no transfer jobs on the A8; render / compute jobs there are
 * synchronous, so doing them at submission keeps queue order). Linear single-sampled surfaces: fills, copies, format
 * conversions, nearest / linear scaling and flips. False when a command is not handled here.
 */
/*
 * a texel's index in a surface: linear rows, or Mesa's twiddled layout (Morton order over power-of-two extents, y in
 * the even bits on the A8; the larger dimension's extra bits above) for the G4P_TWIDDLE experiment
 */
/*
 * 2026-11-28 (G4P_NATIVE3D): 3D-twiddled levels as their slices one after another, each a 2D-twiddled image of the
 * level's extent padded to 4 x 4 and powers of two (iOS capture 2026-11-27: slice z of a 4x4x4-padded level at
 * z x 16 texels, a 2x2 slice at the start of its 4x4 slot); apple_slice_texels() is the slice size
 */
static uint64_t apple_slice_texels(const struct pvr_transfer_cmd_surface *surf)
{
   return (uint64_t)util_next_power_of_two(MAX2(surf->width, 4)) * util_next_power_of_two(MAX2(surf->height, 4));
}

/*
 * 2026-11-28: the A8's 3D twiddle, measured (tools/gl/g4pgl3d.c, G4P_TEX3DPROBE): memory-index bits y0 x0 y1 x1 z0
 * z1 y2 x2 z2 y3 x3 z3 (4x4x4 bricks of 2D-twiddled 4x4 slices, then y / x / z per level) for 16^3; the extents padded
 * to powers of two of at least 4, a dimension's bits skipped once it has none left (assumed for non-cubic levels)
 */
static uint64_t apple_texel3(const struct pvr_transfer_cmd_surface *surf, uint32_t x, uint32_t y, uint32_t z)
{
   const unsigned l[3] = { util_logbase2(util_next_power_of_two(MAX2(surf->width, 4))),
                           util_logbase2(util_next_power_of_two(MAX2(surf->height, 4))),
                           util_logbase2(util_next_power_of_two(MAX2(surf->depth, 4))) };
   const uint32_t c[3] = { x, y, z };
   static const uint8_t first[6][2] = { { 1, 0 }, { 0, 0 }, { 1, 1 }, { 0, 1 }, { 2, 0 }, { 2, 1 } };
   uint64_t o = 0;
   unsigned n = 0;
   for (unsigned i = 0; i < 6; i++) {
      const unsigned d = first[i][0], b = first[i][1];
      if (b < l[d])
         o |= (uint64_t)((c[d] >> b) & 1) << n++;
   }
   for (unsigned b = 2; b < 16; b++) {
      static const uint8_t order[3] = { 1, 0, 2 };
      for (unsigned i = 0; i < 3; i++)
         if (b < l[order[i]])
            o |= (uint64_t)((c[order[i]] >> b) & 1) << n++;
   }
   return o;
}


/* the 16 low bits of v moved to the even bit positions (Morton interleave) */
static inline uint64_t apple_spread16(uint32_t v)
{
   v &= 0xffffu;
   v = (v | v << 8) & 0x00ff00ffu;
   v = (v | v << 4) & 0x0f0f0f0fu;
   v = (v | v << 2) & 0x33333333u;
   v = (v | v << 1) & 0x55555555u;
   return v;
}

static uint64_t apple_texel(const struct pvr_transfer_cmd_surface *surf, uint32_t x, uint32_t y)
{
   if (surf->mem_layout == PVR_MEMLAYOUT_3DTWIDDLED)
      return apple_texel3(surf, x, y, (uint32_t)surf->z_position);
   /*
    * 2026-11-28: a multisampled (linear) surface keeps each pixel's samples next to each other in sample order,
    * measured (g4pvk G4PVK_MSAA=2: pixel (x, y) sample s at (y x stride + x) x 4 + s); this is sample 0
    */
   if (surf->mem_layout != PVR_MEMLAYOUT_TWIDDLED && surf->mem_layout != PVR_MEMLAYOUT_3DTWIDDLED)
      return ((uint64_t)y * surf->stride + x) * MAX2(surf->sample_count, 1);
   const bool t3 = surf->mem_layout == PVR_MEMLAYOUT_3DTWIDDLED;
   const uint32_t w = util_next_power_of_two(MAX2(surf->width, t3 ? 4 : 1)),
                  h = util_next_power_of_two(MAX2(surf->height, t3 ? 4 : 1));
   const unsigned lw = util_logbase2(w), lh = util_logbase2(h), lm = MIN2(lw, lh);
   /* the larger dimension's bits above the square part (from the unswapped coordinates: a tall image took x's) */
   const uint64_t extra = (uint64_t)(lw > lh ? x >> lm : y >> lm) << (2 * lm);
   /* the A8's order (9.69, g4pvk TRI=5: exact only so): y in the even bits */
   SWAP(x, y);
   /* 2026-12-03: bit b of x at 2b, of y at 2b + 1 by spreading the low lm bits (was a loop per bit) */
   const uint32_t m = lm >= 16 ? 0xffffu : (1u << lm) - 1;
   return apple_spread16(x & m) | apple_spread16(y & m) << 1 | extra;
}

/* 2026-12-02: 3D sources whose slices the CPU blit can address from the pointer apple_surface_ptr() gave */
static bool apple_texel_z_ok(const struct pvr_transfer_cmd_surface *surf)
{
   return surf->mem_layout == PVR_MEMLAYOUT_3DTWIDDLED ||
          (surf->mem_layout == PVR_MEMLAYOUT_LINEAR && surf->apple_z_set && surf->apple_z_slices > 1);
}

/*
 * 2026-12-02: texel (x, y) of slice z (z < 0: the surface's own slice) from the pointer apple_surface_ptr() gave: the
 * level's base for the measured 3D order, the z_position slice for linear 3D surfaces
 */
static const uint8_t *apple_texel_z(const struct pvr_transfer_cmd_surface *surf, const uint8_t *p, uint32_t x,
                                    uint32_t y, int32_t z, uint32_t slot)
{
   if (z < 0)
      return p + apple_texel(surf, x, y) * slot;
   if (surf->mem_layout == PVR_MEMLAYOUT_3DTWIDDLED)
      return p + apple_texel3(surf, x, y, (uint32_t)z) * slot;
   const int64_t dz = (int64_t)z - (int64_t)floorf(surf->apple_z);
   return p + dz * (int64_t)surf->apple_z_pitch + apple_texel(surf, x, y) * slot;
}

/* G4P_XFERTIME: phase times of the current CPU transfer (ns) */
static __thread int64_t apple_t_src, apple_t_dstin;

/* the extent (bytes from the returned pointer) the last apple_surface_ptr() call checked */
static __thread uint64_t apple_last_extent;

static uint8_t *apple_surface_ptr(struct pvr_winsys *ws, const struct pvr_transfer_cmd_surface *surf, uint32_t *bpp)
{
   const bool t3 = surf->mem_layout == PVR_MEMLAYOUT_3DTWIDDLED;
   if ((surf->mem_layout != PVR_MEMLAYOUT_LINEAR && surf->mem_layout != PVR_MEMLAYOUT_TWIDDLED && !t3) ||
       (surf->mem_layout == PVR_MEMLAYOUT_TWIDDLED && surf->depth > 1) ||
       (surf->sample_count > 1 && (surf->mem_layout != PVR_MEMLAYOUT_LINEAR)) ||
       vk_format_is_compressed(surf->vk_format) || !surf->stride)
      return NULL;
   uint64_t avail = 0;
   uint8_t *p = ws->ops->apple_cpu_ptr(ws, surf->dev_addr.addr, &avail);
   if (!p)
      return NULL;
   *bpp = vk_format_get_blocksize(surf->vk_format);
   /*
    * the whole surface must lie in the mapping (9.69: a surface larger than its buffer overwrote the heap next to a
    * mapping and zeroed the device's allocator under Zink)
    */
   const bool t3m = t3; /* the measured 3D order: the whole level, apple_texel3() */
   const uint64_t extent = t3m ? apple_slice_texels(surf) * util_next_power_of_two(MAX2(surf->depth, 4)) * *bpp
                           : t3 ? apple_slice_texels(surf) * *bpp
                           : surf->mem_layout == PVR_MEMLAYOUT_TWIDDLED
                              ? (uint64_t)util_next_power_of_two(MAX2(surf->width, 1)) *
                                   util_next_power_of_two(MAX2(surf->height, 1)) * *bpp
                              : ((uint64_t)(MAX2(surf->height, 1) - 1) * surf->stride + surf->width) * *bpp *
                                   MAX2(surf->sample_count, 1);
   const uint64_t slice = t3m ? 0
                          : t3 ? (uint64_t)(uint32_t)surf->z_position * apple_slice_texels(surf) * *bpp
                          : surf->depth > 1 ? (uint64_t)(uint32_t)surf->z_position * surf->height * surf->stride * *bpp : 0;
   if (g4p_opt(SYNCDBG))
      mesa_loge("g4p xfer: va %" PRIx64 " ptr %p avail %" PRIu64 " extent %" PRIu64 " %ux%u stride %u bpp %u layout %d",
                surf->dev_addr.addr, (void *)p, avail, extent, surf->width, surf->height, surf->stride, *bpp,
                surf->mem_layout);
   if (slice + extent > avail) {
      pvr_g4p_not_done("CPU transfer surface %ux%u (stride %u, %u bytes per texel) exceeds its buffer (%" PRIu64
                " bytes): not done", surf->width, surf->height, surf->stride, *bpp, avail);
      return NULL;
   }
   if (surf->depth > 1) /* a slice of a 3D surface: slices one after another (linear, or apple_slice_texels()) */
      p += slice;
   apple_last_extent = extent;
   return p;
}

/*
 * apple-g4p (2026-12-03): a transfer source staged in cached memory. GPU buffers are CPU-mapped uncached
 * (dma_alloc_coherent on a non-coherent SoC), and the per-texel loops read them 4 bytes at a time in twiddled order:
 * one sequential memcpy of the surface into a reused thread buffer first, then the loops read cached memory.
 * Not for linear 3D sources (the slice blend reads past the staged slice) or surfaces past 64 MiB.
 */
static const uint8_t *apple_stage_source(const struct pvr_transfer_cmd_surface *surf, const uint8_t *p)
{
   static __thread uint8_t *buf;
   static __thread uint64_t cap;
   const uint64_t n = apple_last_extent;
   if (!p || !n || n > (64ull << 20) || (surf->depth > 1 && surf->mem_layout == PVR_MEMLAYOUT_LINEAR) ||
       surf->apple_z_slices > 1)
      return p;
   if (n > cap) {
      uint8_t *nb = realloc(buf, n);
      if (!nb)
         return p;
      buf = nb;
      cap = n;
   }
   const int64_t t0 = os_time_get_nano();
   memcpy(buf, p, n);
   apple_t_src += os_time_get_nano() - t0;
   return buf;
}

/*
 * G4P_TEX3DPROBE=1 (tools/gl/g4pgl3d.c): a 3D-twiddled destination slice gets each texel's own memory index
 * (z x apple_slice_texels() + i) as its 32-bit value instead of the data, so sampling texel (x, y, z) returns the index
 * the hardware read: the A8's 3D texel order, measured
 */
static void apple_tex3d_probe(const struct pvr_transfer_cmd_surface *surf, uint8_t *dst, uint32_t bpp)
{
   if (!g4p_opt(TEX3DPROBE) || surf->mem_layout != PVR_MEMLAYOUT_3DTWIDDLED || bpp != 4 || !dst)
      return;
   const uint64_t n = apple_slice_texels(surf);
   /* the measured order (apple_surface_ptr: the level's base): slice z's share of the indices at their own place */
   const uint64_t at = (uint64_t)(uint32_t)surf->z_position * n;
   for (uint64_t i = 0; i < n; i++) {
      const uint32_t v = (uint32_t)((uint64_t)(uint32_t)surf->z_position * n + i);
      memcpy(dst + (at + i) * 4, &v, 4);
   }
}

/*
 * apple-g4p (2026-12-03): the destination staged in cached memory as well: the per-texel loops wrote the uncached
 * mapping 4 bytes at a time in twiddled order (one bus transaction each; tools/glperf upload ~57 MB/s). The surface
 * is read in first (sequentially) unless the transfer covers all of it, the loops write the staged copy, and it goes
 * back with one memcpy when the transfer was done. Same exclusions as the source staging;
 */
struct apple_dst_stage {
   uint8_t *real, *buf;
   uint64_t n;
};

static uint8_t *apple_stage_dest(struct apple_dst_stage *st, const struct pvr_transfer_cmd *cmd, uint8_t *p)
{
   static __thread uint8_t *buf;
   static __thread uint64_t cap;
   const struct pvr_transfer_cmd_surface *surf = &cmd->dst;
   const uint64_t n = apple_last_extent;
   st->real = NULL;
   if (!p || !n || n > (64ull << 20) || (surf->depth > 1 && surf->mem_layout == PVR_MEMLAYOUT_LINEAR) ||
       surf->mem_layout == PVR_MEMLAYOUT_3DTWIDDLED)
      return p;
   if (n > cap) {
      uint8_t *nb = realloc(buf, n);
      if (!nb)
         return p;
      buf = nb;
      cap = n;
   }
   /* a transfer over the whole 2D surface (scissor from 0, 0 to its size, power-of-two padding included for
    * twiddled) overwrites every texel: no read-in */
   const bool tw = surf->mem_layout == PVR_MEMLAYOUT_TWIDDLED;
   const uint32_t fw = tw ? util_next_power_of_two(MAX2(surf->width, 1)) : surf->width;
   const uint32_t fh = tw ? util_next_power_of_two(MAX2(surf->height, 1)) : surf->height;
   const bool full = cmd->scissor.offset.x <= 0 && cmd->scissor.offset.y <= 0 &&
                     cmd->scissor.offset.x + (int64_t)cmd->scissor.extent.width >= fw &&
                     cmd->scissor.offset.y + (int64_t)cmd->scissor.extent.height >= fh &&
                     (tw ? fw == surf->width && fh == surf->height : surf->stride == surf->width) &&
                     MAX2(surf->sample_count, 1) == 1;
   /*
    * 2026-12-24: one aspect of the combined depth / stencil format leaves the other's bytes of every texel: read in
    * even when it covers the surface. A full-screen depth clear between draws wrote back whatever the staging buffer
    * held as the stencil (GLES2 / GLES3 depth_stencil_clear.depth_stencil_masked). Only a fill of both writes all.
    */
   const bool one_aspect =
      util_format_is_depth_and_stencil(vk_format_to_pipe_format(surf->vk_format)) &&
      (!(cmd->flags & PVR_TRANSFER_CMD_FLAGS_FILL) || (cmd->flags & PVR_TRANSFER_CMD_FLAGS_DSMERGE));
   if (!full || one_aspect) {
      const int64_t t0 = os_time_get_nano();
      memcpy(buf, p, n);
      apple_t_dstin += os_time_get_nano() - t0;
   }
   st->real = p;
   st->buf = buf;
   st->n = n;
   return buf;
}

static bool apple_cpu_transfer_staged(struct pvr_device *device, const struct pvr_transfer_cmd *cmd,
                                      struct apple_dst_stage *st);

/*
 * 2026-12-03: apple_texel() with its per-surface work done once (the 1:1 copy loop spent ~51 ns a texel recomputing
 * power-of-two sizes and logarithms for both surfaces): linear and 2D-twiddled surfaces only (3D keeps apple_texel)
 */
struct apple_addr {
   bool tw;
   uint32_t stride, m;
   unsigned lm, lw, lh;
};

static bool apple_addr_init(struct apple_addr *a, const struct pvr_transfer_cmd_surface *surf)
{
   memset(a, 0, sizeof(*a));
   if (surf->mem_layout == PVR_MEMLAYOUT_LINEAR) {
      if (MAX2(surf->sample_count, 1) != 1)
         return false;
      a->stride = surf->stride;
      return true;
   }
   if (surf->mem_layout != PVR_MEMLAYOUT_TWIDDLED)
      return false;
   const uint32_t w = util_next_power_of_two(MAX2(surf->width, 1)), h = util_next_power_of_two(MAX2(surf->height, 1));
   a->tw = true;
   a->lw = util_logbase2(w);
   a->lh = util_logbase2(h);
   a->lm = MIN2(a->lw, a->lh);
   a->m = a->lm >= 16 ? 0xffffu : (1u << a->lm) - 1;
   return true;
}

/* the part of texel (x, y)'s index that depends on y only (twiddled: y's spread bits and the larger-height extra) */
static inline uint64_t apple_addr_row(const struct apple_addr *a, uint32_t y)
{
   if (!a->tw)
      return (uint64_t)y * a->stride;
   const uint64_t extra = a->lw > a->lh ? 0 : (uint64_t)(y >> a->lm) << (2 * a->lm);
   return apple_spread16(y & a->m) | extra;
}

static inline uint64_t apple_addr_col(const struct apple_addr *a, uint32_t x)
{
   if (!a->tw)
      return x;
   const uint64_t extra = a->lw > a->lh ? (uint64_t)(x >> a->lm) << (2 * a->lm) : 0;
   return apple_spread16(x & a->m) << 1 | extra;
}

static inline void apple_copy_texel(uint8_t *d, const uint8_t *s, unsigned n)
{
   switch (n) {
   case 4: { uint32_t v; memcpy(&v, s, 4); memcpy(d, &v, 4); break; }
   case 8: { uint64_t v; memcpy(&v, s, 8); memcpy(d, &v, 8); break; }
   case 16: { uint64_t v[2]; memcpy(v, s, 16); memcpy(d, v, 16); break; }
   default: memcpy(d, s, n); break;
   }
}

/*
 * 2026-12-20: 4-byte texels, a T x rows piece (T a multiple of 4, rows even) between linear rows (lin, lstride bytes
 * apart) and the twiddled order at tw (indices rb(j) | col[i] from there). A 2 x 2 quad is 4 consecutive texels:
 * with y in index bit 0 (the default) [r0[i], r1[i], r0[i + 1], r1[i + 1]], a zip of two rows (TWXY: x in bit 0,
 * [r0[i], r0[i + 1], r1[i], r1[i + 1]], the same with 64-bit lanes). Two 4-texel row loads give two quads, 8 texels
 * per 2 index computations; the per-texel reorder was the CPU cost of an upload once the memory side was fixed.
 */
static void apple_tw4_rows(uint8_t *tw, uint8_t *lin, size_t lstride, unsigned T, unsigned rows, const uint32_t *col,
                           const struct apple_addr *ta, bool to_tw)
{
   for (unsigned j = 0; j < rows; j += 2) {
      const uint32_t rb = (uint32_t)apple_addr_row(ta, j);
      uint8_t *l0 = lin + j * lstride, *l1 = l0 + lstride;
      for (unsigned i = 0; i < T; i += 4) {
         uint8_t *qa = tw + (size_t)(rb | col[i]) * 4, *qb = tw + (size_t)(rb | col[i + 2]) * 4;
#if defined(__aarch64__)
         if (to_tw) {
            const uint32x4_t a = vld1q_u32((const uint32_t *)(l0 + i * 4)), b = vld1q_u32((const uint32_t *)(l1 + i * 4));
            vst1q_u32((uint32_t *)qa, vzip1q_u32(a, b));
            vst1q_u32((uint32_t *)qb, vzip2q_u32(a, b));
         } else {
            const uint32x4_t A = vld1q_u32((const uint32_t *)qa), B = vld1q_u32((const uint32_t *)qb);
            vst1q_u32((uint32_t *)(l0 + i * 4), vuzp1q_u32(A, B));
            vst1q_u32((uint32_t *)(l1 + i * 4), vuzp2q_u32(A, B));
         }
#else
         uint32_t r0[4], r1[4], q[8];
         if (to_tw) {
            memcpy(r0, l0 + i * 4, 16);
            memcpy(r1, l1 + i * 4, 16);
            for (unsigned k = 0; k < 2; k++) {
               uint32_t *d = q + 4 * k;
               d[0] = r0[2 * k], d[1] = r1[2 * k], d[2] = r0[2 * k + 1], d[3] = r1[2 * k + 1];
            }
            memcpy(qa, q, 16);
            memcpy(qb, q + 4, 16);
         } else {
            memcpy(q, qa, 16);
            memcpy(q + 4, qb, 16);
            for (unsigned k = 0; k < 2; k++) {
               const uint32_t *d = q + 4 * k;
               r0[2 * k] = d[0], r1[2 * k] = d[1], r0[2 * k + 1] = d[2], r1[2 * k + 1] = d[3];
            }
            memcpy(l0 + i * 4, r0, 16);
            memcpy(l1 + i * 4, r1, 16);
         }
#endif
      }
   }
}

/*
 * 2026-12-21: apple_tw4_rows for one aligned 8 x 8 block with constant trip counts and the in-block row / column
 * offsets precomputed (rb[j]: row 2j, col[i]: column i): the per-block address arithmetic was a third of an upload's
 * reorder time (1.9 ms per 1024 x 1024 against 1.23 ms for the bare loop)
 */
static inline void apple_tw4_block8(uint8_t *tw, uint8_t *lin, size_t lstride, const uint32_t rb[4],
                                    const uint32_t col[8], bool to_tw)
{
#if defined(__aarch64__)
   for (unsigned j = 0; j < 4; j++) {
      uint8_t *l0 = lin + 2 * j * lstride, *l1 = l0 + lstride;
      for (unsigned i = 0; i < 8; i += 4) {
         uint8_t *qa = tw + (size_t)(rb[j] | col[i]) * 4, *qb = tw + (size_t)(rb[j] | col[i + 2]) * 4;
         if (to_tw) {
            const uint32x4_t a = vld1q_u32((const uint32_t *)(l0 + i * 4)), b = vld1q_u32((const uint32_t *)(l1 + i * 4));
            vst1q_u32((uint32_t *)qa, vzip1q_u32(a, b));
            vst1q_u32((uint32_t *)qb, vzip2q_u32(a, b));
         } else {
            const uint32x4_t A = vld1q_u32((const uint32_t *)qa), B = vld1q_u32((const uint32_t *)qb);
            vst1q_u32((uint32_t *)(l0 + i * 4), vuzp1q_u32(A, B));
            vst1q_u32((uint32_t *)(l1 + i * 4), vuzp2q_u32(A, B));
         }
      }
   }
#else
   for (unsigned j = 0; j < 4; j++)
      for (unsigned i = 0; i < 8; i += 2)
         for (unsigned k = 0; k < 2; k++) {
            /* quad (i, 2j): texels (i + a, 2j + b) at 4 consecutive slots from rb[j] | col[i] */
            uint32_t *q = (uint32_t *)(tw + (size_t)(rb[j] | col[i]) * 4);
            uint32_t *r = (uint32_t *)(lin + (2 * j + k) * lstride) + i;
            const unsigned s0 = k, s1 = k + 2;
            if (to_tw)
               q[s0] = r[0], q[s1] = r[1];
            else
               r[0] = q[s0], r[1] = q[s1];
         }
#endif
}

#if defined(__aarch64__)
/*
 * 2026-12-21: linear -> one 8 x 8 twiddled block (4-byte texels) straight into the destination in memory order: the
 * 16 quads are built in registers and stored as one sequential 256-byte run, no staging copy (1024 x 1024 RAM -> GPU
 * buffer: 1.06 ms against 1.26 ms staged). In-block order: quad (qx, qy) at slot spread(qy) | spread(qx) << 1
 * (the tables below; the caller checks the surface's offsets are these).
 */
static inline void apple_tw4_block8_seq(uint8_t *tw, const uint8_t *lin, size_t lstride)
{
   static const uint8_t sx[16] = { 0, 0, 1, 1, 0, 0, 1, 1, 2, 2, 3, 3, 2, 2, 3, 3 };
   static const uint8_t sy[16] = { 0, 1, 0, 1, 2, 3, 2, 3, 0, 1, 0, 1, 2, 3, 2, 3 };
   uint32x4_t A[8], B[8];
#pragma GCC unroll 8
   for (unsigned r = 0; r < 8; r++) {
      A[r] = vld1q_u32((const uint32_t *)(lin + r * lstride));
      B[r] = vld1q_u32((const uint32_t *)(lin + r * lstride + 16));
   }
   uint32_t *out = (uint32_t *)tw;
#pragma GCC unroll 16
   for (unsigned q = 0; q < 16; q++) {
      const unsigned x = sx[q], y = sy[q];
      const uint32x4_t a = x < 2 ? A[2 * y] : B[2 * y], b = x < 2 ? A[2 * y + 1] : B[2 * y + 1];
      vst1q_u32(out + q * 4, (x & 1) ? vzip2q_u32(a, b) : vzip1q_u32(a, b));
   }
}
#endif

/*
 * 2026-12-20: a 1:1 copy between a 2D-twiddled and a linear surface in aligned 8 x 8 blocks: a block is 64 texels in
 * a row of the twiddled order, so it moves as one burst (memcpy of 64 texels) and the reorder happens in a cached
 * buffer on the stack, where the per-texel loop read / wrote the uncached mapping a texel at a time in a scattered
 * order (readback / upload through Zink). Partial blocks at the rectangle's edges: per texel. False: not this case
 * (the caller's loop).
 */
static bool apple_copy_tw_blocks(uint8_t *dst, const struct pvr_transfer_cmd_surface *dsurf, const uint8_t *src,
                                 const struct pvr_transfer_cmd_surface *ssurf, int32_t dx0, int32_t dy0, int32_t dx1,
                                 int32_t dy1, int32_t ox, int32_t oy, unsigned bpp)
{
   struct apple_addr da, sa;
   if (bpp > 16 || !apple_addr_init(&da, dsurf) || !apple_addr_init(&sa, ssurf) ||
       dx0 >= dx1 || dy0 >= dy1)
      return false;
   if (da.tw && sa.tw) {
      /* both twiddled, offsets a multiple of 8: block for block (64 texels in a row on both ends) */
      if (da.lm < 3 || sa.lm < 3 || (ox & 7) || (oy & 7))
         return false;
      for (int32_t by = dy0 & ~7; by < dy1; by += 8)
         for (int32_t bx = dx0 & ~7; bx < dx1; bx += 8) {
            if (bx >= dx0 && by >= dy0 && bx + 8 <= dx1 && by + 8 <= dy1) {
               memcpy(dst + (apple_addr_row(&da, by) + apple_addr_col(&da, bx)) * bpp,
                      src + (apple_addr_row(&sa, by + oy) + apple_addr_col(&sa, bx + ox)) * bpp, 64 * bpp);
               continue;
            }
            for (int32_t y = MAX2(by, dy0); y < MIN2(by + 8, dy1); y++)
               for (int32_t x = MAX2(bx, dx0); x < MIN2(bx + 8, dx1); x++)
                  apple_copy_texel(dst + (apple_addr_row(&da, y) + apple_addr_col(&da, x)) * bpp,
                                   src + (apple_addr_row(&sa, y + oy) + apple_addr_col(&sa, x + ox)) * bpp, bpp);
         }
      return true;
   }
   if (da.tw == sa.tw)
      return false;
   const bool tdst = da.tw;
   const struct apple_addr *ta = tdst ? &da : &sa, *la = tdst ? &sa : &da;
   if (ta->lm < 3)
      return false;
   /* the twiddled side's coordinates: t = d + (tdst ? 0 : o); the linear side's: t - toff */
   const int32_t tox = tdst ? 0 : ox, toy = tdst ? 0 : oy; /* t = d + to */
   const int32_t lox = tdst ? ox : 0, loy = tdst ? oy : 0; /* linear = d + lo */
   uint32_t lt[8][8];
   for (unsigned j = 0; j < 8; j++)
      for (unsigned i = 0; i < 8; i++)
         lt[j][i] = (uint32_t)(apple_addr_row(ta, j) | apple_addr_col(ta, i));
   uint8_t tmp[64 * 16];
   const int32_t tx0 = dx0 + tox, ty0 = dy0 + toy, tx1 = dx1 + tox, ty1 = dy1 + toy;
   uint8_t *tbase = tdst ? dst : (uint8_t *)src;
   /*
    * 2026-12-20: whole T x T tiles (T * T texels contiguous in the twiddled order, up to 16 KiB) move as one burst
    * through a cached thread buffer, the linear side a T-texel row at a time. The 8 x 8 blocks read the uncached
    * mapping 256 bytes at a time, which the CPU does not prefetch: a 1024 x 1024 read-back's transfer took ~6.9 ms
    * (one memcpy of the same 4 MiB from that mapping: ~1.3 ms). G4P_NOTWTILES=1: blocks only.
    */
   unsigned lt_log = MIN2(ta->lm, 6u);
   while (lt_log > 3 && (1u << (2 * lt_log)) * bpp > 16384)
      lt_log--;
   const int32_t T = 1 << lt_log;
   const bool tiles = !g4p_opt(NOTWTILES) && T >= 16 && (!tdst || g4p_opt(TWTILESUP));
#define APPLE_TILE_FULL(x, y)                                                                                       \
   (tiles && ((x) & ~(T - 1)) >= tx0 && ((y) & ~(T - 1)) >= ty0 && ((x) & ~(T - 1)) + T <= tx1 &&                  \
    ((y) & ~(T - 1)) + T <= ty1)
   if (tiles) {
      static __thread uint8_t tile[16384] __attribute__((aligned(64))); /* 2027-01-01: as the half blit, a cache-line start whatever else the TLS block holds */
      uint8_t row[64 * 16];
      uint32_t col[64];
      for (int32_t i = 0; i < T; i++)
         col[i] = (uint32_t)apple_addr_col(ta, i);
      for (int32_t ty = (ty0 + T - 1) & ~(T - 1); ty + T <= ty1; ty += T)
         for (int32_t tx = (tx0 + T - 1) & ~(T - 1); tx + T <= tx1; tx += T) {
            uint8_t *tp = tbase + (apple_addr_row(ta, ty) + apple_addr_col(ta, tx)) * bpp;
            const int32_t ldx = tx - tox, ldy = ty - toy; /* destination coordinates of the tile */
            if (!tdst)
               memcpy(tile, tp, (size_t)T * T * bpp);
            if (bpp == 4 && !g4p_opt(NOTWQUADS)) {
               uint8_t *lin = tdst ? (uint8_t *)src + (apple_addr_row(la, ldy + loy) + (ldx + lox)) * 4
                                   : dst + (apple_addr_row(la, ldy) + ldx) * 4;
               apple_tw4_rows(tile, lin, (size_t)la->stride * 4, T, T, col, ta, tdst);
               if (tdst)
                  memcpy(tp, tile, (size_t)T * T * 4);
               continue;
            }
            for (int32_t j = 0; j < T; j++) {
               const uint32_t rb = (uint32_t)apple_addr_row(ta, j);
               if (tdst) {
                  const uint8_t *lp = src + (apple_addr_row(la, ldy + loy + j) + (ldx + lox)) * bpp;
                  if (bpp == 4) {
                     for (int32_t i = 0; i < T; i++)
                        memcpy(tile + (rb | col[i]) * 4, lp + i * 4, 4);
                  } else {
                     for (int32_t i = 0; i < T; i++)
                        apple_copy_texel(tile + (rb | col[i]) * bpp, lp + i * bpp, bpp);
                  }
               } else {
                  if (bpp == 4) {
                     for (int32_t i = 0; i < T; i++)
                        memcpy(row + i * 4, tile + (rb | col[i]) * 4, 4);
                  } else {
                     for (int32_t i = 0; i < T; i++)
                        apple_copy_texel(row + i * bpp, tile + (rb | col[i]) * bpp, bpp);
                  }
                  memcpy(dst + (apple_addr_row(la, ldy + j) + ldx) * bpp, row, (size_t)T * bpp);
               }
            }
            if (tdst)
               memcpy(tp, tile, (size_t)T * T * bpp);
         }
   }
   /* 2026-12-21: the 8 x 8 quad reorder's in-block offsets, once per copy (were 8 per block) */
   const bool quads8 = bpp == 4 && !g4p_opt(NOTWQUADS);
   uint32_t col8[8], rb8[4];
   for (unsigned i = 0; i < 8; i++)
      col8[i] = (uint32_t)apple_addr_col(ta, i);
   for (unsigned j = 0; j < 4; j++)
      rb8[j] = (uint32_t)apple_addr_row(ta, 2 * j);
   /* the upload direction straight into the destination when the in-block order is the plain twiddle (G4P_NOTWSEQ=1: off) */
   bool seq8 = false;
#if defined(__aarch64__)
   if (quads8 && tdst && !g4p_opt(NOTWSEQ)) {
      seq8 = true;
      for (unsigned i = 0; i < 8; i++) {
         uint32_t sp = 0;
         for (unsigned b = 0; b < 3; b++)
            sp |= ((i >> b) & 1u) << (2 * b);
         if (col8[i] != sp << 1)
            seq8 = false;
      }
      for (unsigned j = 0; j < 4; j++) {
         uint32_t sp = 0;
         for (unsigned b = 0; b < 3; b++)
            sp |= (((2 * j) >> b) & 1u) << (2 * b);
         if (rb8[j] != sp)
            seq8 = false;
      }
   }
#else
   (void)seq8;
#endif
   for (int32_t by = ty0 & ~7; by < ty1; by += 8) {
      for (int32_t bx = tx0 & ~7; bx < tx1; bx += 8) {
         if (APPLE_TILE_FULL(bx, by))
            continue; /* moved as a tile above */
         const bool full = bx >= tx0 && by >= ty0 && bx + 8 <= tx1 && by + 8 <= ty1;
         if (full) {
            uint8_t *tp = tbase + (apple_addr_row(ta, by) + apple_addr_col(ta, bx)) * bpp;
            const int32_t ldx = bx - tox, ldy = by - toy; /* destination coordinates of the block */
#if defined(__aarch64__)
            if (seq8) {
               apple_tw4_block8_seq(tp, src + (apple_addr_row(la, ldy + loy) + (ldx + lox)) * 4, (size_t)la->stride * 4);
               continue;
            }
#endif
            if (quads8) {
               uint8_t *lin = tdst ? (uint8_t *)src + (apple_addr_row(la, ldy + loy) + (ldx + lox)) * 4
                                   : dst + (apple_addr_row(la, ldy) + ldx) * 4;
               if (!tdst)
                  memcpy(tmp, tp, 64 * 4);
               apple_tw4_block8(tmp, lin, (size_t)la->stride * 4, rb8, col8, tdst);
               if (tdst)
                  memcpy(tp, tmp, 64 * 4);
               continue;
            }
            if (tdst) {
               for (unsigned j = 0; j < 8; j++) {
                  const uint8_t *lp = src + (apple_addr_row(la, ldy + loy + j) + (ldx + lox)) * bpp;
                  for (unsigned i = 0; i < 8; i++)
                     apple_copy_texel(tmp + lt[j][i] * bpp, lp + i * bpp, bpp);
               }
               memcpy(tp, tmp, 64 * bpp);
            } else {
               memcpy(tmp, tp, 64 * bpp);
               for (unsigned j = 0; j < 8; j++) {
                  uint8_t *lp = dst + (apple_addr_row(la, ldy + j) + ldx) * bpp;
                  for (unsigned i = 0; i < 8; i++)
                     apple_copy_texel(lp + i * bpp, tmp + lt[j][i] * bpp, bpp);
               }
            }
            continue;
         }
         for (int32_t ty = MAX2(by, ty0); ty < MIN2(by + 8, ty1); ty++)
            for (int32_t tx = MAX2(bx, tx0); tx < MIN2(bx + 8, tx1); tx++) {
               const int32_t dx = tx - tox, dy = ty - toy;
               apple_copy_texel(dst + (apple_addr_row(&da, dy) + apple_addr_col(&da, dx)) * bpp,
                                src + (apple_addr_row(&sa, dy + oy) + apple_addr_col(&sa, dx + ox)) * bpp, bpp);
            }
      }
   }
   return true;
#undef APPLE_TILE_FULL
}

/*
 * 2026-12-20: a 1:1 same-format copy between 2D twiddled / linear surfaces straight between the mappings: the 8 x 8
 * blocks read and write them in 256-byte runs (bpp 4), so staging both surfaces in cached memory (two whole-surface
 * memcpys, ~2.2 of ~4.6 ms for a 1024 x 1024 upload) only costs. False: not this case, nothing written.
 * G4P_NODIRECTXFER=1: off.
 */
static bool apple_surf_direct_ok(const struct pvr_transfer_cmd_surface *s)
{
   return (s->mem_layout == PVR_MEMLAYOUT_LINEAR || s->mem_layout == PVR_MEMLAYOUT_TWIDDLED) &&
          MAX2(s->sample_count, 1) == 1 && s->depth <= 1;
}

static bool apple_cpu_transfer_direct(struct pvr_device *device, const struct pvr_transfer_cmd *cmd)
{
   if (g4p_opt(NODIRECTXFER) || g4p_opt(XFERTIME) || cmd->source_count != 1 ||
       (cmd->flags & (PVR_TRANSFER_CMD_FLAGS_FILL | PVR_TRANSFER_CMD_FLAGS_DSMERGE | PVR_TRANSFER_CMD_FLAGS_PICKD)))
      return false;
   const struct pvr_transfer_cmd_source *src = &cmd->sources[0];
   if (src->surface.vk_format != cmd->dst.vk_format || !apple_surf_direct_ok(&src->surface) ||
       !apple_surf_direct_ok(&cmd->dst) || !src->mapping_count)
      return false;
   const int32_t x0 = MAX2(cmd->scissor.offset.x, 0), y0 = MAX2(cmd->scissor.offset.y, 0);
   const int32_t x1 = MIN2(cmd->scissor.offset.x + (int32_t)cmd->scissor.extent.width, (int32_t)cmd->dst.width);
   const int32_t y1 = MIN2(cmd->scissor.offset.y + (int32_t)cmd->scissor.extent.height, (int32_t)cmd->dst.height);
   const int32_t sw = src->surface.width, sh = src->surface.height;
   for (uint32_t m = 0; m < src->mapping_count; m++) {
      const VkRect2D *sr = &src->mappings[m].src_rect, *dr = &src->mappings[m].dst_rect;
      const int32_t ox = sr->offset.x - dr->offset.x, oy = sr->offset.y - dr->offset.y;
      const int32_t dx0 = MAX2(dr->offset.x, x0), dy0 = MAX2(dr->offset.y, y0);
      const int32_t dx1 = MIN2(dr->offset.x + (int32_t)dr->extent.width, x1);
      const int32_t dy1 = MIN2(dr->offset.y + (int32_t)dr->extent.height, y1);
      if (sr->extent.width != dr->extent.width || sr->extent.height != dr->extent.height || src->mappings[m].flip_x ||
          src->mappings[m].flip_y || dx0 >= dx1 || dy0 >= dy1 || dx0 + ox < 0 || dy0 + oy < 0 || dx1 + ox > sw ||
          dy1 + oy > sh)
         return false;
      /* the block path takes it (twiddled on at least one end, the square part 8 x 8 or more) */
      const bool stw = src->surface.mem_layout == PVR_MEMLAYOUT_TWIDDLED, dtw = cmd->dst.mem_layout == PVR_MEMLAYOUT_TWIDDLED;
      if (!stw && !dtw)
         return false;
      if (stw && dtw && ((ox & 7) || (oy & 7)))
         return false;
   }
   uint32_t dbpp = 0, sbpp = 0;
   uint8_t *dst = apple_surface_ptr(device->ws, &cmd->dst, &dbpp);
   const uint8_t *sp = dst ? apple_surface_ptr(device->ws, &src->surface, &sbpp) : NULL;
   if (!dst || !sp || dbpp != sbpp || dbpp > 16)
      return false;
   for (uint32_t m = 0; m < src->mapping_count; m++) {
      const VkRect2D *sr = &src->mappings[m].src_rect, *dr = &src->mappings[m].dst_rect;
      const int32_t ox = sr->offset.x - dr->offset.x, oy = sr->offset.y - dr->offset.y;
      const int32_t dx0 = MAX2(dr->offset.x, x0), dy0 = MAX2(dr->offset.y, y0);
      const int32_t dx1 = MIN2(dr->offset.x + (int32_t)dr->extent.width, x1);
      const int32_t dy1 = MIN2(dr->offset.y + (int32_t)dr->extent.height, y1);
      if (!apple_copy_tw_blocks(dst, &cmd->dst, sp, &src->surface, dx0, dy0, dx1, dy1, ox, oy, dbpp)) {
         if (m)
            mesa_logw("apple-g4p: direct transfer refused after %u of %u rectangles (redone staged)", m,
                      src->mapping_count);
         return false;
      }
   }
   return true;
}

/*
 * 2026-12-20: a linear 8-bit UNORM blit of a whole square power-of-two twiddled surface to its half size (glperf's
 * 1024 -> 512, a mipmap level from the one above). Texel (2x + i, 2y + j) is at 4 * twiddle(x, y) + twiddle(i, j), so
 * destination texel k is the average of source texels 4k .. 4k + 3: one sequential pass, (a + b + c + d + 2) >> 2 per
 * byte, which is what the float filter gives at weight 0.5. Straight from the source mapping to the destination
 * mapping in one pass (the staged path read the source back in twiddled order from a 4 MiB copy: ~10 ms per 1024 ->
 * 512; 2027-01-01: through a 16 KiB thread buffer each way it was 632 blits/s in glperf, one pass 968, and the thread
 * buffers' alignment moved with unrelated thread-local data: 650 -> 578 on 12-27). G4P_NOBLITHALF=1: off.
 */
static void apple_half4(uint8_t *d, const uint8_t *s, size_t dtexels)
{
   size_t k = 0;
#if defined(__aarch64__)
   /*
    * a 16-byte load is one quad: widening low + high half gives texels 0 + 2 and 1 + 3 per channel, the two halves
    * added give the quad's sums (vld4 deinterleaving was 6x slower on the A8: 2.35 vs 0.40 ms per 1024 -> 512)
    */
   for (; k + 4 <= dtexels; k += 4, s += 64, d += 16) {
      const uint8x16_t q0 = vld1q_u8(s), q1 = vld1q_u8(s + 16), q2 = vld1q_u8(s + 32), q3 = vld1q_u8(s + 48);
      const uint64x2_t b0 = vreinterpretq_u64_u16(vaddl_u8(vget_low_u8(q0), vget_high_u8(q0)));
      const uint64x2_t b1 = vreinterpretq_u64_u16(vaddl_u8(vget_low_u8(q1), vget_high_u8(q1)));
      const uint64x2_t b2 = vreinterpretq_u64_u16(vaddl_u8(vget_low_u8(q2), vget_high_u8(q2)));
      const uint64x2_t b3 = vreinterpretq_u64_u16(vaddl_u8(vget_low_u8(q3), vget_high_u8(q3)));
      const uint16x8_t s01 =
         vaddq_u16(vreinterpretq_u16_u64(vzip1q_u64(b0, b1)), vreinterpretq_u16_u64(vzip2q_u64(b0, b1)));
      const uint16x8_t s23 =
         vaddq_u16(vreinterpretq_u16_u64(vzip1q_u64(b2, b3)), vreinterpretq_u16_u64(vzip2q_u64(b2, b3)));
      vst1q_u8(d, vcombine_u8(vrshrn_n_u16(s01, 2), vrshrn_n_u16(s23, 2)));
   }
#endif
   for (; k < dtexels; k++, s += 16, d += 4) {
      uint32_t t[4];
      memcpy(t, s, 16);
      const uint32_t lo = (t[0] & 0x00ff00ffu) + (t[1] & 0x00ff00ffu) + (t[2] & 0x00ff00ffu) + (t[3] & 0x00ff00ffu) +
                          0x00020002u;
      const uint32_t hi = ((t[0] >> 8) & 0x00ff00ffu) + ((t[1] >> 8) & 0x00ff00ffu) + ((t[2] >> 8) & 0x00ff00ffu) +
                          ((t[3] >> 8) & 0x00ff00ffu) + 0x00020002u;
      const uint32_t r = ((lo >> 2) & 0x00ff00ffu) | (((hi >> 2) & 0x00ff00ffu) << 8);
      memcpy(d, &r, 4);
   }
}

static bool apple_blit_half_direct(struct pvr_device *device, const struct pvr_transfer_cmd *cmd)
{
   if (g4p_opt(NOBLITHALF) || g4p_opt(XFERTIME) || cmd->source_count != 1 || cmd->sources[0].mapping_count != 1 ||
       (cmd->flags & (PVR_TRANSFER_CMD_FLAGS_FILL | PVR_TRANSFER_CMD_FLAGS_DSMERGE | PVR_TRANSFER_CMD_FLAGS_PICKD)))
      return false;
   const struct pvr_transfer_cmd_source *src = &cmd->sources[0];
   const struct pvr_transfer_cmd_surface *ss = &src->surface, *ds = &cmd->dst;
   if (src->filter != PVR_FILTER_LINEAR || ss->vk_format != ds->vk_format ||
       ss->mem_layout != PVR_MEMLAYOUT_TWIDDLED || ds->mem_layout != PVR_MEMLAYOUT_TWIDDLED || ss->depth > 1 ||
       ds->depth > 1 || MAX2(ss->sample_count, 1) != 1 || MAX2(ds->sample_count, 1) != 1 ||
       ss->width != ss->height || !util_is_power_of_two_nonzero(ss->width) || ss->width < 2 ||
       ds->width * 2 != ss->width || ds->height * 2 != ss->height)
      return false;
   const struct util_format_description *fd = util_format_description(vk_format_to_pipe_format(ss->vk_format));
   if (!fd || fd->layout != UTIL_FORMAT_LAYOUT_PLAIN || fd->colorspace != UTIL_FORMAT_COLORSPACE_RGB ||
       fd->nr_channels != 4 || fd->block.bits != 32)
      return false;
   for (unsigned i = 0; i < 4; i++)
      if (fd->channel[i].type != UTIL_FORMAT_TYPE_UNSIGNED || !fd->channel[i].normalized || fd->channel[i].size != 8)
         return false;
   const VkRect2D *sr = &src->mappings[0].src_rect, *dr = &src->mappings[0].dst_rect;
   if (src->mappings[0].flip_x || src->mappings[0].flip_y || sr->offset.x || sr->offset.y || dr->offset.x ||
       dr->offset.y || sr->extent.width != ss->width || sr->extent.height != ss->height ||
       dr->extent.width != ds->width || dr->extent.height != ds->height || cmd->scissor.offset.x > 0 ||
       cmd->scissor.offset.y > 0 ||
       cmd->scissor.offset.x + (int64_t)cmd->scissor.extent.width < (int64_t)ds->width ||
       cmd->scissor.offset.y + (int64_t)cmd->scissor.extent.height < (int64_t)ds->height)
      return false;
   uint32_t dbpp = 0, sbpp = 0;
   uint8_t *dst = apple_surface_ptr(device->ws, ds, &dbpp);
   const uint8_t *sp = dst ? apple_surface_ptr(device->ws, ss, &sbpp) : NULL;
   if (!dst || !sp || dbpp != 4 || sbpp != 4)
      return false;
   apple_half4(dst, sp, (size_t)ds->width * ds->height);
   return true;
}

/*
 * apple-g4p (2026-12-29): a depth / stencil resolve by its mode (VK_KHR_depth_stencil_resolve): a sample, the minimum,
 * the maximum or (depth only) the average of @ss samples of @t into @out. False: not a format this takes (then sample
 * 0, as before).
 */
static bool apple_resolve_zs_texel(enum pipe_format pf, unsigned bpp, enum pvr_resolve_op op, const uint8_t *t,
                                   unsigned ss, uint8_t *out)
{
   if (op >= PVR_RESOLVE_SAMPLE0) {
      const unsigned k = (unsigned)(op - PVR_RESOLVE_SAMPLE0) < ss ? (unsigned)(op - PVR_RESOLVE_SAMPLE0) : 0;
      memcpy(out, t + k * bpp, bpp);
      return true;
   }
   /* plain aspects only: a combined texel's aspect copies take the merge path (apple_cpu_transfer_staged) */
   const bool zf = pf == PIPE_FORMAT_Z32_FLOAT && bpp == 4;
   const bool s8 = pf == PIPE_FORMAT_S8_UINT && bpp == 1;
   const bool z16 = pf == PIPE_FORMAT_Z16_UNORM && bpp == 2;
   /* D24S8's depth bytes (3, G4P_D24) or X8_D24_UNORM_PACK32 (4, depth in bits 0..23; resolve depth_max / average) */
   const bool z24 = pf == PIPE_FORMAT_Z24X8_UNORM && (bpp == 3 || bpp == 4);
   if (!zf && !s8 && !z16 && !z24)
      return false;
   memcpy(out, t, bpp);
   if (z24) {
      uint32_t r = 0;
      uint64_t sum = 0;
      for (unsigned k = 0; k < ss; k++) {
         const uint32_t v = t[k * bpp] | t[k * bpp + 1] << 8 | (uint32_t)t[k * bpp + 2] << 16;
         sum += v;
         r = !k ? v : op == PVR_RESOLVE_MIN ? MIN2(r, v) : MAX2(r, v);
      }
      if (op == PVR_RESOLVE_BLEND)
         r = (uint32_t)((sum + ss / 2) / ss);
      out[0] = r, out[1] = r >> 8, out[2] = r >> 16;
      if (bpp == 4)
         out[3] = 0;
      return true;
   }
   if (z16) { /* unorm: the integers order as the depths; the average rounded to nearest */
      uint16_t v, r = 0;
      uint32_t sum = 0;
      for (unsigned k = 0; k < ss; k++) {
         memcpy(&v, t + k * bpp, 2);
         sum += v;
         r = !k ? v : op == PVR_RESOLVE_MIN ? MIN2(r, v) : MAX2(r, v);
      }
      if (op == PVR_RESOLVE_BLEND)
         r = (uint16_t)((sum + ss / 2) / ss);
      memcpy(out, &r, 2);
      return true;
   }
   if (zf) {
      float v, r = 0.0f;
      for (unsigned k = 0; k < ss; k++) {
         memcpy(&v, t + k * bpp, 4);
         r = !k ? v : op == PVR_RESOLVE_MIN ? MIN2(r, v) : op == PVR_RESOLVE_MAX ? MAX2(r, v) : r + v;
      }
      if (op == PVR_RESOLVE_BLEND)
         r /= ss;
      memcpy(out, &r, 4);
   }
   if (s8 && op != PVR_RESOLVE_BLEND) { /* stencil has no average: sample 0 stays */
      uint8_t r = t[0];
      for (unsigned k = 1; k < ss; k++)
         r = op == PVR_RESOLVE_MIN ? MIN2(r, t[k]) : MAX2(r, t[k]);
      out[0] = r;
   }
   return true;
}

static bool apple_cpu_transfer(struct pvr_device *device, const struct pvr_transfer_cmd *cmd)
{
   if (apple_blit_half_direct(device, cmd) || apple_cpu_transfer_direct(device, cmd))
      return true;
   struct apple_dst_stage st = { 0 };
   const int64_t t0 = g4p_opt(XFERTIME) ? os_time_get_nano() : 0;
   apple_t_src = apple_t_dstin = 0;
   const bool done = apple_cpu_transfer_staged(device, cmd, &st);
   const int64_t t1 = t0 ? os_time_get_nano() : 0;
   if (st.real && done)
      memcpy(st.real, st.buf, st.n);
   if (t0) /* G4P_XFERTIME=1: each CPU transfer's time (source staging / destination read-in / write-back) and size */
      mesa_loge("g4p xfer time: %.3f ms (src %.2f, dst in %.2f, loop %.2f, out %.2f), %ux%u -> %ux%u, flags %#x, "
                "%u sources, staged %" PRIu64 " B",
                (os_time_get_nano() - t0) / 1e6, apple_t_src / 1e6, apple_t_dstin / 1e6,
                (t1 - t0 - apple_t_src - apple_t_dstin) / 1e6, (os_time_get_nano() - t1) / 1e6, cmd->source_count ? cmd->sources[0].surface.width : 0,
                cmd->source_count ? cmd->sources[0].surface.height : 0, cmd->dst.width, cmd->dst.height, cmd->flags,
                cmd->source_count, st.n);
   return done;
}

/*
 * 2027-01-01: a compressed blit source (ETC2 / EAC / ASTC) decoded on the CPU into a linear RGBA float surface of its
 * texels, which the blit below reads like any float source (sRGB decoded to linear first, as a blit filters in linear):
 * the source as its block grid in a same-size uncompressed format (the twiddled grid is pow2(ceil(texels / block)),
 * pvr_image.c), each block through util's unpackers (ASTC: _mesa_unpack_astc_2d_ldr, RGBA8, sRGB-encoded for sRGB).
 * The surface and its texels stay valid until the next call (thread-local buffer). NULL: not handled.
 */
static const float *apple_decode_compressed(struct pvr_winsys *ws, const struct pvr_transfer_cmd_surface *surf,
                                            struct pvr_transfer_cmd_surface *out)
{
   static __thread float *buf;
   static __thread uint64_t cap;
   const enum pipe_format pf = vk_format_to_pipe_format(surf->vk_format);
   const struct util_format_description *d = util_format_description(pf);
   const unsigned bw = d->block.width, bh = d->block.height, bb = d->block.bits / 8;
   if (surf->mem_layout == PVR_MEMLAYOUT_3DTWIDDLED || surf->depth > 1 || MAX2(surf->sample_count, 1) != 1 ||
       (bb != 8 && bb != 16) || bw > 12 || bh > 12 || !surf->width || !surf->height)
      return NULL;
   struct pvr_transfer_cmd_surface bs = *surf;
   bs.width = DIV_ROUND_UP(surf->width, bw);
   bs.height = DIV_ROUND_UP(surf->height, bh);
   bs.stride = surf->mem_layout == PVR_MEMLAYOUT_LINEAR ? DIV_ROUND_UP(surf->stride, bw) : bs.width;
   bs.vk_format = bb == 8 ? VK_FORMAT_R32G32_UINT : VK_FORMAT_R32G32B32A32_UINT;
   uint32_t bpp = 0;
   const uint8_t *p = apple_surface_ptr(ws, &bs, &bpp);
   if (!p || bpp != bb)
      return NULL;
   const uint64_t n = (uint64_t)surf->width * surf->height * 4;
   if (n * sizeof(float) > (256ull << 20))
      return NULL;
   if (n > cap) {
      float *nb = realloc(buf, n * sizeof(float));
      if (!nb)
         return NULL;
      buf = nb;
      cap = n;
   }
   const bool astc = d->layout == UTIL_FORMAT_LAYOUT_ASTC, etc = d->layout == UTIL_FORMAT_LAYOUT_ETC;
   enum pipe_format epf = util_format_is_srgb(pf) ? PIPE_FORMAT_R8G8B8A8_SRGB : PIPE_FORMAT_R8G8B8A8_UNORM;
   unsigned ebpp = 4;
   switch (pf) {
   case PIPE_FORMAT_ETC2_R11_UNORM: epf = PIPE_FORMAT_R16_UNORM; ebpp = 2; break;
   case PIPE_FORMAT_ETC2_R11_SNORM: epf = PIPE_FORMAT_R16_SNORM; ebpp = 2; break;
   case PIPE_FORMAT_ETC2_RG11_UNORM: epf = PIPE_FORMAT_R16G16_UNORM; break;
   case PIPE_FORMAT_ETC2_RG11_SNORM: epf = PIPE_FORMAT_R16G16_SNORM; break;
   default: break;
   }
   if (!astc && !etc)
      return NULL;
   const enum pipe_format rgba8 = util_format_is_srgb(pf) ? PIPE_FORMAT_R8G8B8A8_SRGB : PIPE_FORMAT_R8G8B8A8_UNORM;
   uint8_t px8[12 * 12 * 4];
   float px[12 * 12 * 4];
   for (uint32_t by = 0; by < bs.height; by++)
      for (uint32_t bx = 0; bx < bs.width; bx++) {
         const uint8_t *blk = p + apple_texel(&bs, bx, by) * bb;
         if (astc && !util_format_is_srgb(pf)) {
            /* FP16, the ASTC default decode: 8 bits fell short of 10-bit destinations (a2r10g10b10_snorm linear) */
            uint16_t h[12 * 12 * 4];
            _mesa_unpack_astc_block_f16(h, blk, pf);
            for (unsigned i = 0; i < bw * bh * 4; i++)
               px[i] = _mesa_half_to_float(h[i]);
         } else if (astc) {
            _mesa_unpack_astc_2d_ldr(px8, bw * 4, blk, bb, bw, bh, pf);
            util_format_unpack_rgba_rect(rgba8, px, bw * 16, px8, bw * 4, bw, bh);
         } else if (etc) {
            /* util's ETC2 / EAC entries are not decoders (only ETC1's is): Mesa's ETC2 / EAC decoder, RGBA8 (sRGB
             * encoded for the sRGB forms) or 16-bit unorm / snorm R / RG for EAC, then to floats */
            _mesa_unpack_etc2_format(px8, bw * ebpp, blk, bb, bw, bh, pf, false);
            util_format_unpack_rgba_rect(epf, px, bw * 16, px8, bw * ebpp, bw, bh);
         } else {
            return NULL;
         }
         for (unsigned y = 0; y < bh && by * bh + y < surf->height; y++) {
            const unsigned w = MIN2(bw, surf->width - bx * bw);
            memcpy(buf + ((uint64_t)(by * bh + y) * surf->width + bx * bw) * 4, px + y * bw * 4, w * 4 * sizeof(float));
         }
      }
   *out = *surf;
   out->vk_format = VK_FORMAT_R32G32B32A32_SFLOAT;
   out->mem_layout = PVR_MEMLAYOUT_LINEAR;
   out->stride = surf->width;
   out->sample_count = 1;
   return buf;
}

static bool apple_cpu_transfer_staged(struct pvr_device *device, const struct pvr_transfer_cmd *cmd,
                                      struct apple_dst_stage *st)
{
   if (g4p_opt(SYNCDBG))
      mesa_loge("g4p xfer: device %p flags %#x sources %u scissor %d,%d %ux%u", (void *)device, cmd->flags,
                cmd->source_count, cmd->scissor.offset.x, cmd->scissor.offset.y, cmd->scissor.extent.width,
                cmd->scissor.extent.height);
   struct pvr_winsys *ws = device->ws;
   uint32_t dbpp = 0, sbpp = 0;
   uint8_t *dst = apple_stage_dest(st, cmd, apple_surface_ptr(ws, &cmd->dst, &dbpp));
   const enum pipe_format dpf = vk_format_to_pipe_format(cmd->dst.vk_format);
   const struct util_format_description *dd = util_format_description(dpf);

   /* depth / stencil merges: fills of a combined depth-stencil format only (one aspect of it, below) */
   const bool merge = cmd->flags & PVR_TRANSFER_CMD_FLAGS_DSMERGE;
   /* 9.69: single-source merges (one aspect into the combined format) are the aspect copies below */
   if (!dst || dbpp > 16 || (merge && !(cmd->flags & PVR_TRANSFER_CMD_FLAGS_FILL) && cmd->source_count != 1) ||
       ((cmd->flags & PVR_TRANSFER_CMD_FLAGS_PICKD) && !merge))
      return false;
   const int32_t x0 = MAX2(cmd->scissor.offset.x, 0), y0 = MAX2(cmd->scissor.offset.y, 0);
   const int32_t x1 = MIN2(cmd->scissor.offset.x + (int32_t)cmd->scissor.extent.width, (int32_t)cmd->dst.width);
   const int32_t y1 = MIN2(cmd->scissor.offset.y + (int32_t)cmd->scissor.extent.height, (int32_t)cmd->dst.height);

   /*
    * 2026-12-29: a merge with a source and FILL (a depth / stencil resolve whose attachment clears the other aspect,
    * pvr_copy_or_resolve_depth_stencil_region clear_complement): the aspect copy below, the other aspect filled
    */
   const bool fill_other = merge && cmd->source_count == 1 && (cmd->flags & PVR_TRANSFER_CMD_FLAGS_FILL);
   if ((cmd->flags & PVR_TRANSFER_CMD_FLAGS_FILL) && !fill_other) {
      uint8_t texel[16] = { 0 };
      if (cmd->source_count)
         return false;
      if (util_format_is_depth_or_stencil(dpf)) {
         const bool z = util_format_has_depth(dd), st = util_format_has_stencil(dd);
         if (z && st) {
            /*
             * 9.69: Z32_FLOAT_S8X24 (the A8's D32S8: f32 depth, then the stencil byte): both, or with DSMERGE only
             * the aspect PICKD names (depth) or the other one (stencil), the rest of each texel kept
             */
            /* 2026-12-30 (G4P_D24): Z24_UNORM_S8_UINT, depth in bytes 0..2 (unorm), stencil in byte 3 */
            const bool z24 = dpf == PIPE_FORMAT_Z24_UNORM_S8_UINT && dbpp == 4;
            if (dpf != PIPE_FORMAT_Z32_FLOAT_S8X24_UINT && !z24)
               return false;
            const bool wz = !merge || (cmd->flags & PVR_TRANSFER_CMD_FLAGS_PICKD), ws8 = !merge || !wz;
            const uint8_t s8 = cmd->clear_color[1].ui;
            uint8_t zb[4];
            if (z24)
               util_format_pack_z_float(PIPE_FORMAT_Z24X8_UNORM, zb, &cmd->clear_color[0].f, 1);
            else
               memcpy(zb, &cmd->clear_color[0].f, 4);
            for (int32_t y = y0; y < y1; y++)
               for (int32_t x = x0; x < x1; x++)
                  for (unsigned smp = 0; smp < MAX2(cmd->dst.sample_count, 1); smp++) {
                     uint8_t *t = dst + (apple_texel(&cmd->dst, x, y) + smp) * dbpp;
                     if (wz)
                        memcpy(t, zb, z24 ? 3 : 4);
                     if (ws8)
                        t[z24 ? 3 : 4] = s8;
                  }
            apple_tex3d_probe(&cmd->dst, dst, dbpp);
            return true;
         }
         if (merge)
            return false;
         if (z)
            util_format_pack_z_float(dpf, texel, &cmd->clear_color[0].f, 1);
         else {
            const uint8_t s8 = cmd->clear_color[1].ui;
            util_format_pack_s_8uint(dpf, texel, &s8, 1);
         }
      } else if (util_format_is_pure_integer(dpf)) {
         uint32_t c[4];
         for (unsigned i = 0; i < 4; i++)
            c[i] = cmd->clear_color[i].ui;
         util_format_pack_rgba(dpf, texel, c, 1);
      } else if (util_format_is_scaled(dpf)) {
         /*
          * 2026-12-02: USCALED / SSCALED clear values come as integers (the CTS gives them in uint32 / int32, its
          * channel class for scaled is integer, and checks the stored integers)
          */
         const bool sgn = dd->channel[util_format_get_first_non_void_channel(dpf)].type == UTIL_FORMAT_TYPE_SIGNED;
         float c[4];
         for (unsigned i = 0; i < 4; i++)
            c[i] = sgn ? (float)cmd->clear_color[i].i : (float)cmd->clear_color[i].ui;
         util_format_pack_rgba(dpf, texel, c, 1);
      } else {
         float c[4];
         for (unsigned i = 0; i < 4; i++)
            c[i] = cmd->clear_color[i].f;
         util_format_pack_rgba(dpf, texel, c, 1);
      }
      /*
       * 2026-12-10: every sample of a multisampled (linear) surface, which apple_texel() addresses at sample 0 with the
       * samples next to each other; only sample 0 was filled (Vulkan image_clearing clear_color_attachment
       * multiple_layers *_sample_count_4: the deferred fills of layers past 0 resolved to a quarter of the colour)
       */
      const unsigned fill_samples = MAX2(cmd->dst.sample_count, 1);
      for (int32_t y = y0; y < y1; y++)
         for (int32_t x = x0; x < x1; x++)
            for (unsigned smp = 0; smp < fill_samples; smp++)
               memcpy(dst + (apple_texel(&cmd->dst, x, y) + smp) * dbpp, texel, dbpp);
      apple_tex3d_probe(&cmd->dst, dst, dbpp);
      return true;
   }

   if (cmd->source_count != 1)
      return false;
   const struct pvr_transfer_cmd_source *src = &cmd->sources[0];
   /* 2027-01-01: a compressed blit source as its decoded texels (apple_decode_compressed) */
   struct pvr_transfer_cmd_source apple_dec_src;
   const float *apple_dec = NULL;
   if (vk_format_is_compressed(src->surface.vk_format) && !vk_format_is_compressed(cmd->dst.vk_format) &&
       !g4p_opt(NOBLITDECODE)) {
      apple_dec_src = *src;
      apple_dec = apple_decode_compressed(ws, &src->surface, &apple_dec_src.surface);
      if (!apple_dec)
         return false;
      src = &apple_dec_src;
      sbpp = 16;
   }
   const uint8_t *sp = apple_dec ? (const uint8_t *)apple_dec
                                 : apple_stage_source(&src->surface, apple_surface_ptr(ws, &src->surface, &sbpp));
   const enum pipe_format spf = vk_format_to_pipe_format(src->surface.vk_format);
   if (!sp || sbpp > 16)
      return false;
   const bool same = spf == dpf;
   const bool depth = util_format_is_depth_or_stencil(spf) || util_format_is_depth_or_stencil(dpf);
   const bool integer = util_format_is_pure_integer(spf) || util_format_is_pure_integer(dpf);
   /*
    * 9.69: one aspect into / out of the A8's combined depth / stencil format (D24S8 and D32FS8 are both
    * Z32_FLOAT_S8X24: float depth in bytes 0..3, stencil in byte 4): Zink uploads and reads back depth and stencil
    * separately (GLES3 texture.shadow / format.sized d24_unorm_s8_uint, d32f_s8: 'transfer not done on the CPU').
    * Texel for texel, no scaling (aspect copies are 1:1); the other aspect is kept.
    */
   const bool z24_dst = dpf == PIPE_FORMAT_Z24_UNORM_S8_UINT && dbpp == 4, z24_src = spf == PIPE_FORMAT_Z24_UNORM_S8_UINT && sbpp == 4;
   const bool zs_dst = (dpf == PIPE_FORMAT_Z32_FLOAT_S8X24_UINT && dbpp == 8) || z24_dst;
   const bool zs_src = (spf == PIPE_FORMAT_Z32_FLOAT_S8X24_UINT && sbpp == 8) || z24_src;
   /*
    * 2026-12-30 (G4P_D24): D24S8 is Z24_UNORM_S8_UINT (4 bytes: depth bytes 0..2, stencil byte 3); its depth aspect is
    * X8_D24 (Z24X8_UNORM), the same bytes, so the aspects are byte ranges as for Z32_FLOAT_S8X24
    */
   const unsigned zb_len = z24_dst || z24_src ? 3 : 4, s8_at = z24_dst || z24_src ? 3 : 4;
   const enum pipe_format zplain = z24_dst || z24_src ? PIPE_FORMAT_Z24X8_UNORM : PIPE_FORMAT_Z32_FLOAT;
   int zs_off = -1, zs_len = 0, zs_soff = 0;
   if (g4p_opt(ZSDBG))
      mesa_loge("g4p zs: %s -> %s, bpp %u -> %u, flags %#x", util_format_name(spf), util_format_name(dpf), sbpp, dbpp,
                cmd->flags);
   if (merge && (!(cmd->flags & PVR_TRANSFER_CMD_FLAGS_FILL) || fill_other) && zs_dst) {
      /* a merge: PICKD takes the depth from the source, otherwise the stencil; the source plain or combined */
      const bool pd = cmd->flags & PVR_TRANSFER_CMD_FLAGS_PICKD;
      zs_off = pd ? 0 : s8_at, zs_len = pd ? zb_len : 1;
      zs_soff = zs_src ? zs_off : 0;
      if (z24_dst != z24_src && zs_src)
         return false;
      /* a plain source: S8 (1 byte), Z32_FLOAT (4) or X8_D24 (4 bytes, depth in 0..2) */
      if ((!zs_src && !(sbpp == (unsigned)zs_len || (pd && z24_dst && spf == PIPE_FORMAT_Z24X8_UNORM && sbpp == 4))) ||
          (zs_src && sbpp != dbpp))
         return false;
   } else if (merge && !(cmd->flags & PVR_TRANSFER_CMD_FLAGS_FILL)) {
      return false;
   } else if (depth && !same) {
      /*
       * 2026-12-30: a colour format on the other side is a bit copy of one aspect (VK_KHR_maintenance8 depth /
       * stencil <-> colour copies): 4 bytes = the depth aspect (D32_SFLOAT or X8_D24), 1 byte = the stencil aspect
       * (CTS api.ds_color_copy d32_sfloat_s8_uint <-> r32 / r8, 'transfer not done on the CPU' or a wrong byte)
       */
      const bool scol = !util_format_is_depth_or_stencil(spf), dcol = !util_format_is_depth_or_stencil(dpf);
      if (zs_dst && (spf == zplain || scol) && sbpp == 4)
         zs_off = 0, zs_len = zb_len, zs_soff = 0;
      else if (zs_dst && (spf == PIPE_FORMAT_S8_UINT || scol) && sbpp == 1)
         zs_off = s8_at, zs_len = 1, zs_soff = 0;
      else if (zs_src && (dpf == zplain || dcol) && dbpp == 4)
         zs_off = 0, zs_len = zb_len, zs_soff = 0;
      else if (zs_src && (dpf == PIPE_FORMAT_S8_UINT || dcol) && dbpp == 1)
         zs_off = 0, zs_len = 1, zs_soff = s8_at;
   }
   if (zs_off >= 0) {
      const int32_t sw0 = src->surface.width, sh0 = src->surface.height;
      const unsigned zss = MAX2(src->surface.sample_count, 1), zds = MAX2(cmd->dst.sample_count, 1);
      for (uint32_t m = 0; m < src->mapping_count; m++) {
         const VkRect2D *sr = &src->mappings[m].src_rect, *dr = &src->mappings[m].dst_rect;
         if (sr->extent.width != dr->extent.width || sr->extent.height != dr->extent.height || src->mappings[m].flip_x ||
             src->mappings[m].flip_y)
            return false;
         for (int32_t y = MAX2(dr->offset.y, y0); y < MIN2(dr->offset.y + (int32_t)dr->extent.height, y1); y++)
            for (int32_t x = MAX2(dr->offset.x, x0); x < MIN2(dr->offset.x + (int32_t)dr->extent.width, x1); x++) {
               const int32_t sx = CLAMP(sr->offset.x + x - dr->offset.x, 0, sw0 - 1);
               const int32_t sy = CLAMP(sr->offset.y + y - dr->offset.y, 0, sh0 - 1);
               const uint8_t *t = sp + apple_texel(&src->surface, sx, sy) * sbpp;
               uint8_t *dp = dst + apple_texel(&cmd->dst, x, y) * dbpp;
               /* 2026-12-29: a multisampled source into one sample: the aspect resolved by the mode, not sample 0 */
               uint8_t rv[4];
               const uint8_t *val = t + zs_soff;
               if (zss > 1 && zds == 1 && zss <= 16) {
                  uint8_t smp[16 * 4];
                  for (unsigned k = 0; k < zss; k++)
                     memcpy(smp + k * zs_len, t + k * sbpp + zs_soff, zs_len);
                  if (apple_resolve_zs_texel(zs_len == 4   ? PIPE_FORMAT_Z32_FLOAT
                                             : zs_len == 3 ? PIPE_FORMAT_Z24X8_UNORM
                                                           : PIPE_FORMAT_S8_UINT,
                                             zs_len, src->resolve_op, smp, zss, rv))
                     val = rv;
               }
               /*
                * 2026-12-30: multisampled into multisampled (same count): every sample, not sample 0 only (CTS
                * copy_and_blit depth_stencil_msaa_copy *_S_4_bit: sample 1's stencil stayed 0)
                */
               if (zss > 1 && zss == zds) {
                  for (unsigned k = 1; k < zss; k++) {
                     const uint8_t *tk = t + k * sbpp + zs_soff;
                     uint8_t *dk = dp + k * dbpp;
                     if (zs_dst) {
                        memcpy(dk + zs_off, tk, zs_len);
                     } else {
                        memcpy(dk, tk, zs_len);
                        if (zs_len == 3 && dbpp == 4)
                           dk[3] = 0;
                     }
                  }
               }
               if (zs_dst) {
                  memcpy(dp + zs_off, val, zs_len); /* into the combined texel, the other aspect kept */
                  if (fill_other) {
                     if (zs_off && z24_dst) {
                        uint8_t zb[4];
                        util_format_pack_z_float(PIPE_FORMAT_Z24X8_UNORM, zb, &cmd->clear_color[0].f, 1);
                        memcpy(dp, zb, 3);
                     } else if (zs_off) {
                        memcpy(dp, &cmd->clear_color[0].f, 4);
                     } else {
                        dp[s8_at] = (uint8_t)cmd->clear_color[1].ui;
                     }
                  }
               } else {
                  memcpy(dp, val, zs_len);
                  if (zs_len == 3 && dbpp == 4)
                     dp[3] = 0; /* X8_D24's unused byte */
               }
            }
      }
      apple_tex3d_probe(&cmd->dst, dst, dbpp);
      return true;
   }
   if (depth && !same)
      return false;
   const unsigned ss = MAX2(src->surface.sample_count, 1), ds = MAX2(cmd->dst.sample_count, 1);
   const bool linear = src->filter == PVR_FILTER_LINEAR && !depth && !integer && ss == 1;
   const int32_t sw = src->surface.width, sh = src->surface.height;
   /*
    * 2026-12-02: a linear blit from a 3D source also filters between its slices: z_position is the source slice
    * range's midpoint for this destination slice (pvr_blit.c), so the two nearest slices are blended by its fraction
    * (CTS blit_image 3d *_linear: the slice at floor(z) alone failed).
    */
   const int32_t sd = (int32_t)MAX3(src->surface.depth, src->surface.apple_z_slices, 1);
   const bool lz = linear && sd > 1 && apple_texel_z_ok(&src->surface);
   const float gz = (src->surface.apple_z_set ? src->surface.apple_z : src->surface.z_position) - 0.5f;
   const int32_t iz = (int32_t)floorf(gz);
   const float wz = lz ? gz - iz : 0.0f;
   const int32_t zl[2] = { CLAMP(iz, 0, sd - 1), CLAMP(iz + 1, 0, sd - 1) };
   /* 2026-12-03: same-format 8-bit UNORM (every channel, no sRGB) blits filter bytes */
   bool unorm8 = linear && same && !lz && sbpp <= 16;
   {
      const struct util_format_description *sd8 = util_format_description(spf);
      unorm8 = unorm8 && sd8 && sd8->layout == UTIL_FORMAT_LAYOUT_PLAIN && sd8->colorspace == UTIL_FORMAT_COLORSPACE_RGB &&
               sd8->block.bits == 8u * sd8->nr_channels;
      for (unsigned i = 0; unorm8 && i < sd8->nr_channels; i++)
         unorm8 = sd8->channel[i].type == UTIL_FORMAT_TYPE_UNSIGNED && sd8->channel[i].normalized &&
                  sd8->channel[i].size == 8;
   }

   for (uint32_t m = 0; m < src->mapping_count; m++) {
      const VkRect2D *sr = &src->mappings[m].src_rect, *dr = &src->mappings[m].dst_rect;
      const int32_t dx0 = MAX2(dr->offset.x, x0), dy0 = MAX2(dr->offset.y, y0);
      const int32_t dx1 = MIN2(dr->offset.x + (int32_t)dr->extent.width, x1);
      const int32_t dy1 = MIN2(dr->offset.y + (int32_t)dr->extent.height, y1);
      if (!dr->extent.width || !dr->extent.height)
         continue;
      /*
       * 2026-12-03: a 1:1 copy of the same format (no scaling, no flip, single-sampled): integer coordinates, a row
       * memcpy when both ends are linear, else one address each and the texel's bytes (the general loop below took
       * ~65 ns a texel in float coordinates: tools/glperf upload / readback ~57 MB/s).
       */
      if (same && !lz && ss == 1 && ds == 1 && sr->extent.width == dr->extent.width &&
          sr->extent.height == dr->extent.height && !src->mappings[m].flip_x && !src->mappings[m].flip_y) {
         const int32_t ox = sr->offset.x - dr->offset.x, oy = sr->offset.y - dr->offset.y;
         const bool rows = src->surface.mem_layout == PVR_MEMLAYOUT_LINEAR &&
                           cmd->dst.mem_layout == PVR_MEMLAYOUT_LINEAR;
         if (dbpp == sbpp && dx0 + ox >= 0 && dx1 + ox <= sw && dy0 + oy >= 0 &&
             dy1 + oy <= sh &&
             apple_copy_tw_blocks(dst, &cmd->dst, sp, &src->surface, dx0, dy0, dx1, dy1, ox, oy, dbpp))
            continue;
         for (int32_t dy = dy0; dy < dy1; dy++) {
            const int32_t sy = CLAMP(dy + oy, 0, sh - 1);
            if (rows && dx0 + ox >= 0 && dx1 + ox <= sw) {
               memcpy(dst + apple_texel(&cmd->dst, dx0, dy) * dbpp, sp + apple_texel(&src->surface, dx0 + ox, sy) * sbpp,
                      (size_t)(dx1 - dx0) * dbpp);
               continue;
            }
            struct apple_addr da, sa;
            if (apple_addr_init(&da, &cmd->dst) && apple_addr_init(&sa, &src->surface)) {
               const uint64_t drow = apple_addr_row(&da, dy), srow = apple_addr_row(&sa, sy);
               for (int32_t dx = dx0; dx < dx1; dx++) {
                  const int32_t sx = CLAMP(dx + ox, 0, sw - 1);
                  apple_copy_texel(dst + (drow + apple_addr_col(&da, dx)) * dbpp,
                                   sp + (srow + apple_addr_col(&sa, sx)) * sbpp, dbpp);
               }
               continue;
            }
            for (int32_t dx = dx0; dx < dx1; dx++) {
               const int32_t sx = CLAMP(dx + ox, 0, sw - 1);
               memcpy(dst + apple_texel(&cmd->dst, dx, dy) * dbpp, sp + apple_texel(&src->surface, sx, sy) * sbpp, dbpp);
            }
         }
         continue;
      }
      /*
       * 2026-12-20: the 8-bit UNORM filtered blit (same format, single-sampled, 2D) with each column's two source
       * offsets and weights and each row's computed once (apple_texel per tap was ~318 ns a pixel: glperf 1024 ->
       * 512 blit 85 ms); the same float filter and rounding as below. G4P_NOBLITFAST=1: off.
       */
      struct apple_addr bda, bsa;
      const int32_t bw = dx1 - dx0;
      if (linear && unorm8 && !lz && ss == 1 && ds == 1 && dx0 < dx1 && dy0 < dy1 &&
          sbpp <= 16 && bw <= 16384 && !g4p_opt(NOBLITFAST) && apple_addr_init(&bda, &cmd->dst) &&
          apple_addr_init(&bsa, &src->surface)) {
         uint64_t *col = malloc(sizeof(uint64_t) * 2 * bw + sizeof(float) * bw);
         if (col) {
            float *cw = (float *)(col + 2 * bw);
            for (int32_t dx = dx0; dx < dx1; dx++) {
               float u = (dx - dr->offset.x + 0.5f) / dr->extent.width;
               if (src->mappings[m].flip_x)
                  u = 1.0f - u;
               const float gx = sr->offset.x + u * sr->extent.width - 0.5f;
               const int32_t ix = (int32_t)floorf(gx);
               cw[dx - dx0] = gx - ix;
               col[2 * (dx - dx0)] = apple_addr_col(&bsa, CLAMP(ix, 0, sw - 1)) * sbpp;
               col[2 * (dx - dx0) + 1] = apple_addr_col(&bsa, CLAMP(ix + 1, 0, sw - 1)) * sbpp;
            }
            /*
             * 2026-12-20: every column weight 0.5 (an exact 2x reduction: glGenerateMipmap's levels, glperf's 1024 -> 512):
             * with row weight 0.5 too the float filter below gives floor((a + b + c + d) / 4 + 0.5) exactly (every
             * product and sum is exact), i.e. (a + b + c + d + 2) >> 2: the same bytes in integers, 4-byte texels two
             * channels per 32-bit word. G4P_NOBLITHALF=1: always the float filter.
             */
            bool halves = !g4p_opt(NOBLITHALF) && (dbpp & 3) == 0;
            for (int32_t c = 0; c < bw && halves; c++)
               halves = cw[c] == 0.5f;
            for (int32_t dy = dy0; dy < dy1; dy++) {
               float v = (dy - dr->offset.y + 0.5f) / dr->extent.height;
               if (src->mappings[m].flip_y)
                  v = 1.0f - v;
               const float gy = sr->offset.y + v * sr->extent.height - 0.5f;
               const int32_t iy = (int32_t)floorf(gy);
               const float wy = gy - iy;
               const uint8_t *r0 = sp + apple_addr_row(&bsa, CLAMP(iy, 0, sh - 1)) * sbpp;
               const uint8_t *r1 = sp + apple_addr_row(&bsa, CLAMP(iy + 1, 0, sh - 1)) * sbpp;
               const uint64_t drow = apple_addr_row(&bda, dy);
               if (halves && wy == 0.5f) {
                  for (int32_t dx = dx0; dx < dx1; dx++) {
                     const unsigned c = dx - dx0;
                     uint8_t *dp = dst + (drow + apple_addr_col(&bda, dx)) * dbpp;
                     for (unsigned i = 0; i < dbpp; i += 4) {
                        uint32_t t0, t1, t2, t3;
                        memcpy(&t0, r0 + col[2 * c] + i, 4);
                        memcpy(&t1, r0 + col[2 * c + 1] + i, 4);
                        memcpy(&t2, r1 + col[2 * c] + i, 4);
                        memcpy(&t3, r1 + col[2 * c + 1] + i, 4);
                        const uint32_t lo = (t0 & 0x00ff00ffu) + (t1 & 0x00ff00ffu) + (t2 & 0x00ff00ffu) +
                                            (t3 & 0x00ff00ffu) + 0x00020002u;
                        const uint32_t hi = ((t0 >> 8) & 0x00ff00ffu) + ((t1 >> 8) & 0x00ff00ffu) +
                                            ((t2 >> 8) & 0x00ff00ffu) + ((t3 >> 8) & 0x00ff00ffu) + 0x00020002u;
                        const uint32_t r = ((lo >> 2) & 0x00ff00ffu) | (((hi >> 2) & 0x00ff00ffu) << 8);
                        memcpy(dp + i, &r, 4);
                     }
                  }
                  continue;
               }
#if defined(__aarch64__)
               /*
                * 2027-01-01: 4-byte texels, the four channels in one vector: the same fused multiply-adds in the same
                * order as the scalar loop below (which the compiler contracts to fmadd), so the same bytes; glperf's
                * 1024 -> 512 blit with the 2x path off ran 70 blits/s through the scalar loop. G4P_NOBLITNEON=1: off.
                */
               if (dbpp == 4 && sbpp == 4 && !g4p_opt(NOBLITNEON)) {
                  const float32x4_t half = vdupq_n_f32(0.5f), zero = vdupq_n_f32(0.0f), top = vdupq_n_f32(255.0f);
                  for (int32_t dx = dx0; dx < dx1; dx++) {
                     const unsigned c = dx - dx0;
                     const float wx = cw[c];
                     const float w0 = (1.0f - wx) * (1.0f - wy), w1 = wx * (1.0f - wy), w2 = (1.0f - wx) * wy,
                                 w3 = wx * wy;
                     uint32_t q[4];
                     memcpy(&q[0], r0 + col[2 * c], 4);
                     memcpy(&q[1], r0 + col[2 * c + 1], 4);
                     memcpy(&q[2], r1 + col[2 * c], 4);
                     memcpy(&q[3], r1 + col[2 * c + 1], 4);
                     const uint8x16_t bytes = vreinterpretq_u8_u32(vld1q_u32(q));
                     const uint16x8_t lo = vmovl_u8(vget_low_u8(bytes)), hi = vmovl_u8(vget_high_u8(bytes));
                     const float32x4_t f0 = vcvtq_f32_u32(vmovl_u16(vget_low_u16(lo)));
                     const float32x4_t f1 = vcvtq_f32_u32(vmovl_u16(vget_high_u16(lo)));
                     const float32x4_t f2 = vcvtq_f32_u32(vmovl_u16(vget_low_u16(hi)));
                     const float32x4_t f3 = vcvtq_f32_u32(vmovl_u16(vget_high_u16(hi)));
                     float32x4_t b = vfmaq_n_f32(zero, f0, w0);
                     b = vfmaq_n_f32(b, f1, w1);
                     b = vfmaq_n_f32(b, f2, w2);
                     b = vfmaq_n_f32(b, f3, w3);
                     b = vminq_f32(vmaxq_f32(vaddq_f32(b, half), zero), top);
                     const uint16x4_t n16 = vmovn_u32(vcvtq_u32_f32(b));
                     const uint8x8_t n8 = vmovn_u16(vcombine_u16(n16, n16));
                     const uint32_t r = vget_lane_u32(vreinterpret_u32_u8(n8), 0);
                     memcpy(dst + (drow + apple_addr_col(&bda, dx)) * dbpp, &r, 4);
                  }
                  continue;
               }
#endif
               for (int32_t dx = dx0; dx < dx1; dx++) {
                  const unsigned c = dx - dx0;
                  const float wx = cw[c];
                  const float w[4] = { (1.0f - wx) * (1.0f - wy), wx * (1.0f - wy), (1.0f - wx) * wy, wx * wy };
                  const uint8_t *t[4] = { r0 + col[2 * c], r0 + col[2 * c + 1], r1 + col[2 * c], r1 + col[2 * c + 1] };
                  uint8_t *dp = dst + (drow + apple_addr_col(&bda, dx)) * dbpp;
                  for (unsigned i = 0; i < dbpp; i++) {
                     float b = 0.0f;
                     for (unsigned k = 0; k < 4; k++)
                        b += w[k] * t[k][i];
                     dp[i] = (uint8_t)CLAMP(b + 0.5f, 0.0f, 255.0f);
                  }
               }
            }
            free(col);
            continue;
         }
      }
      for (int32_t dy = dy0; dy < dy1; dy++) {
         float v = (dy - dr->offset.y + 0.5f) / dr->extent.height;
         if (src->mappings[m].flip_y)
            v = 1.0f - v;
         const float fy = sr->offset.y + v * sr->extent.height;
         for (int32_t dx = dx0; dx < dx1; dx++) {
            float u = (dx - dr->offset.x + 0.5f) / dr->extent.width;
            if (src->mappings[m].flip_x)
               u = 1.0f - u;
            const float fx = sr->offset.x + u * sr->extent.width;
            uint8_t *dp = dst + apple_texel(&cmd->dst, dx, dy) * dbpp;
            if (!linear) {
               const int32_t sx = CLAMP((int32_t)floorf(fx), 0, sw - 1), sy = CLAMP((int32_t)floorf(fy), 0, sh - 1);
               const uint8_t *t = sp + apple_texel(&src->surface, sx, sy) * sbpp;
               if (ss > 1 || ds > 1) {
                  /* multisampled ends: a resolve averages the samples (integers: sample 0), else sample for sample */
                  if (ss > 1 && ds == 1 && depth && same &&
                      apple_resolve_zs_texel(spf, sbpp, src->resolve_op, t, ss, dp))
                     continue;
                  if (ss > 1 && ds == 1 && !integer && !depth) {
                     float acc[4] = { 0, 0, 0, 0 }, c[4];
                     for (unsigned k = 0; k < ss; k++) {
                        util_format_unpack_rgba(spf, c, t + k * sbpp, 1);
                        for (unsigned i = 0; i < 4; i++)
                           acc[i] += c[i] / ss;
                     }
                     util_format_pack_rgba(dpf, dp, acc, 1);
                  } else {
                     for (unsigned k = 0; k < ds; k++) {
                        const uint8_t *tk = t + (ss == ds ? k : 0) * sbpp;
                        if (same) {
                           memcpy(dp + k * dbpp, tk, dbpp);
                        } else {
                           uint32_t c[4];
                           util_format_unpack_rgba(spf, c, tk, 1);
                           util_format_pack_rgba(dpf, dp + k * dbpp, c, 1);
                        }
                     }
                  }
                  continue;
               }
               if (same) {
                  memcpy(dp, t, dbpp);
               } else {
                  uint32_t c[4];
                  util_format_unpack_rgba(spf, c, t, 1);
                  util_format_pack_rgba(dpf, dp, c, 1);
               }
               continue;
            }
            const float gx = fx - 0.5f, gy = fy - 0.5f;
            const int32_t ix = (int32_t)floorf(gx), iy = (int32_t)floorf(gy);
            const float wx = gx - ix, wy = gy - iy;
            if (unorm8) {
               /* 2026-12-03: 8-bit UNORM, same format: the bytes filtered directly (unpack / filter / pack per tap
                * was ~97 ms per 1024 -> 512 blit), rounded as util_format packs */
               float b[16] = { 0 };
               for (unsigned k = 0; k < 4; k++) {
                  const int32_t sx = CLAMP(ix + (int32_t)(k & 1), 0, sw - 1), sy = CLAMP(iy + (int32_t)(k >> 1), 0, sh - 1);
                  const float w = (k & 1 ? wx : 1.0f - wx) * (k >> 1 ? wy : 1.0f - wy);
                  const uint8_t *t = sp + apple_texel(&src->surface, sx, sy) * sbpp;
                  for (unsigned i = 0; i < sbpp; i++)
                     b[i] += w * t[i];
               }
               for (unsigned i = 0; i < dbpp; i++)
                  dp[i] = (uint8_t)CLAMP(b[i] + 0.5f, 0.0f, 255.0f);
               continue;
            }
            float acc[4] = { 0, 0, 0, 0 };
            for (unsigned l = 0; l < (lz ? 2u : 1u); l++) {
               const float wl = !lz ? 1.0f : l ? wz : 1.0f - wz;
               for (unsigned k = 0; k < 4; k++) {
                  const int32_t sx = CLAMP(ix + (int32_t)(k & 1), 0, sw - 1), sy = CLAMP(iy + (int32_t)(k >> 1), 0, sh - 1);
                  const float w = wl * (k & 1 ? wx : 1.0f - wx) * (k >> 1 ? wy : 1.0f - wy);
                  float c[4];
                  util_format_unpack_rgba(spf, c, apple_texel_z(&src->surface, sp, sx, sy, lz ? zl[l] : -1, sbpp), 1);
                  for (unsigned i = 0; i < 4; i++)
                     acc[i] += w * c[i];
               }
            }
            util_format_pack_rgba(dpf, dp, acc, 1);
         }
      }
   }
   apple_tex3d_probe(&cmd->dst, dst, dbpp);
   return true;
}

VkResult pvr_arch_transfer_job_submit(struct pvr_transfer_ctx *ctx,
                                      struct pvr_sub_cmd_transfer *sub_cmd,
                                      struct vk_sync *wait_sync,
                                      struct vk_sync *signal_sync)
{
   if (ctx->device->ws->features.apple_usc && ctx->device->ws->ops->apple_cpu_ptr) {
      if (g4p_opt(SYNCDBG)) {
         volatile char probe;
         mesa_loge("g4p xfer: entry, stack %p device %p allocator free %p", (void *)&probe, (void *)ctx->device,
                   (void *)ctx->device->vk.alloc.pfnFree);
      }
      struct pvr_winsys_transfer_submit_info info = { .wait = wait_sync };
      if (g4p_opt(SYNCDBG))
         mesa_loge("g4p xfer: info at %p size %zu, allocator free %p", (void *)&info, sizeof(info),
                   (void *)ctx->device->vk.alloc.pfnFree);
      if (g4p_opt(SYNCDBG))
         mesa_loge("g4p layout (transfer): vk_device.alloc %zu pvr_device %zu vk_device %zu transfer_ctx.device %zu",
                   offsetof(struct vk_device, alloc), sizeof(struct pvr_device), sizeof(struct vk_device),
                   offsetof(struct pvr_transfer_ctx, device));
      if (g4p_opt(SYNCDBG))
         mesa_loge("g4p xfer: before wait, ctx %p device %p allocator free %p", (void *)ctx, (void *)ctx->device,
                   (void *)ctx->device->vk.alloc.pfnFree);
      VkResult result = ctx->device->ws->ops->transfer_submit(ctx->ws_ctx, &info, &ctx->device->pdevice->dev_info,
                                                             NULL);
      if (result != VK_SUCCESS)
         return result;
      if (g4p_opt(SYNCDBG))
         mesa_loge("g4p xfer: after wait, device allocator free %p", (void *)ctx->device->vk.alloc.pfnFree);
      list_for_each_entry (struct pvr_transfer_cmd, transfer_cmd, sub_cmd->transfer_cmds, link) {
         if (!apple_cpu_transfer(ctx->device, transfer_cmd))
            pvr_g4p_not_done("transfer not done on the CPU (flags %#x, %u sources, format %d -> %d, layout %d)",
                      transfer_cmd->flags, transfer_cmd->source_count,
                      transfer_cmd->source_count ? transfer_cmd->sources[0].surface.vk_format : 0,
                      transfer_cmd->dst.vk_format, transfer_cmd->dst.mem_layout);
         if (g4p_opt(WATCHVA)) { /* debug (9.69): which job changes 16 bytes at a GPU address */
            uint64_t avail = 0;
            const uint32_t *w = ctx->device->ws->ops->apple_cpu_ptr(ctx->device->ws, strtoull(g4p_opt(WATCHVA), NULL, 0), &avail);
            if (w && avail >= 16)
               mesa_loge("g4p watch: after CPU transfer to %#" PRIx64 " %ux%u z %d (fmt %d): %08x %08x %08x %08x",
                         transfer_cmd->dst.dev_addr.addr, transfer_cmd->dst.width, transfer_cmd->dst.height,
                         (int)transfer_cmd->dst.z_position, transfer_cmd->dst.vk_format, w[0], w[1], w[2], w[3]);
         }
      }
      if (g4p_opt(SYNCDBG))
         mesa_loge("g4p xfer: after CPU work, device allocator free %p", (void *)ctx->device->vk.alloc.pfnFree);
      info.wait = NULL;
      return ctx->device->ws->ops->transfer_submit(ctx->ws_ctx, &info, &ctx->device->pdevice->dev_info,
                                                   signal_sync);
   }

   list_for_each_entry_safe (struct pvr_transfer_cmd,
                             transfer_cmd,
                             sub_cmd->transfer_cmds,
                             link) {
      /* The fw guarantees that any kick on the same context will be
       * synchronized in submission order. This means only the first kick must
       * wait, and only the last kick need signal.
       */
      struct vk_sync *first_cmd_wait_sync = NULL;
      struct vk_sync *last_cmd_signal_sync = NULL;
      VkResult result;

      if (list_first_entry(sub_cmd->transfer_cmds,
                           struct pvr_transfer_cmd,
                           link) == transfer_cmd) {
         first_cmd_wait_sync = wait_sync;
      }

      if (list_last_entry(sub_cmd->transfer_cmds,
                          struct pvr_transfer_cmd,
                          link) == transfer_cmd) {
         last_cmd_signal_sync = signal_sync;
      }

      result = pvr_queue_transfer(ctx,
                                  transfer_cmd,
                                  first_cmd_wait_sync,
                                  last_cmd_signal_sync);
      if (result != VK_SUCCESS)
         return result;
   }

   return VK_SUCCESS;
}

/*
 * apple-g4p (2026-11-28, G4P_TILEBUF): after a render, the targets in tile buffers (8 dwords per pixel, apple_tb_pitch
 * pixels a row, written by the fragment shader's plain stores: pco_trans_nir.c) into their images, through the CPU transfer
 * path's addressing (linear rows or the A8's twiddle). Formats of 32-bit channels only (the tile buffer holds the
 * output registers' raw words); others are left as they are, with a warning.
 */
static void apple_tilebuf_copy(struct pvr_device *device, const struct pvr_render_job *job, bool in);

void pvr_apple_tilebuf_copyout(struct pvr_device *device, const struct pvr_render_job *job)
{
   apple_tilebuf_copy(device, job, false);
}

/*
 * before the render: the targets' current contents into their tile buffers, so pixels the render does not write
 * come out as they were (a render that does not cover the target, load-op LOAD; the buffer held an earlier render's
 * outputs: GLES3 shader executor cases failed in a batch, passed alone)
 */
void pvr_apple_tilebuf_copyin(struct pvr_device *device, const struct pvr_render_job *job)
{
   apple_tilebuf_copy(device, job, true);
}

static void apple_tilebuf_copy(struct pvr_device *device, const struct pvr_render_job *job, bool in)
{
   struct pvr_winsys *ws = device->ws;
   for (uint32_t i = 0; i < job->apple_tbcopy_count; i++) {
      const struct pvr_apple_tbcopy *c = &job->apple_tbcopy[i];
      if (c->bounce) {
         uint64_t bounce_B = 0, image_B = 0;
         uint8_t *bounce = ws->ops->apple_cpu_ptr(ws, c->bounce, &bounce_B);
         uint8_t *image = ws->ops->apple_cpu_ptr(ws, c->addr, &image_B);
         if (!bounce || !image || (uint64_t)c->bounce_pitch * c->height > bounce_B ||
             (uint64_t)c->pitch * (c->height - 1) + c->row_B > image_B) {
            pvr_g4p_not_done("colour target %ux%u at %#" PRIx64 " not copied", c->width, c->height, c->addr);
            continue;
         }
         for (uint32_t y = 0; y < c->height; y++) {
            if (in)
               memcpy(bounce + (size_t)y * c->bounce_pitch, image + (size_t)y * c->pitch, c->row_B);
            else
               memcpy(image + (size_t)y * c->pitch, bounce + (size_t)y * c->bounce_pitch, c->row_B);
         }
         continue;
      }
      if (g4p_opt(TBDBG))
         mesa_loge("g4p tb %s: tile buffer %u offset %u -> %#" PRIx64 " %ux%u format %d clear %d", in ? "in" : "out",
                   c->tile_buffer, c->offset_dw, c->addr, c->width, c->height, c->format, c->clear);
      const uint32_t bpp = vk_format_get_blocksize(c->format);
      const struct util_format_description *d = vk_format_description(c->format);
      /* 2026-11-30: any whole-word format (16-bit channels are packed pairs in the registers, as in memory) */
      if (!d || bpp > 16 ||
          c->tile_buffer >= device->tile_buffer_state.buffer_count || c->offset_dw * 4 + bpp > 32) {
         pvr_g4p_not_done("tile-buffer target format %d not copied out", c->format);
         continue;
      }
      /*
       * 2026-11-30: 8 / 16-bit normalised targets (not 16F, not the 16-bit packed 565 / 5551 / 4444) are f16 pairs in
       * the output registers (pco_nir_pvfio.c): one dword for one or two channels, two for more, in channel order;
       * sRGB already encoded by the shader. Converted here instead of copied.
       */
      const enum pipe_format pf = vk_format_to_pipe_format(c->format);
      const struct util_format_description *pd = util_format_description(pf);
      const int fc = util_format_get_first_non_void_channel(pf);
      /* 2026-12-24: R11G11B10_FLOAT too (three f16 channels; copied raw it came out as noise, tools/gl/g4pglmrt) */
      const bool f16pairs =
         pd &&
         (pf == PIPE_FORMAT_R11G11B10_FLOAT ||
          (fc >= 0 && !util_format_is_pure_integer(pf) && pd->layout == UTIL_FORMAT_LAYOUT_PLAIN &&
           pd->channel[fc].size <= 16 && pd->channel[fc].type != UTIL_FORMAT_TYPE_FLOAT &&
           pd->block.bits != 16 * (pd->nr_channels >= 3)));
      const enum pipe_format lin = util_format_linear(pf);
      const unsigned rwords = pd && pd->nr_channels > 2 ? 2 : 1;
      const struct pvr_bo *tb = device->tile_buffer_state.buffers[c->tile_buffer];
      uint64_t savail = 0, davail = 0;
      const uint8_t *src = ws->ops->apple_cpu_ptr(ws, tb->vma->dev_addr.addr, &savail);
      uint8_t *dst = ws->ops->apple_cpu_ptr(ws, c->addr, &davail);
      if (!src || !dst)
         continue;
      struct pvr_transfer_cmd_surface surf = {
         .width = c->width, .height = c->height, .depth = 1, .stride = c->stride, .vk_format = c->format,
         .mem_layout = c->layout, .sample_count = 1,
      };
      /*
       * 2026-12-24: the clear colour in the format (channels narrower than 32 bits: RGBA8I took the red channel's word
       * for all four: GLES3 draw_buffers_indexed.random.max_required_draw_buffers.0)
       */
      uint32_t clear_texel[4] = { 0 };
      if (in && c->clear && !f16pairs)
         util_format_pack_rgba(pf, clear_texel, c->clear_raw, 1);
      for (uint32_t y = 0; y < c->height; y++)
         for (uint32_t x = 0; x < c->width; x++) {
            const uint64_t so = (((uint64_t)y * job->apple_tb_pitch + x) * 8 + c->offset_dw) * 4, dofs = apple_texel(&surf, x, y) * bpp;
            if (f16pairs && so + 4 * rwords <= savail && dofs + bpp <= davail) {
               uint16_t *h = (uint16_t *)((uint8_t *)src + so);
               float rgba[4] = { 0, 0, 0, 1 }, ch[4] = { 0, 0, 0, 1 };
               if (in) {
                  if (c->clear) {
                     memcpy(rgba, c->clear_raw, sizeof(rgba));
                     if (lin != pf) /* sRGB: the buffer holds encoded values, as the shader writes them */
                        for (unsigned k = 0; k < 3; k++)
                           rgba[k] = util_format_linear_to_srgb_float(rgba[k]);
                  } else
                     util_format_unpack_rgba(lin, rgba, dst + dofs, 1);
                  for (unsigned k = 0; k < 4; k++)
                     if (pd->swizzle[k] < 4)
                        ch[pd->swizzle[k]] = rgba[k];
                  for (unsigned k = 0; k < 2 * rwords; k++)
                     h[k] = _mesa_float_to_half(ch[k]);
               } else {
                  for (unsigned k = 0; k < 2 * rwords && k < 4; k++)
                     ch[k] = _mesa_half_to_float(h[k]);
                  for (unsigned k = 0; k < 4; k++)
                     rgba[k] = pd->swizzle[k] < 4 ? ch[pd->swizzle[k]] : pd->swizzle[k] == PIPE_SWIZZLE_1 ? 1.0f : 0.0f;
                  util_format_pack_rgba(lin, dst + dofs, rgba, 1);
               }
               continue;
            }
            if (so + bpp <= savail && dofs + bpp <= davail) {
               if (in && c->clear)
                  memcpy((uint8_t *)src + so, clear_texel, bpp);
               else if (in)
                  memcpy((uint8_t *)src + so, dst + dofs, bpp);
               else
                  memcpy(dst + dofs, src + so, bpp);
            }
         }
   }
}

/*
 * apple-g4p (2026-12-20): VK_EXT_host_image_copy. Zink writes glTexSubImage2D straight into an idle texture with
 * vkCopyMemoryToImage instead of a staging buffer, a transfer on the queue and its fence (glperf 1024 x 1024 upload:
 * Zink's copy, the CPU transfer and the render ran one after another, ~430 MB/s; iOS 1061). The copies use the CPU
 * transfer's addressing: 8 x 8 twiddle blocks, else texel by texel; wide images' 32-bit slots like the transfers.
 * Scope: uncompressed colour formats, 1D / 2D (arrays, cubes), one sample (pvr_formats.c refuses the rest when
 * VK_IMAGE_USAGE_HOST_TRANSFER_BIT is asked for). G4P_NOHIC=1: the extension is not advertised.
 */
#include "pvr_entrypoints.h"
#include "pvr_image.h"
#include "vk_image.h"

static bool apple_hic_image_surface(struct pvr_device *device, const struct pvr_image *img, uint32_t level,
                                    uint32_t layer, struct pvr_transfer_cmd_surface *s, uint8_t **ptr)
{
   const VkImageSubresource sub = { .aspectMask = VK_IMAGE_ASPECT_COLOR_BIT, .mipLevel = level, .arrayLayer = layer };
   VkSubresourceLayout l;
   uint32_t bpp = 0;

   if (img->vk.image_type == VK_IMAGE_TYPE_3D || img->vk.samples > 1 || vk_format_is_compressed(img->vk.format) ||
       img->memlayout == PVR_MEMLAYOUT_3DTWIDDLED)
      return false;
   pvr_get_image_subresource_layout(img, &sub, &l);
   memset(s, 0, sizeof(*s));
   s->dev_addr = PVR_DEV_ADDR_OFFSET(img->dev_addr, l.offset);
   s->width = MAX2(img->vk.extent.width >> level, 1u);
   s->height = MAX2(img->vk.extent.height >> level, 1u);
   s->depth = 1;
   s->vk_format = img->vk.format;
   s->stride = l.rowPitch / vk_format_get_blocksize(img->vk.format);
   s->mem_layout = img->memlayout;
   s->sample_count = 1;
   *ptr = apple_surface_ptr(device->ws, s, &bpp);
   return *ptr != NULL;
}

static void apple_hic_host_surface(struct pvr_transfer_cmd_surface *s, VkFormat format, uint32_t row_len,
                                   uint32_t img_h)
{
   memset(s, 0, sizeof(*s));
   s->width = row_len;
   s->height = img_h;
   s->depth = 1;
   s->stride = row_len;
   s->vk_format = format;
   s->mem_layout = PVR_MEMLAYOUT_LINEAR;
   s->sample_count = 1;
}

/* rectangle (dx, dy) w x h of dst from (sx, sy) of src, both 2D linear / twiddled single-sampled surfaces */
static bool apple_hic_rect(uint8_t *dst, const struct pvr_transfer_cmd_surface *ds, const uint8_t *src,
                           const struct pvr_transfer_cmd_surface *ss, int32_t dx, int32_t dy, uint32_t w, uint32_t h,
                           int32_t sx, int32_t sy)
{
   const unsigned bpp = vk_format_get_blocksize(ds->vk_format);
   const int32_t ox = sx - dx, oy = sy - dy;
   struct apple_addr da, sa;

   if (!w || !h)
      return true;
   if (bpp > 16 || !apple_addr_init(&da, ds) || !apple_addr_init(&sa, ss))
      return false;
   if (apple_copy_tw_blocks(dst, ds, src, ss, dx, dy, dx + (int32_t)w, dy + (int32_t)h, ox, oy, bpp))
      return true;
   for (int32_t y = dy; y < dy + (int32_t)h; y++) {
      const uint64_t drow = apple_addr_row(&da, y), srow = apple_addr_row(&sa, y + oy);
      if (!da.tw && !sa.tw) {
         memcpy(dst + (drow + dx) * bpp, src + (srow + dx + ox) * bpp, (size_t)w * bpp);
         continue;
      }
      for (int32_t x = dx; x < dx + (int32_t)w; x++)
         apple_copy_texel(dst + (drow + apple_addr_col(&da, x)) * bpp,
                          src + (srow + apple_addr_col(&sa, x + ox)) * bpp, bpp);
   }
   return true;
}

/* the layers a region names (1D / 2D arrays; 3D is refused) */
static uint32_t apple_hic_layers(const struct pvr_image *img, const VkImageSubresourceLayers *sub)
{
   return vk_image_subresource_layer_count(&img->vk, sub);
}

static VkResult apple_hic_memory_image(struct pvr_device *device, struct pvr_image *img,
                                       const VkImageSubresourceLayers *sub, VkOffset3D off, VkExtent3D ext,
                                       uint32_t row_len, uint32_t img_h, void *host, bool to_image, bool raw)
{
   const uint32_t bpp = vk_format_get_blocksize(img->vk.format);
   row_len = row_len ? row_len : ext.width;
   img_h = img_h ? img_h : ext.height;
   for (uint32_t l = 0; l < apple_hic_layers(img, sub); l++) {
      struct pvr_transfer_cmd_surface is, hs;
      uint8_t *ip;
      if (!apple_hic_image_surface(device, img, sub->mipLevel, sub->baseArrayLayer + l, &is, &ip))
         return vk_errorf(device, VK_ERROR_MEMORY_MAP_FAILED, "apple-g4p: host image copy: image not addressable");
      if (raw) {
         /* VK_HOST_IMAGE_COPY_MEMCPY: the subresource as the image stores it */
         const VkImageSubresource s = { sub->aspectMask, sub->mipLevel, sub->baseArrayLayer + l };
         VkSubresourceLayout sl;
         pvr_get_image_subresource_layout(img, &s, &sl);
         uint8_t *hp = (uint8_t *)host + (uint64_t)l * sl.size;
         if (to_image)
            memcpy(ip, hp, sl.size);
         else
            memcpy(hp, ip, sl.size);
         continue;
      }
      uint8_t *hp = (uint8_t *)host + (uint64_t)l * row_len * img_h * bpp;
      apple_hic_host_surface(&hs, img->vk.format, row_len, img_h);
      const bool ok = to_image ? apple_hic_rect(ip, &is, hp, &hs, off.x, off.y, ext.width, ext.height, 0, 0)
                               : apple_hic_rect(hp, &hs, ip, &is, 0, 0, ext.width, ext.height, off.x, off.y);
      if (!ok)
         return vk_errorf(device, VK_ERROR_MEMORY_MAP_FAILED, "apple-g4p: host image copy: layout not handled");
   }
   return VK_SUCCESS;
}

VKAPI_ATTR VkResult VKAPI_CALL pvr_rogue_CopyMemoryToImage(VkDevice _device, const VkCopyMemoryToImageInfo *info)
{
   VK_FROM_HANDLE(pvr_device, device, _device);
   VK_FROM_HANDLE(pvr_image, img, info->dstImage);
   for (uint32_t i = 0; i < info->regionCount; i++) {
      const VkMemoryToImageCopy *r = &info->pRegions[i];
      VkResult res = apple_hic_memory_image(device, img, &r->imageSubresource, r->imageOffset, r->imageExtent,
                                            r->memoryRowLength, r->memoryImageHeight, (void *)r->pHostPointer, true,
                                            info->flags & VK_HOST_IMAGE_COPY_MEMCPY_BIT);
      if (res != VK_SUCCESS)
         return res;
   }
   return VK_SUCCESS;
}

VKAPI_ATTR VkResult VKAPI_CALL pvr_rogue_CopyImageToMemory(VkDevice _device, const VkCopyImageToMemoryInfo *info)
{
   VK_FROM_HANDLE(pvr_device, device, _device);
   VK_FROM_HANDLE(pvr_image, img, info->srcImage);
   for (uint32_t i = 0; i < info->regionCount; i++) {
      const VkImageToMemoryCopy *r = &info->pRegions[i];
      VkResult res = apple_hic_memory_image(device, img, &r->imageSubresource, r->imageOffset, r->imageExtent,
                                            r->memoryRowLength, r->memoryImageHeight, r->pHostPointer, false,
                                            info->flags & VK_HOST_IMAGE_COPY_MEMCPY_BIT);
      if (res != VK_SUCCESS)
         return res;
   }
   return VK_SUCCESS;
}

VKAPI_ATTR VkResult VKAPI_CALL pvr_rogue_CopyImageToImage(VkDevice _device, const VkCopyImageToImageInfo *info)
{
   VK_FROM_HANDLE(pvr_device, device, _device);
   VK_FROM_HANDLE(pvr_image, src, info->srcImage);
   VK_FROM_HANDLE(pvr_image, dst, info->dstImage);
   for (uint32_t i = 0; i < info->regionCount; i++) {
      const VkImageCopy2 *r = &info->pRegions[i];
      for (uint32_t l = 0; l < apple_hic_layers(src, &r->srcSubresource); l++) {
         struct pvr_transfer_cmd_surface ss, ds;
         uint8_t *sp, *dp;
         if (!apple_hic_image_surface(device, src, r->srcSubresource.mipLevel, r->srcSubresource.baseArrayLayer + l,
                                      &ss, &sp) ||
             !apple_hic_image_surface(device, dst, r->dstSubresource.mipLevel, r->dstSubresource.baseArrayLayer + l,
                                      &ds, &dp))
            return vk_errorf(device, VK_ERROR_MEMORY_MAP_FAILED, "apple-g4p: host image copy: image not addressable");
         if (info->flags & VK_HOST_IMAGE_COPY_MEMCPY_BIT) {
            const VkImageSubresource s = { r->srcSubresource.aspectMask, r->srcSubresource.mipLevel,
                                           r->srcSubresource.baseArrayLayer + l };
            VkSubresourceLayout sl;
            pvr_get_image_subresource_layout(src, &s, &sl);
            memcpy(dp, sp, sl.size);
            continue;
         }
         if (!apple_hic_rect(dp, &ds, sp, &ss, r->dstOffset.x, r->dstOffset.y, r->extent.width, r->extent.height,
                             r->srcOffset.x, r->srcOffset.y))
            return vk_errorf(device, VK_ERROR_MEMORY_MAP_FAILED, "apple-g4p: host image copy: layout not handled");
      }
   }
   return VK_SUCCESS;
}

VKAPI_ATTR VkResult VKAPI_CALL pvr_rogue_TransitionImageLayout(VkDevice device, uint32_t transitionCount,
                                         const VkHostImageLayoutTransitionInfo *pTransitions)
{
   /* layouts do not change how an image is stored */
   return VK_SUCCESS;
}
