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
#include <vulkan/vulkan.h>

#include "pvr_g4p_meta.h"
#include "pvr_blit.h"
#include "pvr_buffer.h"
#include "pvr_clear.h"
#include "pvr_cmd_buffer.h"
#include "pvr_csb.h"
#include "pvr_device.h"
#include "pvr_entrypoints.h"
#include "pvr_formats.h"
#include "pvr_hw_pass.h"
#include "pvr_image.h"
#include "pvr_job_transfer.h"
#include "pvr_pass.h"
#include "pvr_physical_device.h"
#include "pvr_types.h"
#include "pvr_usc.h"
#include "util/format/u_format.h"
#include "vk_format.h"
#include "pvr_utrace.h"
#include "util/bitscan.h"
#include "util/list.h"
#include "util/macros.h"
#include "util/half_float.h"
#include "util/format_srgb.h"
#include "util/u_dynarray.h"
#include "util/u_math.h"
#include "vk_alloc.h"
#include "vk_command_buffer.h"
#include "vk_command_pool.h"
#include "vk_format.h"
#include "vk_log.h"
#include "common/pvr_apple_options.h"

/* TODO: Investigate where this limit comes from. */
#define PVR_MAX_TRANSFER_SIZE_IN_TEXELS 2048U
#define PVR_RESOLVE_DEFAULT PVR_RESOLVE_BLEND

static inline void
pvr_transfer_cmd_init_default(struct pvr_cmd_buffer *cmd_buffer,
                              struct pvr_transfer_cmd *transfer_cmd)
{
   transfer_cmd->sources[0].filter = PVR_FILTER_POINT;
   transfer_cmd->sources[0].resolve_op = PVR_RESOLVE_DEFAULT;
   transfer_cmd->sources[0].addr_mode = ROGUE_TEXSTATE_ADDRMODE_CLAMP_TO_EDGE;
   transfer_cmd->cmd_buffer = cmd_buffer;
}

static struct pvr_transfer_cmd *
pvr_transfer_cmd_alloc(struct pvr_cmd_buffer *cmd_buffer)
{
   struct pvr_transfer_cmd *transfer_cmd;

   transfer_cmd = vk_zalloc(&cmd_buffer->vk.pool->alloc,
                            sizeof(*transfer_cmd),
                            8U,
                            VK_SYSTEM_ALLOCATION_SCOPE_COMMAND);
   if (!transfer_cmd) {
      vk_command_buffer_set_error(&cmd_buffer->vk, VK_ERROR_OUT_OF_HOST_MEMORY);
      return NULL;
   }

   /* transfer_cmd->mapping_count is already set to zero. */
   pvr_transfer_cmd_init_default(cmd_buffer, transfer_cmd);

   return transfer_cmd;
}

static void pvr_setup_buffer_surface(struct pvr_transfer_cmd_surface *surface,
                                     VkRect2D *rect,
                                     pvr_dev_addr_t dev_addr,
                                     VkDeviceSize offset,
                                     VkFormat vk_format,
                                     VkFormat image_format,
                                     uint32_t width,
                                     uint32_t height,
                                     uint32_t stride)
{
   enum pipe_format pformat = vk_format_to_pipe_format(image_format);

   surface->dev_addr = PVR_DEV_ADDR_OFFSET(dev_addr, offset);
   surface->width = width;
   surface->height = height;
   surface->stride = stride;
   surface->vk_format = vk_format;
   surface->mem_layout = PVR_MEMLAYOUT_LINEAR;
   surface->sample_count = 1;

   /* Initialize rectangle extent. Also, rectangle.offset should be set to
    * zero, as the offset is already adjusted in the device address above. We
    * don't explicitly set offset to zero as transfer_cmd is zero allocated.
    */
   rect->extent.width = width;
   rect->extent.height = height;

   if (util_format_is_compressed(pformat)) {
      uint32_t block_width = util_format_get_blockwidth(pformat);
      uint32_t block_height = util_format_get_blockheight(pformat);

      surface->width = MAX2(1U, DIV_ROUND_UP(surface->width, block_width));
      surface->height = MAX2(1U, DIV_ROUND_UP(surface->height, block_height));
      surface->stride = MAX2(1U, DIV_ROUND_UP(surface->stride, block_width));

      rect->offset.x /= block_width;
      rect->offset.y /= block_height;
      rect->extent.width =
         MAX2(1U, DIV_ROUND_UP(rect->extent.width, block_width));
      rect->extent.height =
         MAX2(1U, DIV_ROUND_UP(rect->extent.height, block_height));
   }
}

VkFormat pvr_get_raw_copy_format(VkFormat format)
{
   switch (vk_format_get_blocksize(format)) {
   case 1:
      return VK_FORMAT_R8_UINT;
   case 2:
      return VK_FORMAT_R8G8_UINT;
   case 3:
      return VK_FORMAT_R8G8B8_UINT;
   case 4:
      return VK_FORMAT_R32_UINT;
   case 6:
      return VK_FORMAT_R16G16B16_UINT;
   case 8:
      return VK_FORMAT_R32G32_UINT;
   case 12:
      return VK_FORMAT_R32G32B32_UINT;
   case 16:
      return VK_FORMAT_R32G32B32A32_UINT;
   default:
      UNREACHABLE("Unhandled copy block size.");
   }
}

static void pvr_setup_transfer_surface(struct pvr_device *device,
                                       struct pvr_transfer_cmd_surface *surface,
                                       VkRect2D *rect,
                                       const struct pvr_image *image,
                                       uint32_t array_layer,
                                       uint32_t mip_level,
                                       const VkOffset3D *offset,
                                       const VkExtent3D *extent,
                                       float fdepth,
                                       VkFormat format,
                                       VkImageAspectFlags aspect_mask)
{
   uint8_t plane;
   switch (aspect_mask) {
   case VK_IMAGE_ASPECT_PLANE_1_BIT:
      plane = 1;
      break;
   case VK_IMAGE_ASPECT_PLANE_2_BIT:
      plane = 2;
      break;
   default:
      plane = 0;
      break;
   };

   const uint32_t height =
      MAX2(vk_format_get_plane_height(image->vk.format,
                                      plane,
                                      image->vk.extent.height) >>
              mip_level,
           1U);
   const uint32_t width =
      MAX2(vk_format_get_plane_width(image->vk.format,
                                     plane,
                                     image->vk.extent.width) >>
              mip_level,
           1U);
   enum pipe_format image_pformat = vk_format_to_pipe_format(
      vk_format_get_plane_aspect_format(image->vk.format, aspect_mask));
   enum pipe_format pformat = vk_format_to_pipe_format(format);
   const VkImageSubresource sub_resource = {
      .aspectMask = aspect_mask,
      .mipLevel = mip_level,
      .arrayLayer = array_layer,
   };
   VkSubresourceLayout info;
   uint32_t depth;

   if (image->memlayout == PVR_MEMLAYOUT_3DTWIDDLED)
      depth = MAX2(image->vk.extent.depth >> mip_level, 1U);
   else
      depth = 1U;

   pvr_get_image_subresource_layout(image, &sub_resource, &info);

   surface->dev_addr = PVR_DEV_ADDR_OFFSET(image->dev_addr, info.offset);
   surface->width = width;
   surface->height = height;
   surface->depth = depth;

   const uint32_t texel_bytes = vk_format_get_blocksize(format);
   assert(info.rowPitch % texel_bytes == 0);
   surface->stride = info.rowPitch / texel_bytes;

   surface->vk_format = format;
   surface->mem_layout = image->memlayout;
   surface->sample_count = image->vk.samples;

   if (image->memlayout == PVR_MEMLAYOUT_3DTWIDDLED)
      surface->z_position = fdepth;
   else
      surface->dev_addr.addr += info.depthPitch * ((uint32_t)fdepth);

   rect->offset.x = offset->x;
   rect->offset.y = offset->y;
   rect->extent.width = extent->width;
   rect->extent.height = extent->height;

   if (util_format_is_compressed(image_pformat) &&
       !util_format_is_compressed(pformat)) {
      uint32_t block_width = util_format_get_blockwidth(image_pformat);
      uint32_t block_height = util_format_get_blockheight(image_pformat);

      surface->width = MAX2(1U, DIV_ROUND_UP(surface->width, block_width));
      surface->height = MAX2(1U, DIV_ROUND_UP(surface->height, block_height));
      surface->stride = MAX2(1U, DIV_ROUND_UP(surface->stride, block_width));

      rect->offset.x /= block_width;
      rect->offset.y /= block_height;
      rect->extent.width =
         MAX2(1U, DIV_ROUND_UP(rect->extent.width, block_width));
      rect->extent.height =
         MAX2(1U, DIV_ROUND_UP(rect->extent.height, block_height));
   }
}

struct apple_img_span {
   pvr_dev_addr_t addr; /* first texel of the first layer */
   uint32_t pitch;      /* bytes per row */
   uint64_t layer;      /* bytes per layer */
};
static bool apple_img_span(const struct pvr_image *img, const VkImageSubresourceLayers *sub, VkOffset3D off,
                           struct apple_img_span *out);

/*
 * apple-g4p (9.59): blits as compute rectangle copies (no transfer jobs on the A8 yet): same format, 4-byte texels,
 * the same size, upright or flipped vertically.
 * True when done here.
 */
static bool apple_blit_region(struct pvr_cmd_buffer *cmd_buffer, const struct pvr_image *src,
                              const struct pvr_image *dst, const VkImageBlit2 *r, VkResult *result)
{
   const int32_t sw = r->srcOffsets[1].x - r->srcOffsets[0].x, sh = r->srcOffsets[1].y - r->srcOffsets[0].y;
   const int32_t dw = r->dstOffsets[1].x - r->dstOffsets[0].x, dh = r->dstOffsets[1].y - r->dstOffsets[0].y;
   struct apple_img_span s, d;

   /*
    * apple-g4p (9.69): a same-size vertical flip (Zink's PBO uploads blit y-flipped, src 65 x -37): one row copy per
    * row, the last source row first. It took the transfer path, which hangs the A8 (GLES3 teximage2d_pbo.*).
    */
   if (cmd_buffer->device->ws->features.apple_usc && src->vk.format == dst->vk.format && sw == dw && sw > 0 &&
       sh == -dh && dh > 0 && r->srcOffsets[1].z - r->srcOffsets[0].z == 1 &&
       r->dstOffsets[1].z - r->dstOffsets[0].z == 1) {
      /* sh < 0: the source runs from srcOffsets[0].y down to srcOffsets[1].y; destination row y is source row
       * srcOffsets[0].y - 1 - y, so s is the row at srcOffsets[0].y (one past the first copied) */
      const VkOffset3D so = { r->srcOffsets[0].x, r->srcOffsets[0].y, r->srcOffsets[0].z };
      if (!apple_img_span(src, &r->srcSubresource, so, &s) || !apple_img_span(dst, &r->dstSubresource, r->dstOffsets[0], &d))
         return false;
      const uint32_t bpp = vk_format_get_blocksize(src->vk.format);
      if ((s.addr.addr | d.addr.addr | s.pitch | d.pitch | (dw * bpp)) & 3)
         return false;
      const uint32_t layers = vk_image_subresource_layer_count(&src->vk, &r->srcSubresource);
      *result = VK_SUCCESS;
      for (uint32_t l = 0; l < layers && *result == VK_SUCCESS; l++)
         for (int32_t y = 0; y < dh && *result == VK_SUCCESS; y++)
            *result = pvr_arch_apple_rect_op(cmd_buffer,
                                             PVR_DEV_ADDR_OFFSET(s.addr, l * s.layer + (y + 1) * -(int64_t)s.pitch),
                                             s.pitch, PVR_DEV_ADDR_OFFSET(d.addr, l * d.layer + y * (uint64_t)d.pitch),
                                             d.pitch, dw * bpp, 1, 0);
      return true;
   }

   if (!cmd_buffer->device->ws->features.apple_usc || src->vk.format != dst->vk.format ||
       vk_format_get_blocksize(src->vk.format) != 4 || sw <= 0 || sh <= 0 || sw != dw || sh != dh ||
       r->srcOffsets[1].z - r->srcOffsets[0].z != 1 || r->dstOffsets[1].z - r->dstOffsets[0].z != 1 ||
       !apple_img_span(src, &r->srcSubresource, r->srcOffsets[0], &s) ||
       !apple_img_span(dst, &r->dstSubresource, r->dstOffsets[0], &d))
      return false;
   const uint32_t layers = vk_image_subresource_layer_count(&src->vk, &r->srcSubresource);
   *result = VK_SUCCESS;
   for (uint32_t l = 0; l < layers && *result == VK_SUCCESS; l++)
      *result = pvr_arch_apple_rect_op(cmd_buffer, PVR_DEV_ADDR_OFFSET(s.addr, l * s.layer), s.pitch,
                                       PVR_DEV_ADDR_OFFSET(d.addr, l * d.layer), d.pitch, dw * 4, dh, 0);
   return true;
}

void pvr_rogue_CmdBlitImage2(VkCommandBuffer commandBuffer,
                             const VkBlitImageInfo2 *pBlitImageInfo)
{
   VK_FROM_HANDLE(pvr_cmd_buffer, cmd_buffer, commandBuffer);
   VK_FROM_HANDLE(pvr_image, src, pBlitImageInfo->srcImage);
   VK_FROM_HANDLE(pvr_image, dst, pBlitImageInfo->dstImage);
   struct pvr_device *device = cmd_buffer->device;
   enum pvr_filter filter = PVR_FILTER_DONTCARE;

   PVR_CHECK_COMMAND_BUFFER_BUILDING_STATE(cmd_buffer);

   PVR_TRACE_BEGIN_TRANSFER(cmd_buffer, PVR_TRANSFER_OP_BLIT_IMAGE);

   if (pBlitImageInfo->filter == VK_FILTER_LINEAR)
      filter = PVR_FILTER_LINEAR;

   if (g4p_opt(WSIDBG))
      mesa_loge("g4p: blit image %d -> %d, %u regions, src %dx%d dst %dx%d", src->vk.format, dst->vk.format,
                pBlitImageInfo->regionCount,
                pBlitImageInfo->pRegions[0].srcOffsets[1].x - pBlitImageInfo->pRegions[0].srcOffsets[0].x,
                pBlitImageInfo->pRegions[0].srcOffsets[1].y - pBlitImageInfo->pRegions[0].srcOffsets[0].y,
                pBlitImageInfo->pRegions[0].dstOffsets[1].x - pBlitImageInfo->pRegions[0].dstOffsets[0].x,
                pBlitImageInfo->pRegions[0].dstOffsets[1].y - pBlitImageInfo->pRegions[0].dstOffsets[0].y);
   for (uint32_t i = 0U; i < pBlitImageInfo->regionCount; i++) {
      const VkImageBlit2 *region = &pBlitImageInfo->pRegions[i];
      VkResult apple_result;

      if (apple_blit_region(cmd_buffer, src, dst, region, &apple_result)) {
         if (apple_result != VK_SUCCESS)
            return;
         continue;
      }
      /* apple-g4p (2026-12-03): G4P_GPUXFER=1: a vk_meta render (pvr_g4p_meta.c) */
      if (pvr_g4p_meta_blit(cmd_buffer, pBlitImageInfo, region))
         continue;

      const uint32_t layer_count =
         vk_image_subresource_layer_count(&src->vk, &region->srcSubresource);
      assert(
         layer_count ==
         vk_image_subresource_layer_count(&dst->vk, &region->dstSubresource));

      const bool inverted_dst_z =
         (region->dstOffsets[1].z < region->dstOffsets[0].z);
      const bool inverted_src_z =
         (region->srcOffsets[1].z < region->srcOffsets[0].z);
      const uint32_t min_src_z = inverted_src_z ? region->srcOffsets[1].z
                                                : region->srcOffsets[0].z;
      const uint32_t max_src_z = inverted_src_z ? region->srcOffsets[0].z
                                                : region->srcOffsets[1].z;
      const uint32_t min_dst_z = inverted_dst_z ? region->dstOffsets[1].z
                                                : region->dstOffsets[0].z;
      const uint32_t max_dst_z = inverted_dst_z ? region->dstOffsets[0].z
                                                : region->dstOffsets[1].z;

      /*
       * 9.69: a mirrored source (srcOffsets[1] < srcOffsets[0], Zink's y-flipped read-back) as a positive
       * rectangle and a flip; the unsigned difference made a source height of ~4e9
       */
      const bool src_flip_x = region->srcOffsets[1].x < region->srcOffsets[0].x;
      const bool src_flip_y = region->srcOffsets[1].y < region->srcOffsets[0].y;
      const VkOffset3D src_off = {
         .x = MIN2(region->srcOffsets[0].x, region->srcOffsets[1].x),
         .y = MIN2(region->srcOffsets[0].y, region->srcOffsets[1].y),
         .z = region->srcOffsets[0].z,
      };
      const uint32_t src_width = abs(region->srcOffsets[1].x - region->srcOffsets[0].x);
      const uint32_t src_height = abs(region->srcOffsets[1].y - region->srcOffsets[0].y);
      uint32_t dst_width;
      uint32_t dst_height;

      float initial_depth_offset;
      VkExtent3D src_extent;
      VkExtent3D dst_extent;
      VkOffset3D dst_offset = region->dstOffsets[0];
      float z_slice_stride;
      bool flip_x;
      bool flip_y;

      if (region->dstOffsets[1].x > region->dstOffsets[0].x) {
         dst_width = region->dstOffsets[1].x - region->dstOffsets[0].x;
         flip_x = false;
      } else {
         dst_width = region->dstOffsets[0].x - region->dstOffsets[1].x;
         flip_x = true;
         dst_offset.x = region->dstOffsets[1].x;
      }

      if (region->dstOffsets[1].y > region->dstOffsets[0].y) {
         dst_height = region->dstOffsets[1].y - region->dstOffsets[0].y;
         flip_y = false;
      } else {
         dst_height = region->dstOffsets[0].y - region->dstOffsets[1].y;
         flip_y = true;
         dst_offset.y = region->dstOffsets[1].y;
      }
      flip_x ^= src_flip_x;
      flip_y ^= src_flip_y;

      /* If any of the extent regions is zero, then reject the blit and
       * continue.
       */
      if (!src_width || !src_height || !dst_width || !dst_height ||
          !(max_dst_z - min_dst_z) || !(max_src_z - min_src_z)) {
         mesa_loge("BlitImage: Region %i has an area of zero", i);
         continue;
      }

      src_extent = (VkExtent3D){
         .width = src_width,
         .height = src_height,
         .depth = 0U,
      };

      dst_extent = (VkExtent3D){
         .width = dst_width,
         .height = dst_height,
         .depth = 0U,
      };

      /* The z_position of a transfer surface is intended to be in the range
       * of 0.0f <= z_position <= depth. It will be used as a texture coordinate
       * in the source surface for cases where linear filtering is enabled, so
       * the fractional part will need to represent the exact midpoint of a z
       * slice range in the source texture, as it maps to each destination
       * slice.
       *
       * For destination surfaces, the fractional part is discarded, so
       * we can safely pass the slice index.
       */

      /* Calculate the ratio of z slices in our source region to that of our
       * destination region, to get the number of z slices in our source region
       * to iterate over for each destination slice.
       *
       * If our destination region is inverted, we iterate backwards.
       */
      z_slice_stride =
         (inverted_dst_z ? -1.0f : 1.0f) *
         ((float)(max_src_z - min_src_z) / (float)(max_dst_z - min_dst_z));

      /* Offset the initial depth offset by half of the z slice stride, into the
       * blit region's z range.
       */
      initial_depth_offset =
         (inverted_dst_z ? max_src_z : min_src_z) + (0.5f * z_slice_stride);

      for (uint32_t j = 0U; j < layer_count; j++) {
         struct pvr_transfer_cmd_surface src_surface = { 0 };
         struct pvr_transfer_cmd_surface dst_surface = { 0 };
         VkRect2D src_rect;
         VkRect2D dst_rect;

         /* Get the subresource info for the src and dst images, this is
          * required when incrementing the address of the depth slice used by
          * the transfer surface.
          */
         VkSubresourceLayout src_info, dst_info;
         const VkImageSubresource src_sub_resource = {
            .aspectMask = region->srcSubresource.aspectMask,
            .mipLevel = region->srcSubresource.mipLevel,
            .arrayLayer = region->srcSubresource.baseArrayLayer + j,
         };
         const VkImageSubresource dst_sub_resource = {
            .aspectMask = region->dstSubresource.aspectMask,
            .mipLevel = region->dstSubresource.mipLevel,
            .arrayLayer = region->dstSubresource.baseArrayLayer + j,
         };

         pvr_get_image_subresource_layout(src, &src_sub_resource, &src_info);
         pvr_get_image_subresource_layout(dst, &dst_sub_resource, &dst_info);

         /* Setup the transfer surfaces once per image layer, which saves us
          * from repeating subresource queries by manually incrementing the
          * depth slices.
          */
         pvr_setup_transfer_surface(device,
                                    &src_surface,
                                    &src_rect,
                                    src,
                                    region->srcSubresource.baseArrayLayer + j,
                                    region->srcSubresource.mipLevel,
                                    &src_off,
                                    &src_extent,
                                    initial_depth_offset,
                                    vk_format_get_plane_aspect_format(
                                       src->vk.format,
                                       region->srcSubresource.aspectMask),
                                    region->srcSubresource.aspectMask);

         pvr_setup_transfer_surface(device,
                                    &dst_surface,
                                    &dst_rect,
                                    dst,
                                    region->dstSubresource.baseArrayLayer + j,
                                    region->dstSubresource.mipLevel,
                                    &dst_offset,
                                    &dst_extent,
                                    min_dst_z,
                                    vk_format_get_plane_aspect_format(
                                       dst->vk.format,
                                       region->dstSubresource.aspectMask),
                                    region->dstSubresource.aspectMask);

         /*
          * Linear sources: the slice address from a float z (the integer stride below truncated fractional strides
          * to 0 when scaling in z, and a negative one when mirroring was undefined)
          */
         const uint64_t src_z_base = src_surface.dev_addr.addr -
                                     src_info.depthPitch * (uint64_t)(uint32_t)initial_depth_offset;
         float src_z = initial_depth_offset;

         for (uint32_t dst_z = min_dst_z; dst_z < max_dst_z; dst_z++) {
            struct pvr_transfer_cmd *transfer_cmd;
            VkResult result;

            if (src_surface.mem_layout != PVR_MEMLAYOUT_3DTWIDDLED) {
               src_surface.dev_addr.addr =
                  src_z_base + src_info.depthPitch * (uint64_t)(uint32_t)floorf(MAX2(src_z, 0.0f));
               src_surface.apple_z = MAX2(src_z, 0.0f);
               src_surface.apple_z_set = true;
               /* 2026-12-27: without them no blend between slices (CTS blit_image 3d r16g16b16_sfloat, *_stripes_z) */
               if (src->vk.image_type == VK_IMAGE_TYPE_3D) {
                  src_surface.apple_z_slices = u_minify(src->vk.extent.depth, region->srcSubresource.mipLevel);
                  src_surface.apple_z_pitch = src_info.depthPitch;
               }
            }

            /* TODO: See if we can allocate all the transfer cmds in one go. */
            transfer_cmd = pvr_transfer_cmd_alloc(cmd_buffer);
            if (!transfer_cmd)
               goto end_cmd_blit_image2;

            transfer_cmd->sources[0].mappings[0].src_rect = src_rect;
            transfer_cmd->sources[0].mappings[0].dst_rect = dst_rect;
            transfer_cmd->sources[0].mappings[0].flip_x = flip_x;
            transfer_cmd->sources[0].mappings[0].flip_y = flip_y;
            transfer_cmd->sources[0].mapping_count++;

            transfer_cmd->sources[0].surface = src_surface;
            transfer_cmd->sources[0].filter = filter;
            transfer_cmd->source_count = 1;

            transfer_cmd->dst = dst_surface;
            transfer_cmd->scissor = dst_rect;

            result =
               pvr_arch_cmd_buffer_add_transfer_cmd(cmd_buffer, transfer_cmd);
            if (result != VK_SUCCESS) {
               vk_free(&cmd_buffer->vk.pool->alloc, transfer_cmd);
               goto end_cmd_blit_image2;
            }

            if (src_surface.mem_layout == PVR_MEMLAYOUT_3DTWIDDLED)
               src_surface.z_position += z_slice_stride;
            src_z += z_slice_stride;

            if (dst_surface.mem_layout == PVR_MEMLAYOUT_3DTWIDDLED)
               dst_surface.z_position += 1.0f;
            else
               dst_surface.dev_addr.addr += dst_info.depthPitch;
         }
      }
   }

end_cmd_blit_image2:
   PVR_TRACE_END_TRANSFER(cmd_buffer);
}

static VkFormat pvr_get_copy_format(VkFormat format,
                                    VkImageAspectFlagBits aspect)
{
   format = vk_format_get_plane_aspect_format(format, aspect);

   switch (format) {
   case VK_FORMAT_R8_SNORM:
      return VK_FORMAT_R8_SINT;
   case VK_FORMAT_R8G8_SNORM:
   case VK_FORMAT_R8G8_SSCALED:
      return VK_FORMAT_R8G8_SINT;
   case VK_FORMAT_R8G8B8_SNORM:
      return VK_FORMAT_R8G8B8_SINT;
   case VK_FORMAT_R8G8B8A8_SNORM:
      return VK_FORMAT_R8G8B8A8_SINT;
   case VK_FORMAT_B8G8R8A8_SNORM:
      return VK_FORMAT_B8G8R8A8_SINT;
   default:
      return format;
   }
}

static void
pvr_setup_surface_for_image(struct pvr_device *device,
                            struct pvr_transfer_cmd_surface *surface,
                            VkRect2D *rect,
                            const struct pvr_image *image,
                            uint32_t array_layer,
                            uint32_t array_offset,
                            uint32_t mip_level,
                            const VkOffset3D *offset,
                            const VkExtent3D *extent,
                            uint32_t depth,
                            VkFormat format,
                            const VkImageAspectFlags aspect_mask)
{
   if (image->vk.image_type != VK_IMAGE_TYPE_3D) {
      pvr_setup_transfer_surface(device,
                                 surface,
                                 rect,
                                 image,
                                 array_layer + array_offset,
                                 mip_level,
                                 offset,
                                 extent,
                                 0.0f,
                                 format,
                                 aspect_mask);
   } else {
      pvr_setup_transfer_surface(device,
                                 surface,
                                 rect,
                                 image,
                                 array_layer,
                                 mip_level,
                                 offset,
                                 extent,
                                 (float)depth,
                                 format,
                                 aspect_mask);
   }
}

static VkFormat pvr_get_copy_or_resolve_format(VkFormat format,
                                               VkImageAspectFlags aspects,
                                               bool do_resolve)
{
   /* Resolve does filtering, never convert to SINT. */
   if (do_resolve)
      return vk_format_get_plane_aspect_format(format, aspects);

   return pvr_get_copy_format(format, aspects);
}

static VkResult
pvr_copy_or_resolve_image_region(struct pvr_cmd_buffer *cmd_buffer,
                                 enum pvr_resolve_op resolve_op,
                                 const struct pvr_image *src,
                                 const struct pvr_image *dst,
                                 const VkImageCopy2 *region,
                                 struct pvr_transfer_cmd *ds_transfer_cmd)
{
   enum pipe_format src_pformat = vk_format_to_pipe_format(
      vk_format_get_plane_aspect_format(src->vk.format,
                                        region->srcSubresource.aspectMask));
   enum pipe_format dst_pformat = vk_format_to_pipe_format(
      vk_format_get_plane_aspect_format(dst->vk.format,
                                        region->dstSubresource.aspectMask));
   const bool do_resolve = src->vk.samples > 1U && dst->vk.samples < 2U;
   bool src_block_compressed = util_format_is_compressed(src_pformat);
   bool dst_block_compressed = util_format_is_compressed(dst_pformat);
   VkExtent3D src_extent;
   VkExtent3D dst_extent;
   VkFormat dst_format;
   VkFormat src_format;
   uint32_t dst_layers;
   uint32_t src_layers;
   uint32_t max_slices;
   uint32_t flags = 0U;

   src_extent = region->extent;
   dst_extent = region->extent;

   if (src_block_compressed && !dst_block_compressed) {
      uint32_t block_width = util_format_get_blockwidth(src_pformat);
      uint32_t block_height = util_format_get_blockheight(src_pformat);

      dst_extent.width = MAX2(1U, DIV_ROUND_UP(src_extent.width, block_width));
      dst_extent.height =
         MAX2(1U, DIV_ROUND_UP(src_extent.height, block_height));
   } else if (!src_block_compressed && dst_block_compressed) {
      uint32_t block_width = util_format_get_blockwidth(dst_pformat);
      uint32_t block_height = util_format_get_blockheight(dst_pformat);

      dst_extent.width = MAX2(1U, src_extent.width * block_width);
      dst_extent.height = MAX2(1U, src_extent.height * block_height);
   }

   src_format = pvr_get_copy_or_resolve_format(src->vk.format,
                                               region->srcSubresource.aspectMask,
                                               do_resolve);
   if (pvr_vk_format_is_combined_ds(src->vk.format)) {
      dst_format = dst->vk.format;
   } else if (pvr_vk_format_is_combined_ds(dst->vk.format)) {
      /* A colour source into one aspect of a combined depth / stencil image
       * (VK_KHR_maintenance8): the destination keeps its own texel layout,
       * the aspect is picked by the source's texel size.
       */
      dst_format = dst->vk.format;
   } else if (src_block_compressed && !dst_block_compressed) {
      src_format = dst_format =
         pvr_get_copy_or_resolve_format(dst->vk.format,
                                        region->srcSubresource.aspectMask,
                                        do_resolve);
   } else if (dst->vk.image_type == VK_IMAGE_TYPE_3D &&
              dst_block_compressed) {
      src_format = dst_format =
         pvr_get_copy_or_resolve_format(dst->vk.format,
                                        region->dstSubresource.aspectMask,
                                        do_resolve);
   } else if (src_block_compressed && dst_block_compressed) {
      /* For compressed copies, only retain the size from the original
       * source image format.
       */
      src_format = dst_format = pvr_get_raw_copy_format(src->vk.format);
   } else {
      /* We don't care what format dst is as it's guaranteed to be size
       * compatible with src.
       */
      dst_format = src_format;
   }

   if (pvr_vk_format_is_combined_ds(src_format) &&
       pvr_vk_format_is_combined_ds(dst_format) &&
       region->srcSubresource.aspectMask !=
          (VK_IMAGE_ASPECT_DEPTH_BIT | VK_IMAGE_ASPECT_STENCIL_BIT)) {
      /* Takes the stencil of the source and the depth of the destination and
       * combines the two interleaved.
       */
      flags |= PVR_TRANSFER_CMD_FLAGS_DSMERGE;

      if (region->srcSubresource.aspectMask & VK_IMAGE_ASPECT_DEPTH_BIT) {
         /* Takes the depth of the source and the stencil of the destination and
          * combines the two interleaved.
          */
         flags |= PVR_TRANSFER_CMD_FLAGS_PICKD;
      }
   }

   if (do_resolve) {
      /* Blend is not defined for integer formats */
      if (resolve_op == PVR_RESOLVE_BLEND && vk_format_is_int(src_format)) {
         /* Override for either color or DS */
         resolve_op = PVR_RESOLVE_SAMPLE0;
      }
   } else {
      assert(!ds_transfer_cmd ||
             ds_transfer_cmd->sources[0].resolve_op == PVR_RESOLVE_DEFAULT);
      /* Override for either color or DS */
      resolve_op = PVR_RESOLVE_DEFAULT;
   }

   src_layers =
      vk_image_subresource_layer_count(&src->vk, &region->srcSubresource);
   dst_layers =
      vk_image_subresource_layer_count(&dst->vk, &region->dstSubresource);

   /* srcSubresource.layerCount must match layerCount of dstSubresource in
    * copies not involving 3D images. In copies involving 3D images, if there is
    * a 2D image it's layerCount.
    */
   max_slices = MAX3(src_layers, dst_layers, region->extent.depth);

   for (uint32_t i = 0U; i < max_slices; i++) {
      struct pvr_transfer_cmd *transfer_cmd;
      VkResult result;

      transfer_cmd = pvr_transfer_cmd_alloc(cmd_buffer);
      if (!transfer_cmd)
         return VK_ERROR_OUT_OF_HOST_MEMORY;

      if (ds_transfer_cmd)
         memcpy(transfer_cmd, ds_transfer_cmd, sizeof(*transfer_cmd));

      transfer_cmd->sources[0].resolve_op = resolve_op;
      transfer_cmd->flags |= flags;

      pvr_setup_surface_for_image(
         cmd_buffer->device,
         &transfer_cmd->sources[0].surface,
         &transfer_cmd->sources[0].mappings[0U].src_rect,
         src,
         region->srcSubresource.baseArrayLayer,
         i,
         region->srcSubresource.mipLevel,
         &region->srcOffset,
         &src_extent,
         region->srcOffset.z + i,
         src_format,
         region->srcSubresource.aspectMask);

      pvr_setup_surface_for_image(cmd_buffer->device,
                                  &transfer_cmd->dst,
                                  &transfer_cmd->scissor,
                                  dst,
                                  region->dstSubresource.baseArrayLayer,
                                  i,
                                  region->dstSubresource.mipLevel,
                                  &region->dstOffset,
                                  &dst_extent,
                                  region->dstOffset.z + i,
                                  dst_format,
                                  region->dstSubresource.aspectMask);

      transfer_cmd->sources[0].mappings[0U].dst_rect = transfer_cmd->scissor;
      transfer_cmd->sources[0].mapping_count++;
      transfer_cmd->source_count = 1;

      result = pvr_arch_cmd_buffer_add_transfer_cmd(cmd_buffer, transfer_cmd);
      if (result != VK_SUCCESS) {
         vk_free(&cmd_buffer->vk.pool->alloc, transfer_cmd);
         return result;
      }
   }

   return VK_SUCCESS;
}

VkResult
pvr_copy_or_resolve_color_image_region(struct pvr_cmd_buffer *cmd_buffer,
                                       const struct pvr_image *src,
                                       const struct pvr_image *dst,
                                       const VkImageCopy2 *region)
{
   return pvr_copy_or_resolve_image_region(cmd_buffer,
                                           PVR_RESOLVE_DEFAULT,
                                           src,
                                           dst,
                                           region,
                                           NULL);
}

VkResult pvr_copy_or_resolve_depth_stencil_region(
   struct pvr_cmd_buffer *cmd_buffer,
   const struct pvr_image *src_image,
   const struct pvr_image *dst_image,
   int resolve_op,
   bool clear_complement,
   const VkClearDepthStencilValue *ds_clear_values,
   const VkImageCopy2 *region)
{
   struct pvr_transfer_cmd transfer_cmd = { 0 };

   pvr_transfer_cmd_init_default(cmd_buffer, &transfer_cmd);

   if (clear_complement) {
      transfer_cmd.clear_color[1].ui = ds_clear_values->stencil;
      transfer_cmd.clear_color[0].f = ds_clear_values->depth;
      transfer_cmd.flags |= PVR_TRANSFER_CMD_FLAGS_FILL;
   }

   return pvr_copy_or_resolve_image_region(cmd_buffer,
                                           resolve_op,
                                           src_image,
                                           dst_image,
                                           region,
                                           &transfer_cmd);
}

static bool pvr_can_merge_ds_regions(const struct pvr_image *src_image,
                                     const struct pvr_image *dst_image,
                                     const VkImageCopy2 *pRegionA,
                                     const VkImageCopy2 *pRegionB)
{
   assert(pRegionA->srcSubresource.aspectMask != 0U);
   assert(pRegionB->srcSubresource.aspectMask != 0U);

   if (!((pRegionA->srcSubresource.aspectMask ^
          pRegionB->srcSubresource.aspectMask) &
         (VK_IMAGE_ASPECT_DEPTH_BIT | VK_IMAGE_ASPECT_STENCIL_BIT))) {
      return false;
   }

   /* Assert if aspectMask mismatch between src and dst, given it's a depth and
    * stencil image so not multi-planar and from the Vulkan 1.0.223 spec:
    *
    *    If neither srcImage nor dstImage has a multi-planar image format then
    *    for each element of pRegions, srcSubresource.aspectMask and
    *    dstSubresource.aspectMask must match.
    */
   assert(pRegionA->srcSubresource.aspectMask ==
          pRegionA->dstSubresource.aspectMask);
   assert(pRegionB->srcSubresource.aspectMask ==
          pRegionB->dstSubresource.aspectMask);

   if (!(pRegionA->srcSubresource.mipLevel ==
            pRegionB->srcSubresource.mipLevel &&
         pRegionA->srcSubresource.baseArrayLayer ==
            pRegionB->srcSubresource.baseArrayLayer &&
         vk_image_subresource_layer_count(&src_image->vk,
                                          &pRegionA->srcSubresource) ==
            vk_image_subresource_layer_count(&src_image->vk,
                                             &pRegionB->srcSubresource))) {
      return false;
   }

   if (!(pRegionA->dstSubresource.mipLevel ==
            pRegionB->dstSubresource.mipLevel &&
         pRegionA->dstSubresource.baseArrayLayer ==
            pRegionB->dstSubresource.baseArrayLayer &&
         vk_image_subresource_layer_count(&dst_image->vk,
                                          &pRegionA->dstSubresource) ==
            vk_image_subresource_layer_count(&dst_image->vk,
                                             &pRegionB->dstSubresource))) {
      return false;
   }

   if (!(pRegionA->srcOffset.x == pRegionB->srcOffset.x &&
         pRegionA->srcOffset.y == pRegionB->srcOffset.y &&
         pRegionA->srcOffset.z == pRegionB->srcOffset.z)) {
      return false;
   }

   if (!(pRegionA->dstOffset.x == pRegionB->dstOffset.x &&
         pRegionA->dstOffset.y == pRegionB->dstOffset.y &&
         pRegionA->dstOffset.z == pRegionB->dstOffset.z)) {
      return false;
   }

   if (!(pRegionA->extent.width == pRegionB->extent.width &&
         pRegionA->extent.height == pRegionB->extent.height &&
         pRegionA->extent.depth == pRegionB->extent.depth)) {
      return false;
   }

   return true;
}

/*
 * apple-g4p: A8 images are linear (pvr_image_init), so copies between buffers and images and between images of the
 * same texel size are strided rectangle copies, run as compute jobs (pvr_arch_apple_rect_op). Single-plane colour
 * images, depth 1, rows and addresses in 4-byte multiples; false when that does not hold (the transfer path then).
 */


static bool apple_img_span(const struct pvr_image *img,
                           const VkImageSubresourceLayers *sub,
                           VkOffset3D off,
                           struct apple_img_span *out)
{
   const struct pvr_image_plane *plane = &img->planes[0];
   const struct pvr_mip_level *mip = &plane->mip_levels[sub->mipLevel];
   const uint32_t bpp = vk_format_get_blocksize(img->vk.format);

   /*
    * apple-g4p (9.69): 3D images too: a z slice is one pitch x height_pitch of the level (the transfer path the copy
    * fell back to hung the A8: GLES3.1 copy_image ..._to_texture3d, "render did not finish")
    */
   const bool is3d = img->vk.image_type == VK_IMAGE_TYPE_3D;
   /*
    * G4P_CPUXFER=1 (2026-12-02, debugging): no compute word copies, every copy / blit / clear on the CPU transfer path
    * (on the laptop's no-op drm-shim the compute jobs do not run, the CPU path does: copy / blit / clear results
    * there become meaningful for linear images too)
    */
   if (g4p_opt(CPUXFER))
      return false;
   if (img->memlayout != PVR_MEMLAYOUT_LINEAR || img->plane_count != 1 ||
       vk_format_is_compressed(img->vk.format) || vk_format_is_depth_or_stencil(img->vk.format) ||
       (off.z && !is3d))
      return false;
   /*
    * 2026-12-15: a multisampled image keeps each pixel's samples next to each other (pvr_image.c), so its rows are
    * samples x pitch bytes and a pixel samples x bpp (copy_and_blit resolve_image *copy_before_resolving: copies of 4x
    * images moved a quarter of each row; the caller scales its row bytes the same way)
    */
   const uint32_t ns = MAX2(img->vk.samples, 1);
   out->addr = PVR_DEV_ADDR_OFFSET(img->dev_addr,
                                   plane->addr_offset +
                                      pvr_image_subresource_offset(img, plane, sub->mipLevel,
                                                                   is3d ? (uint32_t)off.z : sub->baseArrayLayer) +
                                      ((uint64_t)off.y * mip->pitch + (uint64_t)off.x * bpp) * ns);
   out->pitch = mip->pitch * ns;
   out->layer = pvr_image_subresource_stride(img, plane, sub->mipLevel);
   return true;
}

static bool apple_copy_layers(struct pvr_cmd_buffer *cmd_buffer,
                              pvr_dev_addr_t src,
                              uint32_t src_pitch,
                              uint64_t src_layer,
                              pvr_dev_addr_t dst,
                              uint32_t dst_pitch,
                              uint64_t dst_layer,
                              uint32_t row_bytes,
                              uint32_t rows,
                              uint32_t layers,
                              VkResult *result)
{
   if ((src.addr | dst.addr | src_pitch | dst_pitch | row_bytes) & 3)
      return false;
   *result = VK_SUCCESS;
   for (uint32_t l = 0; l < layers && *result == VK_SUCCESS; l++)
      *result = pvr_arch_apple_rect_op(cmd_buffer,
                                       PVR_DEV_ADDR_OFFSET(src, l * src_layer),
                                       src_pitch,
                                       PVR_DEV_ADDR_OFFSET(dst, l * dst_layer),
                                       dst_pitch,
                                       row_bytes,
                                       rows,
                                       0);
   return true;
}

/* buffer <-> image region; true when done here (result in *result) */
static bool apple_buffer_image_region(struct pvr_cmd_buffer *cmd_buffer,
                                      pvr_dev_addr_t buffer_addr,
                                      const struct pvr_image *img,
                                      const VkBufferImageCopy2 *region,
                                      bool to_image,
                                      VkResult *result)
{
   struct apple_img_span sp;

   if (!cmd_buffer->device->ws->features.apple_usc ||
       (region->imageExtent.depth != 1 && img->vk.image_type != VK_IMAGE_TYPE_3D) ||
       !apple_img_span(img, &region->imageSubresource, region->imageOffset, &sp))
      return false;
   const uint32_t bpp = vk_format_get_blocksize(img->vk.format);
   const uint32_t row_len = region->bufferRowLength ? region->bufferRowLength : region->imageExtent.width;
   const uint32_t img_h = region->bufferImageHeight ? region->bufferImageHeight : region->imageExtent.height;
   const pvr_dev_addr_t buf = PVR_DEV_ADDR_OFFSET(buffer_addr, region->bufferOffset);
   const uint64_t buf_layer = (uint64_t)row_len * img_h * bpp;
   /* 3D: the slices (imageExtent.depth) as layers, one buffer image apart */
   const uint32_t layers = img->vk.image_type == VK_IMAGE_TYPE_3D
                              ? region->imageExtent.depth
                              : vk_image_subresource_layer_count(&img->vk, &region->imageSubresource);

   if (to_image)
      return apple_copy_layers(cmd_buffer, buf, row_len * bpp, buf_layer, sp.addr, sp.pitch, sp.layer,
                               region->imageExtent.width * bpp, region->imageExtent.height, layers, result);
   return apple_copy_layers(cmd_buffer, sp.addr, sp.pitch, sp.layer, buf, row_len * bpp, buf_layer,
                            region->imageExtent.width * bpp, region->imageExtent.height, layers, result);
}


void pvr_rogue_CmdCopyImage2(VkCommandBuffer commandBuffer,
                             const VkCopyImageInfo2 *pCopyImageInfo)
{
   VK_FROM_HANDLE(pvr_cmd_buffer, cmd_buffer, commandBuffer);
   VK_FROM_HANDLE(pvr_image, src, pCopyImageInfo->srcImage);
   VK_FROM_HANDLE(pvr_image, dst, pCopyImageInfo->dstImage);

   const bool can_merge_ds = pvr_vk_format_is_combined_ds(src->vk.format) &&
                             pvr_vk_format_is_combined_ds(dst->vk.format);

   PVR_CHECK_COMMAND_BUFFER_BUILDING_STATE(cmd_buffer);

   if (g4p_opt(WSIDBG))
      mesa_loge("g4p: copy image %d -> %d, %u regions, first %ux%u", src->vk.format, dst->vk.format,
                pCopyImageInfo->regionCount, pCopyImageInfo->pRegions[0].extent.width,
                pCopyImageInfo->pRegions[0].extent.height);

   PVR_TRACE_BEGIN_TRANSFER(cmd_buffer, PVR_TRANSFER_OP_COPY_IMAGE);

   for (uint32_t i = 0U; i < pCopyImageInfo->regionCount; i++) {
      VkResult result;
      const VkImageCopy2 *r = &pCopyImageInfo->pRegions[i];
      struct apple_img_span ss, ds;

      /* apple-g4p: linear images of the same texel size: rectangle copies (apple_copy_layers) */
      /* 3D (9.69): its slices are the layers (extent.depth; the 2D side's layer count is the same) */
      const bool any3d = src->vk.image_type == VK_IMAGE_TYPE_3D || dst->vk.image_type == VK_IMAGE_TYPE_3D;
      const uint32_t ncopy = src->vk.image_type == VK_IMAGE_TYPE_3D
                                ? r->extent.depth
                                : vk_image_subresource_layer_count(&src->vk, &r->srcSubresource);
      if (cmd_buffer->device->ws->features.apple_usc && (r->extent.depth == 1 || any3d) &&
          vk_format_get_blocksize(src->vk.format) == vk_format_get_blocksize(dst->vk.format) &&
          apple_img_span(src, &r->srcSubresource, r->srcOffset, &ss) &&
          apple_img_span(dst, &r->dstSubresource, r->dstOffset, &ds) &&
          apple_copy_layers(cmd_buffer, ss.addr, ss.pitch, ss.layer, ds.addr, ds.pitch, ds.layer,
                            r->extent.width * vk_format_get_blocksize(src->vk.format) * MAX2(src->vk.samples, 1),
                            r->extent.height,
                            ncopy, &result)) {
         if (result != VK_SUCCESS)
            break;
         continue;
      }
      /* apple-g4p (2026-12-03): G4P_GPUXFER=1: a vk_meta render (pvr_g4p_meta.c) */
      if (pvr_g4p_meta_copy_image(cmd_buffer, pCopyImageInfo, r))
         continue;

      /* If an application has split a copy between D24S8 images into two
       * separate copy regions (one for the depth aspect and one for the
       * stencil aspect) attempt to merge the two regions back into one blit.
       *
       * This can only be merged if both regions are identical apart from the
       * aspectMask, one of which has to be depth and the other has to be
       * stencil.
       *
       * Only attempt to merge consecutive regions, ignore the case of merging
       * non-consecutive regions.
       */
      if (can_merge_ds && i != (pCopyImageInfo->regionCount - 1)) {
         const bool ret =
            pvr_can_merge_ds_regions(src,
                                     dst,
                                     &pCopyImageInfo->pRegions[i],
                                     &pCopyImageInfo->pRegions[i + 1]);
         if (ret) {
            VkImageCopy2 region = pCopyImageInfo->pRegions[i];

            region.srcSubresource.aspectMask = VK_IMAGE_ASPECT_DEPTH_BIT |
                                               VK_IMAGE_ASPECT_STENCIL_BIT;
            region.dstSubresource.aspectMask = VK_IMAGE_ASPECT_DEPTH_BIT |
                                               VK_IMAGE_ASPECT_STENCIL_BIT;

            result = pvr_copy_or_resolve_color_image_region(cmd_buffer,
                                                            src,
                                                            dst,
                                                            &region);
            if (result != VK_SUCCESS)
               goto end_cmd_copy_image2;

            /* Skip the next region as it has been processed with the last
             * region.
             */
            i++;

            continue;
         }
      }

      result =
         pvr_copy_or_resolve_color_image_region(cmd_buffer,
                                                src,
                                                dst,
                                                &pCopyImageInfo->pRegions[i]);
      if (result != VK_SUCCESS)
         goto end_cmd_copy_image2;
   }

end_cmd_copy_image2:
   PVR_TRACE_END_TRANSFER(cmd_buffer);
}

VkResult
pvr_copy_buffer_to_image_region_format(struct pvr_cmd_buffer *const cmd_buffer,
                                       const pvr_dev_addr_t buffer_dev_addr,
                                       const uint32_t buffer_alignment,
                                       const struct pvr_image *const image,
                                       const VkBufferImageCopy2 *const region,
                                       const VkFormat src_format,
                                       const VkFormat dst_format,
                                       const uint32_t flags)
{
   enum pipe_format pformat = vk_format_to_pipe_format(dst_format);
   uint32_t row_length_in_texels;
   uint32_t buffer_slice_size;
   uint32_t buffer_layer_size;
   uint32_t height_in_blks;
   uint32_t row_length;
   uint32_t layer_count;

   if (region->bufferRowLength == 0)
      row_length_in_texels = region->imageExtent.width;
   else
      row_length_in_texels = region->bufferRowLength;

   if (region->bufferImageHeight == 0)
      height_in_blks = region->imageExtent.height;
   else
      height_in_blks = region->bufferImageHeight;

   row_length = row_length_in_texels * vk_format_get_blocksize(src_format);
   buffer_slice_size = height_in_blks * row_length;

   /* A compressed image is copied in elements of its block size (the raw copy
    * format), so the compressed test on the copy format never ran: the buffer's
    * rows and slices are rows of blocks of the image's format.
    * pvr_setup_buffer_surface() takes the row length in texels and divides it
    * by the block width itself.
    */
   const enum pipe_format image_pformat = vk_format_to_pipe_format(
      vk_format_get_plane_aspect_format(image->vk.format,
                                        region->imageSubresource.aspectMask));
   if (util_format_is_compressed(image_pformat)) {
      const uint32_t bw = util_format_get_blockwidth(image_pformat);
      const uint32_t bh = util_format_get_blockheight(image_pformat);

      height_in_blks = DIV_ROUND_UP(height_in_blks, bh);
      buffer_slice_size = height_in_blks *
                          DIV_ROUND_UP(row_length_in_texels, bw) *
                          util_format_get_blocksize(image_pformat);
   } else if (util_format_is_compressed(pformat)) {
      height_in_blks =
         DIV_ROUND_UP(height_in_blks, util_format_get_blockheight(pformat));
      row_length_in_texels =
         DIV_ROUND_UP(row_length_in_texels,
                      util_format_get_blockwidth(pformat)) *
         util_format_get_blocksize(pformat);
      row_length = row_length_in_texels * vk_format_get_blocksize(src_format);
      buffer_slice_size = height_in_blks * row_length;
   }
   buffer_layer_size = buffer_slice_size * region->imageExtent.depth;
   buffer_layer_size = align(buffer_layer_size, buffer_alignment);

   layer_count =
      vk_image_subresource_layer_count(&image->vk, &region->imageSubresource);

   for (uint32_t i = 0; i < region->imageExtent.depth; i++) {
      const uint32_t depth = i + (uint32_t)region->imageOffset.z;

      for (uint32_t j = 0; j < layer_count; j++) {
         const VkDeviceSize buffer_offset = region->bufferOffset +
                                            (j * buffer_layer_size) +
                                            (i * buffer_slice_size);
         struct pvr_transfer_cmd *transfer_cmd;
         VkResult result;

         transfer_cmd = pvr_transfer_cmd_alloc(cmd_buffer);
         if (!transfer_cmd)
            return VK_ERROR_OUT_OF_HOST_MEMORY;

         transfer_cmd->flags = flags;

         pvr_setup_buffer_surface(
            &transfer_cmd->sources[0].surface,
            &transfer_cmd->sources[0].mappings[0].src_rect,
            buffer_dev_addr,
            buffer_offset,
            src_format,
            vk_format_get_plane_aspect_format(
               image->vk.format,
               region->imageSubresource.aspectMask),
            region->imageExtent.width,
            region->imageExtent.height,
            row_length_in_texels);

         transfer_cmd->sources[0].surface.sample_count = image->vk.samples;
         transfer_cmd->sources[0].surface.depth = 1;
         transfer_cmd->source_count = 1;

         pvr_setup_transfer_surface(cmd_buffer->device,
                                    &transfer_cmd->dst,
                                    &transfer_cmd->scissor,
                                    image,
                                    region->imageSubresource.baseArrayLayer + j,
                                    region->imageSubresource.mipLevel,
                                    &region->imageOffset,
                                    &region->imageExtent,
                                    depth,
                                    dst_format,
                                    region->imageSubresource.aspectMask);

         transfer_cmd->sources[0].mappings[0].dst_rect = transfer_cmd->scissor;
         transfer_cmd->sources[0].mapping_count++;

         result =
            pvr_arch_cmd_buffer_add_transfer_cmd(cmd_buffer, transfer_cmd);
         if (result != VK_SUCCESS) {
            vk_free(&cmd_buffer->vk.pool->alloc, transfer_cmd);
            return result;
         }
      }
   }

   return VK_SUCCESS;
}


static VkResult
pvr_copy_buffer_to_image_region(struct pvr_cmd_buffer *const cmd_buffer,
                                const pvr_dev_addr_t buffer_dev_addr,
                                const struct pvr_image *const image,
                                const VkBufferImageCopy2 *const region)
{
   const VkImageAspectFlags aspect_mask = region->imageSubresource.aspectMask;
   const uint32_t buffer_alignment = 1;
   VkFormat src_format;
   VkFormat dst_format;
   uint32_t flags = 0;
   VkResult apple_result;

   if (apple_buffer_image_region(cmd_buffer, buffer_dev_addr, image, region, true, &apple_result))
      return apple_result;

   /* From the Vulkan spec:
    *
    *    dstImage must have a sample count equal to VK_SAMPLE_COUNT_1_BIT
    */
   assert(image->vk.samples == VK_SAMPLE_COUNT_1_BIT);

   if (vk_format_has_depth(image->vk.format) &&
       vk_format_has_stencil(image->vk.format)) {
      flags |= PVR_TRANSFER_CMD_FLAGS_DSMERGE;

      if ((aspect_mask & VK_IMAGE_ASPECT_STENCIL_BIT) != 0) {
         src_format = vk_format_stencil_only(image->vk.format);
      } else {
         src_format = vk_format_depth_only(image->vk.format);
         flags |= PVR_TRANSFER_CMD_FLAGS_PICKD;
      }

      dst_format = image->vk.format;
   } else {
      src_format = pvr_get_raw_copy_format(
         vk_format_get_plane_aspect_format(image->vk.format, aspect_mask));
      dst_format = src_format;
   }

   return pvr_copy_buffer_to_image_region_format(cmd_buffer,
                                                 buffer_dev_addr,
                                                 buffer_alignment,
                                                 image,
                                                 region,
                                                 src_format,
                                                 dst_format,
                                                 flags);
}

void pvr_rogue_CmdCopyBufferToImage2(
   VkCommandBuffer commandBuffer,
   const VkCopyBufferToImageInfo2 *pCopyBufferToImageInfo)
{
   VK_FROM_HANDLE(pvr_buffer, src, pCopyBufferToImageInfo->srcBuffer);
   VK_FROM_HANDLE(pvr_image, dst, pCopyBufferToImageInfo->dstImage);
   VK_FROM_HANDLE(pvr_cmd_buffer, cmd_buffer, commandBuffer);

   PVR_CHECK_COMMAND_BUFFER_BUILDING_STATE(cmd_buffer);

   PVR_TRACE_BEGIN_TRANSFER(cmd_buffer, PVR_TRANSFER_OP_COPY_BUFFER_TO_IMAGE);

   for (uint32_t i = 0; i < pCopyBufferToImageInfo->regionCount; i++) {
      /*
       * apple-g4p (2026-12-03): G4P_GPUXFER=1: twiddled images through a vk_meta render (pvr_g4p_meta.c); linear
       * ones keep the compute word copies (apple_buffer_image_region)
       */
      if (dst->memlayout != PVR_MEMLAYOUT_LINEAR &&
          pvr_g4p_meta_copy_buffer_to_image(cmd_buffer, pCopyBufferToImageInfo, &pCopyBufferToImageInfo->pRegions[i]))
         continue;
      const VkResult result =
         pvr_copy_buffer_to_image_region(cmd_buffer,
                                         src->dev_addr,
                                         dst,
                                         &pCopyBufferToImageInfo->pRegions[i]);
      if (result != VK_SUCCESS)
         goto end_cmd_copy_buffer_to_image2;
   }

end_cmd_copy_buffer_to_image2:
   PVR_TRACE_END_TRANSFER(cmd_buffer);
}

VkResult
pvr_copy_image_to_buffer_region_format(struct pvr_cmd_buffer *const cmd_buffer,
                                       const struct pvr_image *const image,
                                       const pvr_dev_addr_t buffer_dev_addr,
                                       const uint32_t buffer_alignment,
                                       const VkBufferImageCopy2 *const region,
                                       const VkFormat src_format,
                                       const VkFormat dst_format)
{
   enum pipe_format pformat = vk_format_to_pipe_format(
      vk_format_get_plane_aspect_format(image->vk.format,
                                        region->imageSubresource.aspectMask));
   struct pvr_transfer_cmd_surface dst_surface = { 0 };
   VkImageSubresource sub_resource;
   uint32_t buffer_image_height;
   uint32_t buffer_row_length;
   uint32_t buffer_slice_size;
   uint32_t max_array_layers;
   VkRect2D dst_rect = { 0 };
   uint32_t max_depth_slice;
   VkSubresourceLayout info;

   if (region->bufferRowLength == 0)
      buffer_row_length = region->imageExtent.width;
   else
      buffer_row_length = region->bufferRowLength;

   if (region->bufferImageHeight == 0)
      buffer_image_height = region->imageExtent.height;
   else
      buffer_image_height = region->bufferImageHeight;

   max_array_layers =
      region->imageSubresource.baseArrayLayer +
      vk_image_subresource_layer_count(&image->vk, &region->imageSubresource);

   /* in elements of the copy format: a compressed image's are its blocks */
   if (util_format_is_compressed(pformat)) {
      buffer_slice_size =
         DIV_ROUND_UP(buffer_image_height, util_format_get_blockheight(pformat)) *
         DIV_ROUND_UP(buffer_row_length, util_format_get_blockwidth(pformat)) *
         vk_format_get_blocksize(dst_format);
   } else {
      buffer_slice_size = buffer_image_height * buffer_row_length *
                          vk_format_get_blocksize(dst_format);
   }

   buffer_slice_size = align(buffer_slice_size, buffer_alignment);

   max_depth_slice = region->imageExtent.depth + region->imageOffset.z;

   pvr_setup_buffer_surface(
      &dst_surface,
      &dst_rect,
      buffer_dev_addr,
      region->bufferOffset,
      dst_format,
      vk_format_get_plane_aspect_format(image->vk.format,
                                        region->imageSubresource.aspectMask),
      /* the region only, as the buffer to image copy: the buffer need not hold the rest of its row length and image
       * height (image_to_buffer tightly_sized_buffer_offset_r32g32b32_uint) */
      region->imageExtent.width,
      region->imageExtent.height,
      buffer_row_length);

   dst_rect.extent.width = region->imageExtent.width;
   dst_rect.extent.height = region->imageExtent.height;
   dst_surface.sample_count = image->vk.samples;

   if (util_format_is_compressed(pformat)) {
      uint32_t block_width = util_format_get_blockwidth(pformat);
      uint32_t block_height = util_format_get_blockheight(pformat);

      dst_rect.extent.width =
         MAX2(1U, DIV_ROUND_UP(dst_rect.extent.width, block_width));
      dst_rect.extent.height =
         MAX2(1U, DIV_ROUND_UP(dst_rect.extent.height, block_height));
   }

   sub_resource = (VkImageSubresource){
      .aspectMask = region->imageSubresource.aspectMask,
      .mipLevel = region->imageSubresource.mipLevel,
      .arrayLayer = region->imageSubresource.baseArrayLayer,
   };

   pvr_get_image_subresource_layout(image, &sub_resource, &info);

   for (uint32_t i = region->imageSubresource.baseArrayLayer;
        i < max_array_layers;
        i++) {
      struct pvr_transfer_cmd_surface src_surface = { 0 };
      VkRect2D src_rect = { 0 };

      /* Note: Set the depth to the initial depth offset, the memory address (or
       * the z_position) for the depth slice will be incremented manually in the
       * loop below.
       */
      pvr_setup_transfer_surface(cmd_buffer->device,
                                 &src_surface,
                                 &src_rect,
                                 image,
                                 i,
                                 region->imageSubresource.mipLevel,
                                 &region->imageOffset,
                                 &region->imageExtent,
                                 region->imageOffset.z,
                                 src_format,
                                 region->imageSubresource.aspectMask);

      for (uint32_t j = region->imageOffset.z; j < max_depth_slice; j++) {
         struct pvr_transfer_cmd *transfer_cmd;
         VkResult result;

         /* TODO: See if we can allocate all the transfer cmds in one go. */
         transfer_cmd = pvr_transfer_cmd_alloc(cmd_buffer);
         if (!transfer_cmd)
            return vk_error(cmd_buffer->device, VK_ERROR_OUT_OF_HOST_MEMORY);

         transfer_cmd->sources[0].mappings[0].src_rect = src_rect;
         transfer_cmd->sources[0].mappings[0].dst_rect = dst_rect;
         transfer_cmd->sources[0].mapping_count++;

         transfer_cmd->sources[0].surface = src_surface;
         transfer_cmd->source_count = 1;

         transfer_cmd->dst = dst_surface;
         transfer_cmd->scissor = dst_rect;

         result =
            pvr_arch_cmd_buffer_add_transfer_cmd(cmd_buffer, transfer_cmd);
         if (result != VK_SUCCESS) {
            vk_free(&cmd_buffer->vk.pool->alloc, transfer_cmd);
            return result;
         }

         dst_surface.dev_addr.addr += buffer_slice_size;

         if (src_surface.mem_layout == PVR_MEMLAYOUT_3DTWIDDLED)
            src_surface.z_position += 1.0f;
         else
            src_surface.dev_addr.addr += info.depthPitch;
      }
   }

   return VK_SUCCESS;
}

static VkResult
pvr_copy_image_to_buffer_region(struct pvr_cmd_buffer *const cmd_buffer,
                                const struct pvr_image *const image,
                                const pvr_dev_addr_t buffer_dev_addr,
                                const VkBufferImageCopy2 *const region)
{
   const VkImageAspectFlags aspect_mask = region->imageSubresource.aspectMask;

   VkFormat src_format = pvr_get_copy_format(image->vk.format, aspect_mask);
   const uint32_t buffer_alignment = 1;
   VkFormat dst_format;
   VkResult apple_result;

   if (apple_buffer_image_region(cmd_buffer, buffer_dev_addr, image, region, false, &apple_result))
      return apple_result;


   /* From the Vulkan spec:
    *
    *    srcImage must have a sample count equal to VK_SAMPLE_COUNT_1_BIT
    */
   assert(image->vk.samples == VK_SAMPLE_COUNT_1_BIT);

   /* All but stencil aspect copies can nearly all be done using an appropriate
    * raw format.
    */
   if (aspect_mask & (~VK_IMAGE_ASPECT_STENCIL_BIT)) {
      if (src_format == VK_FORMAT_D32_SFLOAT_S8_UINT) {
         dst_format = VK_FORMAT_D32_SFLOAT;
      } else {
         src_format = pvr_get_raw_copy_format(src_format);

         dst_format = src_format;
      }
   } else if (aspect_mask & VK_IMAGE_ASPECT_STENCIL_BIT) {
      /* From the Vulkan spec:
       *
       *    Data copied to or from the stencil aspect of any depth/stencil
       *    format is tightly packed with one VK_FORMAT_S8_UINT value per texel.
       */
      dst_format = VK_FORMAT_S8_UINT;
   } else {
      UNREACHABLE("");
   }

   return pvr_copy_image_to_buffer_region_format(cmd_buffer,
                                                 image,
                                                 buffer_dev_addr,
                                                 buffer_alignment,
                                                 region,
                                                 src_format,
                                                 dst_format);
}

void pvr_rogue_CmdCopyImageToBuffer2(
   VkCommandBuffer commandBuffer,
   const VkCopyImageToBufferInfo2 *pCopyImageToBufferInfo)
{
   VK_FROM_HANDLE(pvr_buffer, dst, pCopyImageToBufferInfo->dstBuffer);
   VK_FROM_HANDLE(pvr_image, src, pCopyImageToBufferInfo->srcImage);
   VK_FROM_HANDLE(pvr_cmd_buffer, cmd_buffer, commandBuffer);

   PVR_CHECK_COMMAND_BUFFER_BUILDING_STATE(cmd_buffer);

   PVR_TRACE_BEGIN_TRANSFER(cmd_buffer, PVR_TRANSFER_OP_COPY_IMAGE_TO_BUFFER);

   for (uint32_t i = 0U; i < pCopyImageToBufferInfo->regionCount; i++) {
      const VkBufferImageCopy2 *region = &pCopyImageToBufferInfo->pRegions[i];

      /*
       * apple-g4p (2026-12-03): G4P_GPUXFER=1: twiddled images through a vk_meta dispatch (pvr_g4p_meta.c); linear
       * ones keep the compute word copies (apple_buffer_image_region)
       */
      if (src->memlayout != PVR_MEMLAYOUT_LINEAR &&
          pvr_g4p_meta_copy_image_to_buffer(cmd_buffer, pCopyImageToBufferInfo, region))
         continue;

      const VkResult result = pvr_copy_image_to_buffer_region(cmd_buffer,
                                                              src,
                                                              dst->dev_addr,
                                                              region);
      if (result != VK_SUCCESS)
         goto end_cmd_copy_image_to_buffer2;
   }

end_cmd_copy_image_to_buffer2:
   PVR_TRACE_END_TRANSFER(cmd_buffer);
}

static void pvr_calc_mip_level_extents(const struct pvr_image *image,
                                       uint16_t mip_level,
                                       VkExtent3D *extent_out)
{
   /* 3D textures are clamped to 4x4x4. */
   const uint32_t clamp = (image->vk.image_type == VK_IMAGE_TYPE_3D) ? 4 : 1;
   const VkExtent3D *extent = &image->vk.extent;

   extent_out->width = MAX2(extent->width >> mip_level, clamp);
   extent_out->height = MAX2(extent->height >> mip_level, clamp);
   extent_out->depth = MAX2(extent->depth >> mip_level, clamp);
}

static VkResult pvr_clear_image_range(struct pvr_cmd_buffer *cmd_buffer,
                                      const struct pvr_image *image,
                                      const VkClearColorValue *pColor,
                                      const VkImageSubresourceRange *psRange,
                                      uint32_t flags)
{
   const uint32_t layer_count =
      vk_image_subresource_layer_count(&image->vk, psRange);
   const uint32_t max_layers = psRange->baseArrayLayer + layer_count;
   VkFormat format = image->vk.format;
   const VkOffset3D offset = { 0 };
   VkExtent3D mip_extent;

   assert((psRange->baseArrayLayer + layer_count) <= image->vk.array_layers);

   for (uint32_t layer = psRange->baseArrayLayer; layer < max_layers; layer++) {
      const uint32_t level_count =
         vk_image_subresource_level_count(&image->vk, psRange);
      const uint32_t max_level = psRange->baseMipLevel + level_count;

      assert((psRange->baseMipLevel + level_count) <= image->vk.mip_levels);

      for (uint32_t level = psRange->baseMipLevel; level < max_level; level++) {
         pvr_calc_mip_level_extents(image, level, &mip_extent);

         for (uint32_t depth = 0; depth < mip_extent.depth; depth++) {
            struct pvr_transfer_cmd *transfer_cmd;
            VkResult result;

            transfer_cmd = pvr_transfer_cmd_alloc(cmd_buffer);
            if (!transfer_cmd)
               return VK_ERROR_OUT_OF_HOST_MEMORY;

            transfer_cmd->flags |= flags;
            transfer_cmd->flags |= PVR_TRANSFER_CMD_FLAGS_FILL;

            for (uint32_t i = 0; i < ARRAY_SIZE(transfer_cmd->clear_color); i++)
               transfer_cmd->clear_color[i].ui = pColor->uint32[i];

            pvr_setup_transfer_surface(cmd_buffer->device,
                                       &transfer_cmd->dst,
                                       &transfer_cmd->scissor,
                                       image,
                                       layer,
                                       level,
                                       &offset,
                                       &mip_extent,
                                       depth,
                                       format,
                                       psRange->aspectMask);

            result =
               pvr_arch_cmd_buffer_add_transfer_cmd(cmd_buffer, transfer_cmd);
            if (result != VK_SUCCESS) {
               vk_free(&cmd_buffer->vk.pool->alloc, transfer_cmd);
               return result;
            }
         }
      }
   }

   return VK_SUCCESS;
}

/*
 * apple-g4p: clears of linear 4-byte-texel colour images are fills of the rectangle of each level and layer
 * (pvr_arch_apple_rect_op with an invalid source); true when done here
 */
static bool apple_clear_color_range(struct pvr_cmd_buffer *cmd_buffer,
                                    const struct pvr_image *img,
                                    const VkClearColorValue *color,
                                    const VkImageSubresourceRange *range,
                                    VkResult *result)
{
   const enum pipe_format pf = vk_format_to_pipe_format(img->vk.format);
   uint32_t packed = 0;

   if (!cmd_buffer->device->ws->features.apple_usc || vk_format_get_blocksize(img->vk.format) != 4 ||
       g4p_opt(CPUXFER) /* apple_img_span */ || img->memlayout != PVR_MEMLAYOUT_LINEAR || img->plane_count != 1 || vk_format_is_compressed(img->vk.format) ||
       vk_format_is_depth_or_stencil(img->vk.format) || img->vk.image_type == VK_IMAGE_TYPE_3D)
      return false;
   if (util_format_is_pure_integer(pf)) {
      util_format_pack_rgba(pf, &packed, color->uint32, 1);
   } else if (util_format_is_scaled(pf)) {
      /* USCALED / SSCALED: integer clear values, as the CPU fill (pvr_arch_job_transfer.c apple_cpu_transfer) */
      const struct util_format_description *d = util_format_description(pf);
      const bool sgn = d->channel[util_format_get_first_non_void_channel(pf)].type == UTIL_FORMAT_TYPE_SIGNED;
      float c[4];
      for (unsigned i = 0; i < 4; i++)
         c[i] = sgn ? (float)color->int32[i] : (float)color->uint32[i];
      util_format_pack_rgba(pf, &packed, c, 1);
   } else {
      util_format_pack_rgba(pf, &packed, color->float32, 1);
   }
   *result = VK_SUCCESS;
   const uint32_t levels = vk_image_subresource_level_count(&img->vk, range);
   const uint32_t layers = vk_image_subresource_layer_count(&img->vk, range);
   const uint32_t ns = MAX2(img->vk.samples, 1);
   for (uint32_t l = 0; l < levels && *result == VK_SUCCESS; l++) {
      const struct pvr_image_plane *plane = &img->planes[0];
      const struct pvr_mip_level *mip = &plane->mip_levels[range->baseMipLevel + l];
      const uint32_t w = u_minify(img->vk.extent.width, range->baseMipLevel + l);
      const uint32_t h = u_minify(img->vk.extent.height, range->baseMipLevel + l);
      for (uint32_t a = 0; a < layers && *result == VK_SUCCESS; a++) {
         const pvr_dev_addr_t base =
            PVR_DEV_ADDR_OFFSET(img->dev_addr,
                                plane->addr_offset + pvr_image_layer_offset(plane, range->baseMipLevel + l,
                                                                       range->baseArrayLayer + a));
         if ((base.addr | mip->pitch) & 3)
            return a == 0 && l == 0 ? false : (*result = VK_ERROR_FORMAT_NOT_SUPPORTED, true);
         /* a pixel's samples lie next to each other: rows of samples x pitch bytes, as in apple_img_span() (before
          * 2026-12-23 a 4x clear reached the first quarter of the rows only) */
         *result = pvr_arch_apple_rect_op(cmd_buffer, PVR_DEV_ADDR_INVALID, 0, base, mip->pitch * ns, w * 4 * ns, h,
                                          packed);
      }
   }
   return true;
}

void pvr_rogue_CmdClearColorImage(VkCommandBuffer commandBuffer,
                                  VkImage _image,
                                  VkImageLayout imageLayout,
                                  const VkClearColorValue *pColor,
                                  uint32_t rangeCount,
                                  const VkImageSubresourceRange *pRanges)
{
   VK_FROM_HANDLE(pvr_cmd_buffer, cmd_buffer, commandBuffer);
   VK_FROM_HANDLE(pvr_image, image, _image);

   if (g4p_opt(WSIDBG))
      mesa_loge("g4p: ClearColorImage: format %u, %u ranges", image->vk.format, rangeCount);
   for (uint32_t i = 0; i < rangeCount; i++) {
      VkResult apple_result;
      if (apple_clear_color_range(cmd_buffer, image, pColor, &pRanges[i], &apple_result)) {
         if (apple_result != VK_SUCCESS)
            return;
         continue;
      }
      /* apple-g4p (2026-12-03): G4P_GPUXFER=1: a vk_meta render whose load op clears (pvr_g4p_meta.c) */
      if (pvr_g4p_meta_clear_color(cmd_buffer, image, imageLayout, pColor, &pRanges[i]))
         continue;
      const VkResult result =
         pvr_clear_image_range(cmd_buffer, image, pColor, &pRanges[i], 0);
      if (result != VK_SUCCESS)
         return;
   }
}

void pvr_clear_depth_stencil_image(struct pvr_cmd_buffer *cmd_buffer,
                                   const struct pvr_image *image,
                                   const VkClearDepthStencilValue *pDepthStencil,
                                   uint32_t rangeCount,
                                   const VkImageSubresourceRange *pRanges)
{
   for (uint32_t i = 0; i < rangeCount; i++) {
      const VkImageAspectFlags ds_aspect = VK_IMAGE_ASPECT_DEPTH_BIT |
                                           VK_IMAGE_ASPECT_STENCIL_BIT;
      VkClearColorValue clear_ds = { 0 };
      uint32_t flags = 0U;
      VkResult result;

      if (vk_format_aspects(image->vk.format) == ds_aspect &&
          pRanges[i].aspectMask != ds_aspect) {
         /* A depth or stencil blit to a packed_depth_stencil requires a merge
          * operation.
          */
         flags |= PVR_TRANSFER_CMD_FLAGS_DSMERGE;

         if (pRanges[i].aspectMask & VK_IMAGE_ASPECT_DEPTH_BIT)
            flags |= PVR_TRANSFER_CMD_FLAGS_PICKD;
      }

      clear_ds.float32[0] = pDepthStencil->depth;
      clear_ds.uint32[1] = pDepthStencil->stencil;

      result =
         pvr_clear_image_range(cmd_buffer, image, &clear_ds, pRanges + i, flags);
      if (result != VK_SUCCESS)
         return;
   }
}

void pvr_rogue_CmdClearDepthStencilImage(
   VkCommandBuffer commandBuffer,
   VkImage _image,
   VkImageLayout imageLayout,
   const VkClearDepthStencilValue *pDepthStencil,
   uint32_t rangeCount,
   const VkImageSubresourceRange *pRanges)
{
   VK_FROM_HANDLE(pvr_cmd_buffer, cmd_buffer, commandBuffer);
   VK_FROM_HANDLE(pvr_image, image, _image);

   pvr_clear_depth_stencil_image(cmd_buffer,
                                 image,
                                 pDepthStencil,
                                 rangeCount,
                                 pRanges);
}

static VkResult pvr_cmd_copy_buffer_region(struct pvr_cmd_buffer *cmd_buffer,
                                           pvr_dev_addr_t src_addr,
                                           VkDeviceSize src_offset,
                                           pvr_dev_addr_t dst_addr,
                                           VkDeviceSize dst_offset,
                                           VkDeviceSize size,
                                           uint32_t fill_data,
                                           bool is_fill)
{
   VkDeviceSize offset = 0;

   /*
    * apple-g4p: the transfer queue's fragment programs are not encodable for the A8 yet; word-aligned buffer copies
    * and fills run as compute jobs instead
    */
   if (cmd_buffer->device->ws->features.apple_usc && !g4p_opt(CPUXFER) /* apple_img_span */ &&
       !((src_addr.addr + src_offset) & 3) && !((dst_addr.addr + dst_offset) & 3) && !(size & 3)) {
      return pvr_arch_apple_buffer_op(cmd_buffer,
                                      is_fill ? PVR_DEV_ADDR_INVALID
                                              : PVR_DEV_ADDR_OFFSET(src_addr, src_offset),
                                      PVR_DEV_ADDR_OFFSET(dst_addr, dst_offset),
                                      size,
                                      fill_data);
   }

   while (offset < size) {
      const VkDeviceSize remaining_size = size - offset;
      struct pvr_transfer_cmd *transfer_cmd;
      uint32_t src_align = (src_addr.addr + offset + src_offset) & 0xF;
      uint32_t dst_align = (dst_addr.addr + offset + src_offset) & 0xF;
      uint32_t texel_width;
      VkDeviceSize texels;
      VkFormat vk_format;
      VkResult result;
      uint32_t height;
      uint32_t width;

      if (is_fill) {
         vk_format = VK_FORMAT_R32_UINT;
         texel_width = 4U;
      } else if (remaining_size >= 16U && (src_align % 16U) == 0 &&
                 (dst_align % 16U) == 0) {
         /* Only if address is 128bpp aligned */
         vk_format = VK_FORMAT_R32G32B32A32_UINT;
         texel_width = 16U;
      } else if (remaining_size >= 4U) {
         vk_format = VK_FORMAT_R32_UINT;
         texel_width = 4U;
      } else {
         vk_format = VK_FORMAT_R8_UINT;
         texel_width = 1U;
      }

      texels = remaining_size / texel_width;

      /* Try to do max-width rects, fall back to a 1-height rect for the
       * remainder.
       */
      if (texels > PVR_MAX_TRANSFER_SIZE_IN_TEXELS) {
         width = PVR_MAX_TRANSFER_SIZE_IN_TEXELS;
         height = texels / PVR_MAX_TRANSFER_SIZE_IN_TEXELS;
         height = MIN2(height, PVR_MAX_TRANSFER_SIZE_IN_TEXELS);
      } else {
         width = texels;
         height = 1;
      }

      transfer_cmd = pvr_transfer_cmd_alloc(cmd_buffer);
      if (!transfer_cmd)
         return VK_ERROR_OUT_OF_HOST_MEMORY;

      if (!is_fill) {
         pvr_setup_buffer_surface(
            &transfer_cmd->sources[0].surface,
            &transfer_cmd->sources[0].mappings[0].src_rect,
            src_addr,
            offset + src_offset,
            vk_format,
            vk_format,
            width,
            height,
            width);
         transfer_cmd->source_count = 1;
      } else {
         transfer_cmd->flags |= PVR_TRANSFER_CMD_FLAGS_FILL;

         for (uint32_t i = 0; i < ARRAY_SIZE(transfer_cmd->clear_color); i++)
            transfer_cmd->clear_color[i].ui = fill_data;
      }

      pvr_setup_buffer_surface(&transfer_cmd->dst,
                               &transfer_cmd->scissor,
                               dst_addr,
                               offset + dst_offset,
                               vk_format,
                               vk_format,
                               width,
                               height,
                               width);

      if (transfer_cmd->source_count > 0) {
         transfer_cmd->sources[0].mappings[0].dst_rect = transfer_cmd->scissor;

         transfer_cmd->sources[0].mapping_count++;
      }

      result = pvr_arch_cmd_buffer_add_transfer_cmd(cmd_buffer, transfer_cmd);
      if (result != VK_SUCCESS) {
         vk_free(&cmd_buffer->vk.pool->alloc, transfer_cmd);
         return result;
      }

      offset += width * height * texel_width;
   }

   return VK_SUCCESS;
}

void pvr_rogue_CmdUpdateBuffer(VkCommandBuffer commandBuffer,
                               VkBuffer dstBuffer,
                               VkDeviceSize dstOffset,
                               VkDeviceSize dataSize,
                               const void *pData)
{
   VK_FROM_HANDLE(pvr_cmd_buffer, cmd_buffer, commandBuffer);
   VK_FROM_HANDLE(pvr_buffer, dst, dstBuffer);
   struct pvr_suballoc_bo *pvr_bo;
   VkResult result;

   PVR_CHECK_COMMAND_BUFFER_BUILDING_STATE(cmd_buffer);

   result =
      pvr_arch_cmd_buffer_upload_general(cmd_buffer, pData, dataSize, &pvr_bo);
   if (result != VK_SUCCESS)
      return;

   pvr_cmd_copy_buffer_region(cmd_buffer,
                              pvr_bo->dev_addr,
                              0,
                              dst->dev_addr,
                              dstOffset,
                              dataSize,
                              0U,
                              false);
}

void pvr_rogue_CmdCopyBuffer2(VkCommandBuffer commandBuffer,
                              const VkCopyBufferInfo2 *pCopyBufferInfo)
{
   VK_FROM_HANDLE(pvr_buffer, src, pCopyBufferInfo->srcBuffer);
   VK_FROM_HANDLE(pvr_buffer, dst, pCopyBufferInfo->dstBuffer);
   VK_FROM_HANDLE(pvr_cmd_buffer, cmd_buffer, commandBuffer);

   PVR_CHECK_COMMAND_BUFFER_BUILDING_STATE(cmd_buffer);

   PVR_TRACE_BEGIN_TRANSFER(cmd_buffer, PVR_TRANSFER_OP_COPY_BUFFER);

   for (uint32_t i = 0; i < pCopyBufferInfo->regionCount; i++) {
      const VkResult result =
         pvr_cmd_copy_buffer_region(cmd_buffer,
                                    src->dev_addr,
                                    pCopyBufferInfo->pRegions[i].srcOffset,
                                    dst->dev_addr,
                                    pCopyBufferInfo->pRegions[i].dstOffset,
                                    pCopyBufferInfo->pRegions[i].size,
                                    0U,
                                    false);
      if (result != VK_SUCCESS)
         goto end_cmd_copy_buffer2;
   }

end_cmd_copy_buffer2:
   PVR_TRACE_END_TRANSFER(cmd_buffer);
}

void pvr_rogue_CmdFillBuffer(VkCommandBuffer commandBuffer,
                             VkBuffer dstBuffer,
                             VkDeviceSize dstOffset,
                             VkDeviceSize fillSize,
                             uint32_t data)
{
   VK_FROM_HANDLE(pvr_cmd_buffer, cmd_buffer, commandBuffer);
   VK_FROM_HANDLE(pvr_buffer, dst, dstBuffer);

   PVR_CHECK_COMMAND_BUFFER_BUILDING_STATE(cmd_buffer);

   PVR_TRACE_BEGIN_TRANSFER(cmd_buffer, PVR_TRANSFER_OP_COPY_BUFFER);

   fillSize = vk_buffer_range(&dst->vk, dstOffset, fillSize);

   /* From the Vulkan spec:
    *
    *    "size is the number of bytes to fill, and must be either a multiple
    *    of 4, or VK_WHOLE_SIZE to fill the range from offset to the end of
    *    the buffer. If VK_WHOLE_SIZE is used and the remaining size of the
    *    buffer is not a multiple of 4, then the nearest smaller multiple is
    *    used."
    */
   fillSize &= ~3ULL;

   pvr_cmd_copy_buffer_region(cmd_buffer,
                              PVR_DEV_ADDR_INVALID,
                              0,
                              dst->dev_addr,
                              dstOffset,
                              fillSize,
                              data,
                              true);

   PVR_TRACE_END_TRANSFER(cmd_buffer);
}

/**
 * \brief Returns the maximum number of layers to clear starting from base_layer
 * that contain or match the target rectangle.
 *
 * \param[in] target_rect      The region which the clear should contain or
 *                             match.
 * \param[in] base_layer       The layer index to start at.
 * \param[in] clear_rect_count Amount of clear_rects
 * \param[in] clear_rects      Array of clear rects.
 *
 * \return Max number of layers that cover or match the target region.
 */
static uint32_t
pvr_get_max_layers_covering_target(VkRect2D target_rect,
                                   uint32_t base_layer,
                                   uint32_t clear_rect_count,
                                   const VkClearRect *clear_rects)
{
   const int32_t target_x0 = target_rect.offset.x;
   const int32_t target_x1 = target_x0 + (int32_t)target_rect.extent.width;
   const int32_t target_y0 = target_rect.offset.y;
   const int32_t target_y1 = target_y0 + (int32_t)target_rect.extent.height;

   uint32_t layer_count = 0;

   assert((int64_t)target_x0 + (int64_t)target_rect.extent.width <= INT32_MAX);
   assert((int64_t)target_y0 + (int64_t)target_rect.extent.height <= INT32_MAX);

   for (uint32_t i = 0; i < clear_rect_count; i++) {
      const VkClearRect *clear_rect = &clear_rects[i];
      const uint32_t max_layer =
         clear_rect->baseArrayLayer + clear_rect->layerCount;
      bool target_is_covered;
      int32_t x0, x1;
      int32_t y0, y1;

      if (clear_rect->baseArrayLayer == 0)
         continue;

      assert((uint64_t)clear_rect->baseArrayLayer + clear_rect->layerCount <=
             UINT32_MAX);

      /* Check for layer intersection. */
      if (clear_rect->baseArrayLayer > base_layer || max_layer <= base_layer)
         continue;

      x0 = clear_rect->rect.offset.x;
      x1 = x0 + (int32_t)clear_rect->rect.extent.width;
      y0 = clear_rect->rect.offset.y;
      y1 = y0 + (int32_t)clear_rect->rect.extent.height;

      assert((int64_t)x0 + (int64_t)clear_rect->rect.extent.width <= INT32_MAX);
      assert((int64_t)y0 + (int64_t)clear_rect->rect.extent.height <=
             INT32_MAX);

      target_is_covered = x0 <= target_x0 && x1 >= target_x1;
      target_is_covered &= y0 <= target_y0 && y1 >= target_y1;

      if (target_is_covered)
         layer_count = MAX2(layer_count, max_layer - base_layer);
   }

   return layer_count;
}

/* Return true if vertex shader is required to output render target id to pick
 * the texture array layer.
 */
static inline bool
pvr_clear_needs_rt_id_output(struct pvr_device_info *dev_info,
                             bool multiview_enabled,
                             uint32_t rect_count,
                             const VkClearRect *rects)
{
   if (!PVR_HAS_FEATURE(dev_info, gs_rta_support) || multiview_enabled)
      return false;

   for (uint32_t i = 0; i < rect_count; i++) {
      if (rects[i].baseArrayLayer != 0 || rects[i].layerCount > 1)
         return true;
   }

   return false;
}

/*
 * apple-g4p (2026-12-01): the A8 holds 8 / 16-bit normalised targets (not 16F, not the packed 565 / 5551 / 4444) as
 * f16 pairs in the output registers, sRGB already encoded (pco_nir_pvfio.c); a geometry clear's constants must be
 * in that form (Mesa's accumulation packing put R8's 0xff where an f16 is read: the clear came out 0). Returns the
 * output registers (one for one / two channels, two for more), 0 when the format keeps Mesa's packing.
 */
unsigned pvr_apple_f16_clear_color(VkFormat vkf, VkClearColorValue v, uint32_t out[4])
{
   if (!pvr_apple_f16_outputs)
      return 0;
   enum pipe_format pf = vk_format_to_pipe_format(vkf);
   /*
    * 2026-12-10: the fragment program writes BGRA8 targets in RGBA order (pco_nir_pvfio.c to_pbe_format: R8G8B8A8 /
    * R16G16B16A16_FLOAT, identity swizzle; the target's slot word reorders), so the clear constants are in RGBA
    * order too (Vulkan image_clearing partial_clear_color_attachment b8g8r8a8_*: red and blue swapped).
    */
   if (pf == PIPE_FORMAT_B8G8R8A8_SRGB)
      pf = PIPE_FORMAT_R8G8B8A8_SRGB;
   else if (pf == PIPE_FORMAT_B8G8R8A8_UNORM)
      pf = PIPE_FORMAT_R8G8B8A8_UNORM;
   const struct util_format_description *d = util_format_description(pf);
   const int fc = util_format_get_first_non_void_channel(pf);
   if (!d || fc < 0 || util_format_is_pure_integer(pf) || d->layout != UTIL_FORMAT_LAYOUT_PLAIN ||
       d->channel[fc].size > 16 || d->channel[fc].type == UTIL_FORMAT_TYPE_FLOAT)
      return 0;
   /* 565 / 5551 / 4444: the fragment program packs them into the format's 16-bit word, one register */
   if (d->block.bits == 16 && d->nr_channels >= 3) {
      uint16_t w = 0;
      util_format_pack_rgba(pf, &w, v.float32, 1);
      memset(out, 0, 4 * sizeof(uint32_t));
      out[0] = w;
      return 1;
   }
   /* channel k of the format = the logical component its swizzle names */
   float ch[4] = { 0, 0, 0, 1 };
   for (unsigned k = 0; k < 4; k++) {
      for (unsigned l = 0; l < 4; l++)
         if (d->swizzle[l] == k) {
            ch[k] = v.float32[l];
            if (util_format_is_srgb(pf) && l < 3)
               ch[k] = util_format_linear_to_srgb_float(ch[k]);
         }
   }
   const unsigned regs = d->nr_channels > 2 ? 2 : 1;
   memset(out, 0, 4 * sizeof(uint32_t));
   for (unsigned r = 0; r < regs; r++)
      out[r] = _mesa_float_to_half(ch[2 * r]) | (uint32_t)_mesa_float_to_half(ch[2 * r + 1]) << 16;
   return regs;
}

/*
 * apple-g4p (2026-12-27): the constants of a load op's clear, for a program that runs itself (some targets loaded, or a
 * later subpass's, drawn): in the target's register form, as the fragment programs write it. Returns the words, 0:
 * Mesa's packing (the format's own form already, or a render that loads nothing: the winsys's background program
 * converts it). Before, an RGBA8 target cleared next to loaded ones got its 8-bit word where the f16 pair is read
 * (suballocation.attachment_allocation.grow_shrink.18, .61, roll.3).
 */
unsigned pvr_apple_loadop_clear_words(const struct pvr_load_op *load_op, uint32_t rt, VkClearColorValue v,
                                      uint32_t out[4])
{
   if (!pvr_apple_f16_outputs || !load_op->clears_loads_state.mrt_setup ||
       (load_op->is_hw_object && !load_op->clears_loads_state.rt_load_mask))
      return 0;
   const struct usc_mrt_resource *r = &load_op->clears_loads_state.mrt_setup->mrt_resources[rt];
   const VkFormat format = load_op->clears_loads_state.dest_vk_format[rt];
   if (r->type == USC_MRT_RESOURCE_TYPE_OUTPUT_REG && r->apple_packed) {
      uint32_t w = 0;
      util_format_pack_rgba(vk_format_to_pipe_format(format), &w, v.float32, 1);
      memset(out, 0, 4 * sizeof(uint32_t));
      out[0] = w;
      return 1;
   }
   return pvr_apple_f16_clear_color(format, v, out);
}

static VkResult pvr_clear_color_attachment_static_create_consts_buffer(
   struct pvr_cmd_buffer *cmd_buffer,
   const struct pvr_clear_attach_props *props,
   const uint32_t clear_color[static const PVR_CLEAR_COLOR_ARRAY_SIZE],
   bool uses_tile_buffer,
   uint32_t tile_buffer_idx,
   struct pvr_suballoc_bo **const const_shareds_buffer_out)
{
   struct pvr_device *device = cmd_buffer->device;
   struct pvr_suballoc_bo *const_shareds_buffer;
   uint32_t *buffer;
   VkResult result;

   /* TODO: This doesn't need to be aligned to slc size. Alignment to 4 is fine.
    * Change pvr_arch_cmd_buffer_alloc_mem() to take in an alignment?
    */
   /* TODO: only allocate what's needed, not always
    * _PVR_CLEAR_ATTACH_DATA_COUNT? */
   result = pvr_arch_cmd_buffer_alloc_mem(cmd_buffer,
                                          device->heaps.general_heap,
                                          _PVR_CLEAR_ATTACH_DATA_COUNT,
                                          &const_shareds_buffer);
   if (result != VK_SUCCESS)
      return result;

   buffer = pvr_bo_suballoc_get_map_addr(const_shareds_buffer);

   buffer[PVR_CLEAR_ATTACH_DATA_DWORD0] = clear_color[0];
   buffer[PVR_CLEAR_ATTACH_DATA_DWORD1] = clear_color[1];
   buffer[PVR_CLEAR_ATTACH_DATA_DWORD2] = clear_color[2];
   buffer[PVR_CLEAR_ATTACH_DATA_DWORD3] = clear_color[3];

   STATIC_ASSERT(PVR_CLEAR_ATTACH_DATA_TILE_ADDR_HI == PVR_CLEAR_ATTACH_DATA_TILE_ADDR_LO + 1);
   if (uses_tile_buffer) {
      pvr_tile_buffer_write_addr(cmd_buffer, &buffer[PVR_CLEAR_ATTACH_DATA_TILE_ADDR_LO], tile_buffer_idx);
   } else {
      buffer[PVR_CLEAR_ATTACH_DATA_TILE_ADDR_LO] = 0;
      buffer[PVR_CLEAR_ATTACH_DATA_TILE_ADDR_HI] = 0;
   }

   *const_shareds_buffer_out = const_shareds_buffer;

   return VK_SUCCESS;
}

static VkResult pvr_clear_color_attachment_static(
   struct pvr_cmd_buffer *cmd_buffer,
   const struct usc_mrt_resource *mrt_resource,
   VkFormat format,
   uint32_t clear_color[static const PVR_CLEAR_COLOR_ARRAY_SIZE],
   uint32_t template_idx,
   uint32_t stencil,
   bool vs_has_rt_id_output)
{
   struct pvr_device *device = cmd_buffer->device;
   ASSERTED const struct pvr_device_info *dev_info = &device->pdevice->dev_info;
   ASSERTED const bool has_eight_output_registers =
      PVR_HAS_FEATURE(dev_info, eight_output_registers);
   const struct pvr_device_static_clear_state *dev_clear_state =
      device->static_clear_state;
   const bool uses_tile_buffer = mrt_resource->type ==
                                 USC_MRT_RESOURCE_TYPE_MEMORY;
   const struct pvr_pds_clear_attachment_program_info *clear_attachment_program;
   struct pvr_pds_pixel_shader_sa_program texture_program;
   uint32_t pds_state[PVR_PDS_STATE_LENGTH];
   struct pvr_suballoc_bo *pds_texture_program_bo;
   struct pvr_static_clear_ppp_template template;
   struct pvr_suballoc_bo *const_shareds_buffer;
   uint64_t pds_texture_program_addr;
   struct pvr_suballoc_bo *pvr_bo;
   uint32_t tile_buffer_idx = 0;
   uint32_t out_reg_count;
   uint32_t output_offset;
   uint32_t program_idx;
   uint32_t *buffer;
   VkResult result;

   out_reg_count =
      DIV_ROUND_UP(pvr_get_pbe_accum_format_size_in_bytes(format), 4U);
   {
      uint32_t tmp[4];
      const unsigned ar = pvr_apple_f16_clear_color(format, (VkClearColorValue){ 0 }, tmp);
      if (ar)
         out_reg_count = ar;
      /* 2026-12-02: a packed target of a pack8 render: its raw word, one register (the caller packs it) */
      if (pvr_apple_f16_outputs && mrt_resource->apple_packed && !uses_tile_buffer)
         out_reg_count = 1;
   }

   if (uses_tile_buffer) {
      tile_buffer_idx = mrt_resource->mem.tile_buffer;
      output_offset = mrt_resource->mem.offset_dw;
   } else {
      output_offset = mrt_resource->reg.output_reg;
   }

   assert(has_eight_output_registers || cmd_buffer->device->ws->features.apple_usc ||
          out_reg_count + output_offset <= 4);

   struct pvr_clear_attach_props props = {
      .dword_count = out_reg_count,
      .offset = output_offset,
      .uses_tile_buffer = uses_tile_buffer,
   };

   program_idx = pvr_uscgen_clear_attach_index(&props);
   /* the programs for outputs 4..7 exist on the A8 only (rogue/pvr_clear.c) */
   if (program_idx != ~0u && program_idx >= 20 &&
       !cmd_buffer->device->ws->features.apple_usc)
      program_idx = ~0u;
   if (program_idx == ~0u) {
      pvr_g4p_not_done("attachment clear of %u dwords at output %u not supported, skipped", out_reg_count,
                       output_offset);
      return VK_SUCCESS;
   }

   result = pvr_clear_color_attachment_static_create_consts_buffer(
      cmd_buffer,
      &props,
      clear_color,
      uses_tile_buffer,
      tile_buffer_idx,
      &const_shareds_buffer);
   if (result != VK_SUCCESS)
      return result;

   texture_program =
      (struct pvr_pds_pixel_shader_sa_program){ .num_texture_dma_kicks = 1,
                                                .texture_dma_address = {
                                                   [0] = const_shareds_buffer
                                                            ->dev_addr.addr,
                                                } };

   pvr_csb_pack (&texture_program.texture_dma_control[0],
                 PDSINST_DOUT_FIELDS_DOUTD_SRC1,
                 doutd_src1) {
      doutd_src1.dest = ROGUE_PDSINST_DOUTD_DEST_COMMON_STORE;
      doutd_src1.bsize = _PVR_CLEAR_ATTACH_DATA_COUNT;
   }

   clear_attachment_program =
      &dev_clear_state->pds_clear_attachment_program_info[program_idx];

   /* apple-g4p (2026-12-26): the program stores the other targets back, each sample's own value (pvr_usc.c) */
   bool per_sample = false;
   if (device->ws->features.apple_usc) {
      const struct pvr_renderpass_hwsetup_render *hw_render =
         pvr_arch_pass_info_get_hw_render(&cmd_buffer->state.render_pass_info,
                                          cmd_buffer->state.current_sub_cmd->gfx.hw_render_idx);
      per_sample = hw_render && hw_render->sample_count > 1;
   }

   /* TODO: This doesn't need to be aligned to slc size. Alignment to 4 is fine.
    * Change pvr_arch_cmd_buffer_alloc_mem() to take in an alignment?
    */
   result = pvr_arch_cmd_buffer_alloc_mem(
      cmd_buffer,
      device->heaps.pds_heap,
      clear_attachment_program->texture_program_data_size,
      &pds_texture_program_bo);
   if (result != VK_SUCCESS) {
      list_del(&const_shareds_buffer->link);
      pvr_bo_suballoc_free(const_shareds_buffer);

      return result;
   }

   buffer = pvr_bo_suballoc_get_map_addr(pds_texture_program_bo);
   pds_texture_program_addr = pds_texture_program_bo->dev_addr.addr -
                              device->heaps.pds_heap->base_addr.addr;

   pvr_pds_generate_pixel_shader_sa_texture_state_data(
      &texture_program,
      buffer,
      &device->pdevice->dev_info);

   pvr_csb_pack (&pds_state[PVR_STATIC_CLEAR_PPP_PDS_TYPE_SHADERBASE],
                 TA_STATE_PDS_SHADERBASE,
                 shaderbase) {
      shaderbase.addr = per_sample ? clear_attachment_program->pixel_program_ms_offset
                                   : clear_attachment_program->pixel_program_offset;
   }

   pvr_csb_pack (&pds_state[PVR_STATIC_CLEAR_PPP_PDS_TYPE_TEXUNICODEBASE],
                 TA_STATE_PDS_TEXUNICODEBASE,
                 texunicodebase) {
      texunicodebase.addr = clear_attachment_program->texture_program_offset;
   }

   pvr_csb_pack (&pds_state[PVR_STATIC_CLEAR_PPP_PDS_TYPE_SIZEINFO1],
                 TA_STATE_PDS_SIZEINFO1,
                 sizeinfo1) {
      sizeinfo1.pds_texturestatesize = DIV_ROUND_UP(
         clear_attachment_program->texture_program_data_size,
         ROGUE_TA_STATE_PDS_SIZEINFO1_PDS_TEXTURESTATESIZE_UNIT_SIZE);

      sizeinfo1.pds_tempsize =
         DIV_ROUND_UP(clear_attachment_program->texture_program_pds_temps_count,
                      ROGUE_TA_STATE_PDS_SIZEINFO1_PDS_TEMPSIZE_UNIT_SIZE);
   }

   pvr_csb_pack (&pds_state[PVR_STATIC_CLEAR_PPP_PDS_TYPE_SIZEINFO2],
                 TA_STATE_PDS_SIZEINFO2,
                 sizeinfo2) {
      sizeinfo2.usc_sharedsize =
         DIV_ROUND_UP(_PVR_CLEAR_ATTACH_DATA_COUNT,
                      ROGUE_TA_STATE_PDS_SIZEINFO2_USC_SHAREDSIZE_UNIT_SIZE);
   }

   /* Dummy coefficient loading program. */
   pds_state[PVR_STATIC_CLEAR_PPP_PDS_TYPE_VARYINGBASE] = 0;

   pvr_csb_pack (&pds_state[PVR_STATIC_CLEAR_PPP_PDS_TYPE_TEXTUREDATABASE],
                 TA_STATE_PDS_TEXTUREDATABASE,
                 texturedatabase) {
      texturedatabase.addr = PVR_DEV_ADDR(pds_texture_program_addr);
   }

   assert(template_idx < PVR_STATIC_CLEAR_VARIANT_COUNT);
   template =
      cmd_buffer->device->static_clear_state->ppp_templates[template_idx];

   template.config.pds_state = &pds_state;

   template.config.ispctl.upass =
      cmd_buffer->state.render_pass_info.isp_userpass;

   if (template_idx & VK_IMAGE_ASPECT_STENCIL_BIT) {
      /* clang-format off */
      template.config.ispa.sref = stencil & ROGUE_TA_STATE_ISPA_SREF_SIZE_MAX;
      /* clang-format on */
   }

   if (vs_has_rt_id_output) {
      template.config.output_sel.rhw_pres = true;
      template.config.output_sel.render_tgt_pres = true;
      template.config.output_sel.vtxsize = 4 + 1;
   }

   result = pvr_emit_ppp_from_template(
      &cmd_buffer->state.current_sub_cmd->gfx.control_stream,
      &template,
      &pvr_bo);
   if (result != VK_SUCCESS) {
      list_del(&pds_texture_program_bo->link);
      pvr_bo_suballoc_free(pds_texture_program_bo);

      list_del(&const_shareds_buffer->link);
      pvr_bo_suballoc_free(const_shareds_buffer);

      return pvr_cmd_buffer_set_error_unwarned(cmd_buffer, result);
   }

   list_add(&pvr_bo->link, &cmd_buffer->bo_list);

   return VK_SUCCESS;
}

static void
pvr_set_rta_clear_layer_depth(const struct pvr_image_view *image_view,
                              uint32_t view_layer,
                              uint32_t *image_layer,
                              float *image_depth)
{
   const struct pvr_image *image = vk_to_pvr_image(image_view->vk.image);
   uint32_t view_image_layer = image_view->vk.base_array_layer + view_layer;

   /* Convert layer to depth for 2D array views of 3D images */
   if (image->memlayout == PVR_MEMLAYOUT_3DTWIDDLED) {
      /* Vulkan does not have a 3D array image view type, so for RTAs the
       * view must be a 2D array view of a 3D image.
       */
      assert(image_view->vk.view_type == VK_IMAGE_VIEW_TYPE_2D_ARRAY);

      *image_layer = 0;
      *image_depth = (float) view_image_layer;
   } else {
      *image_layer = view_image_layer;
      *image_depth = 0.0f;
   }
}

/**
 * \brief Record a deferred clear operation into the command buffer.
 *
 * Devices which don't have gs_rta_support require extra handling for RTA
 * clears. We setup a list of deferred clear transfer commands which will be
 * processed at the end of the graphics sub command to account for the missing
 * feature.
 */
static VkResult pvr_add_deferred_rta_clear(struct pvr_cmd_buffer *cmd_buffer,
                                           const VkClearAttachment *attachment,
                                           const VkClearRect *rect,
                                           bool is_render_init)
{
   struct pvr_render_pass_info *pass_info = &cmd_buffer->state.render_pass_info;
   struct pvr_sub_cmd_gfx *sub_cmd = &cmd_buffer->state.current_sub_cmd->gfx;
   const struct pvr_renderpass_hwsetup_render *hw_render =
      pvr_arch_pass_info_get_hw_render(pass_info, sub_cmd->hw_render_idx);
   const struct pvr_image_view *image_view = NULL;
   const struct pvr_image *image = NULL;
   uint32_t attachment_index;

   const VkOffset3D offset = {
      .x = rect->rect.offset.x,
      .y = rect->rect.offset.y,
      .z = 1,
   };
   const VkExtent3D extent = {
      .width = rect->rect.extent.width,
      .height = rect->rect.extent.height,
      .depth = 1,
   };

   /* apple-g4p: the A8 renders layer 0 only, whatever dev_info says (pvr_rogue_CmdClearAttachments) */
   assert(!PVR_HAS_FEATURE(&cmd_buffer->device->pdevice->dev_info, gs_rta_support) ||
          cmd_buffer->device->ws->features.apple_usc);

   /* From the Vulkan 1.3.229 spec VUID-VkClearAttachment-aspectMask-00019:
    *
    *    "If aspectMask includes VK_IMAGE_ASPECT_COLOR_BIT, it must not
    *    include VK_IMAGE_ASPECT_DEPTH_BIT or VK_IMAGE_ASPECT_STENCIL_BIT"
    *
    */
   if (attachment->aspectMask != VK_IMAGE_ASPECT_COLOR_BIT) {
      assert(attachment->aspectMask == VK_IMAGE_ASPECT_DEPTH_BIT ||
             attachment->aspectMask == VK_IMAGE_ASPECT_STENCIL_BIT ||
             attachment->aspectMask ==
                (VK_IMAGE_ASPECT_DEPTH_BIT | VK_IMAGE_ASPECT_STENCIL_BIT));

      attachment_index = hw_render->ds_attach_idx;
   } else if (is_render_init) {
      assert(attachment->colorAttachment < hw_render->color_init_count);
      attachment_index =
         hw_render->color_init[attachment->colorAttachment].index;
   } else if (cmd_buffer->state.current_sub_cmd->is_dynamic_render) {
      const struct pvr_dynamic_render_info *dr_info = pass_info->dr_info;
      attachment_index =
         dr_info->color_attachments[attachment->colorAttachment].index_color;
   } else {
      const struct pvr_renderpass_hwsetup_subpass *hw_pass =
         pvr_arch_get_hw_subpass(pass_info->pass, pass_info->subpass_idx);
      const struct pvr_render_subpass *sub_pass =
         &pass_info->pass->subpasses[hw_pass->index];
      attachment_index =
         sub_pass->color_attachments[attachment->colorAttachment];
      assert(attachment->colorAttachment < sub_pass->color_count);
   }

   if (pass_info->attachments) {
      image_view = pass_info->attachments[attachment_index];
      image = vk_to_pvr_image(image_view->vk.image);
   } else {
      assert(cmd_buffer->vk.level == VK_COMMAND_BUFFER_LEVEL_SECONDARY &&
             (cmd_buffer->usage_flags &
              VK_COMMAND_BUFFER_USAGE_RENDER_PASS_CONTINUE_BIT));
   }

   for (uint32_t i = 0; i < rect->layerCount; i++) {
      uint32_t rt_id = rect->baseArrayLayer + i;
      /* Do not defer the clear of active render target */
      if (hw_render->view_mask & (1 << rt_id))
         continue;

      if (pass_info->attachments) {
         struct pvr_transfer_cmd *transfer_cmd;
         float depth = 0.0f;
         uint32_t layer = 0;

         transfer_cmd = pvr_transfer_cmd_alloc(cmd_buffer);
         if (!transfer_cmd)
            return VK_ERROR_OUT_OF_HOST_MEMORY;

         list_addtail(&transfer_cmd->link, &cmd_buffer->deferred_clears);

         transfer_cmd->flags = PVR_TRANSFER_CMD_FLAGS_FILL;

         if (attachment->aspectMask == VK_IMAGE_ASPECT_COLOR_BIT) {
            for (uint32_t j = 0; j < ARRAY_SIZE(transfer_cmd->clear_color);
                 j++) {
               transfer_cmd->clear_color[j].ui =
                  attachment->clearValue.color.uint32[j];
            }
         } else {
            transfer_cmd->clear_color[0].f =
               attachment->clearValue.depthStencil.depth;
            transfer_cmd->clear_color[1].ui =
               attachment->clearValue.depthStencil.stencil;
         }

         pvr_set_rta_clear_layer_depth(image_view, rt_id, &layer, &depth);
         pvr_setup_transfer_surface(cmd_buffer->device,
                                    &transfer_cmd->dst,
                                    &transfer_cmd->scissor,
                                    image,
                                    layer,
                                    0,
                                    &offset,
                                    &extent,
                                    depth,
                                    image->vk.format,
                                    attachment->aspectMask);
      } else {
         struct pvr_unbound_deferred_clear recorded_clear;

         if (attachment->aspectMask == VK_IMAGE_ASPECT_COLOR_BIT) {
            for (uint32_t j = 0; j < ARRAY_SIZE(recorded_clear.clear_color);
                 j++) {
               recorded_clear.clear_color[j].ui =
                  attachment->clearValue.color.uint32[j];
            }
         } else {
            recorded_clear.clear_color[0].f =
               attachment->clearValue.depthStencil.depth;
            recorded_clear.clear_color[1].ui =
               attachment->clearValue.depthStencil.stencil;
         }

         recorded_clear.extent = extent;
         recorded_clear.offset = offset;
         recorded_clear.array_layer = rt_id;
         recorded_clear.aspect_mask = attachment->aspectMask;
         recorded_clear.attachment_index = attachment_index;
         recorded_clear.apple_layers_covered = false;

         util_dynarray_append(&sub_cmd->unbound_deferred_clears,
                              recorded_clear);
      }
   }

   return VK_SUCCESS;
}

VkResult pvr_bind_unbound_deferred_clear(
   struct pvr_cmd_buffer *cmd_buffer,
   struct pvr_unbound_deferred_clear *recorded_clear)
{
   struct pvr_render_pass_info *pass_info = &cmd_buffer->state.render_pass_info;
   const struct pvr_image_view *image_view;
   struct pvr_transfer_cmd *transfer_cmd;
   const struct pvr_image *image;
   float depth = 0.0f;
   uint32_t layer = 0;

   image_view = pass_info->attachments[recorded_clear->attachment_index];
   image = vk_to_pvr_image(image_view->vk.image);

   transfer_cmd = pvr_transfer_cmd_alloc(cmd_buffer);
   if (!transfer_cmd)
      return VK_ERROR_OUT_OF_HOST_MEMORY;

   list_addtail(&transfer_cmd->link, &cmd_buffer->deferred_clears);

   transfer_cmd->flags = PVR_TRANSFER_CMD_FLAGS_FILL;
   transfer_cmd->apple_layers_covered = recorded_clear->apple_layers_covered;

   if (recorded_clear->aspect_mask == VK_IMAGE_ASPECT_COLOR_BIT) {
      for (uint32_t i = 0; i < ARRAY_SIZE(transfer_cmd->clear_color); i++)
         transfer_cmd->clear_color[i].ui = recorded_clear->clear_color[i].ui;
   } else {
      transfer_cmd->clear_color[0].f = recorded_clear->clear_color[0].f;
      transfer_cmd->clear_color[1].ui = recorded_clear->clear_color[1].ui;
   }

   pvr_set_rta_clear_layer_depth(image_view,
                                 recorded_clear->array_layer,
                                 &layer,
                                 &depth);
   pvr_setup_transfer_surface(cmd_buffer->device,
                              &transfer_cmd->dst,
                              &transfer_cmd->scissor,
                              image,
                              layer,
                              0,
                              &recorded_clear->offset,
                              &recorded_clear->extent,
                              depth,
                              image->vk.format,
                              recorded_clear->aspect_mask);

   return VK_SUCCESS;
}

static void pvr_clear_attachments(struct pvr_cmd_buffer *cmd_buffer,
                                  uint32_t attachment_count,
                                  const VkClearAttachment *attachments,
                                  uint32_t rect_count,
                                  const VkClearRect *rects,
                                  const VkClearRect *apple_layers,
                                  bool is_render_init)
{
   const struct pvr_render_pass *pass = cmd_buffer->state.render_pass_info.pass;
   struct pvr_render_pass_info *pass_info = &cmd_buffer->state.render_pass_info;
   struct pvr_sub_cmd_gfx *sub_cmd = &cmd_buffer->state.current_sub_cmd->gfx;
   struct pvr_device_info *dev_info = &cmd_buffer->device->pdevice->dev_info;
   const struct pvr_renderpass_hwsetup_subpass *hw_pass;
   bool vs_has_rt_id_output, multiview_enabled;
   uint32_t vs_output_size_in_bytes;

   /* TODO: This function can be optimized so that most of the device memory
    * gets allocated together in one go and then filled as needed. There might
    * also be opportunities to reuse pds code and data segments.
    */

   if (pass) {
      hw_pass = pvr_arch_get_hw_subpass(pass, pass_info->subpass_idx);
      multiview_enabled = pass->multiview_enabled;
   } else {
      multiview_enabled = pass_info->dr_info->hw_render.multiview_enabled;
      hw_pass = NULL;
   }

   assert(cmd_buffer->state.current_sub_cmd->type == PVR_SUB_CMD_TYPE_GRAPHICS);

   pvr_arch_reset_graphics_dirty_state(cmd_buffer, false);

   /* We'll be emitting to the control stream. */
   sub_cmd->empty_cmd = false;

   vs_has_rt_id_output = pvr_clear_needs_rt_id_output(dev_info,
                                                      multiview_enabled,
                                                      rect_count,
                                                      rects);

   /* 4 because we're expecting the USC to output X, Y, Z, and W. */
   vs_output_size_in_bytes = PVR_DW_TO_BYTES(4);
   if (vs_has_rt_id_output)
      vs_output_size_in_bytes += PVR_DW_TO_BYTES(1);

   for (uint32_t i = 0; i < attachment_count; i++) {
      const VkClearAttachment *attachment = &attachments[i];
      struct pvr_pds_vertex_shader_program pds_program;
      struct pvr_pds_upload pds_program_upload = { 0 };
      uint64_t current_base_array_layer = ~0;
      VkResult result;
      float depth;

      if (attachment->aspectMask == VK_IMAGE_ASPECT_COLOR_BIT) {
         uint32_t packed_clear_color[PVR_CLEAR_COLOR_ARRAY_SIZE];
         struct pvr_renderpass_hwsetup_render *hw_render;
         const struct usc_mrt_resource *mrt_resource;
         uint32_t global_attachment_idx;
         uint32_t local_attachment_idx;
         VkFormat format;

         local_attachment_idx = attachment->colorAttachment;

         assert(cmd_buffer->state.current_sub_cmd->is_dynamic_render ||
                pass->hw_setup->render_count > 0);
         hw_render = pvr_arch_pass_info_get_hw_render(
            &cmd_buffer->state.render_pass_info,
            0);

         /* TODO: verify that the hw_render if is_render_init is true is
          * exclusive to a non dynamic rendering path.
          */
         if (is_render_init) {
            mrt_resource =
               &hw_render->init_setup.mrt_resources[local_attachment_idx];

            assert(local_attachment_idx < hw_render->color_init_count);
            global_attachment_idx =
               hw_render->color_init[local_attachment_idx].index;
         } else if (cmd_buffer->state.current_sub_cmd->is_dynamic_render) {
            const struct pvr_dynamic_render_info *dr_info = pass_info->dr_info;

            mrt_resource =
               &dr_info->mrt_setup->mrt_resources[local_attachment_idx];
            global_attachment_idx =
               dr_info->color_attachments[local_attachment_idx].index_color;
         } else {
            struct pvr_render_subpass *sub_pass =
               &pass->subpasses[hw_pass->index];

            mrt_resource = &hw_pass->setup.mrt_resources[local_attachment_idx];

            assert(local_attachment_idx < sub_pass->color_count);
            global_attachment_idx =
               sub_pass->color_attachments[local_attachment_idx];
         }

         if (global_attachment_idx == VK_ATTACHMENT_UNUSED)
            continue;

         if (cmd_buffer->state.current_sub_cmd->is_dynamic_render) {
            const struct pvr_dynamic_render_info *dr_info = pass_info->dr_info;

            format = dr_info->attachments[global_attachment_idx].vk_format;
         } else {
            assert(global_attachment_idx < pass->attachment_count);
            format = pass->attachments[global_attachment_idx].vk_format;
         }

         assert(format != VK_FORMAT_UNDEFINED);

         pvr_get_hw_clear_color(format,
                                attachment->clearValue.color,
                                packed_clear_color);
         pvr_apple_f16_clear_color(format, attachment->clearValue.color, packed_clear_color);
         /*
          * apple-g4p (2026-12-02): a packed target of a pack8 render (usc_mrt_resource::apple_packed): the format's
          * packed word in one register, as the shaders write it (renderpasses unused_clear_attachments with four
          * RGBA8 targets: the f16 pair of the fourth did not fit and was skipped).
          */
         if (pvr_apple_f16_outputs && mrt_resource->apple_packed &&
             mrt_resource->type == USC_MRT_RESOURCE_TYPE_OUTPUT_REG) {
            uint32_t w = 0;
            util_format_pack_rgba(vk_format_to_pipe_format(format), &w, attachment->clearValue.color.float32, 1);
            memset(packed_clear_color, 0, sizeof(packed_clear_color));
            packed_clear_color[0] = w;
         }

         result = pvr_clear_color_attachment_static(cmd_buffer,
                                                    mrt_resource,
                                                    format,
                                                    packed_clear_color,
                                                    VK_IMAGE_ASPECT_COLOR_BIT,
                                                    0,
                                                    vs_has_rt_id_output);
         if (result != VK_SUCCESS)
            return;
      } else if (pass && hw_pass->z_replicate != -1 &&
                 attachment->aspectMask & VK_IMAGE_ASPECT_DEPTH_BIT) {
         const VkClearColorValue clear_color = {
            .float32 = { [0] = attachment->clearValue.depthStencil.depth, },
         };
         const uint32_t template_idx = attachment->aspectMask |
                                       VK_IMAGE_ASPECT_COLOR_BIT;
         const uint32_t stencil = attachment->clearValue.depthStencil.stencil;
         uint32_t packed_clear_color[PVR_CLEAR_COLOR_ARRAY_SIZE];
         const struct usc_mrt_resource *mrt_resource;

         mrt_resource = &hw_pass->setup.mrt_resources[hw_pass->z_replicate];

         pvr_get_hw_clear_color(VK_FORMAT_R32_SFLOAT,
                                clear_color,
                                packed_clear_color);

         result = pvr_clear_color_attachment_static(cmd_buffer,
                                                    mrt_resource,
                                                    VK_FORMAT_R32_SFLOAT,
                                                    packed_clear_color,
                                                    template_idx,
                                                    stencil,
                                                    vs_has_rt_id_output);
         if (result != VK_SUCCESS)
            return;
      } else {
         const uint32_t template_idx = attachment->aspectMask;
         struct pvr_static_clear_ppp_template template;
         struct pvr_suballoc_bo *pvr_bo;

         assert(template_idx < PVR_STATIC_CLEAR_VARIANT_COUNT);
         template =
            cmd_buffer->device->static_clear_state->ppp_templates[template_idx];

         if (attachment->aspectMask & VK_IMAGE_ASPECT_STENCIL_BIT) {
            /* clang-format off */
            template.config.ispa.sref =
               attachment->clearValue.depthStencil.stencil &
                  ROGUE_TA_STATE_ISPA_SREF_SIZE_MAX;
            /* clang-format on */
         }

         if (vs_has_rt_id_output) {
            template.config.output_sel.rhw_pres = true;
            template.config.output_sel.render_tgt_pres = true;
            template.config.output_sel.vtxsize = 4 + 1;
         }

         result = pvr_emit_ppp_from_template(&sub_cmd->control_stream,
                                             &template,
                                             &pvr_bo);
         if (result != VK_SUCCESS) {
            pvr_cmd_buffer_set_error_unwarned(cmd_buffer, result);
            return;
         }

         list_add(&pvr_bo->link, &cmd_buffer->bo_list);
      }

      if (attachment->aspectMask & VK_IMAGE_ASPECT_DEPTH_BIT)
         depth = attachment->clearValue.depthStencil.depth;
      else
         depth = 1.0f;

      if (vs_has_rt_id_output) {
         const struct pvr_device_static_clear_state *dev_clear_state =
            cmd_buffer->device->static_clear_state;
         const struct pvr_suballoc_bo *multi_layer_vert_bo =
            dev_clear_state->usc_multi_layer_vertex_shader_bo;

         /* We can't use the device's passthrough pds program since it doesn't
          * have iterate_instance_id enabled. We'll be uploading code sections
          * per each clear rect.
          */

         /* TODO: See if we can allocate all the code section memory in one go.
          * We'd need to make sure that changing instance_id_modifier doesn't
          * change the code section size.
          * Also check if we can reuse the same code segment for each rect.
          * Seems like the instance_id_modifier is written into the data section
          * and used by the pds ADD instruction that way instead of it being
          * embedded into the code section.
          */

         pvr_pds_clear_rta_vertex_shader_program_init_base(&pds_program,
                                                           multi_layer_vert_bo);
      } else {
         /* We can reuse the device's code section but we'll need to upload data
          * sections so initialize the program.
          */
         pvr_pds_clear_vertex_shader_program_init_base(
            &pds_program,
            cmd_buffer->device->static_clear_state->usc_vertex_shader_bo);

         pds_program_upload.code_offset =
            cmd_buffer->device->static_clear_state->pds.code_offset;
         /* TODO: The code size doesn't get used by pvr_clear_vdm_state() maybe
          * let's change its interface to make that clear and not set this?
          */
         pds_program_upload.code_size =
            cmd_buffer->device->static_clear_state->pds.code_size;
      }

      for (uint32_t j = 0; j < rect_count; j++) {
         struct pvr_pds_upload pds_program_data_upload;
         const VkClearRect *clear_rect = &rects[j];
         struct pvr_suballoc_bo *vertices_bo;
         uint32_t vdm_cs_size_in_dw;
         uint32_t *vdm_cs_buffer;
         VkResult result;

         if (!PVR_HAS_FEATURE(dev_info, gs_rta_support) &&
             (clear_rect->baseArrayLayer != 0 || clear_rect->layerCount > 1)) {
            result = pvr_add_deferred_rta_clear(cmd_buffer,
                                                attachment,
                                                clear_rect,
                                                is_render_init);
            if (result != VK_SUCCESS)
               return;

            if (clear_rect->baseArrayLayer != 0)
               continue;
         }

         /* TODO: Allocate all the buffers in one go before the loop, and add
          * support to multi-alloc bo.
          */
         result = pvr_clear_vertices_upload(cmd_buffer->device,
                                            &clear_rect->rect,
                                            depth,
                                            &vertices_bo);
         if (result != VK_SUCCESS) {
            pvr_cmd_buffer_set_error_unwarned(cmd_buffer, result);
            return;
         }

         list_add(&vertices_bo->link, &cmd_buffer->bo_list);

         /* apple-g4p: @rects as layer 0's, @apple_layers the same with their layers */
         if (apple_layers) {
            struct pvr_apple_clear_patch cp = {
               .verts = pvr_bo_suballoc_get_map_addr(vertices_bo),
               .first_layer = apple_layers[j].baseArrayLayer,
               .layer_count = MAX2(apple_layers[j].layerCount, 1),
            };
            memcpy(cp.rect, cp.verts, sizeof(cp.rect));
            pvr_apple_clear_patch_apply(&cp, 0);
            util_dynarray_append(&sub_cmd->apple_clear_patches, cp);
         }

         if (vs_has_rt_id_output) {
            if (current_base_array_layer != clear_rect->baseArrayLayer) {
               const uint32_t base_array_layer = clear_rect->baseArrayLayer;
               struct pvr_pds_upload pds_program_code_upload;

               result =
                  pvr_pds_clear_rta_vertex_shader_program_create_and_upload_code(
                     &pds_program,
                     cmd_buffer,
                     base_array_layer,
                     &pds_program_code_upload);
               if (result != VK_SUCCESS) {
                  pvr_cmd_buffer_set_error_unwarned(cmd_buffer, result);
                  return;
               }

               pds_program_upload.code_offset =
                  pds_program_code_upload.code_offset;
               /* TODO: The code size doesn't get used by pvr_clear_vdm_state()
                * maybe let's change its interface to make that clear and not
                * set this?
                */
               pds_program_upload.code_size = pds_program_code_upload.code_size;

               current_base_array_layer = base_array_layer;
            }

            result =
               pvr_pds_clear_rta_vertex_shader_program_create_and_upload_data(
                  &pds_program,
                  cmd_buffer,
                  vertices_bo,
                  &pds_program_data_upload);
            if (result != VK_SUCCESS)
               return;
         } else {
            result = pvr_pds_clear_vertex_shader_program_create_and_upload_data(
               &pds_program,
               cmd_buffer,
               vertices_bo,
               &pds_program_data_upload);
            if (result != VK_SUCCESS)
               return;
         }

         pds_program_upload.data_offset = pds_program_data_upload.data_offset;
         pds_program_upload.data_size = pds_program_data_upload.data_size;

         vdm_cs_size_in_dw =
            pvr_clear_vdm_state_get_size_in_dw(dev_info,
                                               clear_rect->layerCount);

         pvr_csb_set_relocation_mark(&sub_cmd->control_stream);

         vdm_cs_buffer = pvr_arch_csb_alloc_dwords(&sub_cmd->control_stream,
                                                   vdm_cs_size_in_dw);
         if (!vdm_cs_buffer) {
            pvr_cmd_buffer_set_error_unwarned(cmd_buffer,
                                              sub_cmd->control_stream.status);
            return;
         }

         pvr_pack_clear_vdm_state(dev_info,
                                  &pds_program_upload,
                                  pds_program.temps_used,
                                  4,
                                  vs_output_size_in_bytes,
                                  clear_rect->layerCount,
                                  vdm_cs_buffer);

         pvr_csb_clear_relocation_mark(&sub_cmd->control_stream);
      }
   }
}

void pvr_clear_attachments_render_init(struct pvr_cmd_buffer *cmd_buffer,
                                       const VkClearAttachment *attachment,
                                       const VkClearRect *rect)
{
   pvr_clear_attachments(cmd_buffer, 1, attachment, 1, rect, NULL, true);
}

/*
 * apple-g4p (2026-12-02): a render's clear load op on a layered framebuffer (the A8 renders layer 0 only): layer 0 by
 * the background clear (as for one layer), the other layers as deferred transfer fills, instead of a geometry clear
 * at the start of the render (CTS image_clearing clear_color_attachment.multiple_layers / cube_layers hit the 2 s
 * GPU timeout before the geometry clear was fixed). Returns false when the deferred clear could not be added.
 */
bool pvr_clear_attachments_render_init_layers(struct pvr_cmd_buffer *cmd_buffer,
                                              const VkClearAttachment *attachment,
                                              const VkClearRect *rect)
{
   if (g4p_opt(WSIDBG))
      mesa_loge("g4p: render-init clear of layers %u+%u: layer 0 by background, the rest deferred",
                rect->baseArrayLayer, rect->layerCount);
   VkResult result = pvr_add_deferred_rta_clear(cmd_buffer, attachment, rect, true);
   if (result != VK_SUCCESS) {
      pvr_cmd_buffer_set_error_unwarned(cmd_buffer, result);
      return false;
   }
   return true;
}

/*
 * apple-g4p (re/GPU-BRINGUP.md 9.58): the attachment-clear draw uses Mesa's Rogue-encoded static clear programs,
 * which hang the A8. A full-screen colour clear before anything is drawn in this render (Zink's glClear at the
 * start of a frame) becomes the render's clear load op instead: the clear colour is stored and the attachment
 * switched from load to clear; the background constants are built when the job is set up, from these.
 */
static bool apple_clear_attachments_as_load_op(struct pvr_cmd_buffer *cmd_buffer, uint32_t attachmentCount,
                                               const VkClearAttachment *pAttachments, uint32_t rectCount,
                                               const VkClearRect *pRects)
{
   struct pvr_cmd_buffer_state *state = &cmd_buffer->state;
   struct pvr_render_pass_info *pass_info = &state->render_pass_info;
   struct pvr_sub_cmd_gfx *sub_cmd = &state->current_sub_cmd->gfx;

   if (g4p_opt(WSIDBG) && cmd_buffer->device->ws->features.apple_usc)
      mesa_loge("g4p: clear as load op? empty %d, full screen %u; area %d,%d %ux%u, rect %d,%d %ux%u layers %u+%u",
                sub_cmd->empty_cmd, pvr_get_max_layers_covering_target(pass_info->render_area, 0, rectCount, pRects),
                pass_info->render_area.offset.x, pass_info->render_area.offset.y, pass_info->render_area.extent.width,
                pass_info->render_area.extent.height, pRects[0].rect.offset.x, pRects[0].rect.offset.y,
                pRects[0].rect.extent.width, pRects[0].rect.extent.height, pRects[0].baseArrayLayer,
                pRects[0].layerCount);
   bool full = false;
   for (uint32_t i = 0; i < rectCount; i++) {
      const VkRect2D *r = &pRects[i].rect, *a = &pass_info->render_area;
      full |= pRects[i].baseArrayLayer == 0 && pRects[i].layerCount >= 1 && r->offset.x <= a->offset.x &&
              r->offset.y <= a->offset.y &&
              r->offset.x + (int32_t)r->extent.width >= a->offset.x + (int32_t)a->extent.width &&
              r->offset.y + (int32_t)r->extent.height >= a->offset.y + (int32_t)a->extent.height;
   }
   if (!cmd_buffer->device->ws->features.apple_usc || !sub_cmd->empty_cmd || !full)
      return false;
   struct pvr_renderpass_hwsetup_render *hw_render =
      pvr_arch_pass_info_get_hw_render(pass_info, sub_cmd->hw_render_idx);
   struct pvr_load_op_state *ls = hw_render ? hw_render->load_op_state : NULL;
   if (g4p_opt(WSIDBG))
      mesa_loge("g4p: clear as load op: hw_render %p, load op state %p (%u), dynamic %d", (void *)hw_render,
                (void *)ls, ls ? ls->load_op_count : 0, state->current_sub_cmd->is_dynamic_render);
   /*
    * 2026-12-10: a render with no load op (no colour attachment) can still take a depth / stencil clear as its
    * depth / stencil init below; before, it went to the geometry clear, which did not reach a D32S8 attachment
    * (Vulkan image_clearing clear_depth_stencil_attachment d32_sfloat_s8_uint*: depth 0 / stencil 0 read back)
    */
   bool any_color = false;
   for (uint32_t k = 0; k < attachmentCount; k++)
      any_color |= !!(pAttachments[k].aspectMask & VK_IMAGE_ASPECT_COLOR_BIT);
   if ((!ls || !ls->load_op_count) && any_color)
      return false;
   /*
    * 2026-12-02: depth / stencil aspects too (render-pass objects): with no depth / stencil attachment in the render
    * the clear has no effect; otherwise the render's depth / stencil init becomes a clear with the value stored below
    * (job setup reads clear_values[ds_attach_idx]). Before, any depth / stencil aspect sent the whole clear, colours
    * included, to the skipped geometry clear (CTS unused_clear_attachments *_depthonly / stencilonly / depthstencil).
    */
   const bool ds_ok = !state->current_sub_cmd->is_dynamic_render;
   for (uint32_t k = 0; k < attachmentCount; k++) {
      if (pAttachments[k].aspectMask != VK_IMAGE_ASPECT_COLOR_BIT &&
          (!ds_ok || (pAttachments[k].aspectMask & VK_IMAGE_ASPECT_COLOR_BIT)))
         return false;
   }
   /*
    * 2026-11-30: a render begun without clear values (no attachment with a clear load op: clear_values NULL, the
    * store below segfaulted; CTS renderpass attachment / amber clears, Crash): not this path
    */
   /*
    * 2026-12-02: a render-pass object begun with no clear values (every attachment loaded): the values this clear
    * needs in an array of our own (freed with the others, pvr_cmd_buffer_clear_values_free); before, the clear was
    * skipped (CTS renderpass1 unused_clear_attachments: the attachments kept their earlier contents).
    */
   if (!pass_info->clear_values && !state->current_sub_cmd->is_dynamic_render && pass_info->pass &&
       pass_info->pass->attachment_count) {
      pass_info->clear_values = vk_zalloc(&cmd_buffer->vk.pool->alloc,
                                          pass_info->pass->attachment_count * sizeof(*pass_info->clear_values), 8,
                                          VK_SYSTEM_ALLOCATION_SCOPE_OBJECT);
      if (pass_info->clear_values)
         pass_info->clear_value_count = pass_info->pass->attachment_count;
   }
   if (!pass_info->clear_values)
      return false;
   if (hw_render != pass_info->apple_hw_render) {
      if (ls && ls->load_op_count > ARRAY_SIZE(state->apple_loadop.load_ops))
         return false;
      state->apple_loadop.hw_render = *hw_render;
      if (ls) {
         typed_memcpy(state->apple_loadop.load_ops, ls->load_ops, ls->load_op_count);
         state->apple_loadop.load_op_state = (struct pvr_load_op_state){ .load_op_count = ls->load_op_count,
                                                                         .load_ops = state->apple_loadop.load_ops };
         state->apple_loadop.hw_render.load_op_state = &state->apple_loadop.load_op_state;
      }
      pass_info->apple_hw_render = &state->apple_loadop.hw_render;
      pass_info->apple_hw_render_idx = sub_cmd->hw_render_idx;
      hw_render = pass_info->apple_hw_render;
      ls = hw_render->load_op_state;
   }
   for (uint32_t k = 0; k < attachmentCount; k++) {
      if (pAttachments[k].aspectMask != VK_IMAGE_ASPECT_COLOR_BIT) {
         const uint32_t ds = hw_render->ds_attach_idx;
         if (ds == VK_ATTACHMENT_UNUSED)
            continue; /* no depth / stencil attachment in this render: no effect */
         if (pAttachments[k].aspectMask & VK_IMAGE_ASPECT_DEPTH_BIT) {
            hw_render->depth_init = VK_ATTACHMENT_LOAD_OP_CLEAR;
            pass_info->clear_values[ds].depthStencil.depth = pAttachments[k].clearValue.depthStencil.depth;
         }
         if (pAttachments[k].aspectMask & VK_IMAGE_ASPECT_STENCIL_BIT) {
            hw_render->stencil_init = VK_ATTACHMENT_LOAD_OP_CLEAR;
            pass_info->clear_values[ds].depthStencil.stencil = pAttachments[k].clearValue.depthStencil.stencil;
         }
         continue;
      }
      const uint32_t local = pAttachments[k].colorAttachment;
      uint32_t global;
      if (state->current_sub_cmd->is_dynamic_render)
         global = pass_info->dr_info->color_attachments[local].index_color;
      else if (local < hw_render->color_init_count)
         global = hw_render->color_init[local].index;
      else
         return false;
      /* 2026-11-30: a clear of an unused attachment has no effect (indexed clear_values with ~0: CTS unused_clear_attachments Crash) */
      if (global == VK_ATTACHMENT_UNUSED)
         continue;
      for (uint32_t v = 0; v < ls->load_op_count; v++) {
         struct pvr_load_op *lo = &ls->load_ops[v];
         const uint32_t n = lo->is_hw_object ? lo->hw_render->color_init_count : lo->subpass->color_count;
         for (uint32_t i = 0; i < n; i++) {
            const uint32_t idx = lo->is_hw_object ? lo->hw_render->color_init[i].index
                                                  : lo->subpass->color_attachments[i];
            if (idx != global)
               continue;
            lo->clears_loads_state.rt_load_mask &= ~BITFIELD_BIT(i);
            lo->clears_loads_state.rt_clear_mask |= BITFIELD_BIT(i);
         }
      }
      pass_info->clear_values[global].color = pAttachments[k].clearValue.color;
   }
   return true;
}

/*
 * apple-g4p (9.69): vkCmdClearAttachments after draws as a render split: the rendering is ended (its attachments
 * stored), each rectangle of each attachment is filled by the CPU transfer path (synchronous submission on the A8,
 * so it runs between the two renders), and the rendering begins again with every attachment loaded. The geometry
 * clear's static programs hang the A8. Dynamic rendering only (Zink's); render-pass objects keep the skip.
 */
/*
 * apple-g4p (9.69): a full barrier around the split clear's fills. Zink issues none (its clear is inside the
 * rendering): the CPU fill could run before the ended rendering stored depth / stencil, or the next rendering load
 * before the fill (GLES2 / GLES3 fragment_ops.depth_stencil: the last cleared row of stencil cells wrong).
 */
static void apple_split_barrier(VkCommandBuffer commandBuffer)
{
   const VkMemoryBarrier2 mb = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
      .srcStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
      .srcAccessMask = VK_ACCESS_2_MEMORY_WRITE_BIT,
      .dstStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
      .dstAccessMask = VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT,
   };
   const VkDependencyInfo di = {
      .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
      .memoryBarrierCount = 1,
      .pMemoryBarriers = &mb,
   };
   pvr_rogue_CmdPipelineBarrier2(commandBuffer, &di);
}

/*
 * apple-g4p (2026-12-23): a barrier in dynamic rendering before the shader reads the depth / stencil attachment as an
 * input attachment (VK_KHR_dynamic_rendering_local_read). The A8's fragment programs read the tile's colours only: the
 * rendering ends here, stored (CmdBeginRendering forces the store ops for such attachments), and resumes loaded; the
 * read then takes the image from memory through its descriptor. false: not in a rendering this command buffer began.
 */
bool pvr_apple_split_rendering(struct pvr_cmd_buffer *cmd_buffer)
{
   struct pvr_cmd_buffer_state *state = &cmd_buffer->state;
   VkCommandBuffer commandBuffer = pvr_cmd_buffer_to_handle(cmd_buffer);
   if (!state->apple_ri.valid ||
       (state->apple_ri.info.flags & (VK_RENDERING_SUSPENDING_BIT | VK_RENDERING_RESUMING_BIT)))
      return false;

   /* a copy: CmdEndRendering clears the saved state, CmdBeginRendering saves it again */
   VkRenderingInfo info = state->apple_ri.info;
   VkRenderingAttachmentInfo color[PVR_MAX_COLOR_ATTACHMENTS], depth = state->apple_ri.depth,
                                                                  stencil = state->apple_ri.stencil;
   memcpy(color, state->apple_ri.color, sizeof(color));
   for (uint32_t i = 0; i < info.colorAttachmentCount; i++)
      color[i].loadOp = VK_ATTACHMENT_LOAD_OP_LOAD;
   depth.loadOp = VK_ATTACHMENT_LOAD_OP_LOAD;
   stencil.loadOp = VK_ATTACHMENT_LOAD_OP_LOAD;
   info.pColorAttachments = color;
   if (info.pDepthAttachment)
      info.pDepthAttachment = &depth;
   if (info.pStencilAttachment)
      info.pStencilAttachment = &stencil;

   pvr_rogue_apple_split_store_all(cmd_buffer);
   pvr_rogue_CmdEndRendering(commandBuffer);
   apple_split_barrier(commandBuffer);
   pvr_rogue_CmdBeginRendering(commandBuffer, &info);
   return true;
}

static bool apple_split_clear(struct pvr_cmd_buffer *cmd_buffer, VkCommandBuffer commandBuffer,
                              uint32_t attachmentCount, const VkClearAttachment *pAttachments, uint32_t rectCount,
                              const VkClearRect *pRects)
{
   struct pvr_cmd_buffer_state *state = &cmd_buffer->state;
   if (g4p_opt(WSIDBG))
      mesa_loge("g4p: split clear? saved rendering %d, level %d, flags %#x, %u attachments, %u rects",
                state->apple_ri.valid, cmd_buffer->vk.level, state->apple_ri.info.flags, attachmentCount, rectCount);
   /*
    * 2026-12-02: a secondary that began the rendering itself (apple_ri is only set by vkCmdBeginRendering in this
    * command buffer) splits as a primary: its renders, fills and barriers are sub-commands the primary takes over
    * (CTS dynamic_rendering complete_secondary_cmd_buff unused_clear_attachments with depth / stencil).
    */
   if (!state->apple_ri.valid ||
       (state->apple_ri.info.flags & (VK_RENDERING_SUSPENDING_BIT | VK_RENDERING_RESUMING_BIT)))
      return false;

   /* a copy: CmdEndRendering clears the saved state, CmdBeginRendering saves it again */
   VkRenderingInfo info = state->apple_ri.info;
   VkRenderingAttachmentInfo color[PVR_MAX_COLOR_ATTACHMENTS], depth = state->apple_ri.depth,
                                                                  stencil = state->apple_ri.stencil;
   memcpy(color, state->apple_ri.color, sizeof(color));
   info.pColorAttachments = color;
   if (info.pDepthAttachment)
      info.pDepthAttachment = &depth;
   if (info.pStencilAttachment)
      info.pStencilAttachment = &stencil;

   pvr_rogue_apple_split_store_all(cmd_buffer);
   pvr_rogue_CmdEndRendering(commandBuffer);
   apple_split_barrier(commandBuffer);

   for (uint32_t a = 0; a < attachmentCount; a++) {
      const VkClearAttachment *ca = &pAttachments[a];
      VkImageView view = VK_NULL_HANDLE;
      VkClearColorValue cv = { 0 };
      uint32_t flags = 0;

      if (ca->aspectMask & VK_IMAGE_ASPECT_COLOR_BIT) {
         if (ca->colorAttachment >= info.colorAttachmentCount)
            continue;
         view = color[ca->colorAttachment].imageView;
         cv = ca->clearValue.color;
      } else {
         const VkRenderingAttachmentInfo *ds = (ca->aspectMask & VK_IMAGE_ASPECT_DEPTH_BIT) && info.pDepthAttachment
                                                  ? &depth
                                                  : info.pStencilAttachment ? &stencil : NULL;
         if (!ds)
            continue;
         view = ds->imageView;
         cv.float32[0] = ca->clearValue.depthStencil.depth;
         cv.uint32[1] = ca->clearValue.depthStencil.stencil;
      }
      if (view == VK_NULL_HANDLE)
         continue;
      VK_FROM_HANDLE(pvr_image_view, iview, view);
      const struct pvr_image *image = pvr_image_view_get_image(iview);
      const VkImageAspectFlags ds_aspect = VK_IMAGE_ASPECT_DEPTH_BIT | VK_IMAGE_ASPECT_STENCIL_BIT;
      VkImageAspectFlags aspect = ca->aspectMask;
      if (vk_format_aspects(image->vk.format) == ds_aspect && (aspect & ds_aspect) != ds_aspect &&
          (aspect & ds_aspect)) {
         flags |= PVR_TRANSFER_CMD_FLAGS_DSMERGE;
         if (aspect & VK_IMAGE_ASPECT_DEPTH_BIT)
            flags |= PVR_TRANSFER_CMD_FLAGS_PICKD;
      }
      if (aspect & ds_aspect)
         aspect = vk_format_aspects(image->vk.format) & ds_aspect;
      const uint32_t level = iview->vk.base_mip_level;
      VkExtent3D mip_extent;
      pvr_calc_mip_level_extents(image, level, &mip_extent);

      /*
       * 2026-11-30: every layer of the rect (the A8 renders layer 0 only, but a transfer fill reaches any layer:
       * CTS image_clearing clear_color_attachment.multiple_layers / cube_layers)
       * 2026-12-26: with a view mask the rect's layer 0 is each view's own layer (multiview dynamic_rendering
       * clear_attachments.no_queries.8: the clear went to array layer 0)
       */
      const uint32_t views = info.viewMask;
      for (uint32_t r = 0; r < rectCount; r++)
      for (uint32_t l = views ? 0 : pRects[r].baseArrayLayer;
           l < (views ? util_last_bit(views) : pRects[r].baseArrayLayer + MAX2(pRects[r].layerCount, 1)); l++) {
         if (views && !(views & BITFIELD_BIT(l)))
            continue;
         struct pvr_transfer_cmd *transfer_cmd = pvr_transfer_cmd_alloc(cmd_buffer);
         if (!transfer_cmd) {
            vk_command_buffer_set_error(&cmd_buffer->vk, VK_ERROR_OUT_OF_HOST_MEMORY);
            break;
         }
         transfer_cmd->flags |= flags | PVR_TRANSFER_CMD_FLAGS_FILL;
         for (uint32_t i = 0; i < ARRAY_SIZE(transfer_cmd->clear_color); i++)
            transfer_cmd->clear_color[i].ui = cv.uint32[i];
         const VkOffset3D offset = { 0 };
         pvr_setup_transfer_surface(cmd_buffer->device, &transfer_cmd->dst, &transfer_cmd->scissor, image,
                                    iview->vk.base_array_layer + l, level, &offset, &mip_extent, 0, image->vk.format,
                                    aspect);
         transfer_cmd->scissor = pRects[r].rect;
         if (pvr_arch_cmd_buffer_add_transfer_cmd(cmd_buffer, transfer_cmd) != VK_SUCCESS) {
            vk_free(&cmd_buffer->vk.pool->alloc, transfer_cmd);
            break;
         }
      }
   }

   for (uint32_t i = 0; i < info.colorAttachmentCount; i++)
      color[i].loadOp = VK_ATTACHMENT_LOAD_OP_LOAD;
   depth.loadOp = VK_ATTACHMENT_LOAD_OP_LOAD;
   stencil.loadOp = VK_ATTACHMENT_LOAD_OP_LOAD;
   apple_split_barrier(commandBuffer);
   pvr_rogue_CmdBeginRendering(commandBuffer, &info);
   return true;
}

/*
 * apple-g4p (2026-12-02): a clear in a secondary continuing its primary's dynamic rendering, before anything is
 * drawn in it: kept in the secondary (pvr_cmd_buffer::apple_sec_clears) and done in the primary when executed, ahead
 * of the secondary's commands (pvr_apple_sec_clears_execute). Neither A8 path applies in the secondary: the render
 * and its load ops belong to the primary (clear as load op), and the split needs the rendering begun here. The
 * geometry clear drawn instead had no effect on the phone (CTS dynamic_rendering partial_secondary_cmd_buff
 * unused_clear_attachments). A clear after draws in the secondary keeps the old way.
 */
/*
 * 2027-01-01: a clear in a secondary that inherits conditional rendering (none of its own open) cannot take the
 * primary's predicate at record time (apple_cond_skip_now): kept the same way, the executing command buffer's clear
 * checks it (and a nested one's outer secondary keeps it in turn). Legacy render passes too. CTS
 * conditional_rendering.clear_attachments *_inherited_expect_noop. G4P_NOCONDCLEAR=1: off.
 */
static bool pvr_apple_sec_clear_cond_inherit(const struct pvr_cmd_buffer *cmd_buffer)
{
   return cmd_buffer->state.apple_cond_inherit && !cmd_buffer->state.apple_cond && !g4p_opt(NOCONDCLEAR);
}

static bool pvr_apple_sec_clear_defer(struct pvr_cmd_buffer *cmd_buffer, uint32_t attachmentCount,
                                      const VkClearAttachment *pAttachments, uint32_t rectCount,
                                      const VkClearRect *pRects)
{
   struct pvr_cmd_buffer_state *state = &cmd_buffer->state;

   if (!cmd_buffer->device->ws->features.apple_usc ||
       cmd_buffer->vk.level != VK_COMMAND_BUFFER_LEVEL_SECONDARY ||
       !(cmd_buffer->usage_flags & VK_COMMAND_BUFFER_USAGE_RENDER_PASS_CONTINUE_BIT) || state->apple_ri.valid ||
       !(state->current_sub_cmd->is_dynamic_render || pvr_apple_sec_clear_cond_inherit(cmd_buffer)) ||
       !state->current_sub_cmd->gfx.empty_cmd ||
       list_first_entry(&cmd_buffer->sub_cmds, struct pvr_sub_cmd, link) != state->current_sub_cmd ||
       !attachmentCount || !rectCount)
      return false;

   const size_t size = sizeof(struct pvr_apple_sec_clear) + attachmentCount * sizeof(*pAttachments) +
                       rectCount * sizeof(*pRects);
   uint8_t *p = util_dynarray_grow_bytes(&cmd_buffer->apple_sec_clears, 1, size);
   if (!p)
      return false;
   const struct pvr_apple_sec_clear hdr = { attachmentCount, rectCount };
   memcpy(p, &hdr, sizeof(hdr));
   p += sizeof(hdr);
   memcpy(p, pAttachments, attachmentCount * sizeof(*pAttachments));
   p += attachmentCount * sizeof(*pAttachments);
   memcpy(p, pRects, rectCount * sizeof(*pRects));
   if (g4p_opt(WSIDBG))
      mesa_loge("g4p: secondary clear kept for the primary: %u attachments, %u rects", attachmentCount, rectCount);
   return true;
}

/*
 * the secondary's kept clears in the primary (CmdExecuteCommands, inside the primary's render, before the
 * secondary's commands): the primary's clear, which makes it the render's clear load op when nothing is drawn yet
 * and the clear is full screen, otherwise a render split (dynamic rendering of a primary)
 */
void pvr_rogue_apple_sec_clears_execute(struct pvr_cmd_buffer *cmd_buffer, const struct pvr_cmd_buffer *sec_cmd_buffer)
{
   const uint8_t *p = util_dynarray_begin(&sec_cmd_buffer->apple_sec_clears);
   const uint8_t *end = util_dynarray_end(&sec_cmd_buffer->apple_sec_clears);

   while (p + sizeof(struct pvr_apple_sec_clear) <= end) {
      struct pvr_apple_sec_clear hdr;
      memcpy(&hdr, p, sizeof(hdr));
      p += sizeof(hdr);
      const VkClearAttachment *att = (const VkClearAttachment *)p;
      p += hdr.attachment_count * sizeof(*att);
      const VkClearRect *rects = (const VkClearRect *)p;
      p += hdr.rect_count * sizeof(*rects);
      if (g4p_opt(WSIDBG))
         mesa_loge("g4p: secondary clear in the primary: %u attachments, %u rects", hdr.attachment_count,
                   hdr.rect_count);
      if (!cmd_buffer->state.current_sub_cmd || cmd_buffer->state.current_sub_cmd->type != PVR_SUB_CMD_TYPE_GRAPHICS)
         break;
      pvr_rogue_CmdClearAttachments(pvr_cmd_buffer_to_handle(cmd_buffer), hdr.attachment_count, att,
                                    hdr.rect_count, rects);
   }
}

void pvr_rogue_CmdClearAttachments(VkCommandBuffer commandBuffer,
                                   uint32_t attachmentCount,
                                   const VkClearAttachment *pAttachments,
                                   uint32_t rectCount,
                                   const VkClearRect *pRects)
{
   VK_FROM_HANDLE(pvr_cmd_buffer, cmd_buffer, commandBuffer);
   struct pvr_cmd_buffer_state *state = &cmd_buffer->state;
   struct pvr_sub_cmd_gfx *sub_cmd = &state->current_sub_cmd->gfx;

   PVR_CHECK_COMMAND_BUFFER_BUILDING_STATE(cmd_buffer);
   assert(state->current_sub_cmd->type == PVR_SUB_CMD_TYPE_GRAPHICS);
   /* apple-g4p (2026-12-30): VK_EXT_conditional_rendering, the predicate at record time (pvr_arch_cmd_buffer.c) */
   if (state->apple_cond && (*(const volatile uint32_t *)state->apple_cond != 0) == state->cond_render_invert)
      return;
   if (!state->apple_cond && state->apple_cond_inherit)
      pvr_g4p_not_done("a clear in a secondary that inherits conditional rendering: runs whatever the primary's predicate");
   VkClearRect apple_rects[16], apple_layers[16];
   /* the A8's paths below keep that many rectangles: more in turns (the ones past 16 were dropped) */
   if (cmd_buffer->device->ws->features.apple_usc && rectCount > ARRAY_SIZE(apple_rects)) {
      for (uint32_t i = 0; i < rectCount; i += ARRAY_SIZE(apple_rects))
         pvr_rogue_CmdClearAttachments(commandBuffer, attachmentCount, pAttachments,
                                       MIN2(rectCount - i, ARRAY_SIZE(apple_rects)), pRects + i);
      return;
   }
   if (g4p_opt(WSIDBG))
      mesa_loge("g4p: ClearAttachments: %u attachments, %u rects, first %ux%u", attachmentCount, rectCount,
                rectCount ? pRects[0].rect.extent.width : 0, rectCount ? pRects[0].rect.extent.height : 0);
   if (pvr_apple_sec_clear_defer(cmd_buffer, attachmentCount, pAttachments, rectCount, pRects))
      return;
   /*
    * 2026-12-26: a clear of some layers of a framebuffer whose draws may go to every layer (one render per layer): the
    * rectangles are drawn in the stream, each in its layers' renders (struct pvr_apple_clear_patch), and the deferred
    * transfers of the layers past 0 are dropped then. A secondary does not know the framebuffer: any clear.
    * (geometry.layered secondary_cmd_buffer*.)
    */
   bool apple_partial = false;
   const struct pvr_render_pass_info *const rpi = &state->render_pass_info;
   const bool multiview = rpi->pass ? rpi->pass->multiview_enabled
                                    : rpi->dr_info && rpi->dr_info->hw_render.multiview_enabled;
   if (cmd_buffer->device->ws->features.apple_usc && !multiview) {
      const struct pvr_render_state *rstate = state->render_pass_info.rstate;
      for (uint32_t i = 0; i < rectCount; i++) {
         apple_partial |= rstate ? rstate->layers > 1 && (pRects[i].baseArrayLayer || pRects[i].layerCount < rstate->layers)
                                 : cmd_buffer->vk.level == VK_COMMAND_BUFFER_LEVEL_SECONDARY;
         apple_layers[i] = pRects[i];
      }
   }
   bool layers_queued = false;
   if (cmd_buffer->device->ws->features.apple_usc) {
      /* 2026-11-30: a clear of layers past 0 goes by render split, every layer filled by transfer */
      bool layered = false;
      for (uint32_t i = 0; i < rectCount; i++)
         layered |= pRects[i].baseArrayLayer || pRects[i].layerCount > 1;
      if ((layered || apple_partial) && apple_split_clear(cmd_buffer, commandBuffer, attachmentCount, pAttachments, rectCount, pRects))
         return;
      /*
       * a render pass object (no saved dynamic rendering): the layers past 0 as deferred transfer fills after the
       * render (the A8 renders layer 0 only, so nothing draws them in between); layer 0 continues below
       * 2026-12-26: a render replayed for every layer does draw them: a clear of all layers is then dropped here and
       * left to layer 0's, which every replay runs (it wiped the layers past 0: renderpasses multisample_resolve
       * layers_*), a clear of some to apple_partial's rectangles.
       */
      /*
       * 2026-12-20: dynamic rendering too, when the split does not apply (a resumed render, a secondary buffer's
       * clear replayed in the primary): its layer clears were dropped (renderpasses dynamic_rendering random.seed0,
       * a one-layer vkCmdClearAttachments of layer 1..3).
       */
      const bool dr = state->current_sub_cmd->is_dynamic_render && state->render_pass_info.dr_info &&
                      state->render_pass_info.attachments;
      if (layered && ((!state->current_sub_cmd->is_dynamic_render && state->render_pass_info.pass) || dr)) {
         layers_queued = true;
         const struct pvr_render_pass_info *pi = &state->render_pass_info;
         const struct pvr_render_subpass *sp = NULL;
         if (!dr) {
            const struct pvr_renderpass_hwsetup_subpass *hw_pass = pvr_arch_get_hw_subpass(pi->pass, pi->subpass_idx);
            sp = &pi->pass->subpasses[hw_pass->index];
         }
         const struct pvr_renderpass_hwsetup_render *hw_render =
            pvr_arch_pass_info_get_hw_render(pi, sub_cmd->hw_render_idx);
         for (uint32_t a = 0; a < attachmentCount; a++) {
            const VkClearAttachment *ca = &pAttachments[a];
            if (ca->aspectMask & VK_IMAGE_ASPECT_COLOR_BIT) {
               if (dr ? ca->colorAttachment >= pi->dr_info->color_attachment_count ||
                           pi->dr_info->color_attachments[ca->colorAttachment].index_color == VK_ATTACHMENT_UNUSED
                      : ca->colorAttachment >= sp->color_count ||
                           sp->color_attachments[ca->colorAttachment] == VK_ATTACHMENT_UNUSED)
                  continue;
            } else if (hw_render->ds_attach_idx == VK_ATTACHMENT_UNUSED) {
               continue;
            }
            for (uint32_t i = 0; i < rectCount; i++) {
               if (!pRects[i].baseArrayLayer && pRects[i].layerCount <= 1)
                  continue;
               if (g4p_opt(WSIDBG))
                  mesa_loge("g4p: deferred layer clear: rect %u layers %u+%u, view mask %#x", i, pRects[i].baseArrayLayer,
                            pRects[i].layerCount, hw_render->view_mask);
               const uint32_t before = list_length(&cmd_buffer->deferred_clears);
               const uint32_t before_unbound = sub_cmd->unbound_deferred_clears.size;
               VkResult r = pvr_add_deferred_rta_clear(cmd_buffer, ca, &pRects[i], false);
               if (apple_partial || (!pRects[i].baseArrayLayer && pi->rstate &&
                                     pRects[i].layerCount >= pi->rstate->layers)) {
                  uint32_t k = 0;
                  list_for_each_entry (struct pvr_transfer_cmd, t, &cmd_buffer->deferred_clears, link)
                     if (k++ >= before)
                        t->apple_layers_covered = true;
                  for (uint32_t o = before_unbound; o < sub_cmd->unbound_deferred_clears.size;
                       o += sizeof(struct pvr_unbound_deferred_clear))
                     ((struct pvr_unbound_deferred_clear *)((uint8_t *)sub_cmd->unbound_deferred_clears.data + o))
                        ->apple_layers_covered = true;
               }
               if (r != VK_SUCCESS) {
                  pvr_cmd_buffer_set_error_unwarned(cmd_buffer, r);
                  return;
               }
            }
         }
      }
   }
   if (apple_partial) {
      for (uint32_t i = 0; i < rectCount; i++) {
         apple_rects[i] = pRects[i];
         apple_rects[i].baseArrayLayer = 0;
         apple_rects[i].layerCount = 1;
      }
      pRects = apple_rects;
   } else if (cmd_buffer->device->ws->features.apple_usc) {
      uint32_t n = 0;
      bool dropped = false;
      for (uint32_t i = 0; i < rectCount; i++) {
         if (pRects[i].baseArrayLayer || pRects[i].layerCount > 1)
            dropped = true;
         if (pRects[i].baseArrayLayer)
            continue;
         apple_rects[n] = pRects[i];
         apple_rects[n++].layerCount = 1;
      }
      if (dropped && !layers_queued)
         pvr_g4p_not_done("attachment clears of layers other than 0 skipped");
      if (!n)
         return;
      rectCount = n;
      pRects = apple_rects;
   }
   if (!apple_partial && apple_clear_attachments_as_load_op(cmd_buffer, attachmentCount, pAttachments, rectCount, pRects))
      return;
   /*
    * apple-g4p (9.69): a clear after draws is drawn as geometry with the static clear programs, which hung the A8
    * (CTS occlusion_query.clear_attachments_with_draw) even with an A8 vertex passthrough: skipped with a warning
    * until it is done as a render split. G4P_GEOMCLEAR=1 draws it anyway.
    */
   /*
    * skipped by default again: the GL crash after a skipped clear was the musl thread-stack overflow (c11), and the
    * geometry clear hangs the A8 (GLES2 fragment_ops.depth_stencil: scissored clears; 621 tests run, none hang)
    */
   if (cmd_buffer->device->ws->features.apple_usc && !g4p_opt(GEOMCLEAR) && !apple_partial &&
       apple_split_clear(cmd_buffer, commandBuffer, attachmentCount, pAttachments, rectCount, pRects))
      return;
   /*
    * 2026-12-01: the geometry clear works on the A8 (the passthrough's per-component outputs, the unified window, f16
    * clear constants): drawn when the split does not apply (render pass objects, secondary buffers).
    */

   /* TODO: There are some optimizations that can be made here:
    *  - For a full screen clear, update the clear values for the corresponding
    *    attachment index.
    *  - For a full screen color attachment clear, add its index to a load op
    *    override to add it to the background shader. This will elide any load
    *    op loads currently in the background shader as well as the usual
    *    frag kick for geometry clear.
    */

   /* If we have any depth/stencil clears, update the sub command depth/stencil
    * modification and usage flags.
    */
   if (state->depth_format != VK_FORMAT_UNDEFINED) {
      uint32_t full_screen_clear_count;
      bool has_stencil_clear = false;
      bool has_depth_clear = false;

      for (uint32_t i = 0; i < attachmentCount; i++) {
         const VkImageAspectFlags aspect_mask = pAttachments[i].aspectMask;

         if (aspect_mask & VK_IMAGE_ASPECT_STENCIL_BIT)
            has_stencil_clear = true;

         if (aspect_mask & VK_IMAGE_ASPECT_DEPTH_BIT)
            has_depth_clear = true;

         if (has_stencil_clear && has_depth_clear)
            break;
      }

      sub_cmd->modifies_stencil |= has_stencil_clear;
      sub_cmd->modifies_depth |= has_depth_clear;

      /* We only care about clears that have a baseArrayLayer of 0 as any
       * attachment clears we move to the background shader must apply to all of
       * the attachment's sub resources.
       */
      full_screen_clear_count =
         pvr_get_max_layers_covering_target(state->render_pass_info.render_area,
                                            0,
                                            rectCount,
                                            pRects);

      if (full_screen_clear_count > 0 && !apple_partial) {
         if (has_stencil_clear &&
             sub_cmd->stencil_usage == PVR_DEPTH_STENCIL_USAGE_UNDEFINED) {
            sub_cmd->stencil_usage = PVR_DEPTH_STENCIL_USAGE_NEVER;
         }

         if (has_depth_clear &&
             sub_cmd->depth_usage == PVR_DEPTH_STENCIL_USAGE_UNDEFINED) {
            sub_cmd->depth_usage = PVR_DEPTH_STENCIL_USAGE_NEVER;
         }
      }
   }

   pvr_clear_attachments(cmd_buffer,
                         attachmentCount,
                         pAttachments,
                         rectCount,
                         pRects,
                         apple_partial ? apple_layers : NULL,
                         false);
}

void pvr_rogue_CmdResolveImage2(VkCommandBuffer commandBuffer,
                                const VkResolveImageInfo2 *pResolveImageInfo)
{
   VK_FROM_HANDLE(pvr_image, src, pResolveImageInfo->srcImage);
   VK_FROM_HANDLE(pvr_image, dst, pResolveImageInfo->dstImage);
   VK_FROM_HANDLE(pvr_cmd_buffer, cmd_buffer, commandBuffer);

   PVR_CHECK_COMMAND_BUFFER_BUILDING_STATE(cmd_buffer);

   for (uint32_t i = 0U; i < pResolveImageInfo->regionCount; i++) {
      VkImageCopy2 region = {
         .sType = VK_STRUCTURE_TYPE_IMAGE_COPY_2,
         .srcSubresource = pResolveImageInfo->pRegions[i].srcSubresource,
         .srcOffset = pResolveImageInfo->pRegions[i].srcOffset,
         .dstSubresource = pResolveImageInfo->pRegions[i].dstSubresource,
         .dstOffset = pResolveImageInfo->pRegions[i].dstOffset,
         .extent = pResolveImageInfo->pRegions[i].extent,
      };

      VkResult result =
         pvr_copy_or_resolve_color_image_region(cmd_buffer, src, dst, &region);
      if (result != VK_SUCCESS)
         return;
   }
}
