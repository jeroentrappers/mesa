/*
 * Copyright © 2022 Imagination Technologies Ltd.
 *
 * SPDX-License-Identifier: MIT
 */

#include "pvr_image.h"

#include <assert.h>
#include <stdint.h>

#include "util/format/u_format.h"
#include "vk_format.h"
#include "vk_log.h"
#include "vk_ycbcr_conversion.h"

#include "pvr_buffer.h"
#include "pvr_csb.h"
#include "pvr_device.h"
#include "pvr_entrypoints.h"
#include "pvr_macros.h"
#include "pvr_physical_device.h"
#include "pvr_tex_state.h"
#include "pvr_ycbcr.h"
#include "common/pvr_apple_options.h"

static void pvr_adjust_non_compressed_view(const struct pvr_image *image,
                                           const struct pvr_image_plane *plane,
                                           struct pvr_texture_state_info *info)
{
   const uint32_t base_level = info->base_level;

   if (!vk_format_is_compressed(image->vk.format) ||
       vk_format_is_compressed(info->format)) {
      return;
   }

   /* Cannot use the image state, as the miplevel sizes for an
    * uncompressed chain view may not decrease by 2 each time compared to the
    * compressed one e.g. (22x22,11x11,5x5) -> (6x6,3x3,2x2)
    * Instead manually apply an offset and patch the size
    */
   info->extent.width = u_minify(info->extent.width, base_level);
   info->extent.height = u_minify(info->extent.height, base_level);
   info->extent.depth = u_minify(info->extent.depth, base_level);
   info->extent = vk_image_extent_to_elements(&image->vk, info->extent);
   info->offset += plane->mip_levels[base_level].offset;
   info->base_level = 0;
}

static unsigned int pvr_ycbcr_csc_index(struct vk_ycbcr_conversion *conversion)
{
#define MAPPING(vk, slot_full, slot_narrow)     \
   [VK_SAMPLER_YCBCR_MODEL_CONVERSION_##vk] = { \
      PVR_YCBCR_SLOT_##slot_full,               \
      PVR_YCBCR_SLOT_##slot_narrow              \
   }

   static unsigned int mapping[][2] = {
      MAPPING(RGB_IDENTITY, RGB_IDENTITY, RGB_IDENTITY),
      MAPPING(YCBCR_IDENTITY, YCBCR_IDENTITY_FULL, YCBCR_IDENTITY),
      MAPPING(YCBCR_709, YCBCR_709_FULL, YCBCR_709),
      MAPPING(YCBCR_601, YCBCR_601_FULL, YCBCR_601),
      MAPPING(YCBCR_2020, YCBCR_2020_FULL, YCBCR_2020),
   };
   return mapping[conversion->state.ycbcr_model][conversion->state.ycbcr_range];

#undef MAPPING
}

VkResult PVR_PER_ARCH(CreateImageView)(VkDevice _device,
                                       const VkImageViewCreateInfo *pCreateInfo,
                                       const VkAllocationCallbacks *pAllocator,
                                       VkImageView *pView)
{
   VK_FROM_HANDLE(pvr_device, device, _device);
   struct pvr_texture_state_info info = { 0 };
   unsigned char input_swizzle[4];
   const uint8_t *format_swizzle;
   const struct pvr_image *image;
   struct pvr_image_view *iview;
   VkResult result;

   iview = vk_image_view_create(&device->vk,
                                pCreateInfo,
                                pAllocator,
                                sizeof(*iview));
   if (!iview)
      return vk_error(device, VK_ERROR_OUT_OF_HOST_MEMORY);

   image = pvr_image_view_get_image(iview);
   const struct pvr_image_plane *plane;

   const struct vk_format_ycbcr_info *ycbcr_image =
      vk_format_get_ycbcr_info(image->vk.format);
   const struct vk_format_ycbcr_info *ycbcr_iview =
      vk_format_get_ycbcr_info(iview->vk.format);
   if (ycbcr_image && !ycbcr_iview) {
      plane = pvr_plane_from_aspect_const(image, iview->vk.aspects);
   } else {
      plane = &image->planes[0];
   }

   if (image->vk.image_type == VK_IMAGE_TYPE_3D &&
       (iview->vk.view_type == VK_IMAGE_VIEW_TYPE_2D_ARRAY ||
        iview->vk.view_type == VK_IMAGE_VIEW_TYPE_2D)) {
      iview->vk.layer_count = image->vk.extent.depth;
   }

   info.type = iview->vk.view_type;
   info.base_level = iview->vk.base_mip_level;
   info.mip_levels = iview->vk.level_count;
   info.extent = image->vk.extent;
   /*
    * 2027-01-02: a view of one plane (a plain format) has the plane's extent: a subsampled 4:2:0 / 4:2:2 chroma plane
    * read with the image's extent sampled twice its rows' pitch, the bottom half past the plane (ycbcr.plane_view
    * *_plane_1 / _plane_2: 0 in the lower half)
    */
   if (ycbcr_image && !ycbcr_iview) {
      const struct vk_format_ycbcr_plane *yp = &ycbcr_image->planes[plane - image->planes];
      info.extent.width = DIV_ROUND_UP(info.extent.width, yp->denominator_scales[0]);
      info.extent.height = DIV_ROUND_UP(info.extent.height, yp->denominator_scales[1]);
   }
   info.aspect_mask = iview->vk.aspects;
   info.is_cube = (info.type == VK_IMAGE_VIEW_TYPE_CUBE ||
                   info.type == VK_IMAGE_VIEW_TYPE_CUBE_ARRAY);
   info.array_size = iview->vk.layer_count;
   info.offset = iview->vk.base_array_layer * plane->layer_size;
   info.mipmaps_present = (image->vk.mip_levels > 1) ? true : false;
   info.stride = plane->physical_extent.width;
   info.tex_state_type = PVR_TEXTURE_STATE_SAMPLE;
   info.mem_layout = image->memlayout;
   info.flags = 0;
   info.sample_count = image->vk.samples;
   /* a view of one plane of a multi-planar image starts at that plane (offset 0 for every other view) */
   info.addr = PVR_DEV_ADDR_OFFSET(image->dev_addr, plane->addr_offset);

   info.format = pCreateInfo->format;
   info.layer_size = plane->layer_size;

   if (image->vk.create_flags & VK_IMAGE_CREATE_2D_VIEW_COMPATIBLE_BIT_EXT) {
      info.offset = 0;
      info.z_slice = iview->vk.base_array_layer;
   } else if (image->vk.image_type == VK_IMAGE_TYPE_3D
              && device->vk.enabled_features.imageSlicedViewOf3D
              && image->vk.usage & VK_IMAGE_USAGE_STORAGE_BIT) {
      assert(iview->vk.storage.z_slice_offset <=
             u_uintN_max(PVR_SLICED_VIEW_OFFSET_LENGTH));
      assert(iview->vk.storage.z_slice_count <=
             u_uintN_max(PVR_SLICED_VIEW_COUNT_LENGTH));
      assert(iview->vk.storage.z_slice_count > 0);

      info.z_slice =
         (iview->vk.storage.z_slice_offset << PVR_SLICED_VIEW_OFFSET_OFFSET) |
         (iview->vk.storage.z_slice_count << PVR_SLICED_VIEW_COUNT_OFFSET);
   }

   /*
    * 2026-12-16: a 2D view of a twiddled 3D image (a GL layer attachment) is a 3D state of the whole volume (the
    * packer makes 3DTWIDDLED states 3D): its slices are interleaved, so base_array_layer x layer_size (whole
    * volumes) pointed past the image (the render-pass load: MMU fault, GLES3 fbo.color.tex3d.*: 12 crashes). The
    * slice is the load's z (pvr_setup_texture_state_words).
    */
   if (device->ws->features.apple_usc && image->vk.image_type == VK_IMAGE_TYPE_3D &&
       image->memlayout == PVR_MEMLAYOUT_3DTWIDDLED &&
       (iview->vk.view_type == VK_IMAGE_VIEW_TYPE_2D || iview->vk.view_type == VK_IMAGE_VIEW_TYPE_2D_ARRAY)) {
      info.offset = 0;
      info.z_slice = iview->vk.base_array_layer;
   }

   /*
    * apple-g4p (9.69): 2D (array) views of linear 3D images (the A8's): slices are one level pitch x height_pitch
    * apart, not layer_size (the whole volume): the slice offset and the layer stride (the render-pass load of a 3D
    * slice read past the image: MMU fault, GLES3.1 copy_image ... texture3d)
    */
   if (image->vk.image_type == VK_IMAGE_TYPE_3D && image->memlayout == PVR_MEMLAYOUT_LINEAR &&
       (iview->vk.view_type == VK_IMAGE_VIEW_TYPE_2D || iview->vk.view_type == VK_IMAGE_VIEW_TYPE_2D_ARRAY)) {
      const struct pvr_mip_level *ml = &plane->mip_levels[iview->vk.base_mip_level];
      const uint64_t slice = (uint64_t)ml->pitch * ml->height_pitch;
      info.offset = iview->vk.base_array_layer * slice;
      info.layer_size = slice;
      info.z_slice = 0;
      /*
       * 9.69: the slices the base level has (the view's layer count is the image's depth at level 0): a tall state of
       * level 1 reached past the image (MMU fault, GLES3.1 copy_image ..._to_texture3d render-pass loads)
       */
      const uint32_t depth = u_minify(image->vk.extent.depth, iview->vk.base_mip_level);
      info.array_size = MIN2(info.array_size, depth > iview->vk.base_array_layer ? depth - iview->vk.base_array_layer : 1);
   }

   /*
    * apple-g4p (9.69): a stride (linear) texture state has no base level (word 1's bits 60..63 are the mip count), so
    * the hardware always started at level 0: views with a base level > 0 sampled level 0 (GLES3.1 copy_image: every
    * level past 0 failed; GLES3 mipmap.*.base_level). Start the state at the base level instead: its address, extent
    * and row stride; the levels after it follow in the packed chain (pvr_image_plane_setup_mip_levels).
    */
   if (device->ws->features.apple_usc && image->memlayout == PVR_MEMLAYOUT_LINEAR && info.base_level &&
       !vk_format_is_compressed(image->vk.format)) {
      const struct pvr_mip_level *ml = &plane->mip_levels[info.base_level];
      info.offset += ml->offset;
      info.extent.width = u_minify(info.extent.width, info.base_level);
      info.extent.height = u_minify(info.extent.height, info.base_level);
      info.extent.depth = u_minify(info.extent.depth, info.base_level);
      info.stride = ml->pitch / vk_format_get_blocksize(image->vk.format);
      info.base_level = 0;
   }

   /*
    * apple-g4p (9.69): 3D views of linear 3D images are 2D-array stride states (pvr_arch_tex_state.c) whose layers are
    * the base level's slices (pco_nir.c apple_lower_tex_3d): one pitch x height_pitch apart
    */
   if (device->ws->features.apple_usc && image->memlayout == PVR_MEMLAYOUT_LINEAR &&
       image->vk.image_type == VK_IMAGE_TYPE_3D && iview->vk.view_type == VK_IMAGE_VIEW_TYPE_3D) {
      const struct pvr_mip_level *ml = &plane->mip_levels[iview->vk.base_mip_level];
      info.layer_size = (uint64_t)ml->pitch * ml->height_pitch;
   }

   if (g4p_opt(VIEWDBG))
      mesa_loge("g4p: view type %u fmt %u img %ux%ux%u levels %u: base %u count %u layer %u -> offset %#" PRIx64
                " %ux%u stride %u base %u", iview->vk.view_type, pCreateInfo->format, image->vk.extent.width,
                image->vk.extent.height, image->vk.extent.depth, image->vk.mip_levels, iview->vk.base_mip_level,
                iview->vk.level_count, iview->vk.base_array_layer, (uint64_t)info.offset, info.extent.width,
                info.extent.height, info.stride, info.base_level);

   pvr_adjust_non_compressed_view(image, plane, &info);

   /* apple-g4p (2026-12-23): no multi-planar texture state on the A8: each plane as a texture of its own, sampled and
    * converted by the shader (pvr_nir_lower_ycbcr.c); the view's own state is the first plane's */
   if (ycbcr_iview && device->ws->features.apple_usc) {
      for (unsigned p = 0; p < ycbcr_iview->n_planes; p++) {
         const struct vk_format_ycbcr_plane *fp = &ycbcr_iview->planes[p];
         const struct pvr_image_plane *ip = &image->planes[p];
         struct pvr_texture_state_info pinfo = info;
         /* 2027-01-02: the 10 / 12-bit planes (no texture format of their own) as 16-bit UNORM: the value's top bits,
          * v / 1023 read as (v << 6) / 65535, within a 10-bit step */
         switch (fp->format) {
         case VK_FORMAT_R10X6_UNORM_PACK16:
         case VK_FORMAT_R12X4_UNORM_PACK16:
            pinfo.format = VK_FORMAT_R16_UNORM;
            break;
         case VK_FORMAT_R10X6G10X6_UNORM_2PACK16:
         case VK_FORMAT_R12X4G12X4_UNORM_2PACK16:
            pinfo.format = VK_FORMAT_R16G16_UNORM;
            break;
         default:
            pinfo.format = fp->format;
            break;
         }
         pinfo.aspect_mask = VK_IMAGE_ASPECT_COLOR_BIT;
         pinfo.extent.width = DIV_ROUND_UP(info.extent.width, fp->denominator_scales[0]);
         pinfo.extent.height = DIV_ROUND_UP(info.extent.height, fp->denominator_scales[1]);
         pinfo.stride = ip->physical_extent.width;
         pinfo.layer_size = ip->layer_size;
         pinfo.offset = ip->addr_offset + iview->vk.base_array_layer * ip->layer_size;
         memcpy(pinfo.swizzle, pvr_get_format_swizzle(pinfo.format), sizeof(pinfo.swizzle));
         result = pvr_arch_pack_tex_state(device, &pinfo, &iview->apple_plane_state[p]);
         if (result != VK_SUCCESS)
            goto err_vk_image_view_destroy;
      }
      iview->apple_planes = ycbcr_iview->n_planes;
      iview->image_state[PVR_TEXTURE_STATE_SAMPLE] = iview->apple_plane_state[0];
      *pView = pvr_image_view_to_handle(iview);
      return VK_SUCCESS;
   }

   if (ycbcr_iview) {
      const VkSamplerYcbcrConversionInfo *pConversion =
         vk_find_struct_const(pCreateInfo->pNext,
                              SAMPLER_YCBCR_CONVERSION_INFO);
      VK_FROM_HANDLE(vk_ycbcr_conversion, conversion, pConversion->conversion);
      assert(conversion);

      /* UV swizzle is handled by chroma swap instead */
      input_swizzle[0] = PIPE_SWIZZLE_X;
      input_swizzle[1] = PIPE_SWIZZLE_Y;
      input_swizzle[2] = PIPE_SWIZZLE_Z;
      input_swizzle[3] = PIPE_SWIZZLE_1;

      if (conversion->state.mapping[3] == VK_COMPONENT_SWIZZLE_ZERO) {
         input_swizzle[3] = PIPE_SWIZZLE_0;
      }

      info.swap_chroma = conversion->state.mapping[0] == VK_COMPONENT_SWIZZLE_B;

      info.csc_coeff_index = pvr_ycbcr_csc_index(conversion);

      pvr_csb_pack (&iview->sampler_words[0], TEXSTATE_SAMPLER_WORD0, cfg) {
         cfg.texaddr_plane2_lo =
            PVR_DEV_ADDR_OFFSET(image->dev_addr, image->planes[1].addr_offset);
      }
      pvr_csb_pack (&iview->sampler_words[1], TEXSTATE_SAMPLER_WORD1, cfg) {
         cfg.texaddr_plane2_hi =
            PVR_DEV_ADDR_OFFSET(image->dev_addr, image->planes[1].addr_offset);
         cfg.texaddr_plane3 =
            PVR_DEV_ADDR_OFFSET(image->dev_addr, image->planes[2].addr_offset);
      }
   } else {
      vk_component_mapping_to_pipe_swizzle(iview->vk.swizzle, input_swizzle);
   }

   enum pipe_format pipe_format =
      vk_format_to_pipe_format(iview->vk.view_format);
   if (util_format_is_depth_or_stencil(pipe_format)) {
      switch (pipe_format) {
      case PIPE_FORMAT_S8_UINT:
         pipe_format = PIPE_FORMAT_R8_UINT;
         break;

      case PIPE_FORMAT_Z16_UNORM:
         pipe_format = PIPE_FORMAT_R16_UINT;
         break;

      case PIPE_FORMAT_Z32_FLOAT:
         pipe_format = PIPE_FORMAT_R32_FLOAT;
         break;

      default:
         break;
      }
   }
   /*
    * 2027-01-02: the padded 10 / 12-bit packs are sampled as 16-bit UNORM on the A8 (pvr_arch_tex_state.c
    * pvr_apple_int_as_unorm): that format's channel order; X6R10's own swizzle names the 16-bit word's second channel
    * (red read a constant: ycbcr.plane_view *_compatible_format_r12x4_unorm_pack16)
    */
   if (device->ws->features.apple_usc) {
      switch (pipe_format) {
      case PIPE_FORMAT_X6R10_UNORM:
      case PIPE_FORMAT_X4R12_UNORM:
         pipe_format = PIPE_FORMAT_R16_UNORM;
         break;
      case PIPE_FORMAT_X6R10X6G10_UNORM:
      case PIPE_FORMAT_X4R12X4G12_UNORM:
         pipe_format = PIPE_FORMAT_R16G16_UNORM;
         break;
      default:
         break;
      }
   }
   format_swizzle = util_format_description(pipe_format)->swizzle;

   util_format_compose_swizzles(format_swizzle, input_swizzle, info.swizzle);

   result = pvr_arch_pack_tex_state(device,
                                    &info,
                                    &iview->image_state[info.tex_state_type]);
   if (result != VK_SUCCESS)
      goto err_vk_image_view_destroy;

   /*
    * apple-g4p (2026-12-16): depth cube views sample as the faces' 2D array (shadow samples take the face-layer path,
    * pvr_arch_tex_state.c), so a plain (no compare) sample, which is native, read that state as a cube (GLES3
    * texture.format.sized.cube.depth_component32f_pot): the native state too, chosen per combined image sampler at
    * descriptor write (pvr_arch_descriptor_set.c).
    */
   if (device->ws->features.apple_usc && info.tex_state_type == PVR_TEXTURE_STATE_SAMPLE &&
       iview->vk.view_type == VK_IMAGE_VIEW_TYPE_CUBE && image->memlayout == PVR_MEMLAYOUT_TWIDDLED &&
       vk_format_has_depth(info.format)) {
      struct pvr_texture_state_info ninfo = info;
      ninfo.apple_depth_cube_native = true;
      result = pvr_arch_pack_tex_state(device, &ninfo, &iview->apple_cube_native);
      if (result != VK_SUCCESS)
         goto err_vk_image_view_destroy;
      iview->apple_has_cube_native = true;
   }

   /* Create an additional texture state for cube type if storage
    * usage flag is set.
    */
   if (info.is_cube && image->vk.usage & VK_IMAGE_USAGE_STORAGE_BIT) {
      info.tex_state_type = PVR_TEXTURE_STATE_STORAGE;

      result =
         pvr_arch_pack_tex_state(device,
                                 &info,
                                 &iview->image_state[info.tex_state_type]);
      if (result != VK_SUCCESS)
         goto err_vk_image_view_destroy;
   }

   if (image->vk.usage & VK_IMAGE_USAGE_INPUT_ATTACHMENT_BIT) {
      /* Attachment state is created as if the mipmaps are not supported, so the
       * baselevel is set to zero and num_mip_levels is set to 1. Which gives an
       * impression that this is the only level in the image. This also requires
       * that width, height and depth be adjusted as well. Given
       * iview->vk.extent is already adjusted for base mip map level we use it
       * here.
       */
      /* TODO: Investigate and document the reason for above approach. */
      info.extent = iview->vk.extent;

      info.mip_levels = 1;
      info.mipmaps_present = false;
      info.stride = u_minify(plane->physical_extent.width, info.base_level);
      info.base_level = 0;
      info.tex_state_type = PVR_TEXTURE_STATE_ATTACHMENT;

      if (image->vk.image_type == VK_IMAGE_TYPE_3D &&
          iview->vk.view_type == VK_IMAGE_VIEW_TYPE_2D) {
         info.type = VK_IMAGE_VIEW_TYPE_3D;
      } else {
         info.type = iview->vk.view_type;
      }

      result =
         pvr_arch_pack_tex_state(device,
                                 &info,
                                 &iview->image_state[info.tex_state_type]);
      if (result != VK_SUCCESS)
         goto err_vk_image_view_destroy;
   }

   *pView = pvr_image_view_to_handle(iview);

   return VK_SUCCESS;

err_vk_image_view_destroy:
   vk_image_view_destroy(&device->vk, pAllocator, &iview->vk);

   return result;
}

void PVR_PER_ARCH(DestroyImageView)(VkDevice _device,
                                    VkImageView _iview,
                                    const VkAllocationCallbacks *pAllocator)
{
   VK_FROM_HANDLE(pvr_device, device, _device);
   VK_FROM_HANDLE(pvr_image_view, iview, _iview);

   if (!iview)
      return;

   vk_image_view_destroy(&device->vk, pAllocator, &iview->vk);
}

VkResult
PVR_PER_ARCH(CreateBufferView)(VkDevice _device,
                               const VkBufferViewCreateInfo *pCreateInfo,
                               const VkAllocationCallbacks *pAllocator,
                               VkBufferView *pView)
{
   VK_FROM_HANDLE(pvr_buffer, buffer, pCreateInfo->buffer);
   VK_FROM_HANDLE(pvr_device, device, _device);
   struct pvr_texture_state_info info = { 0 };
   const uint8_t *format_swizzle;
   struct pvr_buffer_view *bview;
   VkResult result;

   bview = vk_buffer_view_create(&device->vk,
                                 pCreateInfo,
                                 pAllocator,
                                 sizeof(*bview));
   if (!bview)
      return vk_error(device, VK_ERROR_OUT_OF_HOST_MEMORY);

   /* If the remaining size of the buffer is not a multiple of the element
    * size of the format, the nearest smaller multiple is used.
    */
   bview->vk.range -=
      bview->vk.range % vk_format_get_blocksize(bview->vk.format);

   /* The range of the buffer view shouldn't be smaller than one texel. */
   assert(bview->vk.range >= vk_format_get_blocksize(bview->vk.format));

   bview->num_rows = DIV_ROUND_UP(bview->vk.elements, PVR_BUFFER_VIEW_WIDTH);

   info.base_level = 0U;
   info.mip_levels = 1U;
   info.mipmaps_present = false;
   info.extent.width = PVR_BUFFER_VIEW_WIDTH;
   info.extent.height = bview->num_rows;
   info.extent.depth = 0U;
   info.sample_count = 1U;
   info.stride = PVR_BUFFER_VIEW_WIDTH;
   info.offset = 0U;
   info.addr = PVR_DEV_ADDR_OFFSET(buffer->dev_addr, pCreateInfo->offset);
   info.mem_layout = PVR_MEMLAYOUT_LINEAR;
   info.is_cube = false;
   info.type = VK_IMAGE_VIEW_TYPE_2D;
   info.tex_state_type = PVR_TEXTURE_STATE_SAMPLE;
   info.format = bview->vk.format;
   /* apple-g4p: buffer fetches are normalised samples at texel centres (pco_nir.c apple_lower_txf) */
   info.flags = device->ws->features.apple_usc ? 0 : PVR_TEXFLAGS_INDEX_LOOKUP;
   info.aspect_mask = VK_IMAGE_ASPECT_COLOR_BIT;
   info.buffer_elems = bview->vk.elements;

   if (PVR_HAS_FEATURE(&device->pdevice->dev_info, tpu_array_textures))
      info.array_size = 1U;

   /* apple-g4p (2026-12-22): no 96-bit texel on the A8: R32, three texels an element (pco_nir.c
    * apple_bound_texel_buffer fetches them) */
   const bool rgb32 = device->ws->features.apple_usc && vk_format_get_blocksize(bview->vk.format) == 12;
   if (rgb32) {
      info.format = bview->vk.format == VK_FORMAT_R32G32B32_UINT   ? VK_FORMAT_R32_UINT
                    : bview->vk.format == VK_FORMAT_R32G32B32_SINT ? VK_FORMAT_R32_SINT
                                                                    : VK_FORMAT_R32_SFLOAT;
      bview->num_rows = DIV_ROUND_UP(3 * bview->vk.elements, PVR_BUFFER_VIEW_WIDTH);
      info.extent.height = bview->num_rows;
   }

   format_swizzle = pvr_get_format_swizzle(info.format);
   memcpy(info.swizzle, format_swizzle, sizeof(info.swizzle));

   result = pvr_arch_pack_tex_state(device, &info, &bview->image_state);
   if (result != VK_SUCCESS)
      goto err_vk_buffer_view_destroy;

   /* apple-g4p (2026-12-20): the out-of-bounds texel's alpha (pco_nir.c apple_bound_texel_buffer, APPLE_TXSALPHA):
    * 1 for a format without alpha, else 0 (and 0 for a null descriptor, whose meta is zero) */
   if (device->ws->features.apple_usc)
      bview->image_state.meta[PCO_IMAGE_META_Z_SLICE] =
         rgb32 ? APPLE_TXS_RGB32 : !util_format_has_alpha(vk_format_to_pipe_format(bview->vk.format));

   *pView = pvr_buffer_view_to_handle(bview);

   return VK_SUCCESS;

err_vk_buffer_view_destroy:
   vk_object_free(&device->vk, pAllocator, bview);

   return result;
}

void PVR_PER_ARCH(DestroyBufferView)(VkDevice _device,
                                     VkBufferView bufferView,
                                     const VkAllocationCallbacks *pAllocator)
{
   VK_FROM_HANDLE(pvr_buffer_view, bview, bufferView);
   VK_FROM_HANDLE(pvr_device, device, _device);

   if (!bview)
      return;

   vk_buffer_view_destroy(&device->vk, pAllocator, &bview->vk);
}
