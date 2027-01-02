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

#include "pvr_image.h"

#include <assert.h>
#include <stdbool.h>
#include <stdint.h>
#include <string.h>

#include "drm-uapi/drm_fourcc.h"
#include "pvr_buffer.h"
#include "pvr_device.h"
#include "pvr_device_info.h"
#include "pvr_entrypoints.h"
#include "pvr_formats.h"
#include "pvr_macros.h"
#include "pvr_physical_device.h"
#include "pvr_tex_state.h"
#include "util/macros.h"
#include "util/u_math.h"
#include "vk_format.h"
#include "vk_image.h"
#include "vk_log.h"
#include "vk_object.h"
#include "vk_util.h"
#include "wsi_common.h"

static void pvr_image_init_memlayout(struct pvr_image *image)
{
   switch (image->vk.tiling) {
   default:
      UNREACHABLE("bad VkImageTiling");
   case VK_IMAGE_TILING_OPTIMAL:
      if (image->vk.wsi_legacy_scanout ||
          vk_format_get_ycbcr_info(image->vk.format))
         image->memlayout = PVR_MEMLAYOUT_LINEAR;
      /*
       * apple-g4p (2026-11-30): multisampled images linear: their samples are measured there (each pixel's next to
       * each other, pvr_arch_job_transfer.c apple_texel), which the transfer resolve reads.
       */
      else if (image->vk.samples > 1 && vk_to_pvr_device(image->vk.base.device)->ws->features.apple_usc)
         image->memlayout = PVR_MEMLAYOUT_LINEAR;
      else if (image->vk.image_type == VK_IMAGE_TYPE_3D)
         image->memlayout = PVR_MEMLAYOUT_3DTWIDDLED;
      else
         image->memlayout = PVR_MEMLAYOUT_TWIDDLED;
      break;
   case VK_IMAGE_TILING_LINEAR:
      image->memlayout = PVR_MEMLAYOUT_LINEAR;
      break;
   case VK_IMAGE_TILING_DRM_FORMAT_MODIFIER_EXT:
      /* Support only LINEAR now */
      assert(image->vk.drm_format_mod == DRM_FORMAT_MOD_LINEAR);
      image->memlayout = PVR_MEMLAYOUT_LINEAR;
      break;
   }
}

static void pvr_image_plane_init_physical_extent(
   struct pvr_image *image,
   const VkImageCreateInfo *pCreateInfo,
   unsigned pbe_stride_align,
   const struct vk_format_ycbcr_info *ycbcr_info,
   uint8_t i)
{
   struct pvr_image_plane *plane = &image->planes[i];
   /* clang-format off */
   if (image->vk.mip_levels > 1 ||
      image->memlayout == PVR_MEMLAYOUT_TWIDDLED ||
      image->memlayout == PVR_MEMLAYOUT_3DTWIDDLED) {
      /* clang-format on */
      plane->physical_extent.width =
         util_next_power_of_two(image->vk.extent.width);
      plane->physical_extent.height =
         util_next_power_of_two(image->vk.extent.height);
      plane->physical_extent.depth =
         util_next_power_of_two(image->vk.extent.depth);
   } else {
      assert(image->memlayout == PVR_MEMLAYOUT_LINEAR);
      plane->physical_extent = image->vk.extent;

      /*
       * apple-g4p (2027-01-02): a plane of a multi-planar image is laid out as a single-plane image of its extent
       * would be (its pitch aligned after the subsampling): an image created with VK_IMAGE_CREATE_ALIAS_BIT aliases
       * it (ycbcr.plane_view.memory_alias), and a plane view reads it with the plane's extent
       */
      if (ycbcr_info && image->vk.tiling != VK_IMAGE_TILING_DRM_FORMAT_MODIFIER_EXT &&
          vk_to_pvr_device(image->vk.base.device)->ws->features.apple_usc) {
         plane->physical_extent.width =
            align(DIV_ROUND_UP(image->vk.extent.width, ycbcr_info->planes[i].denominator_scales[0]),
                  pbe_stride_align);
         plane->physical_extent.height =
            DIV_ROUND_UP(image->vk.extent.height, ycbcr_info->planes[i].denominator_scales[1]);
         ycbcr_info = NULL;
      } else {
         /* Align the image for being rendered to (written by the PBE). */
         plane->physical_extent.width =
            align(plane->physical_extent.width, pbe_stride_align);
      }

      if (image->vk.tiling == VK_IMAGE_TILING_DRM_FORMAT_MODIFIER_EXT) {
         const VkImageDrmFormatModifierExplicitCreateInfoEXT *explicit_mod =
            vk_find_struct_const(
               pCreateInfo->pNext,
               IMAGE_DRM_FORMAT_MODIFIER_EXPLICIT_CREATE_INFO_EXT);
         if (explicit_mod) {
            const uint32_t bpp =
              vk_format_get_blocksize(image->vk.format);
            plane->physical_extent.width =
              explicit_mod->pPlaneLayouts[i].rowPitch / bpp;
         }
      }
   }

   if (ycbcr_info) {
      plane->physical_extent.width /=
         ycbcr_info->planes[i].denominator_scales[0];
      plane->physical_extent.height /=
         ycbcr_info->planes[i].denominator_scales[1];
   }
}

static void pvr_image_init_physical_extent(struct pvr_image *image,
                                           const VkImageCreateInfo *pCreateInfo,
                                           unsigned pbe_stride_align)
{
   assert(image->memlayout != PVR_MEMLAYOUT_UNDEFINED);

   const struct vk_format_ycbcr_info *ycbcr_info =
      vk_format_get_ycbcr_info(image->vk.format);

   for (uint8_t plane = 0; plane < image->plane_count; plane++) {
      pvr_image_plane_init_physical_extent(image,
                                           pCreateInfo,
                                           pbe_stride_align,
                                           ycbcr_info,
                                           plane);
   }
}

static void pvr_image_plane_setup_mip_levels(struct pvr_image *image, uint8_t i)
{
   struct pvr_image_plane *plane = &image->planes[i];
   VkFormat plane_format = vk_format_get_plane_format(image->vk.format, i);

   const uint32_t extent_alignment =
      image->vk.image_type == VK_IMAGE_TYPE_3D ? 4 : 1;
   const unsigned int cpp = vk_format_get_blocksize(plane_format);
   VkExtent3D extent =
      vk_image_extent_to_elements(&image->vk, plane->physical_extent);

   assert(image->vk.mip_levels <= ARRAY_SIZE(plane->mip_levels));

   plane->layer_size = 0;

   /*
    * apple-g4p (2026-12-31): blocks other than 4 x 4 (ASTC 5x4..12x12, offered on the A8 only) in a 2D-twiddled
    * image: each level's block grid is a power of two per side, pow2(ceil(level texels / block)), as the Morton order
    * addresses it (the CPU transfers' apple_addr pads the same way) and as the A9's TextureGen2 lays them out
    * (Orchard pvr_g5p_image.c). The default minifies the block count and keeps it unpadded: ASTC 5x4 / 6x6 / 10x5 ..
    * levels 1+ were read from the wrong offsets (4x4 / 8x8 on power-of-two images passed).
    */
   const unsigned bw = vk_format_get_blockwidth(plane_format), bh = vk_format_get_blockheight(plane_format);
   const bool pow2_blocks = image->memlayout == PVR_MEMLAYOUT_TWIDDLED && vk_format_is_compressed(plane_format) &&
                            (bw != 4 || bh != 4);
   if (pow2_blocks) {
      /* from the image's own extent, not the power-of-two physical one: an npot 6x5 image of height 65 has 16 block
       * rows (pow2(ceil(65 / 5))), not 32 (ceil(128 / 5) = 26 -> 32): levels 1+ of npot images read past (ASTC's
       * magenta error colour); for 4 x 4 blocks the two agree */
      const uint32_t pw = image->vk.extent.width, ph = image->vk.extent.height;
      const uint32_t chain = util_logbase2(MAX2(pw, ph)) + 1;
      /*
       * 2027-01-01: level l's grid is level 0's padded grid halved, max(1, pow2(ceil(w / bw)) >> l), as the A8 reads it
       * (tools/gl/g4pglastc: ASTC 5x4 130 x 132, level 0 grid 32 x 64, level 3 16 x 16 texels is 4 x 8 blocks, not
       * pow2(4) x pow2(4); with 4 x 4 level 3 the A8 read magenta from level 4 down). G4P_ASTCLVLPOW2=1: per level.
       */
      const bool per_level = g4p_opt(ASTCLVLPOW2);
      const uint32_t gw = util_next_power_of_two(DIV_ROUND_UP(pw, bw)), gh = util_next_power_of_two(DIV_ROUND_UP(ph, bh));
      /*
       * 2027-01-01: cube-compatible images: a native cube state (pvr_arch_tex_state.c apple_native_cube) steps levels
       * and faces by a square grid, max(gw, gh) >> l blocks a side, while it addresses within a level by the rectangular
       * one (tools/gl/g4pglastc ASTC_CUBE=1, ASTC 10x5 150 x 150: grid 16 x 32; level 1 read at block 1024 = 32 x 32,
       * level 2 at 1280, level 3 at 1344, face 1 at 1536 = the 1367-block chain page-aligned). Only rectangular blocks
       * (5x4 .. 12x10) differ. A 2D-array view of such an image steps by the rectangular chain: not matched.
       * G4P_ASTCCUBERECT=1: rectangular.
       */
      const bool cube_square = (image->vk.create_flags & VK_IMAGE_CREATE_CUBE_COMPATIBLE_BIT) && bw != bh && !per_level &&
                               !g4p_opt(ASTCCUBERECT);
      for (uint32_t l = 0; l < MAX2(chain, image->vk.mip_levels); l++) {
         const uint32_t ew = per_level ? util_next_power_of_two(DIV_ROUND_UP(u_minify(pw, l), bw)) : MAX2(gw >> l, 1u);
         const uint32_t eh = per_level ? util_next_power_of_two(DIV_ROUND_UP(u_minify(ph, l), bh)) : MAX2(gh >> l, 1u);
         const uint32_t es = MAX2(ew, eh);
         const VkDeviceSize level_size = (VkDeviceSize)image->vk.samples * cpp * (cube_square ? es * es : ew * eh);
         if (l < image->vk.mip_levels) {
            struct pvr_mip_level *mip_level = &plane->mip_levels[l];
            mip_level->pitch = cpp * ew;
            mip_level->height_pitch = eh;
            mip_level->size = level_size;
            mip_level->offset = plane->layer_size;
         }
         /* the whole chain counts in a layer's size when the image has levels (as below) */
         if (l < image->vk.mip_levels || image->vk.mip_levels > 1)
            plane->layer_size += level_size;
      }
      if (image->vk.array_layers > 1)
         plane->layer_size = align64(plane->layer_size, image->alignment);
      plane->size = plane->layer_size * image->vk.array_layers;
      return;
   }

   for (uint32_t i = 0; i < image->vk.mip_levels; i++) {
      struct pvr_mip_level *mip_level = &plane->mip_levels[i];

      mip_level->pitch = cpp * align(extent.width, extent_alignment);
      mip_level->height_pitch = align(extent.height, extent_alignment);
      mip_level->size = image->vk.samples * mip_level->pitch *
                        mip_level->height_pitch *
                        align(extent.depth, extent_alignment);
      mip_level->offset = plane->layer_size;

      plane->layer_size += mip_level->size;

      extent.height = u_minify(extent.height, 1);
      extent.width = u_minify(extent.width, 1);
      extent.depth = u_minify(extent.depth, 1);
   }

   if (image->vk.mip_levels > 1) {
      /* The hw calculates layer strides as if a full mip chain up until 1x1x1
       * were present so we need to account for that in the `layer_size`.
       */
      while (extent.height != 1 || extent.width != 1 || extent.depth != 1) {
         const uint32_t height_pitch = align(extent.height, extent_alignment);
         const uint32_t pitch = cpp * align(extent.width, extent_alignment);

         plane->layer_size += image->vk.samples * pitch * height_pitch *
                              align(extent.depth, extent_alignment);

         extent.height = u_minify(extent.height, 1);
         extent.width = u_minify(extent.width, 1);
         extent.depth = u_minify(extent.depth, 1);
      }
   }

   /* TODO: It might be useful to store the alignment in the image so it can be
    * checked (via an assert?) when setting
    * RGX_CR_TPU_TAG_CEM_4K_FACE_PACKING_EN, assuming this is where the
    * requirement comes from.
    */
   if (image->vk.array_layers > 1)
      plane->layer_size = align64(plane->layer_size, image->alignment);

   plane->size = plane->layer_size * image->vk.array_layers;
}

static void pvr_image_setup_mip_levels(struct pvr_image *image)
{
   VkDeviceSize offset = 0;
   for (uint8_t plane = 0; plane < image->plane_count; plane++) {
      pvr_image_plane_setup_mip_levels(image, plane);

      offset = align(offset, image->alignment);
      image->planes[plane].offset = offset;
      image->planes[plane].addr_offset = offset;
      offset += image->planes[plane].size;
   }

   image->total_size = offset;

   /*
    * apple-g4p (9.69): the A8 loads and stores colour targets in whole 32 x 32 tiles, so a level whose height (or
    * width) is not a multiple of 32 is read / written up to 31 rows (and columns) past its end. In a layer or level
    * that lands in the image's own memory, but past the last one it reached the next page: an MMU fault and a hung
    * GPU in long runs (GLES3.1 copy_image ..._to_texture3d, "render did not finish (2)"; alone the next page was
    * mapped). The memory runs on for 32 rows of the widest level and 32 pixels. brkosebay's A8 driver pads
    * single-level 2D images the same way (pvr_g5p_image_a8_tile_pad_image(), MIT; Apple sizes an 800x600 texture to
    * 608 rows). Imported memory keeps its size (the exporter sized it). 2027-01-02: so does an image created with
    * VK_IMAGE_CREATE_ALIAS_BIT, which is bound over a plane of the size of its data (ycbcr.plane_view.memory_alias:
    * the pad ran past the multi-planar image's memory, VK_ERROR_MEMORY_MAP_FAILED).
    */
   if (pvr_apple_f16_outputs && image->memlayout == PVR_MEMLAYOUT_LINEAR && image->plane_count == 1 &&
       !(image->vk.create_flags & VK_IMAGE_CREATE_ALIAS_BIT) &&
       vk_format_is_color(image->vk.format) && !vk_format_is_compressed(image->vk.format) &&
       !image->vk.external_handle_types && image->vk.tiling != VK_IMAGE_TILING_DRM_FORMAT_MODIFIER_EXT) {
      const struct pvr_mip_level *ml = &image->planes[0].mip_levels[0];
      const uint32_t cpp = vk_format_get_blocksize(image->vk.format);
      image->total_size += (uint64_t)ml->pitch * 32 + (uint64_t)cpp * 32;
   }
}

static unsigned get_pbe_stride_align(const struct pvr_device_info *dev_info);

static VkResult pvr_pick_modifier(const VkImageCreateInfo *pCreateInfo,
                                  unsigned pbe_stride_align,
                                  uint64_t *modifier)
{
   const VkImageDrmFormatModifierListCreateInfoEXT *mod_list =
         vk_find_struct_const(pCreateInfo->pNext,
                              IMAGE_DRM_FORMAT_MODIFIER_LIST_CREATE_INFO_EXT);

   const VkImageDrmFormatModifierExplicitCreateInfoEXT *explicit_mod =
      vk_find_struct_const(
         pCreateInfo->pNext,
         IMAGE_DRM_FORMAT_MODIFIER_EXPLICIT_CREATE_INFO_EXT);

   /* Only support LINEAR now */
   *modifier = DRM_FORMAT_MOD_INVALID;

   if (mod_list)
      for (unsigned i = 0; i < mod_list->drmFormatModifierCount; i++)
         if (mod_list->pDrmFormatModifiers[i] == DRM_FORMAT_MOD_LINEAR)
            *modifier = DRM_FORMAT_MOD_LINEAR;

   if (explicit_mod) {
      const uint32_t bpp = vk_format_get_blocksize(pCreateInfo->format);
      assert(explicit_mod->drmFormatModifier == DRM_FORMAT_MOD_LINEAR &&
             explicit_mod->drmFormatModifierPlaneCount == 1);
      *modifier = explicit_mod->drmFormatModifier;

      if (explicit_mod->pPlaneLayouts[0].offset != 0)
         return VK_ERROR_INVALID_DRM_FORMAT_MODIFIER_PLANE_LAYOUT_EXT;

      if (explicit_mod->pPlaneLayouts[0].rowPitch %
          (bpp * pbe_stride_align) != 0) {
         return VK_ERROR_INVALID_DRM_FORMAT_MODIFIER_PLANE_LAYOUT_EXT;
      }

      if (explicit_mod->pPlaneLayouts[0].rowPitch <
          pCreateInfo->extent.width * bpp) {
         return VK_ERROR_INVALID_DRM_FORMAT_MODIFIER_PLANE_LAYOUT_EXT;
      }
   }

   return VK_SUCCESS;
}

VkResult pvr_CreateImage(VkDevice _device,
                         const VkImageCreateInfo *pCreateInfo,
                         const VkAllocationCallbacks *pAllocator,
                         VkImage *pImage)
{
   VK_FROM_HANDLE(pvr_device, device, _device);
   struct pvr_image *image;

   if (wsi_common_is_swapchain_image(pCreateInfo)) {
      return wsi_common_create_swapchain_image(&device->pdevice->wsi_device,
                                               pCreateInfo,
                                               pImage);
   }

   image =
      vk_image_create(&device->vk, pCreateInfo, pAllocator, sizeof(*image));
   if (!image)
      return vk_error(device, VK_ERROR_OUT_OF_HOST_MEMORY);

   pvr_image_init(device, pCreateInfo, image);

   *pImage = pvr_image_to_handle(image);

   return VK_SUCCESS;
}

void pvr_DestroyImage(VkDevice _device,
                      VkImage _image,
                      const VkAllocationCallbacks *pAllocator)
{
   VK_FROM_HANDLE(pvr_device, device, _device);
   VK_FROM_HANDLE(pvr_image, image, _image);

   if (!image)
      return;

   pvr_image_fini(device, image);
   vk_image_destroy(&device->vk, pAllocator, &image->vk);
}

void pvr_image_init(struct pvr_device *device,
                    const VkImageCreateInfo *pCreateInfo,
                    struct pvr_image *image)
{
   unsigned pbe_stride_align = get_pbe_stride_align(&device->pdevice->dev_info);

   /*
    * Apple A8 (apple-g4p): its PBE takes any pixel pitch, but linear images may go to the display (adp-t7000 wants
    * 64-byte pitches): 16 pixels
    */
   if (device->ws->features.apple_usc)
      pbe_stride_align = MAX2(pbe_stride_align, 16);

   image->plane_count = vk_format_get_plane_count(image->vk.format);
   image->disjoint = (pCreateInfo->flags & VK_IMAGE_CREATE_DISJOINT_BIT) && image->plane_count > 1;
   image->alignment = device->pdevice->ws->page_size;

   if (pCreateInfo->tiling == VK_IMAGE_TILING_DRM_FORMAT_MODIFIER_EXT) {
      VkResult res = pvr_pick_modifier(pCreateInfo,
                                       pbe_stride_align,
                                       &image->vk.drm_format_mod);
      if (res != VK_SUCCESS)
         assert(res == VK_SUCCESS);

      assert(image->vk.drm_format_mod == DRM_FORMAT_MOD_LINEAR);
   }

   pvr_image_init_memlayout(image);
   /*
    * Apple A8: images are linear (re/GPU-BRINGUP.md 9.32: the TPU samples linear images with the PBE's linear words;
    * the twiddle order of Mesa's TWIDDLED layout is not checked against the A8's yet), so uploads are row copies
    */
   /*
    * 2026-11-28 (default; the
    * A8's PBE / ISP store twiddled (GLES3 quick sample +4, render-to-texture and depth sets unchanged), and cube views
    * need it (the native cube state, pvr_arch_tex_state.c). Storage images stay linear.
    */
   /* colour and depth / stencil targets are twiddled too (the end of tile and ZLSCTL have twiddled forms) */
   const VkImageUsageFlags twiddle_refuse = VK_IMAGE_USAGE_STORAGE_BIT;
   /* 2026-11-28: depth / stencil images twiddled too (Mesa's ZLSCTL twiddled load / store) */
   const bool apple_twiddle = ((image->memlayout == PVR_MEMLAYOUT_TWIDDLED && image->vk.image_type == VK_IMAGE_TYPE_2D) ||
                               (image->memlayout == PVR_MEMLAYOUT_3DTWIDDLED)) &&
                              image->vk.samples == 1 &&
                              !(image->vk.usage & twiddle_refuse) &&
                              /* 2027-01-02: aliases of a (linear) multi-planar image's plane stay linear */
                              !(pCreateInfo->flags & VK_IMAGE_CREATE_ALIAS_BIT);
   if (device->ws->features.apple_usc && !vk_format_is_compressed(image->vk.format) && !apple_twiddle)
      image->memlayout = PVR_MEMLAYOUT_LINEAR;
   if (apple_twiddle && g4p_opt(WSIDBG))
      mesa_loge("g4p: twiddled image %ux%u format %d", image->vk.extent.width, image->vk.extent.height, image->vk.format);
   pvr_image_init_physical_extent(image, pCreateInfo, pbe_stride_align);
   /*
    * Apple A8 (9.66): the ISP's depth / stencil load and store cover whole 32x32 tiles (ZLSCTL's extent is in tiles),
    * so a linear depth image needs rows and columns up to the tile boundary; otherwise the store runs past its
    * allocation (glmark2 terrain's 750x1334 depth buffer wrote into the next image: coloured bands)
    */
   if (device->ws->features.apple_usc && vk_format_is_depth_or_stencil(image->vk.format) &&
       image->memlayout == PVR_MEMLAYOUT_LINEAR) {
      for (uint8_t i = 0; i < image->plane_count; i++) {
         image->planes[i].physical_extent.width = align(image->planes[i].physical_extent.width, 32);
         image->planes[i].physical_extent.height = align(image->planes[i].physical_extent.height, 32);
      }
   }
   pvr_image_setup_mip_levels(image);
}

void pvr_image_fini(struct pvr_device *device, struct pvr_image *image)
{
   if (image->disjoint) {
      for (unsigned p = 0; p < image->plane_count; p++) {
         if (image->plane_vma[p])
            pvr_unbind_memory(device, image->plane_vma[p]);
         image->plane_vma[p] = NULL;
      }
      image->vma = NULL;
      return;
   }
   if (image->vma)
      pvr_unbind_memory(device, image->vma);
   image->vma = NULL;
}

/*
 * apple-g4p (2027-01-02): a disjoint image's plane (VkBindImagePlaneMemoryInfo): a mapping of its own; the planes'
 * addr_offset then reach each one's memory from plane 0's address (the image's dev_addr)
 */
static VkResult pvr_bind_image_plane(struct pvr_device *device,
                                     struct pvr_image *image,
                                     struct pvr_device_memory *mem,
                                     VkDeviceSize offset,
                                     VkImageAspectFlags aspect)
{
   const struct pvr_image_plane *plane = pvr_plane_from_aspect_const(image, aspect);
   const unsigned p = plane - image->planes;
   if (image->plane_vma[p]) {
      pvr_unbind_memory(device, image->plane_vma[p]);
      image->plane_vma[p] = NULL;
   }
   VkResult result = pvr_bind_memory(device, mem, offset, align64(plane->size, image->alignment), image->alignment,
                                     &image->plane_vma[p], &image->plane_addr[p]);
   if (result != VK_SUCCESS)
      return result;
   if (p == 0) {
      image->vma = image->plane_vma[0];
      image->dev_addr = image->plane_addr[0];
   }
   for (unsigned q = 0; q < image->plane_count; q++) {
      if (image->plane_vma[q] && image->plane_vma[0])
         image->planes[q].addr_offset = image->plane_addr[q].addr - image->dev_addr.addr;
   }
   return VK_SUCCESS;
}

/* clang-format off */
/* Consider a 4 page buffer object.
 *   _________________________________________
 *  |         |          |         |          |
 *  |_________|__________|_________|__________|
 *                  |
 *                  \__ offset (0.5 page size)
 *
 *                  |___size(2 pages)____|
 *
 *            |__VMA size required (3 pages)__|
 *
 *                  |
 *                  \__ returned dev_addr = vma + offset % page_size
 *
 *   VMA size = align(size + offset % page_size, page_size);
 *
 *   Note: the above handling is currently divided between generic
 *   driver code and winsys layer. Given are the details of how this is
 *   being handled.
 *   * As winsys vma allocation interface does not have offset information,
 *     it can not calculate the extra size needed to adjust for the unaligned
 *     offset. So generic code is responsible for allocating a VMA that has
 *     extra space to deal with the above scenario.
 *   * Remaining work of mapping the vma to bo is done by vma_map interface,
 *     as it contains offset information, we don't need to do any adjustments
 *     in the generic code for this part.
 *
 *  TODO: Look into merging heap_alloc and vma_map into single interface.
 */
/* clang-format on */

VkResult pvr_BindImageMemory2(VkDevice _device,
                              uint32_t bindInfoCount,
                              const VkBindImageMemoryInfo *pBindInfos)
{
   VK_FROM_HANDLE(pvr_device, device, _device);
   VkResult first_error = VK_SUCCESS;
   uint32_t i;

   for (i = 0; i < bindInfoCount; i++) {
      VK_FROM_HANDLE(pvr_device_memory, mem, pBindInfos[i].memory);
      VK_FROM_HANDLE(pvr_image, image, pBindInfos[i].image);
      VkDeviceSize offset = pBindInfos[i].memoryOffset;
      VkResult result;

#if defined(PVR_USE_WSI_PLATFORM)
      const VkBindImageMemorySwapchainInfoKHR *swapchain_info =
         vk_find_struct_const(pBindInfos[i].pNext,
                              BIND_IMAGE_MEMORY_SWAPCHAIN_INFO_KHR);

      if (swapchain_info && swapchain_info->swapchain != VK_NULL_HANDLE) {
         VkDeviceMemory _swapchain_memory =
            wsi_common_get_memory(swapchain_info->swapchain,
                                  swapchain_info->imageIndex);
         VK_FROM_HANDLE(pvr_device_memory, swapchain_memory, _swapchain_memory);

         mem = swapchain_memory;
         offset = 0;
      }
#endif

      const VkBindImagePlaneMemoryInfo *plane_info =
         vk_find_struct_const(pBindInfos[i].pNext, BIND_IMAGE_PLANE_MEMORY_INFO);
      if (image->disjoint && plane_info)
         result = pvr_bind_image_plane(device, image, mem, offset, plane_info->planeAspect);
      else
         result = pvr_bind_memory(device,
                                  mem,
                                  offset,
                                  image->total_size,
                                  image->alignment,
                                  &image->vma,
                                  &image->dev_addr);
      /* VK_KHR_maintenance6: each bind's own result; the others stay bound */
      const VkBindMemoryStatus *status = vk_find_struct_const(pBindInfos[i].pNext, BIND_MEMORY_STATUS);
      if (status) {
         *status->pResult = result;
         if (result != VK_SUCCESS && first_error == VK_SUCCESS)
            first_error = result;
         continue;
      }
      if (result != VK_SUCCESS) {
         while (i--) {
            VK_FROM_HANDLE(pvr_image, image, pBindInfos[i].image);

            pvr_image_fini(device, image);
         }

         return result;
      }
   }

   return first_error;
}

void pvr_get_image_subresource_layout(const struct pvr_image *image,
                                      const VkImageSubresource *subresource,
                                      VkSubresourceLayout *layout)
{
   const struct pvr_image_plane *plane =
      pvr_plane_from_aspect_const(image, subresource->aspectMask);
   const struct pvr_mip_level *mip_level =
      &plane->mip_levels[subresource->mipLevel];

   /* the address offset: the transfers add it to dev_addr (pvr_GetImageSubresourceLayout2 gives the API's) */
   layout->offset = plane->addr_offset +
                    pvr_image_layer_offset(plane, subresource->mipLevel, subresource->arrayLayer);
   layout->rowPitch = mip_level->pitch;
   layout->depthPitch = mip_level->pitch * mip_level->height_pitch;
   layout->arrayPitch = plane->layer_size;
   layout->size = mip_level->size;
}

void pvr_GetImageSubresourceLayout2(VkDevice device,
                                    VkImage _image,
                                    const VkImageSubresource2 *pSubresource,
                                    VkSubresourceLayout2 *pLayout)
{
   VK_FROM_HANDLE(pvr_image, image, _image);

   pvr_get_image_subresource_layout(image,
                                    &pSubresource->imageSubresource,
                                    &pLayout->subresourceLayout);
   /* a disjoint image's plane from its own memory's start, the others' from the image's */
   const struct pvr_image_plane *plane =
      pvr_plane_from_aspect_const(image, pSubresource->imageSubresource.aspectMask);
   pLayout->subresourceLayout.offset += (image->disjoint ? 0 : plane->offset) - plane->addr_offset;

   /* apple-g4p (2026-12-20): VK_HOST_IMAGE_COPY_MEMCPY copies a subresource as stored */
   VkSubresourceHostMemcpySize *memcpy_size = vk_find_struct(pLayout, SUBRESOURCE_HOST_MEMCPY_SIZE);
   if (memcpy_size)
      memcpy_size->size = pLayout->subresourceLayout.size;
}

void pvr_GetDeviceImageSubresourceLayout(
   VkDevice _device,
   const VkDeviceImageSubresourceInfo *pInfo,
   VkSubresourceLayout2 *pLayout)
{
   VK_FROM_HANDLE(pvr_device, device, _device);
   struct pvr_image image = { 0 };

   vk_image_init(&device->vk, &image.vk, pInfo->pCreateInfo);
   pvr_image_init(device, pInfo->pCreateInfo, &image);

   pvr_GetImageSubresourceLayout2(_device,
                                  pvr_image_to_handle(&image),
                                  pInfo->pSubresource,
                                  pLayout);

   pvr_image_fini(device, &image);
   vk_image_finish(&image.vk);
}

/* Leave this at the very end, to avoid leakage of HW-defs here */
#define PVR_BUILD_ARCH_ROGUE
#include "pvr_csb.h"
#include "common/pvr_apple_options.h"

static unsigned get_pbe_stride_align(const struct pvr_device_info *dev_info)
{
   return PVR_HAS_FEATURE(dev_info, pbe_stride_align_1pixel)
             ? 1
             : ROGUE_PBESTATE_REG_WORD0_LINESTRIDE_UNIT_SIZE;
}
