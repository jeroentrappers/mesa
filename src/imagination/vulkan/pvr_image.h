/*
 * Copyright © 2022 Imagination Technologies Ltd.
 *
 * based in part on anv driver which is:
 * Copyright © 2015 Intel Corporation
 *
 * based in part on radv driver which is:
 * Copyright © 2016 Red Hat.
 * Copyright © 2016 Bas Nieuwenhuizen
 *
 * SPDX-License-Identifier: MIT
 */

#ifndef PVR_IMAGE_H
#define PVR_IMAGE_H

#include <stdint.h>

#include "vk_image.h"

#include "pvr_common.h"
#include "pvr_types.h"
#include "common/pvr_apple_options.h"

#define PVR_MAX_PLANE_COUNT 3

struct pvr_device;

struct pvr_mip_level {
   /* Offset of the mip level in bytes */
   uint32_t offset;

   /* Aligned mip level size in bytes */
   uint32_t size;

   /* Aligned row length in bytes */
   uint32_t pitch;

   /* Aligned height in bytes */
   uint32_t height_pitch;
};

struct pvr_image_plane {
   /* Derived and other state */
   VkExtent3D physical_extent;

   VkDeviceSize layer_size;
   VkDeviceSize size;
   VkDeviceSize offset;

   /*
    * apple-g4p (9.69): level-major layout (A8 linear colour arrays): each level holds all layers, mip_levels[].offset
    * is the level's start in the plane and a layer is mip_levels[].size further (pvr_image_layer_offset())
    */
   bool level_major;

   struct pvr_mip_level mip_levels[14];
};

/* a layer of a level, from the plane's start (both layouts) */
static inline uint64_t pvr_image_layer_offset(const struct pvr_image_plane *plane, uint32_t level, uint32_t layer)
{
   return plane->mip_levels[level].offset +
          (uint64_t)layer * (plane->level_major ? plane->mip_levels[level].size : plane->layer_size);
}

/* the distance between two layers of a level */
static inline uint64_t pvr_image_layer_stride(const struct pvr_image_plane *plane, uint32_t level)
{
   return plane->level_major ? plane->mip_levels[level].size : plane->layer_size;
}

struct pvr_image {
   struct vk_image vk;

   /* vma this image is bound to */
   struct pvr_winsys_vma *vma;

   /* Device address the image is mapped to in device virtual address space */
   pvr_dev_addr_t dev_addr;

   enum pvr_memlayout memlayout;
   /* apple-g4p (common/pvr_apple_wide.h): an R8 / R16 storage image with each texel in a 32-bit slot */
   bool apple_wide;

   VkDeviceSize alignment;
   VkDeviceSize total_size;

   uint8_t plane_count;
   struct pvr_image_plane planes[PVR_MAX_PLANE_COUNT];
};

/*
 * apple-g4p (9.69): a subresource's start from the plane's start and the distance to the next one, for every image
 * type: array layers (both layouts, pvr_image_layer_offset()) and the z slices of a 3D image's level (pitch x
 * height_pitch apart, re/A8-GPU-MODEL.md section 1). `index` is the layer, or the slice of a 3D image.
 */
static inline uint64_t pvr_image_subresource_stride(const struct pvr_image *image,
                                                    const struct pvr_image_plane *plane,
                                                    uint32_t level)
{
   if (image->vk.image_type == VK_IMAGE_TYPE_3D)
      return (uint64_t)plane->mip_levels[level].pitch * plane->mip_levels[level].height_pitch;
   return pvr_image_layer_stride(plane, level);
}

static inline uint64_t pvr_image_subresource_offset(const struct pvr_image *image,
                                                    const struct pvr_image_plane *plane,
                                                    uint32_t level,
                                                    uint32_t index)
{
   if (image->vk.image_type == VK_IMAGE_TYPE_3D)
      return plane->mip_levels[level].offset + (uint64_t)index * pvr_image_subresource_stride(image, plane, level);
   return pvr_image_layer_offset(plane, level, index);
}

/* Gets the first plane and asserts we only have one plane. For use in areas
 * where we never want to deal with multiplanar images.
 */
static inline struct pvr_image_plane *pvr_single_plane(struct pvr_image *image)
{
   assert(image->plane_count == 1);
   return &image->planes[0];
}

static inline const struct pvr_image_plane *
pvr_single_plane_const(const struct pvr_image *image)
{
   assert(image->plane_count == 1);
   return &image->planes[0];
}

/*
 * apple-g4p (2026-12-06): the plane a view addresses: a single-plane view of a multi-planar image names its plane in
 * vk.aspects (PLANE_N); a full YCbCr view (several plane bits or COLOR) falls back to plane 0. Single-plane images as
 * pvr_single_plane_const.
 */
static inline const struct pvr_image_plane *
pvr_view_plane_const(const struct pvr_image *image, VkImageAspectFlags view_aspects)
{
   const VkImageAspectFlags planes =
      view_aspects & (VK_IMAGE_ASPECT_PLANE_0_BIT | VK_IMAGE_ASPECT_PLANE_1_BIT | VK_IMAGE_ASPECT_PLANE_2_BIT);

   if (image->plane_count == 1)
      return &image->planes[0];
   if (planes == VK_IMAGE_ASPECT_PLANE_1_BIT)
      return &image->planes[1];
   if (planes == VK_IMAGE_ASPECT_PLANE_2_BIT)
      return &image->planes[2];
   return &image->planes[0];
}

static inline struct pvr_image_plane *
pvr_plane_from_aspect(struct pvr_image *image, VkImageAspectFlags aspect)
{
   switch (aspect) {
   case VK_IMAGE_ASPECT_COLOR_BIT:
   case VK_IMAGE_ASPECT_DEPTH_BIT:
   case VK_IMAGE_ASPECT_STENCIL_BIT:
   case VK_IMAGE_ASPECT_DEPTH_BIT | VK_IMAGE_ASPECT_STENCIL_BIT:
      return pvr_single_plane(image);
   case VK_IMAGE_ASPECT_PLANE_0_BIT:
   case VK_IMAGE_ASPECT_MEMORY_PLANE_0_BIT_EXT:
      return &image->planes[0];
   case VK_IMAGE_ASPECT_PLANE_1_BIT:
   case VK_IMAGE_ASPECT_MEMORY_PLANE_1_BIT_EXT:
      return &image->planes[1];
   case VK_IMAGE_ASPECT_PLANE_2_BIT:
   case VK_IMAGE_ASPECT_MEMORY_PLANE_2_BIT_EXT:
      return &image->planes[2];
   default:
      UNREACHABLE("invalid image aspect");
   }
}

static inline const struct pvr_image_plane *
pvr_plane_from_aspect_const(const struct pvr_image *image,
                            VkImageAspectFlags aspect)
{
   switch (aspect) {
   case VK_IMAGE_ASPECT_COLOR_BIT:
   case VK_IMAGE_ASPECT_DEPTH_BIT:
   case VK_IMAGE_ASPECT_STENCIL_BIT:
   case VK_IMAGE_ASPECT_DEPTH_BIT | VK_IMAGE_ASPECT_STENCIL_BIT:
      return pvr_single_plane_const(image);
   case VK_IMAGE_ASPECT_PLANE_0_BIT:
   case VK_IMAGE_ASPECT_MEMORY_PLANE_0_BIT_EXT:
      return &image->planes[0];
   case VK_IMAGE_ASPECT_PLANE_1_BIT:
   case VK_IMAGE_ASPECT_MEMORY_PLANE_1_BIT_EXT:
      return &image->planes[1];
   case VK_IMAGE_ASPECT_PLANE_2_BIT:
   case VK_IMAGE_ASPECT_MEMORY_PLANE_2_BIT_EXT:
      return &image->planes[2];
   default:
      UNREACHABLE("invalid image aspect");
   }
}

struct pvr_image_view {
   struct vk_image_view vk;

   /* Prepacked Texture Image dword 0 and 1. It will be copied to the
    * descriptor info during pvr_UpdateDescriptorSets().
    *
    * We create separate texture states for sampling, storage and input
    * attachment cases.
    */
   struct pvr_image_descriptor image_state[PVR_TEXTURE_STATE_MAX_ENUM];
   /* apple-g4p (2026-12-16): a depth cube view's native CUBE state, for samplers without compare (the sample state is
    * the faces' 2D array, which shadow samples need) */
   struct pvr_image_descriptor apple_cube_native;
   bool apple_has_cube_native;

   /* apple-g4p (2026-12-23): a multi-planar view's planes, each an ordinary 2D texture (planes: 0 for other views) */
   struct pvr_image_descriptor apple_plane_state[3];
   unsigned apple_planes;

   /* Prepacked Sampler Words with YCbCr plane addresses */
   uint64_t sampler_words[ROGUE_NUM_TEXSTATE_SAMPLER_WORDS];
};

VK_DEFINE_NONDISP_HANDLE_CASTS(pvr_image, vk.base, VkImage, VK_OBJECT_TYPE_IMAGE)

VK_DEFINE_NONDISP_HANDLE_CASTS(pvr_image_view,
                               vk.base,
                               VkImageView,
                               VK_OBJECT_TYPE_IMAGE_VIEW)

static inline const struct pvr_image *
vk_to_pvr_image(const struct vk_image *image)
{
   return container_of(image, const struct pvr_image, vk);
}

static inline const struct pvr_image *
pvr_image_view_get_image(const struct pvr_image_view *const iview)
{
   return vk_to_pvr_image(iview->vk.image);
}

void pvr_get_image_subresource_layout(const struct pvr_image *image,
                                      const VkImageSubresource *subresource,
                                      VkSubresourceLayout *layout);

void pvr_image_init(struct pvr_device *device,
                    const VkImageCreateInfo *pCreateInfo,
                    struct pvr_image *image);
void pvr_image_fini(struct pvr_device *device, struct pvr_image *image);

/*
 * 2026-12-16: the A8's render-pass load of a twiddled volume's slice (a 2D view of a 3DTWIDDLED image) samples the
 * whole volume's 3D state at the slice's z (pvr_arch_image.c, pvr_arch_cmd_buffer.c, pvr_usc.c)
 */
static inline bool pvr_apple_load_3d_slice(bool apple_usc, const struct pvr_image *image, VkImageViewType view_type)
{
   return apple_usc && image->vk.image_type == VK_IMAGE_TYPE_3D &&
          image->memlayout == PVR_MEMLAYOUT_3DTWIDDLED && !g4p_opt(NOTW3DSLICE) &&
          (view_type == VK_IMAGE_VIEW_TYPE_2D || view_type == VK_IMAGE_VIEW_TYPE_2D_ARRAY);
}

#endif /* PVR_IMAGE_H */
