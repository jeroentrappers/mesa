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

#ifndef PVR_SAMPLER_H
#define PVR_SAMPLER_H

#include <stdint.h>

#include "vk_sampler.h"

#include "pvr_common.h"
#include "util/format/u_format.h"
#include "util/u_math.h"
#include "vk_format.h"

struct pvr_sampler {
   struct vk_sampler vk;
   struct pvr_sampler_descriptor descriptor;
   uint32_t border_color_table_index;
};

VK_DEFINE_NONDISP_HANDLE_CASTS(pvr_sampler,
                               vk.base,
                               VkSampler,
                               VK_OBJECT_TYPE_SAMPLER)

/*
 * apple-g4p: the components of a border colour that the format has (Vulkan "Border Texel Components After
 * Replacement"): a missing colour component is 0, a missing alpha 1; depth and stencil keep the first one. Before the
 * view's swizzle.
 */
static inline void
pvr_apple_border_components(uint32_t lanes[4], VkFormat format, bool is_int)
{
   const struct util_format_description *desc = util_format_description(vk_format_to_pipe_format(format));
   const bool zs = vk_format_is_depth_or_stencil(format);
   for (unsigned c = 0; c < 4; c++) {
      if (zs ? c == 0 : desc->swizzle[c] <= PIPE_SWIZZLE_W)
         continue;
      lanes[c] = c < 3 ? 0u : is_int ? 1u : fui(1.0f);
   }
}

#endif /* PVR_SAMPLER_H */
