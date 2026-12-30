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

/**
 * Constants for VkPhysicalDeviceLimits.
 */

#ifndef PVR_LIMITS_H
#define PVR_LIMITS_H

#include "hwdef/rogue_hw_defs.h"
#include "pvr_device_info.h"
#include "util/u_math.h"

#define PVR_MAX_COLOR_ATTACHMENTS PVR_NUM_PBE_EMIT_REGS
#define PVR_MAX_QUEUES 2U
#define PVR_MAX_VIEWPORTS 16U /* apple-g4p (2026-12-05): the PPP takes 16 (view_port_count); advertised with G4P_MULTIVP */
#define PVR_MAX_NEG_OFFSCREEN_OFFSET 4096U
#define PVR_MAX_MULTIVIEW 6U

#define PVR_MAX_PUSH_CONSTANTS_SIZE 128U
/* apple-g4p (9.69): gl_NumWorkGroups as three dwords after the API's push constants (filled at dispatch) */
#define PVR_APPLE_NUM_WGS_OFFSET PVR_MAX_PUSH_CONSTANTS_SIZE
/* apple-g4p: vkCmdDispatchBase's first group, three dwords (pipelines created with DISPATCH_BASE read them) */
#define PVR_APPLE_BASE_WG_OFFSET (PVR_APPLE_NUM_WGS_OFFSET + 12)
/* apple-g4p (2026-12-01): the largest compute spill buffer a dispatch gets (the user range is 448 MiB) */
#define PVR_APPLE_SPILL_MAX_BYTES (64u << 20)
/*
 * apple-g4p: the transform feedback block of a capturing vertex shader (pco_nir.c apple_lower_xfb_sysvals): four
 * 64-bit record base addresses, then the draw's vertex count
 */
#define PVR_APPLE_XFB_OFFSET (PVR_APPLE_BASE_WG_OFFSET + 12)
#define PVR_APPLE_XFB_SIZE 48 /* 4 record bases, vertex count, vertex index limit, strip mode, first vertex (dwords) */
/*
 * apple-g4p (2026-12-02): the per-draw block of geometry shader emulation (vulkan/poly/pvr_poly.h PVR_POLY_PC_*) after
 * the transform feedback block: 64 bytes of system values, then a 64-bit address per vertex buffer binding, then
 * the layer the render draws (M4, 8 bytes), then a 32-bit stride per vertex buffer binding
 */
#define PVR_APPLE_POLY_PC_OFFSET (PVR_APPLE_XFB_OFFSET + PVR_APPLE_XFB_SIZE)
#define PVR_APPLE_POLY_PC_SIZE (64 + 8 * PVR_MAX_VERTEX_INPUT_BINDINGS + 8 + 4 * PVR_MAX_VERTEX_INPUT_BINDINGS)

#define PVR_LINE_WIDTH_MIN (1.0f / 16.0f)
#define PVR_LINE_WIDTH_MAX 16.0f
#define PVR_LINE_WIDTH_GRANULARITY (1.0f / 16.0f)

#define PVR_POINT_SIZE_RANGE_MIN 1.0f
#define PVR_POINT_SIZE_RANGE_MAX 511.0f
#define PVR_POINT_SIZE_GRANULARITY 0.0625f

#define PVR_TEX_FORMAT_COUNT \
   (ROGUE_TEXSTATE_IMAGE_WORD0_TEXFORMAT_MAX_SIZE + 1U)

#define PVR_MAX_ARRAY_LAYERS (ROGUE_TEXSTATE_IMAGE_WORD1_DEPTH_MAX_SIZE + 1U)

#define PVR_MAX_DESCRIPTOR_SETS 8U /* apple-g4p (2026-12-30): 8, the PDS program's set list */
#define PVR_MAX_DESCRIPTOR_SET_UNIFORM_DYNAMIC_BUFFERS 8U
#define PVR_MAX_DESCRIPTOR_SET_STORAGE_DYNAMIC_BUFFERS 8U

#define PVR_MAX_DESCRIPTORS_PER_SET 1024U

#define PVR_MAX_PUSH_DESCRIPTORS 32U

/* size in bytes of the largest descriptor */
/* 6 uint64_t + 8 uint32_t  = 6 * 8 + 8 * 4 = 80 bytes */
/* increase this a bit to give some head room */
#define PVR_MAX_DESCRIPTOR_SIZE 96U

#define PVR_MAX_FRAMEBUFFER_LAYERS PVR_MAX_ARRAY_LAYERS

/* The limit is somewhat arbitrary, it just translates into more pds code
 * and larger arrays, 32 appears to be the popular (and highest choice) across
 * other implementations.
 */
#define PVR_MAX_VERTEX_INPUT_BINDINGS 16U

#define PVR_XFB_MAX_STREAMS 1U
#define PVR_XFB_MAX_BUFFERS 4U
#define PVR_XFB_PTEMP_ENTRIES_PER_VARYING 3U
/* Number of 64-bit persistent temps declared by the XFB PDS programs. */
#define PVR_XFB_MAX_PTEMPS_SETS \
   (PVR_XFB_MAX_BUFFERS * PVR_XFB_PTEMP_ENTRIES_PER_VARYING)
#define PVR_XFB_MAX_TOTAL_VARYINGS 128U
#define PVR_XFB_MAX_DATA_SIZE 512U
#define PVR_XFB_MAX_DATA_STRIDE 2048U

#define PVR_TEXEL_BUFFER_OFFSET_ALIGNMENT 16U
#define PVR_UNIFORM_BUFFER_OFFSET_ALIGNMENT 4U
#define PVR_STORAGE_BUFFER_OFFSET_ALIGNMENT 4U

#define PVR_MAX_USER_PLANES 8U

/* We need one RenderTarget per supported MSAA mode as each render target
 * contains state that is dependent on the sample count of the render that is
 * rendering to it.
 *
 * As we do not know the sample count until we know the renderpass framebuffer
 * combination being used, we create one per supported sample mode.
 */
#define PVR_RENDER_TARGETS_PER_FRAMEBUFFER(dev_info)                         \
   ({                                                                        \
      uint32_t __ret = PVR_GET_FEATURE_VALUE(dev_info, max_multisample, 4U); \
      util_logbase2(__ret) + 1;                                              \
   })

#endif
