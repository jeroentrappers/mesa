/* SPDX-License-Identifier: MIT */
/*
 * apple-g4p (2026-12-03): A8 transfers as GPU work through the common runtime's vk_meta (rogue/pvr_g4p_meta.c).
 * Opt-in: G4P_GPUXFER=1 (G4P_GPUXFER_LOG=1 logs every decision, GPU or CPU and why).
 */
#ifndef PVR_G4P_META_H
#define PVR_G4P_META_H

#include <stdbool.h>
#include "util/macros.h"
#include <vulkan/vulkan_core.h>

struct pvr_buffer;
struct pvr_cmd_buffer;
struct pvr_device;
struct pvr_image;

/* draws / dispatches of refused (stand-in) pipelines skipped on this thread (pvr_arch_cmd_buffer.c, pvr_device.c) */
extern __thread unsigned pvr_g4p_stub_skips;

/*
 * Work the driver was asked for and leaves out (a draw, a dispatch, a copy, a descriptor): every such place calls this.
 * Counted for the process; the first PVR_G4P_NOT_DONE_LOGGED are logged (all with G4P_WSIDBG) and the total when a
 * device is destroyed; G4P_NOTDONELOG=FILE gets a line for each (tools count them after a test list). Whether the application also gets an error is the caller's decision: Zink loses the whole batch
 * with a command buffer that failed.
 */
#define PVR_G4P_NOT_DONE_LOGGED 16
void pvr_g4p_not_done(const char *fmt, ...) PRINTFLIKE(1, 2);
void pvr_g4p_not_done_total(void);

/* G4P_GPUXFER=1 (read once, pvr_device.c); also widens the transfer stages of barriers (pvr_pipeline.h) */
bool pvr_g4p_gpuxfer(void);

VkResult pvr_g4p_meta_init(struct pvr_device *device);
void pvr_g4p_meta_finish(struct pvr_device *device);

/* each: true when the region was recorded as GPU work here (errors go to the command buffer), false: CPU path */
bool pvr_g4p_meta_blit(struct pvr_cmd_buffer *cmd_buffer, const VkBlitImageInfo2 *info, const VkImageBlit2 *region);
bool pvr_g4p_meta_copy_image(struct pvr_cmd_buffer *cmd_buffer, const VkCopyImageInfo2 *info,
                             const VkImageCopy2 *region);
bool pvr_g4p_meta_copy_buffer_to_image(struct pvr_cmd_buffer *cmd_buffer, const VkCopyBufferToImageInfo2 *info,
                                       const VkBufferImageCopy2 *region);
bool pvr_g4p_meta_copy_image_to_buffer(struct pvr_cmd_buffer *cmd_buffer, const VkCopyImageToBufferInfo2 *info,
                                       const VkBufferImageCopy2 *region);
bool pvr_g4p_meta_clear_color(struct pvr_cmd_buffer *cmd_buffer, struct pvr_image *image, VkImageLayout layout,
                              const VkClearColorValue *color, const VkImageSubresourceRange *range);

#endif
