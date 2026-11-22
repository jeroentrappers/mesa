/*
 * Copyright © 2026 Jeroen Trappers
 * SPDX-License-Identifier: MIT
 */

#ifndef PVR_G4P_PUBLIC_H
#define PVR_G4P_PUBLIC_H

#include <stdint.h>
#include <vulkan/vulkan.h>

#include "pvr_winsys.h"

/* Apple A8 GPU (PowerVR 6XT class, "G4P") behind the apple-g4p DRM driver. */
#define PVR_G4P_DRIVER_NAME "apple-g4p"

VkResult pvr_g4p_winsys_create(int render_fd,
                               int display_fd,
                               const VkAllocationCallbacks *alloc,
                               struct pvr_winsys **const ws_out);

#endif /* PVR_G4P_PUBLIC_H */
