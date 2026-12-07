/*
 * Copyright 2026 Jeroen Trappers
 * SPDX-License-Identifier: MIT
 */

/*
 * A no-op drm-shim for the apple-g4p kernel driver (the Apple A8 GPU, include/drm-uapi/apple_g4p_drm.h), so the
 * pvr Vulkan driver (and GL through Zink) runs on a development machine without the GPU: shaders are compiled and
 * encoded for the A8 (pco_apple.c), command streams are built and "submitted", nothing executes. Rendering results
 * are garbage; what this is for is everything up to the GPU, quickly: the shaders the A8 encoder refuses, encoder
 * crashes, the encodings it emits (G4P_CODEDUMP, tools/g4pisa/a8isa.py --compare), command-stream assertions.
 *
 *    LD_PRELOAD=libapple_g4p_noop_drm_shim.so VK_DRIVER_FILES=... deqp-...
 *
 * Buffers are CPU memory (drm-shim); GPU addresses are handed out from the pool / user / code windows as the kernel
 * would; submits complete at once with status 0.
 */

#include <errno.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#include "drm-shim/drm_shim.h"
#include "drm-uapi/apple_g4p_drm.h"
#include "util/macros.h"

static uint64_t next_pool_va = APPLE_G4P_POOL_VA;
static uint64_t next_user_va = APPLE_G4P_USER_VA_START;

static int g4p_ioctl_noop(UNUSED int fd, UNUSED unsigned long request, UNUSED void *arg)
{
   return 0;
}

static int g4p_ioctl_get_param(UNUSED int fd, UNUSED unsigned long request, void *arg)
{
   struct drm_apple_g4p_get_param *p = arg;

   switch (p->param) {
   case DRM_APPLE_G4P_PARAM_POOL_VA:
      p->value = APPLE_G4P_POOL_VA;
      return 0;
   case DRM_APPLE_G4P_PARAM_POOL_SIZE:
      p->value = 64ull << 20;
      return 0;
   case DRM_APPLE_G4P_PARAM_CORE_ID:
   case DRM_APPLE_G4P_PARAM_CORE_REVISION:
      p->value = 0;
      return 0;
   case DRM_APPLE_G4P_PARAM_MEMORY_CONTEXT:
      p->value = 1;
      return 0;
   default:
      return -1;
   }
}

static int g4p_ioctl_bo_create(int fd, UNUSED unsigned long request, void *arg)
{
   struct drm_apple_g4p_bo_create *a = arg;
   /* G4P_SHIM_MAXBO=bytes: larger buffers fail as the phone's kernel does when memory runs short (EINVAL) */
   if (getenv("G4P_SHIM_MAXBO") && a->size > strtoull(getenv("G4P_SHIM_MAXBO"), NULL, 0))
      return -EINVAL;
   struct shim_fd *shim_fd = drm_shim_fd_lookup(fd);
   struct shim_bo *bo = calloc(1, sizeof(*bo));
   const uint64_t size = ALIGN_POT(a->size, 4096);

   /* 2026-12-07: the shim's address space full (Vulkan memory.allocation 494 MB): fail as the kernel would, instead
    * of handing out (and then freeing) a buffer at offset 0, which asserted in util_vma_heap_free */
   if (drm_shim_bo_init(bo, size)) {
      free(bo);
      return -ENOMEM;
   }
   a->handle = drm_shim_bo_get_handle(shim_fd, bo);
   a->mmap_offset = drm_shim_bo_get_mmap_offset(shim_fd, bo);
   if (a->flags & APPLE_G4P_BO_NOMAP) {
      a->gpu_va = 0;
   } else if (a->flags & APPLE_G4P_BO_SEPARATE) {
      a->gpu_va = next_user_va;
      next_user_va += size;
   } else {
      a->gpu_va = next_pool_va;
      next_pool_va += size;
   }
   drm_shim_bo_put(bo);
   return 0;
}

static int g4p_ioctl_submit(UNUSED int fd, UNUSED unsigned long request, void *arg)
{
   struct drm_apple_g4p_submit *s = arg;

   s->status = 0;
   s->elapsed_us = 1;
   s->fault[0] = s->fault[1] = 0;
   return 0;
}

static int g4p_ioctl_submit_render(UNUSED int fd, UNUSED unsigned long request, void *arg)
{
   struct drm_apple_g4p_submit_render *s = arg;

   s->status = 0;
   s->elapsed_us = 1;
   return 0;
}

static ioctl_fn_t driver_ioctls[] = {
   [DRM_APPLE_G4P_GET_PARAM] = g4p_ioctl_get_param,
   [DRM_APPLE_G4P_BO_CREATE] = g4p_ioctl_bo_create,
   [DRM_APPLE_G4P_SUBMIT] = g4p_ioctl_submit,
   [DRM_APPLE_G4P_VM_BIND] = g4p_ioctl_noop,
   [DRM_APPLE_G4P_SUBMIT_RENDER] = g4p_ioctl_submit_render,
};

void drm_shim_driver_init(void)
{
   shim_device.driver_ioctls = driver_ioctls;
   shim_device.driver_ioctl_count = ARRAY_SIZE(driver_ioctls);

   shim_device.version_major = 1;
   shim_device.version_minor = 0;
   shim_device.version_patchlevel = 0;

   drm_shim_platform_device_setup("apple-g4p", "/soc/gpu", "apple,t7000-gpu");
}
