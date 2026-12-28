/*
 * Copyright © 2026 Jeroen Trappers
 * SPDX-License-Identifier: MIT
 *
 * Winsys for the Apple A8 GPU (a PowerVR 6XT derivative, "G4P") behind the apple-g4p DRM driver.
 *
 * The kernel interface differs from powervr-km: buffers are created with APPLE_G4P_BO_CREATE and placed with
 * APPLE_G4P_VM_BIND; a render job is submitted as the two firmware command bodies (TA 0x580 bytes, 3D 0x8c0 bytes)
 * of Apple's firmware with APPLE_G4P_SUBMIT_RENDER, the kernel owning the channels, the parameter buffer and the
 * PM state. The command bodies are blocks of Rogue register values at fixed offsets, so this winsys places the
 * values of Mesa's geometry / fragment register streams (csbgen kmd_stream) there.
 * Layout and field mapping: linux-on-iphone6 re/GPU-BRINGUP.md 9.01-9.16 (TA / 3D words), 9.20.
 *
 * Address space (one per DRM file):
 *   0x3_0000_0000 + 64 MiB  the kernel's pool (code base: PDS / USC addresses are offsets from here)
 *   0x3_0400_0000 .. 0x3_2000_0000  VM_BIND code window: static data, PDS heap, USC heap, transfer heap
 *   0x3_2000_0000 .. 0x3_3c00_0000  user range: general (+ region header) and visibility test heaps
 *
 * Status: buffers, heaps, device info and render submission; compute and transfer are not implemented yet.
 */

#define _GNU_SOURCE 1

#include <errno.h>
#include <inttypes.h>
#include <fcntl.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <unistd.h>
#include <xf86drm.h>

#include "drm-uapi/apple_g4p_drm.h"
#include "drm-uapi/drm.h"
#include "pds/pvr_pds.h"
#include "pvr_device_info.h"
#include "pvr_g4p_public.h"
#include "pvr_types.h"
#include "pvr_winsys.h"
#include "pvr_winsys_helper.h"
#include "util/list.h"
#include "util/rb_tree.h"
#include "util/simple_mtx.h"
#include "util/macros.h"
#include "util/u_math.h"
#include "util/vma.h"
#include "vk_alloc.h"
#include "vk_drm_syncobj.h"
#include "util/u_atomic.h"
#include "vk_log.h"
#include "vk_sync.h"
#include "util/log.h"
#include "util/os_file.h"
#include "util/libsync.h"
#include "util/format/u_format.h"
#include "util/half_float.h"
#include "pvr_formats.h" /* the accumulation formats of Mesa's clear words */
#include "util/format_srgb.h"
#include "util/u_debug_stack.h"
#include "vk_format.h"
#include "common/pvr_apple_mrt.h"
#include "common/pvr_apple_wide.h"
#include "common/pvr_apple_options.h"

#define G4P_CODE_BASE 0x300000000ULL
#define G4P_STATIC_VA APPLE_G4P_CODE_VA_START
#define G4P_STATIC_SIZE 0x10000ULL
#define G4P_PDS_END 0x310000000ULL
#define G4P_USC_END 0x318000000ULL
#define G4P_VIS_SIZE 0x01000000ULL

/* offsets in the static buffer */
#define ST_TA_CODE 0x0400  /* the TA's own PDS programs (9.10) */
#define ST_TA_DATA 0x0480
#define ST_TA_TASK 0x0500
#define ST_TA_USC 0x0580
/* 9.24: Apple-encoded per-tile programs (as the 9.10 replay: task blocks are small PDS programs) */
#define ST_BG_TASK 0x0600 /* background: USC task block */
#define ST_BG_USC 0x0680  /*   shared register 0 -> output 0 (32-bit), emit one register */
#define ST_BG_CODE 0x0700 /*   one DOUTD (with end) from Mesa's background data segment */
#define ST_EOT_TASK 0x0780
#define ST_EOT_TASK_MS 0x0b00 /* the same at sample rate FULL (word 1 0x14): 4x renders (re/MSAA-A8.md) */
#define ST_EOT_USC 0x0800  /* the emit alone (9.08) */
#define ST_EOT_CODE 0x0880 /* three DOUTDs of the PBE state block from T0 */
#define ST_PBK 0x0900      /* target program (3D +0x3bc / +0x674 / +0x688) */
#define ST_HLT 0x0980      /* halt block (3D +0x3d4) */
#define ST_TAU 0x0a00      /* T40's one-instruction USC program */
#define ST_TAU2 0x0a80     /* its two-target form (Apple's mrt2, 9.69) */
#define ST_PBE 0x1000      /* per submission: Apple PBE state block (9.09) */
#define ST_BGD 0x1200      /*   background DMA table: Mesa's, address without flag bits */
#define ST_BGZERO 0x1280   /*   16 zero bytes: the background of renders Mesa gives none (9.69) */
#define ST_BG_USC2 0x1300  /*   background program with the clear colour as immediates (f16 pairs, 9.08) */
#define ST_LOAD_USC 0x1400 /*   Apple's A8 colour load program (render-pass loads, 9.62) */
#define ST_LOADC 0x1480    /*   per submission: its 14 common dwords (texture state, sampler, position matrix) */
/* 9.24: the cover draw (9.11: every tile gets geometry), then a link to Mesa's VDM stream */
#define ST_CV_VS 0x2000   /* vertex program: r0..r3 -> outputs 0..3 */
#define ST_CV_VSC 0x2080  /* vertex PDS code */
#define ST_CV_VSD 0x20c0  /* vertex PDS data */
#define ST_CV_VB 0x2100   /* three vertices */
#define ST_CV_PPP 0x2200  /* PPP chunks, 0x40 apart */
#define ST_CV_STREAM 0x2600
#define ST_T0 0x1100       /*   DMA table of the end of tile */
#define ST_T40 0x1180      /*   DMA table of the target program */

struct g4p_winsys {
   struct pvr_winsys base;
   /* 9.23: GPU VA -> buffer, to read Mesa's PDS data (the pixel-event emit words) on the CPU */
   pthread_mutex_t maps_lock;
   struct rb_tree maps; /* struct g4p_vma by address; every mapping, without a limit (g4p_maps_add) */
   struct pvr_device_info dev_info;
   struct pvr_winsys_heap general_heap, pds_heap, usc_heap, transfer_frag_heap, vis_test_heap;
   uint32_t static_handle;
   void *static_map;
   /* the TA / 3D scratch (9.00), one for every render target: renders are synchronous (9.60: one per framebuffer
    * ran CMA out with Zink's framebuffer cache) */
   pthread_mutex_t scr_lock;
   unsigned scr_refs;
   struct pvr_winsys_bo *scr_bo;
   struct pvr_winsys_vma *scr_vma;
   uint64_t scr_va;
   /*
    * 2026-12-21 (G4P_ASYNCRENDER=1): the kernel's fence of the render in flight is in rsync; the syncs it was
    * handed to (covered: a null job waiting on one of them needs no CPU wait, the kernel runs renders in order).
    * Everything that writes the shared state (static_map, the scratch) or touches GPU memory on the CPU drains
    * first: one render in flight, overlapping only the CPU work between submissions.
    */
   uint32_t rsync;
   int async_render; /* 1 on, 0 off, -1 refused by the kernel */
   pthread_mutex_t rlock;
   bool render_pending;
   bool render_lost; /* an asynchronous render failed: the device is lost */
   uint32_t covered[32];
   unsigned ncovered;
};

struct g4p_bo {
   struct pvr_winsys_bo base;
   uint32_t handle;
   uint64_t mmap_offset;
   int dmabuf_fd;           /* imported buffers: the dma-buf, for export (-1: none) */
   uint32_t display_handle; /* display buffers: the dumb buffer's handle on display_fd, kept open (0: none) */
   int display_fd;
   struct list_head vmas;   /* struct g4p_vma: its mappings (maps_lock) */
   void *apple_map; /* 9.69: the CPU transfer / query path's own mapping (pbo->map is the application's) */
};

struct g4p_vma {
   struct pvr_winsys_vma base;
   struct rb_node node;      /* in g4p_winsys::maps while mapped */
   struct list_head bo_link; /* in g4p_bo::vmas while mapped */
};

struct g4p_free_list {
   struct pvr_winsys_free_list base;
};

/* the TA / 3D scratch buffers (9.00): tile / region data, TA +0x038, +0x050.., 3D +0x068, +0x070 */
/*
 * 2026-12-22: the +0x038 area holds 8 bytes per tile, indexed by the tile's Morton (Z-order) number: x in the even
 * bits, y in the odd ones. A render spans 8 x (morton(tiles x - 1, tiles y - 1) + 1) bytes, which TA +0x454 names
 * (iOS: 0x800 / 0x2000 / 0x8000 at <= 256^2 / 1024^2 / 2048^2, the square spans). A 128 x 8192 render (4 x 256
 * tiles) spans 0x55580 bytes and 8192 x 128 0x2ab00, not the 8 x tiles a row-major layout would take: the TA read
 * up to 0x55580 past +0x038 while +0x454 said 0x8000, so the area past it was never initialised, and past the old
 * 0x20000 area it ran into whatever buffer followed the scratch. With a draw_indirect test's leftovers there, the
 * TE followed their words into the parameter manager's address space (BIF fault in catalogue 9, TE write VA
 * 0x3_8000_0060) and the render hung: GLES3.1 fbo.no_attachments.maximums.height after any draw_indirect case.
 * 8192 x 8192 (256 x 256 tiles) spans 0x80000: the area holds the largest framebuffer.
 */
#define SCR_TB 0x000000
#define SCR_38 0x200000
#define SCR_38_SIZE 0x80000
#define SCR_50 (SCR_38 + SCR_38_SIZE)
#define SCR_68 (SCR_50 + 0x10000)
#define SCR_70 (SCR_68 + 0x10000)
#define SCR_SIZE (SCR_70 + 0x10000)

/* the tile's Morton number: x bits in the even positions, y bits in the odd ones */
static uint32_t g4p_tile_morton(uint32_t x, uint32_t y)
{
   uint32_t r = 0;
   for (unsigned b = 0; b < 16; b++)
      r |= ((x >> b) & 1) << (2 * b) | ((y >> b) & 1) << (2 * b + 1);
   return r;
}

struct g4p_rt_dataset {
   struct pvr_winsys_rt_dataset base;
   uint32_t width, height;
   struct pvr_winsys_bo *scratch;
   struct pvr_winsys_vma *scratch_vma;
   uint64_t scratch_va;
};

struct g4p_ctx {
   union {
      struct pvr_winsys_render_ctx render;
      struct pvr_winsys_compute_ctx compute;
      struct pvr_winsys_transfer_ctx transfer;
   };
};

#define to_g4p_ws(ws) container_of((ws), struct g4p_winsys, base)
#define to_g4p_bo(bo) container_of((bo), struct g4p_bo, base)
#define to_g4p_rt(rt) container_of((rt), struct g4p_rt_dataset, base)

/*
 * The display fd the WSI imports scanout buffers through: the first winsys's (the physical device's). The logical
 * device's winsys opens the display node again; its dumb buffers would not be in the WSI file's PRIME cache, and
 * adp-t7000 has no import of dma-bufs (only that cache resolves its own buffers).
 */
static int g4p_wsi_display_fd = -1;

static VkResult g4p_ioctl(int fd, unsigned long req, void *arg, VkResult err)
{
   int ret;

   do
      ret = ioctl(fd, req, arg);
   while (ret == -1 && (errno == EINTR || errno == EAGAIN));
   if (ret)
      mesa_loge("apple-g4p: ioctl %#lx failed: %s", req, strerror(errno));
   return ret ? vk_error(NULL, err) : VK_SUCCESS;
}

/* ---------------------------------------------------------------- buffers */

static VkResult g4p_bo_new(struct g4p_winsys *ws, uint64_t size, uint32_t flags, uint32_t *handle,
                           uint64_t *mmap_offset, uint64_t *gpu_va)
{
   struct drm_apple_g4p_bo_create a = { .size = size, .flags = flags };
   VkResult result = g4p_ioctl(ws->base.render_fd, DRM_IOCTL_APPLE_G4P_BO_CREATE, &a,
                               VK_ERROR_OUT_OF_DEVICE_MEMORY);

   if (result != VK_SUCCESS) {
      mesa_loge("apple-g4p: bo create of %#" PRIx64 " bytes (flags %#x) failed", size, flags);
      return result;
   }
   *handle = a.handle;
   *mmap_offset = a.mmap_offset;
   if (gpu_va)
      *gpu_va = a.gpu_va;
   return VK_SUCCESS;
}

static void g4p_gem_close(struct g4p_winsys *ws, uint32_t handle)
{
   struct drm_gem_close c = { .handle = handle };

   ioctl(ws->base.render_fd, DRM_IOCTL_GEM_CLOSE, &c);
}

static VkResult g4p_buffer_create(struct pvr_winsys *ws, uint64_t size, uint64_t alignment,
                                  enum pvr_winsys_bo_type type, uint32_t flags,
                                  struct pvr_winsys_bo **const bo_out)
{
   struct g4p_winsys *g = to_g4p_ws(ws);
   struct g4p_bo *bo;
   VkResult result;

   size = ALIGN_POT(ALIGN_POT(size, alignment), ws->page_size);
   if (g4p_opt(BOTRACE) && size == 0x1000) {
      /* the callers of a one-page allocation (G4P_BOTRACE) */
      struct debug_stack_frame frames[4];
      debug_backtrace_capture(frames, 1, ARRAY_SIZE(frames));
      debug_backtrace_dump(frames, ARRAY_SIZE(frames));
   }
   bo = vk_zalloc(ws->alloc, sizeof(*bo), 8, VK_SYSTEM_ALLOCATION_SCOPE_DEVICE);
   if (!bo)
      return vk_error(NULL, VK_ERROR_OUT_OF_HOST_MEMORY);
   list_inithead(&bo->vmas);
   bo->dmabuf_fd = -1;

   if (type == PVR_WINSYS_BO_TYPE_DISPLAY && ws->display_fd >= 0) {
      /* a scanout buffer of the display driver, imported (9.15: one contiguous range) */
      uint32_t dhandle;
      struct drm_prime_handle ex = { .flags = DRM_CLOEXEC | DRM_RDWR };
      struct drm_prime_handle im = { 0 };

      const int dfd = g4p_wsi_display_fd >= 0 ? g4p_wsi_display_fd : ws->display_fd;
      struct drm_mode_create_dumb cd = { .height = 1, .width = size, .bpp = 8 };
      if (ioctl(dfd, DRM_IOCTL_MODE_CREATE_DUMB, &cd)) {
         /*
          * 9.68: the display carve-out (12 MB) is full (vkmark's headless images at 750x1334): an own buffer, which
          * the kernel can export but the display cannot scan out
          */
         mesa_logw_once("apple-g4p: display memory full, %#" PRIx64 "-byte image in GPU memory (not scanout)", size);
         result = g4p_bo_new(g, size, APPLE_G4P_BO_SEPARATE | APPLE_G4P_BO_NOMAP, &bo->handle, &bo->mmap_offset,
                             NULL);
         if (result != VK_SUCCESS)
            goto err_free;
         goto created;
      }
      dhandle = cd.handle;
      ex.handle = dhandle;
      result = g4p_ioctl(dfd, DRM_IOCTL_PRIME_HANDLE_TO_FD, &ex, VK_ERROR_OUT_OF_DEVICE_MEMORY);
      if (result == VK_SUCCESS) {
         im.fd = ex.fd;
         result = g4p_ioctl(ws->render_fd, DRM_IOCTL_PRIME_FD_TO_HANDLE, &im, VK_ERROR_OUT_OF_DEVICE_MEMORY);
         if (result == VK_SUCCESS)
            bo->dmabuf_fd = ex.fd; /* kept: the WSI exports the image again to hand it to KMS */
         else
            close(ex.fd);
      }
      /*
       * The dumb handle stays open: the display driver (adp-t7000) has no import of dma-bufs, so the WSI's
       * PRIME import of this buffer back into the display fd only works through the file's PRIME cache, i.e. while
       * the exporting handle exists.
       */
      if (result == VK_SUCCESS) {
         bo->display_handle = dhandle;
         bo->display_fd = dfd;
      } else {
         struct drm_mode_destroy_dumb dd = { .handle = dhandle };
         ioctl(dfd, DRM_IOCTL_MODE_DESTROY_DUMB, &dd);
      }
      if (result != VK_SUCCESS)
         goto err_free;
      bo->handle = im.handle;
      bo->base.is_imported = true;
   } else {
      /* 8.65 / 8.71: own allocation, placed by vma_map (VM_BIND) */
      result = g4p_bo_new(g, size, APPLE_G4P_BO_SEPARATE | APPLE_G4P_BO_NOMAP, &bo->handle, &bo->mmap_offset,
                          NULL);
      if (result != VK_SUCCESS)
         goto err_free;
   }
created:
   bo->base.ws = ws;
   bo->base.size = size;
   if (g4p_opt(WSIDBG))
      mesa_loge("g4p: bo create type %d size %#" PRIx64 " -> handle %u%s", type, size, bo->handle,
                bo->dmabuf_fd >= 0 ? " (display)" : "");
   *bo_out = &bo->base;
   return VK_SUCCESS;

err_free:
   vk_free(ws->alloc, bo);
   return result;
}

static VkResult g4p_buffer_create_from_fd(struct pvr_winsys *ws, int fd, struct pvr_winsys_bo **const bo_out)
{
   struct drm_prime_handle im = { .fd = fd };
   off_t size = lseek(fd, 0, SEEK_END);
   struct g4p_bo *bo;
   VkResult result;

   if (size == (off_t)-1)
      return vk_error(NULL, VK_ERROR_INVALID_EXTERNAL_HANDLE);
   result = g4p_ioctl(ws->render_fd, DRM_IOCTL_PRIME_FD_TO_HANDLE, &im, VK_ERROR_INVALID_EXTERNAL_HANDLE);
   if (result != VK_SUCCESS)
      return result;
   bo = vk_zalloc(ws->alloc, sizeof(*bo), 8, VK_SYSTEM_ALLOCATION_SCOPE_DEVICE);
   if (!bo) {
      g4p_gem_close(to_g4p_ws(ws), im.handle);
      return vk_error(NULL, VK_ERROR_OUT_OF_HOST_MEMORY);
   }
   list_inithead(&bo->vmas);
   bo->base.ws = ws;
   bo->base.size = size;
   bo->base.is_imported = true;
   bo->handle = im.handle;
   bo->dmabuf_fd = os_dupfd_cloexec(fd);
   *bo_out = &bo->base;
   return VK_SUCCESS;
}

/*
 * GPU address -> mapping, maps_lock held. 2026-12-28: this was an array of 4096 mappings, and the ones over that were
 * left out without a word: the GPU used the buffer, but the driver no longer found its own streams and programs in it
 * (KHR-GLES3 copy_tex_image_conversions: wrong pixels in every copy from then on, or a lost device).
 */
/* (rb_tree: negative when the second argument is the smaller one) */
static int g4p_maps_insert_cmp(const struct rb_node *n, const struct rb_node *add)
{
   const uint64_t a = rb_node_data(struct g4p_vma, n, node)->base.dev_addr.addr;
   const uint64_t b = rb_node_data(struct g4p_vma, add, node)->base.dev_addr.addr;

   return b < a ? -1 : b > a;
}

static int g4p_maps_find_cmp(const struct rb_node *n, const void *key)
{
   const struct g4p_vma *v = rb_node_data(struct g4p_vma, n, node);
   const uint64_t va = *(const uint64_t *)key;

   return va < v->base.dev_addr.addr ? -1 : va >= v->base.dev_addr.addr + v->base.mapped_size ? 1 : 0;
}

static void g4p_maps_remove(struct g4p_winsys *g, struct g4p_vma *v)
{
   if (!v->bo_link.next)
      return;
   rb_tree_remove(&g->maps, &v->node);
   list_del(&v->bo_link);
   v->bo_link.next = NULL;
}

static void g4p_maps_add(struct g4p_winsys *g, struct g4p_bo *bo, struct g4p_vma *v)
{
   g4p_maps_remove(g, v);
   rb_tree_insert(&g->maps, &v->node, g4p_maps_insert_cmp);
   list_addtail(&v->bo_link, &bo->vmas);
}

static struct pvr_winsys_vma *g4p_maps_find(struct g4p_winsys *g, uint64_t va)
{
   struct rb_node *n = rb_tree_search(&g->maps, &va, g4p_maps_find_cmp);

   return n ? &rb_node_data(struct g4p_vma, n, node)->base : NULL;
}

static void g4p_buffer_destroy(struct pvr_winsys_bo *pbo)
{
   struct g4p_bo *bo = to_g4p_bo(pbo);
   struct g4p_winsys *g = to_g4p_ws(pbo->ws);

   if (bo->apple_map)
      munmap(bo->apple_map, pbo->size);

   /*
    * Vulkan allows freeing memory before destroying what is bound to it (the WSI does: FreeMemory, then
    * DestroyImage): unmap what is still mapped while the handle exists, the later vma_unmap is then a no-op
    */
   pthread_mutex_lock(&g->maps_lock);
   list_for_each_entry_safe(struct g4p_vma, v, &bo->vmas, bo_link) {
      struct pvr_winsys_vma *vma = &v->base;
      struct drm_apple_g4p_vm_bind b = { .handle = bo->handle, .op = APPLE_G4P_VM_BIND_UNMAP,
                                         .gpu_va = vma->dev_addr.addr };
      g4p_ioctl(pbo->ws->render_fd, DRM_IOCTL_APPLE_G4P_VM_BIND, &b, VK_ERROR_UNKNOWN);
      g4p_maps_remove(g, v);
      vma->bo = NULL;
      vma->mapped_size = 0;
   }
   pthread_mutex_unlock(&g->maps_lock);

   g4p_gem_close(to_g4p_ws(pbo->ws), bo->handle);
   if (bo->dmabuf_fd >= 0)
      close(bo->dmabuf_fd);
   if (bo->display_handle) {
      struct drm_mode_destroy_dumb dd = { .handle = bo->display_handle };
      ioctl(bo->display_fd, DRM_IOCTL_MODE_DESTROY_DUMB, &dd);
   }
   vk_free(pbo->ws->alloc, bo);
}

static VkResult g4p_buffer_get_fd(struct pvr_winsys_bo *pbo, int *const fd_out)
{
   struct g4p_bo *bo = to_g4p_bo(pbo);

   /* imported buffers (display / PRIME): their dma-buf; apple-g4p's own buffers have no export yet */
   if (bo->dmabuf_fd >= 0) {
      *fd_out = os_dupfd_cloexec(bo->dmabuf_fd);
      if (*fd_out < 0)
         return vk_error(NULL, VK_ERROR_TOO_MANY_OBJECTS);
      return VK_SUCCESS;
   }
   /* 9.68: apple-g4p's own buffers through the kernel's PRIME export (coherent DMA memory) */
   struct drm_prime_handle ex = { .handle = bo->handle, .flags = DRM_CLOEXEC | DRM_RDWR };
   if (ioctl(pbo->ws->render_fd, DRM_IOCTL_PRIME_HANDLE_TO_FD, &ex)) {
      mesa_loge("apple-g4p: export of buffer %u (size %#" PRIx64 ") failed: %s", bo->handle, pbo->size,
                strerror(errno));
      return vk_error(NULL, VK_ERROR_FEATURE_NOT_PRESENT);
   }
   *fd_out = ex.fd;
   return VK_SUCCESS;
}

/*
 * 2026-12-01: imported buffers (PRIME: the display's carve-out buffers, which also back every exportable allocation,
 * pvr_device.c; or another device's export) are mapped through their dma-buf (adp-t7000 and apple-g4p both implement
 * the dma-buf mmap). apple-g4p has no CPU mapping of an import (its import is an sg table), and every transfer runs on
 * the CPU (pvr_arch_job_transfer.c apple_cpu_transfer): without this a copy / clear / blit of external memory was
 * silently skipped (CTS synchronization* cross_instance / signal_order.shared_*: "Memory contents don't match").
 */
static bool g4p_import_map_ok(const struct g4p_bo *bo)
{
   return bo->dmabuf_fd >= 0;
}

static VkResult g4p_buffer_map(struct pvr_winsys_bo *pbo, void *addr)
{
   struct g4p_bo *bo = to_g4p_bo(pbo);
   void *map = NULL;
   VkResult result;

   if (pbo->is_imported && !g4p_import_map_ok(bo)) {
      mesa_loge("apple-g4p: map of an imported buffer (%" PRIu64 " bytes) refused", (uint64_t)pbo->size);
      return vk_error(NULL, VK_ERROR_MEMORY_MAP_FAILED); /* no CPU mapping through apple-g4p */
   }
   if (pbo->is_imported)
      result = pvr_mmap(addr, pbo->size, PROT_READ | PROT_WRITE, MAP_SHARED, bo->dmabuf_fd, 0, &map);
   else
      result = pvr_mmap(addr, pbo->size, PROT_READ | PROT_WRITE, MAP_SHARED, pbo->ws->render_fd, bo->mmap_offset,
                        &map);
   if (result != VK_SUCCESS) {
      mesa_loge("apple-g4p: mmap of %" PRIu64 " bytes at offset %#" PRIx64 " failed (errno %d)", (uint64_t)pbo->size,
                (uint64_t)bo->mmap_offset, errno);
      return result;
   }
   if (g4p_opt(SYNCDBG))
      mesa_loge("g4p map: bo %p addr %p -> %p size %" PRIu64 " (old %p)", (void *)pbo, addr, map, (uint64_t)pbo->size,
                pbo->map);
   pbo->map = map;
   return VK_SUCCESS;
}

static VkResult g4p_buffer_unmap(struct pvr_winsys_bo *pbo, bool reserve)
{
   if (g4p_opt(SYNCDBG))
      mesa_loge("g4p unmap: bo %p map %p size %" PRIu64 " reserve %d", (void *)pbo, pbo->map, (uint64_t)pbo->size,
                reserve);
   VkResult result = pvr_munmap(pbo->map, pbo->size, reserve);

   pbo->map = NULL;
   return result;
}

/* ---------------------------------------------------------------- heaps and mappings */

static VkResult g4p_heap_alloc(struct pvr_winsys_heap *heap, uint64_t size, uint64_t alignment,
                               struct pvr_winsys_vma **vma_out)
{
   struct g4p_vma *vma = vk_zalloc(heap->ws->alloc, sizeof(*vma), 8, VK_SYSTEM_ALLOCATION_SCOPE_DEVICE);
   VkResult result;

   if (!vma)
      return vk_error(NULL, VK_ERROR_OUT_OF_HOST_MEMORY);
   result = pvr_winsys_helper_heap_alloc(heap, size, MAX2(alignment, heap->page_size), &vma->base);
   if (result != VK_SUCCESS) {
      vk_free(heap->ws->alloc, vma);
      return result;
   }
   *vma_out = &vma->base;
   return VK_SUCCESS;
}

static void g4p_heap_free(struct pvr_winsys_vma *vma)
{
   const VkAllocationCallbacks *alloc = vma->heap->ws->alloc;

   pvr_winsys_helper_heap_free(vma);
   vk_free(alloc, container_of(vma, struct g4p_vma, base));
}

static VkResult g4p_vma_map(struct pvr_winsys_vma *vma, struct pvr_winsys_bo *pbo, uint64_t offset, uint64_t size,
                            pvr_dev_addr_t *dev_addr_out)
{
   struct g4p_bo *bo = to_g4p_bo(pbo);
   const uint64_t page = vma->heap->page_size;
   const uint64_t virt_offset = offset & (page - 1);
   const uint64_t aligned_size = ALIGN_POT(virt_offset + size, page);
   /* 9.22: a range mapping of the pages that hold [offset, offset + size) */
   struct drm_apple_g4p_vm_bind b = {
      .handle = bo->handle,
      .op = APPLE_G4P_VM_BIND_MAP,
      .gpu_va = vma->dev_addr.addr,
      .offset = offset - virt_offset,
      .size = aligned_size,
   };
   VkResult result;

   if (ALIGN_POT(offset + size, page) > pbo->size || aligned_size > vma->size) {
      mesa_loge("apple-g4p: vma_map offset %#" PRIx64 " size %#" PRIx64 " does not fit (buffer %#" PRIx64
                ", vma %#" PRIx64 ")", offset, size, pbo->size, vma->size);
      return vk_error(NULL, VK_ERROR_MEMORY_MAP_FAILED);
   }
   result = g4p_ioctl(pbo->ws->render_fd, DRM_IOCTL_APPLE_G4P_VM_BIND, &b, VK_ERROR_MEMORY_MAP_FAILED);
   if (result != VK_SUCCESS) {
      mesa_loge("apple-g4p: vm_bind handle %u va %#" PRIx64 " offset %#" PRIx64 " size %#" PRIx64 "%s", bo->handle,
                (uint64_t)b.gpu_va, (uint64_t)b.offset, (uint64_t)b.size, pbo->is_imported ? " (imported)" : "");
      return result;
   }
   if (g4p_opt(WSIDBG))
      mesa_loge("g4p: vm_bind handle %u va %#" PRIx64 "..%#" PRIx64 " (%#" PRIx64 " bytes)", bo->handle,
                (uint64_t)b.gpu_va, (uint64_t)(b.gpu_va + b.size), (uint64_t)b.size);
   vma->bo = pbo;
   vma->bo_offset = offset;
   vma->mapped_size = aligned_size;
   {
      struct g4p_winsys *g = to_g4p_ws(pbo->ws);
      pthread_mutex_lock(&g->maps_lock);
      g4p_maps_add(g, bo, container_of(vma, struct g4p_vma, base));
      pthread_mutex_unlock(&g->maps_lock);
   }
   if (dev_addr_out)
      *dev_addr_out = PVR_DEV_ADDR_OFFSET(vma->dev_addr, virt_offset);
   return VK_SUCCESS;
}

/*
 * apple-g4p (9.69): the callee returns g4p_flatten_vdm_calls turned into links (below). 2026-12-19: an entry is
 * forgotten when its mapping is taken down. Kept, a later control stream at the same address had a block there
 * (an index list in the middle of a secondary) taken for a patched return and overwritten with a link back: the
 * secondary's later draws were cut off (Vulkan draw.dynamic_rendering.partial_secondary_cmd_buff.basic_draw
 * *_multi_command after any test with a secondary in the same process).
 */
static struct {
   simple_mtx_t lock;
   uint64_t va[512];
   unsigned n;
} g4p_patched_returns = { .lock = SIMPLE_MTX_INITIALIZER };

static bool g4p_is_patched_return(uint64_t va)
{
   bool found = false;
   simple_mtx_lock(&g4p_patched_returns.lock);
   for (unsigned i = 0; i < g4p_patched_returns.n && !found; i++)
      found = g4p_patched_returns.va[i] == va;
   simple_mtx_unlock(&g4p_patched_returns.lock);
   return found;
}

static void g4p_add_patched_return(uint64_t va)
{
   simple_mtx_lock(&g4p_patched_returns.lock);
   if (g4p_patched_returns.n < ARRAY_SIZE(g4p_patched_returns.va))
      g4p_patched_returns.va[g4p_patched_returns.n++] = va;
   simple_mtx_unlock(&g4p_patched_returns.lock);
}

static void g4p_forget_patched_returns(uint64_t start, uint64_t end)
{
   simple_mtx_lock(&g4p_patched_returns.lock);
   for (unsigned i = 0; i < g4p_patched_returns.n;)
      if (g4p_patched_returns.va[i] >= start && g4p_patched_returns.va[i] < end)
         g4p_patched_returns.va[i] = g4p_patched_returns.va[--g4p_patched_returns.n];
      else
         i++;
   simple_mtx_unlock(&g4p_patched_returns.lock);
}

static void g4p_vma_unmap(struct pvr_winsys_vma *vma)
{
   if (!vma->bo)
      return; /* its buffer was destroyed first and took the mapping down (g4p_buffer_destroy) */

   struct g4p_bo *bo = to_g4p_bo(vma->bo);
   struct drm_apple_g4p_vm_bind b = { .handle = bo->handle, .op = APPLE_G4P_VM_BIND_UNMAP,
                                      .gpu_va = vma->dev_addr.addr };

   if (g4p_ioctl(vma->bo->ws->render_fd, DRM_IOCTL_APPLE_G4P_VM_BIND, &b, VK_ERROR_UNKNOWN) != VK_SUCCESS)
      mesa_loge("apple-g4p: vm unbind handle %u va %#" PRIx64 "%s", bo->handle, (uint64_t)b.gpu_va,
                vma->bo->is_imported ? " (imported)" : "");
   {
      struct g4p_winsys *g = to_g4p_ws(vma->bo->ws);
      pthread_mutex_lock(&g->maps_lock);
      g4p_maps_remove(g, container_of(vma, struct g4p_vma, base));
      pthread_mutex_unlock(&g->maps_lock);
   }
   g4p_forget_patched_returns(vma->dev_addr.addr, vma->dev_addr.addr + vma->mapped_size);
   vma->bo = NULL;
   vma->mapped_size = 0;
}

static VkResult g4p_heap_init(struct g4p_winsys *ws, struct pvr_winsys_heap *heap, uint64_t base, uint64_t vma_begin,
                              uint64_t end)
{
   heap->ws = &ws->base;
   heap->base_addr = PVR_DEV_ADDR(base);
   /* everything below vma_begin (the kernel's pool, the static buffer, the lower code heaps) stays out */
   heap->static_data_carveout_addr = PVR_DEV_ADDR(base);
   heap->static_data_carveout_size = vma_begin - base;
   heap->size = end - base;
   heap->page_size = ws->base.page_size;
   heap->log2_page_size = ws->base.log2_page_size;
   util_vma_heap_init(&heap->vma_heap, vma_begin, end - vma_begin);
   heap->vma_heap.alloc_high = false;
   p_atomic_set(&heap->ref_count, 0);
   return pthread_mutex_init(&heap->lock, NULL) ? vk_error(NULL, VK_ERROR_INITIALIZATION_FAILED) : VK_SUCCESS;
}

static void g4p_get_heaps_info(struct pvr_winsys *ws, struct pvr_winsys_heaps *heaps)
{
   struct g4p_winsys *g = to_g4p_ws(ws);

   heaps->general_heap = &g->general_heap;
   heaps->pds_heap = &g->pds_heap;
   heaps->usc_heap = &g->usc_heap;
   heaps->transfer_frag_heap = &g->transfer_frag_heap;
   heaps->vis_test_heap = &g->vis_test_heap;
   heaps->rgn_hdr_heap = &g->general_heap;
}

/* ---------------------------------------------------------------- device info */

static VkResult g4p_device_info_init(struct pvr_winsys *ws, struct pvr_device_info *dev_info,
                                     struct pvr_device_runtime_info *runtime_info)
{
   struct g4p_winsys *g = to_g4p_ws(ws);
   const uint32_t tiles_x = PVR_GET_FEATURE_VALUE(&g->dev_info, tile_size_x, 32);
   const uint32_t max_partitions = PVR_GET_FEATURE_VALUE(&g->dev_info, max_partitions, 8);
   const uint32_t common_store = PVR_GET_FEATURE_VALUE(&g->dev_info, common_store_size_in_dwords, 512 * 4 * 4);
   const uint64_t partition = tiles_x == 16 ? 16 * 16 * max_partitions * 2 : (uint64_t)max_partitions * 1024;

   *dev_info = g->dev_info;
   memset(runtime_info, 0, sizeof(*runtime_info));
   /* the parameter buffer is the kernel's (SUBMIT_RENDER), these only size Mesa's free list objects */
   runtime_info->min_free_list_size = 50ULL << ROGUE_BIF_PM_PHYSICAL_PAGE_SHIFT;
   runtime_info->max_free_list_size = 2ULL * 1024 * 1024 * 1024;
   runtime_info->total_reserved_partition_size = partition;
   runtime_info->reserved_shared_size = common_store - 256 * 4 - partition;
   runtime_info->num_phantoms = DIV_ROUND_UP(PVR_GET_FEATURE_VALUE(&g->dev_info, num_clusters, 1), 4);
   runtime_info->max_coeffs = 4 * 1024;
   runtime_info->cdm_max_local_mem_size_regs = 4 * 1024;
   runtime_info->core_count = 1;
   return VK_SUCCESS;
}

/* ---------------------------------------------------------------- free lists, render target datasets, contexts */

static VkResult g4p_free_list_create(struct pvr_winsys *ws, struct pvr_winsys_vma *free_list_vma,
                                     uint32_t initial_num_pages, uint32_t max_num_pages, uint32_t grow_num_pages,
                                     uint32_t grow_threshold, struct pvr_winsys_free_list *parent_free_list,
                                     struct pvr_winsys_free_list **const free_list_out)
{
   struct g4p_free_list *fl = vk_zalloc(ws->alloc, sizeof(*fl), 8, VK_SYSTEM_ALLOCATION_SCOPE_DEVICE);

   if (!fl)
      return vk_error(NULL, VK_ERROR_OUT_OF_HOST_MEMORY);
   fl->base.ws = ws; /* the kernel owns the real parameter buffer */
   *free_list_out = &fl->base;
   return VK_SUCCESS;
}

static void g4p_free_list_destroy(struct pvr_winsys_free_list *fl)
{
   vk_free(fl->ws->alloc, container_of(fl, struct g4p_free_list, base));
}

static VkResult g4p_heap_alloc(struct pvr_winsys_heap *heap, uint64_t size, uint64_t alignment,
                               struct pvr_winsys_vma **vma_out);
static void g4p_heap_free(struct pvr_winsys_vma *vma);
static VkResult g4p_vma_map(struct pvr_winsys_vma *vma, struct pvr_winsys_bo *pbo, uint64_t offset, uint64_t size,
                            pvr_dev_addr_t *dev_addr_out);
static void g4p_vma_unmap(struct pvr_winsys_vma *vma);

static VkResult g4p_rt_dataset_create(struct pvr_winsys *ws, const struct pvr_winsys_rt_dataset_create_info *info,
                                      const struct pvr_device_info *dev_info,
                                      struct pvr_winsys_rt_dataset **const rt_out)
{
   struct g4p_rt_dataset *rt = vk_zalloc(ws->alloc, sizeof(*rt), 8, VK_SYSTEM_ALLOCATION_SCOPE_DEVICE);
   pvr_dev_addr_t addr;
   VkResult result;

   if (!rt)
      return vk_error(NULL, VK_ERROR_OUT_OF_HOST_MEMORY);
   /* the TA / 3D scratch buffers (9.00): a buffer of ours in the general heap, zero-filled by the kernel; shared */
   struct g4p_winsys *g = to_g4p_ws(ws);
   pthread_mutex_lock(&g->scr_lock);
   if (!g->scr_refs) {
      result = g4p_buffer_create(ws, SCR_SIZE, ws->page_size, PVR_WINSYS_BO_TYPE_GPU, 0, &g->scr_bo);
      if (result != VK_SUCCESS)
         goto err_unlock;
      result = g4p_heap_alloc(&g->general_heap, SCR_SIZE, ws->page_size, &g->scr_vma);
      if (result != VK_SUCCESS)
         goto err_bo;
      result = g4p_vma_map(g->scr_vma, g->scr_bo, 0, SCR_SIZE, &addr);
      if (result != VK_SUCCESS)
         goto err_vma;
      g->scr_va = addr.addr;
   }
   g->scr_refs++;
   pthread_mutex_unlock(&g->scr_lock);
   rt->scratch_va = g->scr_va;
   rt->base.ws = ws;
   rt->width = info->width;
   rt->height = info->height;
   *rt_out = &rt->base;
   return VK_SUCCESS;

err_vma:
   g4p_heap_free(g->scr_vma);
err_bo:
   g4p_buffer_destroy(g->scr_bo);
err_unlock:
   pthread_mutex_unlock(&g->scr_lock);
   vk_free(ws->alloc, rt);
   return result;
}

static void g4p_rt_dataset_destroy(struct pvr_winsys_rt_dataset *prt)
{
   struct g4p_rt_dataset *rt = to_g4p_rt(prt);
   struct g4p_winsys *g = to_g4p_ws(prt->ws);

   pthread_mutex_lock(&g->scr_lock);
   if (!--g->scr_refs) {
      g4p_vma_unmap(g->scr_vma);
      g4p_heap_free(g->scr_vma);
      g4p_buffer_destroy(g->scr_bo);
   }
   pthread_mutex_unlock(&g->scr_lock);
   vk_free(prt->ws->alloc, rt);
}

static VkResult g4p_ctx_new(struct pvr_winsys *ws, void **out)
{
   struct g4p_ctx *c = vk_zalloc(ws->alloc, sizeof(*c), 8, VK_SYSTEM_ALLOCATION_SCOPE_DEVICE);

   if (!c)
      return vk_error(NULL, VK_ERROR_OUT_OF_HOST_MEMORY);
   c->render.ws = ws;
   *out = c;
   return VK_SUCCESS;
}

static VkResult g4p_render_ctx_create(struct pvr_winsys *ws, struct pvr_winsys_render_ctx_create_info *info,
                                      const struct pvr_device_info *dev_info,
                                      struct pvr_winsys_render_ctx **const ctx_out)
{
   /*
    * The VDM context store / resume programs of info->static_state are not used yet: the TA command names the
    * winsys's own PDS programs (static buffer), as in the 9.10 replay.
    */
   return g4p_ctx_new(ws, (void **)ctx_out);
}

static void g4p_ctx_destroy(struct pvr_winsys_render_ctx *ctx)
{
   vk_free(ctx->ws->alloc, ctx);
}

static VkResult g4p_compute_ctx_create(struct pvr_winsys *ws,
                                       const struct pvr_winsys_compute_ctx_create_info *info,
                                       const struct pvr_device_info *dev_info,
                                       struct pvr_winsys_compute_ctx **const ctx_out)
{
   return g4p_ctx_new(ws, (void **)ctx_out);
}

static void g4p_compute_ctx_destroy(struct pvr_winsys_compute_ctx *ctx)
{
   vk_free(ctx->ws->alloc, ctx);
}

static VkResult g4p_transfer_ctx_create(struct pvr_winsys *ws,
                                        const struct pvr_winsys_transfer_ctx_create_info *info,
                                        struct pvr_winsys_transfer_ctx **const ctx_out)
{
   return g4p_ctx_new(ws, (void **)ctx_out);
}

static void g4p_transfer_ctx_destroy(struct pvr_winsys_transfer_ctx *ctx)
{
   vk_free(ctx->ws->alloc, ctx);
}

/* ---------------------------------------------------------------- synchronisation */

/* jobs are synchronous for now: wait on the CPU before, signal on the CPU after */
static VkResult g4p_wait_syncs(struct pvr_winsys *ws, struct vk_sync *const *syncs, unsigned n)
{
   for (unsigned i = 0; i < n; i++) {
      if (!syncs[i])
         continue;
      uint32_t h = vk_sync_as_drm_syncobj(syncs[i])->syncobj;
      if (drmSyncobjWait(ws->render_fd, &h, 1, INT64_MAX, DRM_SYNCOBJ_WAIT_FLAGS_WAIT_FOR_SUBMIT, NULL)) {
         mesa_loge("apple-g4p: sync wait failed: %s", strerror(errno));
         return vk_error(NULL, VK_ERROR_DEVICE_LOST);
      }
   }
   return VK_SUCCESS;
}

static void g4p_signal_syncs(struct pvr_winsys *ws, struct vk_sync *const *syncs, unsigned n)
{
   for (unsigned i = 0; i < n; i++)
      if (syncs[i]) {
         uint32_t h = vk_sync_as_drm_syncobj(syncs[i])->syncobj;
         drmSyncobjSignal(ws->render_fd, &h, 1);
      }
}

/*
 * 2026-12-21: wait for the asynchronous render in flight, if any. The kernel signals the fence with an error after
 * a fault or a timeout (the GPU was reset): that render is lost, as a synchronous submit's status would have said,
 * and so is the device from then on (VK_ERROR_DEVICE_LOST from every later submit).
 */
static VkResult g4p_render_drain(struct g4p_winsys *g)
{
   pthread_mutex_lock(&g->rlock);
   if (g->render_pending) {
      if (drmSyncobjWait(g->base.render_fd, &g->rsync, 1, INT64_MAX, 0, NULL)) {
         mesa_loge("apple-g4p: render wait failed: %s", strerror(errno));
         g->render_lost = true;
      } else {
         int fd = -1;
         struct sync_file_info info = { 0 };
         if (drmSyncobjExportSyncFile(g->base.render_fd, g->rsync, &fd) == 0) {
            if (ioctl(fd, SYNC_IOC_FILE_INFO, &info) == 0 && info.status < 0) {
               mesa_loge("apple-g4p: render failed: %s", strerror(-info.status));
               g->render_lost = true;
            }
            close(fd);
         }
      }
      g->render_pending = false;
      g->ncovered = 0;
   }
   const bool lost = g->render_lost;
   pthread_mutex_unlock(&g->rlock);
   return lost ? vk_error(NULL, VK_ERROR_DEVICE_LOST) : VK_SUCCESS;
}

static void g4p_apple_drain(struct pvr_winsys *ws)
{
   (void)g4p_render_drain(to_g4p_ws(ws));
}

/* rlock held: @h now holds (a copy of) the fence of the render in flight */
static void g4p_cover(struct g4p_winsys *g, uint32_t h)
{
   for (unsigned i = 0; i < g->ncovered; i++)
      if (g->covered[i] == h)
         return;
   if (g->ncovered < ARRAY_SIZE(g->covered))
      g->covered[g->ncovered++] = h;
}

/* rlock held: @h's pending fence is the render in flight's (or an older render's) */
static bool g4p_is_covered(struct g4p_winsys *g, uint32_t h)
{
   for (unsigned i = 0; i < g->ncovered; i++)
      if (g->covered[i] == h)
         return true;
   return false;
}

/* ---------------------------------------------------------------- render submission */

/* ---- Apple USC encodings proven on the hardware (linux-on-iphone6 tools/g4pisa/g4pasm.py, 8.52, 9.08) */
static uint16_t g4p_f16(float x)
{
   uint32_t u, sign, e, m;

   memcpy(&u, &x, 4);
   sign = (u >> 16) & 0x8000;
   e = (u >> 23) & 0xff;
   m = u & 0x7fffff;
   if (e == 0xff)
      return sign | 0x7c00 | (m ? 0x200 : 0);
   if (e < 113)
      return sign; /* small values flush to zero (colours in 0..1 only need normals) */
   if (e > 142)
      return sign | 0x7c00;
   uint32_t h = (e - 112) << 10 | m >> 13, rem = m & 0x1fff;
   h += rem > 0x1000 || (rem == 0x1000 && (h & 1));
   return sign | h;
}

/* r = imm (32-bit form), destination word @dst (0x0100 | 2r: output registers, 16-bit indexed) */
static unsigned g4p_mov_imm(uint16_t *o, uint16_t dst, uint32_t imm)
{
   unsigned n = 0;

   o[n++] = 0x0198 | ((imm >> 9) & 1) << 13;
   o[n++] = dst;
   o[n++] = 0x0101 | (imm & 0x3f) << 1;
   o[n++] = 0x0120 | ((imm >> 6) & 7) << 1 | ((imm >> 10) & 1) << 4 | ((imm >> 14) & 3) << 6 | ((imm >> 11) & 7) << 12;
   if (imm >= 0x10000) {
      o[n - 1] |= 1 | ((imm >> 24) & 1) << 15;
      o[n++] = 0x0100 | ((imm >> 16) & 0xff) | ((imm >> 25) & 0x7f) << 9;
   }
   o[n++] = 0x0154;
   o[n++] = 0x0038;
   return n;
}

/* CPU address of GPU VA @va in a mapped (CPU) buffer of ours, NULL if none */
static void *g4p_cpu_ptr(struct g4p_winsys *g, uint64_t va)
{
   void *p = NULL;

   pthread_mutex_lock(&g->maps_lock);
   struct pvr_winsys_vma *v = g4p_maps_find(g, va);
   if (v) {
      const uint64_t virt = v->bo_offset & (v->heap->page_size - 1);
      const uint64_t start = v->dev_addr.addr + virt;

      if (va >= start && va < start + v->mapped_size - virt && v->bo && v->bo->map)
         p = (uint8_t *)v->bo->map + v->bo_offset + (va - start);
   }
   pthread_mutex_unlock(&g->maps_lock);
   return p;
}

static inline void w32(uint32_t *b, unsigned off, uint32_t v)
{
   b[off / 4] = v;
}

static inline void w64(uint32_t *b, unsigned off, uint64_t v)
{
   memcpy(&b[off / 4], &v, 8);
}

/*
 * reads a fw_stream in the order Mesa wrote it (pvr_arch_job_render.c); sizes from csbgen rogue/kmd_stream.xml
 * (this file is not built per architecture, so the csbgen length macros are not used)
 */
#define KMD_STREAM_HDR_DWORDS 2
#define G4P_CDM_STREAM_MAX 0x700 /* g4p_boot.c G4P_JOB_STREAM_MAX */
#define USC_CLEAR_REGISTER_DWORDS 8
struct stream_cursor {
   const uint32_t *p;
};

static uint32_t rd32(struct stream_cursor *c)
{
   return *c->p++;
}

static uint64_t rd64(struct stream_cursor *c)
{
   uint64_t v;

   memcpy(&v, c->p, 8);
   c->p += 2;
   return v;
}

/*
 * Mesa's PPP state block next to the one iOS emits (9.27): rewritten in a copy in the static buffer, the stream's
 * PPP_STATE words pointed at it. Rogue STATE_HEADER bits (csbgen/rogue/ppp.xml) apply to the A8.
 */
#define ST_PPPFIX 0x3200
static void g4p_fix_ppp(struct g4p_winsys *g, uint32_t *ms, uint8_t *m, uint32_t sbase, const char *dbg)
{
   unsigned slot = 0;
   const bool all = !dbg || !strstr(dbg, "ppp:");

   for (unsigned i = 0; i < 256 && slot < 4; ) {
      const uint32_t b = ms[i], t = b >> 29;
      if (t == 6 || t == 7)
         break;
      if (t == 1) { i += 3; continue; }
      if (t == 2) {
         i += 1 + ((b >> 28) & 1) + ((b >> 27) & 1) + 3 * ((b >> 26) & 1);
         continue;
      }
      if (t == 3) {
         i += 1 + ((b >> 28) & 1) + ((b >> 27) & 1) + ((b >> 26) & 1) + ((b >> 25) & 1) + ((b >> 24) & 1);
         continue;
      }
      if (t == 4) /* stream link: not followed */
         break;
      /* t == 0: PPP_STATE */
      const uint64_t va = (uint64_t)(b & 0xff) << 32 | ms[i + 1];
      const unsigned cnt = (b >> 8) & 0xfff;
      const uint32_t *src = g4p_cpu_ptr(g, va);
      if (!src || cnt < 2 || cnt > 60 || !(src[0] & (1 << 6))) {
         i += 2;
         continue;
      }
      uint32_t *dst = (uint32_t *)(m + ST_PPPFIX + 0x100 * slot);
      const uint32_t h = src[0];
      unsigned si = 1, di = 1;
      dst[0] = h;
      /* ISP words */
      for (unsigned bit = 0; bit < 6; bit++) {
         if (!(h & (1u << bit)))
            continue;
         uint32_t w = src[si++];
         if (bit == 0 && (all || strstr(dbg, "ispctl")))
            w = 0x03c40000;
         if (bit == 0 && dbg && strstr(dbg, "noscen"))
            w &= ~(1u << 16);
         if (bit == 0 && dbg && strstr(dbg, "upass"))
            w |= 0xfu << 22;
         if (bit == 1 && (all || strstr(dbg, "fa")))
            w |= 0x00100000;
         dst[di++] = w;
      }
      /* PDS pointer 0: 4 words; pointer 1 (varying / coefficient program): iOS always has one (a halt) */
      for (unsigned u = 0; u < 4; u++)
         dst[di++] = src[si++];
      {
         /* the fragment kick (shader base: DOUTU data, code at +0x20) as a copy in iOS's form */
         const uint32_t *tb = g4p_cpu_ptr(g, 0x300000000ULL | dst[di - 4]);
         uint32_t *nt = (uint32_t *)(m + ST_PPPFIX + 0x100 * slot + 0x80);
         if (tb && (all || strstr(dbg, "ftemps") || strstr(dbg, "f40"))) {
            memcpy(nt, tb, 0x80);
            if (all || strstr(dbg, "ftemps"))
               nt[1] |= 0x10;
            if (all || strstr(dbg, "f40"))
               nt[16] = 0xc0;
            dst[di - 4] = sbase + ST_PPPFIX + 0x100 * slot + 0x80;
            mesa_loge("g4p: fs task %08x %08x .. +0x20 %08x +0x40 %08x (Mesa's +0x40 %08x)", nt[0], nt[1], nt[8],
                      nt[16], tb[16]);
         }
      }
      if (h & (1 << 7)) {
         dst[di++] = src[si++];
      } else if (all || strstr(dbg, "ptr1")) {
         dst[0] |= 1 << 7;
         dst[di++] = sbase + ST_HLT + 0x40;
      }
      while (si < cnt) {
         dst[di++] = src[si++];
      }
      /* output selects: the word after region clip / viewport / wclamp */
      if ((h & (1 << 17)) && (all || strstr(dbg, "outsel"))) {
         unsigned k = 1;
         for (unsigned bit = 0; bit < 6; bit++)
            k += !!(h & (1u << bit));
         k += 4 + !!(dst[0] & (1 << 7)) + !!(h & (1 << 8)) + !!(h & (1 << 9));
         k += (h & (1 << 10)) ? 2 : 0;
         k += (h & (1 << 11)) ? 6 * (((h >> 12) & 0xf) + 1) : 0;
         k += !!(h & (1 << 16));
         dst[k] = (dst[k] & ~0x00ff0000u) | 0x00010000;
      }
      const uint64_t nva = G4P_STATIC_VA + ST_PPPFIX + 0x100 * slot;
      ms[i] = di << 8 | (uint32_t)(nva >> 32);
      ms[i + 1] = (uint32_t)nva;
      slot++;
      i += 2;
   }
}

/*
 * A colour target's end-of-tile description (re/A8-GPU-MODEL.md section 4): the format word (PBE pack mode << 16 |
 * conversion: 2 normalised, 0 float, 8 raw / integer), the output registers the pixel emits, whether those are raw
 * 32-bit values (the clear / load write them unconverted), whether a 16-bit value is packed by the shader, the 3D
 * slot's channel selectors (0: RGBA, or BGRA when red / blue are swapped) and whether the multi-target end of tile
 * is proven with it. Every entry was checked with g4pvk RTFMT=<fmt> (raw bytes) or the CTS (BRINGUP 9.67, 9.69).
 */
struct g4p_target_fmt {
   uint32_t word;
   uint8_t regs;
   bool raw32, raw16, mrt;
   uint32_t slot;
};

#define G4P_SLOT_R001 0x96800000u
#define G4P_SLOT_RG01 0x94800000u
#define G4P_SLOT_RGB1 0x88800000u
#define G4P_SLOT_RGBA 0x68800000u
#define G4P_SLOT_BGRA 0x60a00000u

static struct g4p_target_fmt g4p_target_format(VkFormat f)
{
   /* the default: 8-bit RGBA / BGRA / sRGB, f16 pairs in two registers, normalised */
   struct g4p_target_fmt t = { .word = 2, .regs = 2 };
   switch (f) {
   case VK_FORMAT_R8G8B8A8_UNORM:
   case VK_FORMAT_B8G8R8A8_UNORM: t.mrt = true; break;
   case VK_FORMAT_A2B10G10R10_UNORM_PACK32: t.word = 14 << 16 | 2; break;
   case VK_FORMAT_R8_UNORM: t = (struct g4p_target_fmt){ 47 << 16 | 2, 1, .slot = G4P_SLOT_R001 }; break;
   case VK_FORMAT_R8G8_UNORM: t = (struct g4p_target_fmt){ 35 << 16 | 2, 1, .slot = G4P_SLOT_RG01 }; break;
   case VK_FORMAT_R16_SFLOAT: t = (struct g4p_target_fmt){ 51 << 16, 1, .slot = G4P_SLOT_R001 }; break;
   case VK_FORMAT_R16G16_SFLOAT: t = (struct g4p_target_fmt){ 39 << 16, 1, .slot = G4P_SLOT_RG01 }; break;
   case VK_FORMAT_R16G16B16A16_SFLOAT: t.word = 10 << 16; break;
   /* F10F11F11 (Mesa's name for 29; 28 packs R / G as 10-bit floats in their 11-bit fields) */
   case VK_FORMAT_B10G11R11_UFLOAT_PACK32: t = (struct g4p_target_fmt){ 29 << 16, 2, .slot = G4P_SLOT_RGB1 }; break;
   /* 32-bit channels: one raw register each */
   case VK_FORMAT_R32_SFLOAT:
      t = (struct g4p_target_fmt){ 54 << 16, 1, .raw32 = true, .mrt = true, .slot = G4P_SLOT_R001 };
      break;
   case VK_FORMAT_R32_UINT:
   case VK_FORMAT_R32_SINT:
      t = (struct g4p_target_fmt){ 54 << 16 | 8, 1, .raw32 = true, .mrt = true, .slot = G4P_SLOT_R001 };
      break;
   case VK_FORMAT_R32G32_SFLOAT: t = (struct g4p_target_fmt){ 0x2a << 16, 2, .raw32 = true }; break;
   case VK_FORMAT_R32G32_UINT:
   case VK_FORMAT_R32G32_SINT: t = (struct g4p_target_fmt){ 0x2a << 16 | 8, 2, .raw32 = true }; break;
   case VK_FORMAT_R32G32B32A32_SFLOAT: t = (struct g4p_target_fmt){ 13 << 16, 4, .raw32 = true }; break;
   case VK_FORMAT_R32G32B32A32_UINT:
   case VK_FORMAT_R32G32B32A32_SINT: t = (struct g4p_target_fmt){ 13 << 16 | 8, 4, .raw32 = true }; break;
   /* 8 / 16-bit integers: the shader's packed bytes, raw (RGBA8UI's word is Apple's, brkosebay's captures) */
   case VK_FORMAT_R8G8B8A8_UINT:
   case VK_FORMAT_R8G8B8A8_SINT: t = (struct g4p_target_fmt){ 0 << 16 | 8, 1, .raw32 = true }; break;
   case VK_FORMAT_R8_UINT:
   case VK_FORMAT_R8_SINT: t = (struct g4p_target_fmt){ 0x2f << 16 | 8, 1, .raw32 = true, .slot = G4P_SLOT_R001 }; break;
   case VK_FORMAT_R8G8_UINT:
   case VK_FORMAT_R8G8_SINT: t = (struct g4p_target_fmt){ 0x23 << 16 | 8, 1, .raw32 = true, .slot = G4P_SLOT_RG01 }; break;
   case VK_FORMAT_R16_UINT:
   case VK_FORMAT_R16_SINT: t = (struct g4p_target_fmt){ 0x31 << 16 | 8, 1, .raw32 = true, .slot = G4P_SLOT_R001 }; break;
   case VK_FORMAT_R16G16_UINT:
   case VK_FORMAT_R16G16_SINT: t = (struct g4p_target_fmt){ 0x25 << 16 | 8, 1, .raw32 = true, .slot = G4P_SLOT_RG01 }; break;
   case VK_FORMAT_R16G16B16A16_UINT:
   case VK_FORMAT_R16G16B16A16_SINT: t = (struct g4p_target_fmt){ 0x08 << 16 | 8, 2, .raw32 = true }; break;
   /*
    * 9.69: the shader packs the 10 / 10 / 10 / 2 word itself (0x92c32064 for (100, 200, 300, 2)): stored as R32 raw;
    * the A2R10B10G10 pack mode (0x0e) converted it again (0x3ff00009). G4P_RGB10A2UI0E=1: that word.
    */
   case VK_FORMAT_A2B10G10R10_UINT_PACK32:
      t = g4p_opt(RGB10A2UI0E) ? (struct g4p_target_fmt){ 0x0e << 16 | 8, 1, .raw32 = true }
                                    : (struct g4p_target_fmt){ 54 << 16 | 8, 1, .raw32 = true, .slot = G4P_SLOT_R001 };
      break;
   default:
      /* 565 / 5551 / 4444: packed by the shader into one register, stored raw (U16 | 8) */
      if (f && vk_format_is_color(f) && vk_format_get_blocksize(f) == 2 && vk_format_get_nr_components(f) >= 3 &&
          !vk_format_is_int(f))
         t = (struct g4p_target_fmt){ 49 << 16 | 8, 1, .raw16 = true, .slot = G4P_SLOT_R001 };
      break;
   }
   return t;
}

/*
 * 2026-11-29: a wide image's target (common/pvr_apple_wide.h, stream tail flags bit 4): 32-bit pixels, the value in
 * the low bytes. The 32-bit format's word (R8 integers as RGBA8UI raw, R16 integers as RG16UI raw, R16F as RG16F, R8
 * as RGBA8), with the narrow format's output registers (what the shader writes; the rest of the pixel is never
 * read). Other formats keep their own form.
 */
static struct g4p_target_fmt g4p_target_format_wide(VkFormat f, bool wide)
{
   const struct g4p_target_fmt narrow = g4p_target_format(f);
   if (!wide)
      return narrow;
   switch (f) {
   case VK_FORMAT_R8_UNORM:
   case VK_FORMAT_R8_UINT:
   case VK_FORMAT_R8_SINT:
   case VK_FORMAT_R16_UINT:
   case VK_FORMAT_R16_SINT:
   case VK_FORMAT_R16_SFLOAT: {
      const enum pipe_format w = pvr_apple_wide_as(vk_format_to_pipe_format(f));
      if (w == PIPE_FORMAT_NONE)
         return narrow;
      struct g4p_target_fmt t = g4p_target_format(vk_format_from_pipe_format(w));
      t.regs = narrow.regs;
      t.mrt = false;
      return t;
   }
   default:
      return narrow;
   }
}

/* 9.69: a colour target of a multi-target end of tile */
struct g4p_mrt_target {
   VkFormat fmt;
   uint64_t addr;
   uint32_t word; /* end-of-tile format word: pack mode << 16 | conversion */
   unsigned regs; /* output registers */
   unsigned reg;  /* first output register */
   bool swap;     /* red / blue swapped (BGRA) */
   uint32_t slot; /* the channel selectors (0: RGBA / BGRA by swap) */
   bool raw16;    /* a 16-bit packed format, packed by the shader (565 / 5551 / 4444) */
   bool packed;   /* packed by the shader into one raw register in the format's layout (pack8) */
};

/* the formats a multi-target end of tile takes (their single-target words, pvr_g4p.c / 9.67) */
static bool g4p_mrt_format(struct g4p_mrt_target *t)
{
   const struct g4p_target_fmt f = g4p_target_format(t->fmt);
   t->word = f.word;
   t->regs = f.regs;
   t->slot = f.slot;
   t->raw16 = f.raw16;
   t->packed = false;
   /* every format of the single-target table (the compiler's rule: common/pvr_apple_mrt.h) */
   return f.mrt || (f.regs);
}

/*
 * 2026-12-18: a target's clear in its output registers, from Mesa's words for it (pvr_get_hw_clear_color(): RGBA
 * in the target's accumulation format, in RGBA order whatever the format's). The registers as the fragment shader
 * fills them (pco_nir_pvfio.c): integers and 32-bit channels as Mesa packs them; 16-bit packed formats (565 / 5551 /
 * 4444) and pack8 targets in the format's own layout; the others f16 pairs in RGBA order (sRGB encoded: the PBE does
 * not encode, 9.67). The BGRA swap is the slot word's (an earlier swap here gave rgb8 red and blue swapped). Returns
 * the registers set (0: not handled).
 */
static unsigned g4p_mrt_clear_regs(const struct g4p_mrt_target *t, const uint32_t *w, unsigned words, uint32_t *r)
{
   const enum pipe_format pf = vk_format_to_pipe_format(t->fmt);
   const enum pvr_pbe_accum_format acc = pvr_rogue_get_pbe_accum_format(t->fmt);
   if (pf == PIPE_FORMAT_NONE || !t->regs || t->regs > 4)
      return 0;
   if (util_format_is_pure_integer(pf) || acc == PVR_PBE_ACCUM_FORMAT_F32 || acc == PVR_PBE_ACCUM_FORMAT_UINT32 ||
       acc == PVR_PBE_ACCUM_FORMAT_SINT32) {
      if (t->regs > words)
         return 0;
      memcpy(r, w, 4 * t->regs);
      return t->regs;
   }
   float c[4] = { 0, 0, 0, 1 };
   const uint8_t *b8 = (const uint8_t *)w;
   const uint16_t *b16 = (const uint16_t *)w;
   const unsigned nc = MIN2(4, util_format_get_nr_components(pf));
   for (unsigned i = 0; i < 4 && i < 4 * words; i++) {
      switch (acc) {
      case PVR_PBE_ACCUM_FORMAT_U8: c[i] = b8[i] / 255.0f; break;
      case PVR_PBE_ACCUM_FORMAT_S8: c[i] = MAX2((int8_t)b8[i] / 127.0f, -1.0f); break;
      case PVR_PBE_ACCUM_FORMAT_U16: if (2 * i < 4 * words) c[i] = b16[i] / 65535.0f; break;
      case PVR_PBE_ACCUM_FORMAT_S16: if (2 * i < 4 * words) c[i] = MAX2((int16_t)b16[i] / 32767.0f, -1.0f); break;
      case PVR_PBE_ACCUM_FORMAT_F16: if (2 * i < 4 * words) c[i] = _mesa_half_to_float(b16[i]); break;
      default: return 0;
      }
   }
   /* channels the accumulation words do not hold (Mesa sizes them by the format's components) */
   for (unsigned i = nc; i < 4; i++)
      c[i] = i == 3 ? 1.0f : 0.0f;
   if (t->raw16 || t->packed) {
      uint32_t v = 0;
      util_format_pack_rgba(pf, &v, c, 1);
      r[0] = v;
      return 1;
   }
   if (util_format_is_srgb(pf))
      for (unsigned i = 0; i < 3; i++)
         c[i] = util_format_linear_to_srgb_float(c[i]);
   r[0] = g4p_f16(c[0]) | (uint32_t)g4p_f16(c[1]) << 16;
   r[1] = g4p_f16(c[2]) | (uint32_t)g4p_f16(c[3]) << 16;
   return MIN2(t->regs, 2);
}

/*
 * 9.69: the multi-target store program (T40's USC), Apple's mrt2 shape (brkosebay's a8-passcap capture,
 * g5p_mrt_eot_usc_mode(), MIT) for n targets: target 0 `1c 01 00 70`, then per target `4c 04` and
 * `1c 01 00 71 <8k> 00` (its DMA block at dword 4k), the last one `1e`; the branch to the end at byte 64, padding,
 * the end. n = 1: Apple's one-target `1e 01 00 70`.
 */
static void g4p_mrt_eot(uint16_t w[33], unsigned n)
{
   uint8_t *b = (uint8_t *)w;
   unsigned o = 0;
   for (unsigned k = 0; k < n; k++) {
      const uint8_t op = k + 1 == n ? 0x1e : 0x1c;
      if (k) {
         b[o++] = 0x4c, b[o++] = 0x04;
         b[o++] = op, b[o++] = 0x01, b[o++] = 0x00, b[o++] = 0x71, b[o++] = (uint8_t)(8 * k), b[o++] = 0x00;
      } else {
         b[o++] = op, b[o++] = 0x01, b[o++] = 0x00, b[o++] = 0x70;
      }
   }
   const unsigned br = o; /* the branch: 00 01 <64 - its offset> 01 00 00 */
   b[o++] = 0x00, b[o++] = 0x01, b[o++] = (uint8_t)(64 - br), b[o++] = 0x01, b[o++] = 0x00, b[o++] = 0x00;
   for (; o < 64; o += 2)
      b[o] = 0x00, b[o + 1] = 0xc0;
   b[64] = 0x00, b[65] = 0x80;
}

/*
 * apple-g4p (9.69): the A8's VDM does not follow a stream link with return (bit 28) and its STREAM_RETURN: a draw
 * in a secondary command buffer, linked that way, hung the TA (Vulkan binding_model.shader_access.secondary_cmd_buf
 * 58 device losses; g4pvk G4PVK_SEC=1: the same blocks as inline, only behind the call). Before each render the call
 * becomes a plain link and the callee's return a plain link back (the return is the last dword of its stream
 * buffer, which keeps a link's space after it). A callee can be called from several streams: its patched returns
 * are remembered and pointed at the current caller's continuation.
 */
/* (the list of patched returns is above g4p_vma_unmap, which forgets those of a mapping taken down) */

static void g4p_flatten_vdm_calls(struct g4p_winsys *g, uint64_t va0)
{
   uint64_t va = va0, ret[8];
   unsigned depth = 0;
   for (unsigned guard = 0; guard < 4096; guard++) {
      uint32_t *w = g4p_cpu_ptr(g, va);
      if (!w)
         return;
      const uint32_t t = w[0] >> 29;
      /* a patched return is a plain link still */
      if (depth && (t == 5 || (t == 4 && !(w[0] & (3U << 27)) && g4p_is_patched_return(va)))) {
         /* the callee's end: a link back to the caller's continuation */
         const uint64_t back = ret[--depth];
         if (t == 5)
            g4p_add_patched_return(va);
         w[0] = 4U << 29 | (uint32_t)((back >> 32) & 0xff);
         w[1] = (uint32_t)back & ~3U;
         va = back;
         continue;
      }
      unsigned k = 1;
      if (t == 0) k = 2;
      else if (t == 1) k = 3;
      else if (t == 2) k = 1 + ((w[0] >> 28) & 1) + ((w[0] >> 27) & 1) + 3 * ((w[0] >> 26) & 1);
      else if (t == 3) k = 1 + ((w[0] >> 28) & 1) + ((w[0] >> 27) & 1) + ((w[0] >> 26) & 1) + ((w[0] >> 25) & 1) + ((w[0] >> 24) & 1);
      else if (t == 4) k = 2 + 2 * ((w[0] >> 27) & 1);
      else if (t == 5 || t == 6 || t == 7)
         return;
      if (t == 4) {
         const uint64_t to = (uint64_t)(w[0] & 0xff) << 32 | (w[1] & ~3U);
         if ((w[0] >> 28) & 1) {
            if (depth >= ARRAY_SIZE(ret) || ((w[0] >> 27) & 1))
               return; /* nested too deep, or a conditional call: left as recorded */
            ret[depth++] = va + 4 * k;
            w[0] &= ~(1U << 28);
         } else if (depth) {
            /* a plain link inside a callee: a buffer extension, or a call already flattened: follow it */
         }
         va = to;
         continue;
      }
      va += 4 * k;
   }
}

static VkResult g4p_render_submit(const struct pvr_winsys_render_ctx *ctx,
                                  const struct pvr_winsys_render_submit_info *info,
                                  const struct pvr_device_info *dev_info, struct vk_sync *signal_sync_geom,
                                  struct vk_sync *signal_sync_frag)
{
   struct pvr_winsys *ws = ctx->ws;
   struct g4p_rt_dataset *rt = to_g4p_rt(info->rt_dataset);
   uint32_t ta[APPLE_G4P_TA_CMD_SIZE / 4] = { 0 }, td[APPLE_G4P_3D_CMD_SIZE / 4] = { 0 };
   /* 2026-12-21: the shared state (static_map, the scratch) is rewritten below: the render in flight first */
   VkResult drained = g4p_render_drain(to_g4p_ws(ws));
   if (drained != VK_SUCCESS)
      return drained;
   /*
    * 9.69: the render's size clipped to the first target's (Mesa's PBE REG_WORD1 maxclip, read ahead from the
    * fragment stream): a render into a small level of a larger framebuffer stored tiles past the level (MMU fault,
    * GLES3.1 copy_image ..._to_texture3d: 65x65 renders into a 1x1 level).
    */
   uint32_t w0 = rt->width, h0 = rt->height;
   {
      const unsigned at = KMD_STREAM_HDR_DWORDS + 12 + (PVR_HAS_FEATURE(dev_info, requires_fb_cdc_zls_setup) ? 2 : 0);
      if (4 * (at + 4) <= info->fragment.fw_stream_len) {
         const uint32_t *f = (const uint32_t *)info->fragment.fw_stream + at;
         const uint64_t r0 = (uint64_t)f[1] << 32 | f[0], r1 = (uint64_t)f[3] << 32 | f[2];
         if (r0 || r1) {
            w0 = MIN2(w0, (uint32_t)((r1 >> 32) & 0x3fff) + 1);
            h0 = MIN2(h0, (uint32_t)(r1 & 0x3fff) + 1);
            if (g4p_opt(WSIDBG) && (w0 != rt->width || h0 != rt->height))
               mesa_loge("g4p: render clipped to %ux%u (framebuffer %ux%u)", w0, h0, rt->width, rt->height);
         }
      }
   }
   const uint32_t w = w0, h = h0, tx = DIV_ROUND_UP(w, 32), ty = DIV_ROUND_UP(h, 32);
   const uint32_t mx = tx > 16 ? ALIGN_POT(tx, 16) : 16, my = ty > 16 ? ALIGN_POT(ty, 16) : 16;
   const uint64_t scr = rt->scratch_va;
   const uint32_t sbase = (uint32_t)(G4P_STATIC_VA - G4P_CODE_BASE);
   struct stream_cursor c;
   struct vk_sync *waits[2] = { info->geometry.wait, info->fragment.wait };
   struct vk_sync *signals[2] = { signal_sync_geom, signal_sync_frag };
   if (g4p_opt(RENDERLOG)) {
      static unsigned nrender;
      mesa_loge("g4p: render %u: %ux%u, geometry stream %u words, fragment stream %u words", nrender++, w, h,
                info->geometry.fw_stream_len / 4, info->fragment.fw_stream_len / 4);
   }
   uint64_t vdm_stream, zlsctl, zload, sload, oclqry, scissor, dbias, pds_bgnd[3], pr_bgnd[3];
   uint64_t pbe[PVR_MAX_COLOR_ATTACHMENTS][ROGUE_NUM_PBESTATE_REG_WORDS];
   uint32_t pixel_output_ctrl, bgobjdepth, bgobjvals, eot_info, eot_data;
   VkResult result;

   /* geometry stream: header, VDM_CTRL_STREAM_BASE, TPU border colours, PPP_CTRL, TE_PSG, VDM PDS state, view */
   c.p = (const uint32_t *)info->geometry.fw_stream + KMD_STREAM_HDR_DWORDS;
   vdm_stream = rd64(&c);

   /* fragment stream (pvr_frag_state_stream_init) */
   c.p = (const uint32_t *)info->fragment.fw_stream + KMD_STREAM_HDR_DWORDS;
   scissor = rd64(&c); /* ISP_SCISSOR_BASE */
   dbias = rd64(&c);   /* ISP_DBIAS_BASE */
   oclqry = rd64(&c);
   zlsctl = rd64(&c);
   if (g4p_opt(DEBUG) && strstr(g4p_opt(DEBUG), "noscbase"))
      scissor = dbias = 0;
   if (!scissor)
      scissor = scr + SCR_68;
   if (!dbias)
      dbias = scr + SCR_70;
   zload = rd64(&c);
   sload = rd64(&c);
   if (PVR_HAS_FEATURE(dev_info, requires_fb_cdc_zls_setup))
      rd64(&c);
   memcpy(pbe, c.p, sizeof(pbe));
   c.p += sizeof(pbe) / 4;
   rd64(&c); /* TPU_BORDER_COLOUR_TABLE_PDM */
   for (unsigned i = 0; i < 3; i++)
      pds_bgnd[i] = rd64(&c);
   for (unsigned i = 0; i < 3; i++)
      pr_bgnd[i] = rd64(&c);
   const uint32_t *clear_regs = c.p;
   c.p += USC_CLEAR_REGISTER_DWORDS;
   pixel_output_ctrl = rd32(&c);
   const uint32_t mesa_poc = pixel_output_ctrl;
   /*
    * 2026-12-20: the render's outputs pass register 3 (Mesa's USC_PIXEL_OUTPUT_CTRL width 8REGISTERS = 2, from every
    * colour output of the render, stored or not). G4P_NOPOC8=1: ignored (old).
    */
   const bool mesa_poc8 = (pixel_output_ctrl & 3) == 2 && !g4p_opt(NOPOC8);
   bgobjdepth = rd32(&c);
   bgobjvals = rd32(&c);
   const uint32_t isp_aa = rd32(&c); /* ISP_AA: mode = log2(samples) */
   rd32(&c); /* ISP_CTL */
   eot_info = rd32(&c);
   if (PVR_HAS_FEATURE(dev_info, cluster_grouping))
      rd32(&c);
   rd32(&c); /* VIEW_IDX */
   eot_data = rd32(&c);
   (void)eot_info;
   /* the first emit's PBE state words, appended by Mesa (frag_stream_pbe_state_tail) */
   uint32_t pbe_state[2] = { 0 }, pbe_flags = 0, load_shareds = 0, load_temps = 0;
   /* 9.69: the second colour target (Mesa's second tail record; used with G4P_MRT=1, still experimental) */
   uint32_t pbe_staten[3][2] = { { 0 } }, pbe_flagsn[3] = { 0 };
   unsigned nextra = 0;
   uint32_t pbe_packed = 0; /* 2026-12-27: bit per target: one register, the shader's packed raw word */
   uint64_t load_usc = 0;
   bool have_state = false;
   {
      const uint32_t *f = (const uint32_t *)info->fragment.fw_stream;
      const unsigned n = info->fragment.fw_stream_len / 4;
      /* Mesa may append quirk extension words after it: look in the last few words */
      for (unsigned i = n >= 40 ? n - 40 : 0; i + 4 <= n && !have_state; i++)
         if (f[i] == (0x47345000U | 3U)) {
            pbe_state[0] = f[i + 1];
            pbe_state[1] = f[i + 2];
            pbe_flags = f[i + 3];
            have_state = true;
            if ((pbe_flags & 2) && i + 8 <= n) {
               load_usc = (uint64_t)f[i + 5] << 32 | f[i + 4];
               load_shareds = f[i + 6];
               load_temps = f[i + 7];
            }
         }
      for (unsigned i = n >= 40 ? n - 40 : 0; i + 4 <= n; i++)
         if (f[i] == (0x47345000U | 4U)) {
            pbe_staten[0][0] = f[i + 1];
            pbe_staten[0][1] = f[i + 2];
            pbe_flagsn[0] = f[i + 3];
            nextra = MAX2(nextra, 1);
         } else if (f[i] == (0x47345000U | 5U) || f[i] == (0x47345000U | 6U)) {
            const unsigned k = (f[i] & 0xf) - 4;
            pbe_staten[k][0] = f[i + 1];
            pbe_staten[k][1] = f[i + 2];
            pbe_flagsn[k] = f[i + 3];
            nextra = MAX2(nextra, k + 1);
         } else if (f[i] == (0x47345000U | 7U)) {
            pbe_packed = f[i + 1];
         }
   }

   /*
    * 9.69: a linear target the A8's PBE cannot store (Mesa's flag: rows not 16-byte multiples or a base not 64-byte
    * aligned, e.g. a 1x1 RG8 mip level): the render is not run (it hung the GPU, MMU fault) and its syncs signalled.
    * G4P_STOREALL=1: run it anyway.
    */
   if (have_state && (pbe_flags & 8) && !g4p_opt(STOREALL)) {
      mesa_logw_once("apple-g4p: renders into targets the A8 cannot store (row pitch / alignment) are skipped");
      VkResult r = g4p_wait_syncs(ws, waits, 2);
      if (r != VK_SUCCESS)
         return r;
      g4p_signal_syncs(ws, signals, 2);
      return VK_SUCCESS;
   }

   /*
    * 2026-11-28: 4x MSAA (G4P_MSAA=1 advertises it; re/MSAA-A8.md, every captured 4x pass generated word for word by
    * g4prender.py): TE_AA, the sample positions, ISP_AA, the macrotile y doubled, region sizes x 4, ISP_CTL, the
    * firmware flags, the end of tile at sample rate, the PBE's box-filter resolve (slot sets 1 and 2), no cover draw
    */
   const bool ms4 = (isp_aa & 3) == 2;
   /* TA command body (9.03, 9.10; the kernel fills the firmware words) */
   w32(ta, 0x004, 2);
   w32(ta, 0x028, 0x1e3ce508);
   w32(ta, 0x02c, 0x1e3ce508);
   w64(ta, 0x030, scr + SCR_TB);
   w64(ta, 0x038, scr + SCR_38);
   w32(ta, 0x048, ms4 ? 0xeaa26e26 : 0x88);
   if (ms4)
      w32(ta, 0x040, 5); /* TE_AA: 4x (2 x 2 with the A8's two samples per pixel) */
   w64(ta, 0x050, scr + SCR_50 + 0x3200);
   w64(ta, 0x058, scr + SCR_50 + 0x3010);
   w32(ta, 0x060, 0x22000802);
   w32(ta, 0x064, 0x14005);
   w32(ta, 0x068, sbase + ST_TA_CODE);
   w32(ta, 0x070, sbase + ST_TA_DATA);
   w32(ta, 0x074, sbase + ST_TA_CODE + 0x10);
   w32(ta, 0x078, 0x20800802);
   w32(ta, 0x07c, 0x14021);
   w32(ta, 0x080, sbase + ST_TA_CODE);
   w32(ta, 0x088, sbase + ST_TA_DATA);
   w32(ta, 0x08c, sbase + ST_TA_CODE + 0x10);
   w32(ta, 0x090, sbase + ST_TA_TASK);
   w64(ta, 0x0a0, vdm_stream); /* VDM_CTRL_STREAM_BASE */
   g4p_flatten_vdm_calls(to_g4p_ws(ws), vdm_stream);
   if (g4p_opt(VDMDUMP)) {
      /* debug (9.69): Mesa's VDM control stream block by block, links (and their returns) followed */
      uint64_t va = vdm_stream, ret[8];
      unsigned depth = 0;
      for (unsigned guard = 0; guard < 400; guard++) {
         const uint32_t *w = g4p_cpu_ptr(to_g4p_ws(ws), va);
         if (!w) {
            mesa_loge("g4p vdm: %#" PRIx64 " not readable", va);
            break;
         }
         const uint32_t t = w[0] >> 29;
         unsigned k = 1;
         static const char *const names[8] = { "ppp", "pds", "vdm", "index", "link", "return", "terminate", "?7" };
         if (t == 0) k = 2;
         else if (t == 1) k = 3;
         else if (t == 2) k = 1 + ((w[0] >> 28) & 1) + ((w[0] >> 27) & 1) + 3 * ((w[0] >> 26) & 1);
         else if (t == 3) k = 1 + ((w[0] >> 28) & 1) + ((w[0] >> 27) & 1) + ((w[0] >> 26) & 1) + ((w[0] >> 25) & 1) + ((w[0] >> 24) & 1);
         else if (t == 4) k = 2 + 2 * ((w[0] >> 27) & 1);
         char line[160];
         int o = snprintf(line, sizeof(line), "g4p vdm: %*s%#" PRIx64 " %-9s", 2 * depth, "", va, names[t]);
         for (unsigned u = 0; u < k && o < (int)sizeof(line) - 10; u++)
            o += snprintf(line + o, sizeof(line) - o, " %08x", w[u]);
         mesa_loge("%s", line);
         if (t == 1) { /* the two PDS segments' first words (code window offsets) */
            for (unsigned g = 1; g < 3; g++) {
               const uint32_t *pw = g4p_cpu_ptr(to_g4p_ws(ws), G4P_CODE_BASE + (w[g] & ~0xfu));
               for (unsigned u = 0; pw && u < 32; u += 8) {
                  int q = snprintf(line, sizeof(line), "g4p vdm:   pds%u+%02x", g, 4 * u);
                  for (unsigned v = u; v < u + 8; v++)
                     q += snprintf(line + q, sizeof(line) - q, " %08x", pw[v]);
                  mesa_loge("%s", line);
               }
            }
         }
         if (t == 0) { /* the PPP state block's words (count w0 bits 8.., address msb w0 bits 0..7, lsb w1) */
            const uint32_t *pw = g4p_cpu_ptr(to_g4p_ws(ws), (uint64_t)(w[0] & 0xff) << 32 | w[1]);
            const unsigned n = MIN2((w[0] >> 8) & 0xfff, 64);
            for (unsigned u = 0; pw && u < n; u += 8) {
               int q = snprintf(line, sizeof(line), "g4p vdm:   ppp+%02x", 4 * u);
               for (unsigned v = u; v < MIN2(u + 8, n); v++)
                  q += snprintf(line + q, sizeof(line) - q, " %08x", pw[v]);
               mesa_loge("%s", line);
            }
         }
         if (t == 6)
            break;
         if (t == 4) {
            const uint64_t to = (uint64_t)(w[0] & 0xff) << 32 | (w[1] & ~3U);
            if ((w[0] >> 28) & 1) {
               if (depth < ARRAY_SIZE(ret))
                  ret[depth++] = va + 4 * k;
            }
            va = to;
            continue;
         }
         if (t == 5) {
            if (!depth)
               break;
            va = ret[--depth];
            continue;
         }
         va += 4 * k;
      }
   }
   w32(ta, 0x3ac, 0x88);
   w32(ta, 0x3b0, 2);
   w32(ta, 0x3b4, (ALIGN_POT(w, 16) - 1) | (h - 1) << 16);
   w32(ta, 0x3b8, (tx - 1) | (ty - 1) << 12); /* TE_SCREEN */
   w32(ta, 0x3bc, mx << 16 | mx << 8 | mx * 3 / 4); /* TE_MTILE1 */
   w32(ta, 0x3c0, my << 16 | my << 8 | my * 3 / 4); /* TE_MTILE2 */
   w32(ta, 0x3c4, mx * my / 16);
   w32(ta, 0x3c8, 0x22000);
   w64(ta, 0x44c, scr + SCR_38);
   /*
    * the +0x038 area's span (above); never below the 0x8000 every render had before (G4P_SPAN8000=1: always
    * 0x8000, the old value)
    */
   {
      const uint32_t span = 8 * (g4p_tile_morton(tx - 1, ty - 1) + 1);
      assert(span <= SCR_38_SIZE);
      w32(ta, 0x454, g4p_opt(SPAN8000) ? 0x8000 : MAX2(0x8000u, ALIGN_POT(span, 0x1000)));
   }
   w32(ta, 0x460, 0xc0);
   w64(ta, 0x470, scr + SCR_50);
   w64(ta, 0x490, scr + SCR_50 + 0x3200);
   w32(ta, 0x540, 0xf);
   w32(ta, 0x558, 0x290);

   /* 3D command body (9.03-9.05, 9.16) */
   w32(td, 0x000, 1);
   w32(td, 0x004, 2);
   w32(td, 0x010, 0x140);
   w64(td, 0x020, scr + SCR_TB);
   w32(td, 0x028, ms4 ? 0xeaa26e26 : 0x88);
   w32(td, 0x034, (mx / 4) << 16 | (my / 4) * (ms4 ? 2 : 1));
   w32(td, 0x038, 5 * mx * my / 16 * (ms4 ? 4 : 1));
   w32(td, 0x060, ms4 ? 0xeaa26e26 : 0x88);
   if (ms4) {
      w32(td, 0x030, 2); /* ISP_AA */
      w32(td, 0x0d0, 2);
      w32(td, 0x854, 1);
      w32(td, 0x85c, 1);
      w32(td, 0x868, 1);
   }
   w64(td, 0x068, scissor); /* ISP_SCISSOR_BASE (Rogue order before OCLQRY, 9.27) */
   w64(td, 0x070, dbias);   /* ISP_DBIAS_BASE */
   w64(td, 0x078, oclqry); /* ISP_OCLQRY_BASE */
   w64(td, 0x080, zlsctl); /* ISP_ZLSCTL */
   w64(td, 0x620, zlsctl);
   w64(td, 0x088, zload); /* ISP_ZLOAD_STORE_BASE */
   w64(td, 0x090, zload);
   w64(td, 0x628, zload);
   w64(td, 0x630, zload);
   w64(td, 0x638, zload);
   w64(td, 0x098, sload); /* ISP_STENCIL_LOAD_STORE_BASE */
   w64(td, 0x0a0, sload);
   w64(td, 0x648, sload);
   w64(td, 0x650, sload);
   w32(td, 0x0a8, 5 * mx * my / 64 * (ms4 ? 4 : 1));
   /* bring-up switches (9.23): G4P_DEBUG=nobg drops the background object, noeot the end-of-tile program */
   const char *dbg = g4p_opt(DEBUG);
   if (dbg && strstr(dbg, "nobg"))
      memset(pds_bgnd, 0, sizeof(pds_bgnd)), memset(pr_bgnd, 0, sizeof(pr_bgnd));
   if (dbg && strstr(dbg, "noeot"))
      eot_data = 0;
   /* the C9-proven values instead of Mesa's (9.03): no ZLS, background depth 1.0 / values 0x300, output width 2 */
   if (dbg && strstr(dbg, "defzls"))
      zlsctl = zload = sload = oclqry = 0;
   if (dbg && strstr(dbg, "defbgobj"))
      bgobjdepth = 0x3f800000, bgobjvals = 0x300;
   if (dbg && strstr(dbg, "defpoc"))
      pixel_output_ctrl = 2;
   if (dbg && strstr(dbg, "dump")) {
      mesa_loge("g4p: zls %#" PRIx64 " zload %#" PRIx64 " sload %#" PRIx64 " oclqry %#" PRIx64, zlsctl, zload, sload, oclqry);
      mesa_loge("g4p: bgnd %#" PRIx64 " %#" PRIx64 " %#" PRIx64 " pr %#" PRIx64, pds_bgnd[0], pds_bgnd[1], pds_bgnd[2], pr_bgnd[0]);
      mesa_loge("g4p: clear regs %08x %08x %08x %08x %08x %08x %08x %08x", clear_regs[0], clear_regs[1],
                clear_regs[2], clear_regs[3], clear_regs[4], clear_regs[5], clear_regs[6], clear_regs[7]);
      const uint32_t *eotd = g4p_cpu_ptr(to_g4p_ws(ws), G4P_CODE_BASE + eot_data);
      const uint32_t *bgd = g4p_cpu_ptr(to_g4p_ws(ws), G4P_CODE_BASE + (pds_bgnd[1] >> 32));
      for (unsigned k = 0; k < 2; k++) {
         const uint32_t *d = k ? bgd : eotd;
         if (d)
            mesa_loge("g4p: %s data %08x %08x %08x %08x %08x %08x %08x %08x %08x %08x %08x %08x %08x %08x %08x %08x",
                      k ? "bg" : "eot", d[0], d[1], d[2], d[3], d[4], d[5], d[6], d[7], d[8], d[9], d[10], d[11],
                      d[12], d[13], d[14], d[15]);
         else
            mesa_loge("g4p: %s data not CPU-mapped", k ? "bg" : "eot");
      }
      mesa_loge("g4p: pbe0 %#" PRIx64 " %#" PRIx64 " %#" PRIx64 " poc %#x bgdepth %#x bgvals %#x eot %#x/%#x stream %#" PRIx64,
                pbe[0][0], pbe[0][1], pbe[0][2], pixel_output_ctrl, bgobjdepth, bgobjvals, eot_info, eot_data, vdm_stream);
   }
   /* PDS_BGRND0 / 1 / 3 [M: BGRND1's texture data address goes to +0x0c0, as iOS's uniform table] */
   w64(td, 0x0b0, pds_bgnd[0]);
   w32(td, 0x0b8, (uint32_t)pds_bgnd[1]);
   w32(td, 0x0c0, (uint32_t)(pds_bgnd[1] >> 32));
   w64(td, 0x0c8, pds_bgnd[2]);
   w64(td, 0x5c0, pr_bgnd[0]);
   w32(td, 0x5c8, (uint32_t)pr_bgnd[1]);
   w32(td, 0x5d0, (uint32_t)(pr_bgnd[1] >> 32));
   w64(td, 0x5d8, pr_bgnd[2]);
   /* PBE: REG_WORD0 and REG_WORD1 per render target into the 16-byte slots (9.16) */
   for (unsigned i = 0; i < 8; i++) {
      static const unsigned slots[3] = { 0x118, 0x4c0, 0x540 };
      for (unsigned s = 0; s < 3; s++) {
         if (pbe[i][0] || pbe[i][1]) {
            /* 4x: slot set 3 without the resolve's downscale (PBE_WORD0 bit 56, Apple's B-msaa4) */
            w64(td, slots[s] + 0x10 * i, s == 2 && ms4 ? pbe[i][0] & ~(1ull << 56) : pbe[i][0]);
            w64(td, slots[s] + 0x10 * i + 8, pbe[i][1]);
         } else {
            w32(td, slots[s] + 0x10 * i, 0x40);
            w32(td, slots[s] + 0x10 * i + 12, 0x4000);
         }
      }
   }
   w32(td, 0x3a8, (mx / 4) << 16 | (my / 4) * (ms4 ? 2 : 1)); /* ISP_MTILE_SIZE */
   w32(td, 0x3ac, bgobjdepth);
   w32(td, 0x698, bgobjdepth);
   w32(td, 0x3b0, bgobjvals);
   w32(td, 0x69c, bgobjvals);
   w32(td, 0x3b8, 0x1f);
   w32(td, 0x3c4, 0x202);
   /* G4P_3C8=hex (probe, 2026-12-18): iOS 0x1500f with over four output registers (cap1218 mix4-*), 0x1700f else */
   w32(td, 0x3c8, g4p_opt(3C8) ? (uint32_t)strtoul(g4p_opt(3C8), NULL, 16) : ms4 ? 0x35007 : 0x1700f);
   w32(td, 0x3cc, 0x1fc);
   w32(td, 0x678, 0x202);
   w32(td, 0x68c, 0x202);
   w64(td, 0x498, dbias);
   w64(td, 0x4a8, scissor);
   /*
    * 9.24: the per-tile programs as Apple runs them (9.10), Apple-encoded and the winsys's own, fed with Mesa's
    * data: background = task block + one DOUTD of Mesa's clear-colour DMA; end of tile = PBE state block (built from
    * Mesa's PBE state / register words) loaded by three DOUTDs + the emit; the target program and the halt block.
    * Written as an r32 pass-through target: the background writes Mesa's packed colour as one 32-bit output.
    */
   if (have_state && !(dbg && strstr(dbg, "mesaeot"))) {
      struct g4p_winsys *g = to_g4p_ws(ws);
      uint8_t *m = g->static_map;
      const uint64_t base = G4P_STATIC_VA;
      const uint64_t addr = ((uint64_t)(pbe_state[1] & 0x3f) << 32 | pbe_state[0]) << 2;
      const uint32_t hi0 = (uint32_t)(pbe[0][0] >> 32);
      const bool linear = !(hi0 & 3);
      const uint32_t pitch_px = linear ? ((hi0 >> 2) & 0xffff) * 8 / 4 + 2 : 0; /* linestride = pitch / 8 - 1 */
      const uint64_t aw = (addr >> 2) << 16 | (linear ? pitch_px - 1 : 1) | (uint64_t)linear << 60;
      uint32_t *pb = (uint32_t *)(m + ST_PBE);
      uint32_t *t0 = (uint32_t *)(m + ST_T0), *t40 = (uint32_t *)(m + ST_T40);
      const uint64_t pbe_va = base + ST_PBE;

      bool rgba8 = false;
      /* 9.67: the target's format (Mesa's stream tail flags bits 8..31) and its output registers */
      const VkFormat fmt0 = (VkFormat)(pbe_flags >> 8);
      /*
       * 9.67: the end of tile's format word (PBE state +0x50, after the target address) is Rogue's PBE pack mode
       * << 16 | the conversion (2 normalised, 0 float), as brkosebay's A8 path writes it from the iPod captures
       * (OrchardLinux/mesa#18, pvr_arch_g5p.c, MIT; Apple: R8 0x002f0002, RG8 0x00230002, RGBA16F 0x000a0000,
       * RGB10A2 0x000e0002, R32F 0x00360000). fmt_regs: the output registers the pixel emits (1 for R / RG f16
       * pairs and R32F, 4 for RGBA32F); fmt_f32: the outputs are 32-bit floats.
       */
      const struct g4p_target_fmt tf0 = g4p_target_format_wide(fmt0, pbe_flags & 0x10);
      uint32_t fmt_word = tf0.word;
      unsigned fmt_regs = tf0.regs;
      bool fmt_f32 = tf0.raw32, fmt_raw16 = tf0.raw16;
      /*
       * 9.69: several targets (up to four; RGBA8 / BGRA8 UNORM two output registers each, R32 float / integer one;
       * at most four registers): each target's {address, format word, 0} block in the end of tile's DMA, the
       * multi-target store program (g4p_mrt_eot(), Apple's mrt2 shape), the outputs in target order.
       */
      struct g4p_mrt_target mt[4];
      const unsigned nt = 1 + nextra;
      /*
       * 2026-12-27: one stored target of a render with more outputs (the others not stored) too, when its registers do
       * not start at 0 or the render's pass register 3: the one-target form stored and loaded register 0
       * (suballocation.attachment_allocation.shrink.12, 13, 53, 55, 56). G4P_NOMRT1=1: the one-target form (old).
       */
      const bool mrt1 = !nextra && (pbe_flags & 0x80) && ((pbe_flags & 0x64) || mesa_poc8 || pbe_packed) && !g4p_opt(NOMRT1);
      bool mrtn = nextra || mrt1;
      unsigned mt_regs = 0;
      for (unsigned k = 0; mrtn && k < nt; k++) {
         mt[k].fmt = k ? (VkFormat)(pbe_flagsn[k - 1] >> 8) : fmt0;
         mt[k].swap = k ? pbe_flagsn[k - 1] & 1 : pbe_flags & 1;
         mt[k].addr = k ? ((uint64_t)(pbe_staten[k - 1][1] & 0x3f) << 32 | pbe_staten[k - 1][0]) << 2 : addr;
         mrtn = g4p_mrt_format(&mt[k]);
         if (mrt1) { /* a wide image's word and channels */
            mt[k].word = tf0.word;
            mt[k].slot = tf0.slot;
         }
         mt[k].reg = mt_regs;
         mt_regs += mt[k].regs;
      }
      /*
       * 2026-11-28: RGBA8 / BGRA8 targets as the shader's packed raw word when the f16 pairs do not fit
       * (common/pvr_apple_mrt.h): RGBA8UI's word, one register.
       * 2026-12-27: which ones, from the render's layout. Worked out from the stored targets before: with a target not
       * stored the rest fitted as f16 pairs here and not in the shaders (attachment_allocation.grow.70).
       */
      bool t0_packed = false;
      if (mrtn && pbe_packed) {
         mt_regs = 0;
         for (unsigned k = 0; k < nt; k++) {
            if (pbe_packed & BITFIELD_BIT(k)) {
               t0_packed |= k == 0;
               mt[k].word = 0 << 16 | 8;
               mt[k].packed = true;
               mt[k].regs = 1;
               mt[k].slot = 0;
               mt[k].swap = false;
            }
            mt[k].reg = mt_regs;
            mt_regs += mt[k].regs;
         }
      }
      mrtn = mrtn && mt_regs <= pvr_apple_out_regs_max();
      /*
       * 2026-12-02 (common/pvr_apple_mrt.h): each target's first output register from the render's layout (Mesa's
       * tail flags bit 7, bits 5..6, 2), when every target has one and they neither overlap nor pass the eight: unused
       * colour slots or targets not stored between them. Same as the cumulative registers otherwise.
       */
      if (mrtn) {
         unsigned given[4], used = 0, end = 0;
         bool ok = true;
         for (unsigned k = 0; ok && k < nt; k++) {
            const uint32_t fl = k ? pbe_flagsn[k - 1] : pbe_flags;
            given[k] = ((fl >> 5) & 3) | ((fl >> 2) & 1) << 2; /* bit 2: the register's bit 2 (2026-12-18) */
            ok = (fl & 0x80) && given[k] + mt[k].regs <= pvr_apple_out_regs_max() &&
                 !(used & BITFIELD_RANGE(given[k], mt[k].regs));
            used |= ok ? BITFIELD_RANGE(given[k], mt[k].regs) : 0;
            end = MAX2(end, given[k] + mt[k].regs);
         }
         for (unsigned k = 0; ok && k < nt; k++) {
            if (given[k] != mt[k].reg && g4p_opt(WSIDBG))
               mesa_loge("g4p: target %u: first output register %u (render's layout; cumulative %u)", k, given[k],
                         mt[k].reg);
            mt[k].reg = given[k];
         }
         if (ok)
            mt_regs = end;
      }
      if (nextra && g4p_opt(WSIDBG))
         mesa_loge("g4p: %u colour targets, %u output registers%s", nt, mt_regs, mrtn ? " (multi-target end of tile)" : " (first only)");
      for (unsigned k = 0; nextra && g4p_opt(WSIDBG) && k < nt; k++)
         mesa_loge("g4p: target %u: state %08x %08x, reg words %016" PRIx64 " %016" PRIx64 " %016" PRIx64, k,
                   k ? pbe_staten[k - 1][0] : pbe_state[0], k ? pbe_staten[k - 1][1] : pbe_state[1], pbe[k][0], pbe[k][1],
                   pbe[k][2]);
      if (mrtn)
         fmt_regs = mt_regs;
      /* G4P_EOTEMITN=n (probe, 2026-12-18): the end of tile's emit count (iOS: up to 7, cap1218 d18-mrt-mix4-144) */
      if (g4p_opt(EOTEMITN))
         fmt_regs = (unsigned)atoi(g4p_opt(EOTEMITN)) & 0xf;
      const uint16_t emit0 = (uint16_t)(fmt_regs << 12 | 0x11c);
      memset(pb, 0, 0x88);
      pb[0] = linear ? 0xc0002d84 : 0xc0002d81; /* r32 (9.24) */
      pb[1] = (h - 1) << 16 | (w - 1) * 4;
      pb[2] = (uint32_t)aw;
      pb[3] = (uint32_t)(aw >> 32);
      pb[4] = 0xfff;
      pb[5] = 0x02022400;
      pb[8] = pb[11] = 0x3f800000;
      pb[18] = (uint32_t)addr;
      pb[19] = (uint32_t)(addr >> 32);
      /* bits 4..5: the first target's first output register too (2026-12-02, g4pvk 4 x R32F with G4P_PB20) */
      /*
       * 2026-12-02: a packed target 0 (pack8) stores the shader's raw word as the other packed targets do (its f16-pair
       * word stored zeros: CTS renderpass1 unused_clear_attachments with four RGBA8 targets).
       */
      const uint32_t t0_word = mrtn && t0_packed ? mt[0].word : fmt_word;
      pb[20] = g4p_opt(PB20) ? (uint32_t)strtoul(g4p_opt(PB20), NULL, 0)
                                  : t0_word | (mrtn ? mt[0].reg << 4 : 0);
      if (g4p_opt(PB21))
         pb[21] = (uint32_t)strtoul(g4p_opt(PB21), NULL, 0);
      for (unsigned k = 1; mrtn && k < nt; k++) {
         pb[18 + 4 * k] = (uint32_t)mt[k].addr;
         pb[19 + 4 * k] = (uint32_t)(mt[k].addr >> 32);
         /*
          * bits 4..6: the target's first output register (g4pvk MRT=4: four R32F targets 4096 / 4096 each with
          * 1 << 4, 2 << 4, 3 << 4; Apple's mrt2 RGBA8 word 0x122 is 1 << 8 | 2 << 4 | 2, 1 its index).
          */
         /*
          * 2026-12-18: bits 8..9 are the target's index (tools/gl/g4pglmrt, every value of the field for the last
          * target of ten layouts: only k stored right in each; the 0x100 below was k for the usual second target). A
          * wrong one stores the first register or 16 bits only (r32ui r32ui rgba32ui: 3001 0 0 1.0), or nothing.
          * G4P_PBW100OLD=1: 0x100 for two-register targets, as before.
          */
         pb[20 + 4 * k] = mt[k].word | mt[k].reg << 4 |
                          (g4p_opt(PBW100OLD) ? (mt[k].regs == 2 ? 0x100 : 0) : k << 8);
         /* G4P_PBX1=bits, G4P_PBXK=k (probe, 2026-12-18): bits XOR-ed into target k's (1) format word */
         if (g4p_opt(PBX1) && k == (g4p_opt(PBXK) ? (unsigned)atoi(g4p_opt(PBXK)) : 1))
            pb[20 + 4 * k] ^= (uint32_t)strtoul(g4p_opt(PBX1), NULL, 0);
      }
      for (unsigned k = 0; mrtn && k < nt && g4p_opt(WSIDBG); k++)
         mesa_loge("g4p: target %u: format word %08x (reg %u, %u regs, t0 packed %d)", k, pb[20 + 4 * k], mt[k].reg,
                   mt[k].regs, t0_packed);
      if (mrtn) {
         uint16_t tau2[33];
         g4p_mrt_eot(tau2, nt);
         memcpy(m + ST_TAU2, tau2, sizeof(tau2));
      }
      const uint32_t t0w[12] = { (uint32_t)pbe_va, (uint32_t)(pbe_va >> 32), (uint32_t)(pbe_va + 0x10),
                                 (uint32_t)((pbe_va + 0x10) >> 32), (uint32_t)(pbe_va + 0x20),
                                 (uint32_t)((pbe_va + 0x20) >> 32), 0x10000004, 0, 0x10008004, 0, 0x90010006, 0 };
      memcpy(t0, t0w, sizeof(t0w));
      const uint32_t t40w[8] = { (uint32_t)(pbe_va + 0x48), (uint32_t)((pbe_va + 0x48) >> 32),
                                 mrtn ? 0x90000000 | 4 * nt : 0x90000004, 0, sbase + (mrtn ? ST_TAU2 : ST_TAU), 0x10,
                                 0, 0 };
      memcpy(t40, t40w, sizeof(t40w));
      __sync_synchronize();

      /* Mesa's background data: {address (flags in bits 62..63), DMA control}: the address bits only (iOS's form) */
      uint32_t bg_data = (uint32_t)(pds_bgnd[1] >> 32);
      const uint32_t *mbg = g4p_cpu_ptr(g, G4P_CODE_BASE + bg_data);
      /*
       * 9.69: no background data (a render that neither clears nor loads, e.g. Zink's PBO upload into an RGBA8I
       * texture): it read address 0 (MMU fault, hung GPU, GLES3 teximage2d_pbo.rgba8i). It runs as a clear to zero
       * from a static zero block, so the target's words are set up as for any clear (GLES3 fragment_out.*, fbo.*:
       * otherwise the tile starts as garbage). For every size: without it a render under one tile row high and wider
       * than one tile ran the previous job's background program, and its texture samples read (0, 0, 0, 1.0) (Zink's
       * R32UI readback, the GLES shader executor's vertex cases: tools/gl/g4pglpts PTS_SAMPLE). It was limited to other
       * sizes (11-26) for NaN in the precision tests' 516 x 1 / 8192 x 2 targets; now one value in 13632 of five of
       * them (sign / acos / frexp / outerproduct), against 150 cases gained.
       */
      uint32_t zero_mbg[4];
      const bool zero_bg = !mbg && !bg_data && !load_usc;
      if (!mbg && !bg_data && !load_usc && g4p_opt(BGDBG))
         mesa_loge("g4p: render without background: flags %x state %d bgnd %016" PRIx64 " %016" PRIx64 " %016" PRIx64
                   " fmt %d %ux%u", pbe_flags, have_state, pds_bgnd[0], pds_bgnd[1], pds_bgnd[2], fmt0, w, h);
      if (zero_bg) {
         const uint64_t zva = G4P_STATIC_VA + ST_BGZERO;
         memset(m + ST_BGZERO, 0, 64);
         zero_mbg[0] = (uint32_t)zva;
         zero_mbg[1] = (uint32_t)(zva >> 32);
         zero_mbg[2] = 0x90000004;
         zero_mbg[3] = 0;
         mbg = zero_mbg;
      }
      if (g4p_opt(RENDERLOG))
         mesa_loge("g4p: render %ux%u isp_aa %u: %s", w, h, isp_aa & 3,
                   load_usc ? (mrtn ? "load (several targets)" : "load") : mbg ? "clear / background" : "no background");
      if (mbg) {
         uint32_t *bgd = (uint32_t *)(m + ST_BGD);
         const uint64_t src = ((uint64_t)mbg[1] << 32 | mbg[0]) & 0xffffffffffULL;
         const uint32_t *col = zero_bg ? (const uint32_t *)(m + ST_BGZERO) : g4p_cpu_ptr(g, src);
         bgd[0] = (uint32_t)src;
         bgd[1] = (uint32_t)(src >> 32);
         bgd[2] = (mbg[2] & ~0xfffu) | 4; /* iOS loads 4 dwords (T30: 0x90000004) */
         bgd[3] = 0;
         bg_data = sbase + ST_BGD;
         /* several targets (9.69): Mesa's load-op program below (it samples every loaded target, outputs in order) */
         /*
          * 2026-12-01: Apple's load program emits the sample as f16 pairs (or 32-bit words): wrong for targets whose
          * output registers hold something else, 8 / 16-bit integers (sampled as UNORM: Mesa's program converts them
          * back), 565 / 5551 / 4444 (packed) and sRGB (encoded by the program): Mesa's load-op program for those
          * (GLES3 fbo.color.clear 23 -> 33 of 36). G4P_APPLELOADALL=1: Apple's for every single target.
          */
         bool mesa_load_fmt = false;
         switch (fmt0) {
         case VK_FORMAT_R8_UINT: case VK_FORMAT_R8_SINT: case VK_FORMAT_R8G8_UINT: case VK_FORMAT_R8G8_SINT:
         case VK_FORMAT_R8G8B8A8_UINT: case VK_FORMAT_R8G8B8A8_SINT: case VK_FORMAT_R16_UINT: case VK_FORMAT_R16_SINT:
         case VK_FORMAT_R16G16B16A16_UINT: case VK_FORMAT_R16G16B16A16_SINT:
         /* 2026-12-20: RG16 integers too (renderpasses attachment.4.543: a loaded (1, 0) stored as (0, 0)) */
         case VK_FORMAT_R16G16_UINT: case VK_FORMAT_R16G16_SINT:
         case VK_FORMAT_R5G6B5_UNORM_PACK16: case VK_FORMAT_B5G6R5_UNORM_PACK16: case VK_FORMAT_R5G5B5A1_UNORM_PACK16:
         case VK_FORMAT_B5G5R5A1_UNORM_PACK16: case VK_FORMAT_A1R5G5B5_UNORM_PACK16: case VK_FORMAT_R4G4B4A4_UNORM_PACK16:
         case VK_FORMAT_B4G4R4A4_UNORM_PACK16: case VK_FORMAT_R8G8B8A8_SRGB: case VK_FORMAT_B8G8R8A8_SRGB:
         case VK_FORMAT_A8B8G8R8_SRGB_PACK32:
            mesa_load_fmt = !g4p_opt(APPLELOADALL);
            break;
         default:
            break;
         }
         /*
          * 2026-12-16: a twiddled volume's slice: Mesa's program (a 3D sample at the slice; Apple's samples 2D). The
          * load constants' image meta word 2 (PCO_IMAGE_META_Z_SLICE, after the 4 state dwords) is the slice's
          * normalised z then, 0 for every other load (pvr_arch_cmd_buffer.c pvr_setup_texture_state_words).
          */
         if (col && !zero_bg && !g4p_opt(NOTW3DSLICE) && col[4 + 2])
            mesa_load_fmt = true;
         /*
          * 2026-12-19: a 4x target: Mesa's program, per sample (pvr_usc.c: it fetches the running sample; below: the
          * task at the full rate). Apple's samples 2D once per pixel: a load, or a partial render's reload (the same
          * background), copied one sample into all four. G4P_NOMSLOAD=1: as before.
          */
         const bool ms_load = ms4 && !g4p_opt(NOMSLOAD);
         if (ms_load)
            mesa_load_fmt = true;
         if (load_usc && col && !mrtn && !mesa_load_fmt && !(dbg && strstr(dbg, "noload")) &&
             !(dbg && strstr(dbg, "mesaload"))) {
            /*
             * a render-pass load (9.62) with Apple's A8 load program (AGXMetalA8's bytes, as brkosebay's A8 Mesa path
             * carries them, g5p_mrt_load_usc_g4p(), MIT): the fragment position through the 2x3 matrix in common
             * dwords 8..13 (identity: pixel coordinates), a 2D sample of the texture state in dwords 0..3 with the
             * sampler in dwords 4..7 (00000fff 02022400: bit 17 of word 1 = unnormalised coordinates), emit of the f16
             * pair. One DMA of the 14 dwords from the static buffer; the texture state is the load constants' first
             * four dwords.
             */
            static const uint8_t apple_load[124] = {
               0x1c, 0x21, 0x00, 0x68, 0x4d, 0x00, 0x99, 0x01, 0x00, 0x01, 0x15, 0x81, 0x20, 0x01, 0x68, 0x04, 0x99, 0x01,
               0x04, 0x81, 0x01, 0x81, 0x30, 0x51, 0x48, 0x09, 0x70, 0x00, 0x99, 0x01, 0x00, 0x01, 0x15, 0x85, 0x20, 0x01,
               0x68, 0x04, 0x99, 0x01, 0x00, 0x81, 0x01, 0x81, 0x30, 0x51, 0x48, 0x09, 0x70, 0x00, 0x9e, 0x41, 0x02, 0x01,
               0xa5, 0x09, 0x00, 0x41, 0xb5, 0x01, 0x00, 0x41, 0x4c, 0x00, 0x9e, 0x41, 0x02, 0x01, 0xad, 0x01, 0x00, 0x41,
               0x84, 0x01, 0x4c, 0x00, 0x9a, 0x01, 0x04, 0x01, 0xa1, 0x89, 0x00, 0x41, 0xb1, 0x01, 0x00, 0x41, 0x4c, 0x00,
               0x9a, 0x01, 0x00, 0x01, 0xa9, 0x81, 0x00, 0x41, 0x88, 0x01, 0x4c, 0x00, 0x1a, 0x59, 0x00, 0x41, 0x00, 0x01,
               0x88, 0x01, 0x00, 0x01, 0x00, 0x80, 0x4d, 0x00, 0x1c, 0x21, 0x00, 0x09, 0x00, 0x82, 0x00, 0x80
            };
            memcpy(m + ST_LOAD_USC, apple_load, sizeof(apple_load));
            if (fmt_regs == 1) /* its final emit (bytes 116..117, `1c21`): one register (R / RG in the first pair) */
               m[ST_LOAD_USC + 117] = 0x11;
            /*
             * 9.69: 32-bit targets (R32F, RGBA32F, 32-bit integers): the sample (bytes 102..113) in its 32-bit
             * result form, byte 1 0x79 for 0x59 (brkosebay's sample_g4p(): Apple's R32F and RGBA8UI load
             * backgrounds; one register per channel), emitting fmt_regs registers. The narrow f16 form kept half of
             * each texel (G4PVK_LOAD: 12345678 -> 00005678).
             */
            if (fmt_f32) {
               assert(m[ST_LOAD_USC + 102] == 0x1a && m[ST_LOAD_USC + 103] == 0x59);
               m[ST_LOAD_USC + 103] = 0x79;
               m[ST_LOAD_USC + 117] = (uint8_t)(fmt_regs << 4 | 1);
            }
            memset(m + ST_LOAD_USC + sizeof(apple_load), 0, 0x80 - sizeof(apple_load));
            uint32_t *lc = (uint32_t *)(m + ST_LOADC);
            static const float ident[6] = { 1.0f, 0.0f, 0.0f, 1.0f, 0.0f, 0.0f };
            memcpy(lc, col, 16);
            lc[4] = 0x00000fff;
            lc[5] = 0x02022400;
            lc[6] = lc[7] = 0;
            memcpy(lc + 8, ident, sizeof(ident));
            const uint64_t lva = G4P_STATIC_VA + ST_LOADC;
            bgd[0] = (uint32_t)lva;
            bgd[1] = (uint32_t)(lva >> 32);
            bgd[2] = (mbg[2] & ~0xfffu) | 14;
            uint32_t *t = (uint32_t *)(m + ST_BG_TASK);
            t[0] = sbase + ST_LOAD_USC;
            t[1] = 0x10;
            const uint16_t eot2[] = { emit0, 0x0900, 0x8200, 0x8000 };
            memcpy(m + ST_EOT_USC, eot2, sizeof(eot2));
            rgba8 = true;
            load_shareds = 14;
            if (g4p_opt(WSIDBG))
               mesa_loge("g4p: render-pass load (Apple's program): texture state %08x %08x %08x %08x", lc[0], lc[1],
                         lc[2], lc[3]);
         } else if (load_usc && !(dbg && strstr(dbg, "noload"))) {
            /*
             * a render-pass load (9.62): Mesa's load-op program (Apple-encoded by pco: samples the target as a texture
             * at the pixel position, f16 pairs, emit) behind the winsys's task block, its whole constant block DMA'd
             */
            bgd[2] = mbg[2];
            /*
             * 2026-11-28 (tools/gl/g4pdemo: a reload after a compute or two-target pass came back as the clear colour,
             * even a constant-red program never showed): the constants DMA'd from the static buffer, as Apple's load
             * program's are, instead of from Mesa's buffer
             */
            /* debugging (2026-11-28): G4P_BGCLAMP=n: DMA / declare at most n shareds */
            if (g4p_opt(BGCLAMP) && load_shareds > strtoul(g4p_opt(BGCLAMP), NULL, 0)) {
               load_shareds = strtoul(g4p_opt(BGCLAMP), NULL, 0);
               bgd[2] = (mbg[2] & ~0xfffu) | load_shareds;
            }
            uint32_t *t = (uint32_t *)(m + ST_BG_TASK);
            t[0] = (uint32_t)(load_usc - G4P_CODE_BASE);
            /*
             * task word 1 (0x10 for the winsys's own programs): the load program (25 temporaries, reaching r24) came
             * out right with 1..7 and 0x17 / 0x47, wrong with 0x08 / 0x10 / 0x1c / 0x20 / 0x30 (9.62); taken as
             * temporaries / 4 in its low bits [M], at most 7 (28 temporaries) until the field is understood
             */
            /*
             * 2026-11-28 (tools/gl/g4pdemo, swept on the A8 with Mesa's 25-temporary load program): bit 4 makes the
             * task run at all (Apple's 0x10; with 1..7 alone the background never ran: the reload came back as the
             * clear colour), and the bits from 6 up give it temporaries (0x10 alone: registers above about r7 read
             * zero; 0x50 / 0x90 right, 0x110 right alone but hung the GPU after an MRT + compute sequence, 0x810 not):
             * one unit (0x40) covers 25 temporaries, taken as 32 per unit: 0x10 | ceil(temps / 32) << 6, at most 2.
             * G4P_BGT1=value: forced.
             */
            t[1] = g4p_opt(BGT1) ? strtoul(g4p_opt(BGT1), NULL, 0)
                                      : 0x10 | MIN2(DIV_ROUND_UP(MAX2(load_temps, 1u), 32), 2u) << 6 |
                                           (ms_load ? 0x4 : 0); /* 0x4: the full sample rate (the 4x end of tile's 0x14) */
            if (load_temps > 64)
               mesa_logw_once("apple-g4p: load program with %u temporaries (more than 64 not measured)", load_temps);
            if (dbg && strstr(dbg, "loadr9")) {
               /* debugging (2026-11-28): Mesa's load program with its r24 constant moved to r9 */
               const uint16_t *src16 = g4p_cpu_ptr(g, load_usc);
               uint16_t prog[256];
               unsigned n = 0, patched = 0;
               for (; src16 && n < 256; n++) {
                  prog[n] = src16[n];
                  if (n >= 1 && src16[n - 1] == 0x0198 && src16[n] == 0x0130)
                     prog[n] = 0x0112, patched++;
                  if (n >= 2 && src16[n - 2] == 0x0199 && (src16[n] >> 8) == 0x61 && src16[n + 1] == 0x0048)
                     prog[n] = (uint16_t)(0x2500 | (src16[n] & 0xff)), patched++;
                  if (n > 4 && src16[n] == 0x8000 && src16[n - 1] == 0x8200)
                     break;
               }
               memcpy(m + ST_BG_USC2, prog, 2 * (n + 1));
               t[0] = sbase + ST_BG_USC2;
               mesa_loge("g4p: loadr9: %u words patched", patched);
            }
            if (dbg && strstr(dbg, "loadconst")) {
               /* the load program's sample + output tail (from its offset 0x4c) at a constant (0.5, 0.5) */
               uint16_t prog[128];
               unsigned n = 0;
               const unsigned smpsh = strstr(dbg, "smp0") ? 0 : strstr(dbg, "smp4") ? 4 : 8;
               const unsigned sd = strstr(dbg, "dst2") ? 2 : 4, sc = sd == 2 ? 6 : 2; /* sample destination, coords */
               const float lcx = g4p_opt(LCX) ? atof(g4p_opt(LCX)) : 0.5f;
               const float lcy = g4p_opt(LCY) ? atof(g4p_opt(LCY)) : 0.5f;
               n += g4p_mov_imm(prog + n, (uint16_t)(0x0100 | 2 * sc), fui(lcx));
               n += g4p_mov_imm(prog + n, (uint16_t)(0x0100 | 2 * (sc + 1)), fui(lcy));
               /* sample sd..sd+3 = image (sh0) / sampler (sh8) at (sc, sc + 1) */
               const uint16_t smp[] = { (uint16_t)(0x391a | (smpsh / 4) << 14), (uint16_t)(0x4100 | 2 * sd), 0x0100,
                                        0x0188, (uint16_t)(0x0100 | 2 * sc), 0x8000, 0x004d };
               memcpy(prog + n, smp, sizeof(smp));
               n += ARRAY_SIZE(smp);
               if (strstr(dbg, "f16")) { /* the f16 result form (Apple's load program, 591a): r0 / r1 directly */
                  prog[n - 7] = (uint16_t)(0x191a | (smpsh / 4) << 14);
                  prog[n - 6] = 0x4100;
                  const uint16_t out16[] = { 0x211c, 0x0900, 0x8200, 0x8000 };
                  memcpy(prog + n, out16, sizeof(out16));
                  n += ARRAY_SIZE(out16);
                  memcpy(m + ST_BG_USC2, prog, 2 * n);
                  t[0] = sbase + ST_BG_USC2;
               }
               for (unsigned h = 0; !strstr(dbg, "f16") && h < 4; h++) { /* sd + h -> f16 half h of r8 / r9 */
                  const uint16_t pk[] = { 0x0189, (uint16_t)(0x0110 + h), (uint16_t)(0x01 | (0x01 | (sd + h) << 2) << 8),
                                          0x01a0, 0x0b44, 0x0070 };
                  memcpy(prog + n, pk, sizeof(pk));
                  n += ARRAY_SIZE(pk);
               }
               const uint16_t out[] = { 0x0198, 0x0100, 0x0120, 0x0154, 0x0038, 0x0198, 0x0102, 0x0124, 0x0154, 0x0038,
                                        0x211c, 0x0900, 0x8200, 0x8000 };
               if (!strstr(dbg, "f16")) {
               memcpy(prog + n, out, sizeof(out));
               n += ARRAY_SIZE(out);
               memcpy(m + ST_BG_USC2, prog, 2 * n);
               t[0] = sbase + ST_BG_USC2;
               }
            }
            if (dbg && strstr(dbg, "loadfc")) { /* the pixel position read, then red */
               uint16_t prog[32];
               unsigned n = 0;
               prog[n++] = 0x211c;
               prog[n++] = 0x6800;
               prog[n++] = 0x004d;
               n += g4p_mov_imm(prog + n, 0x0100, g4p_f16(1.0f));
               n += g4p_mov_imm(prog + n, 0x0102, (uint32_t)g4p_f16(1.0f) << 16);
               prog[n++] = 0x211c;
               prog[n++] = 0x0900;
               prog[n++] = 0x8200;
               prog[n++] = 0x8000;
               memcpy(m + ST_BG_USC2, prog, 2 * n);
               t[0] = sbase + ST_BG_USC2;
            }
            if (dbg && strstr(dbg, "loadred")) { /* the launch alone: a constant red program */
               uint16_t prog[32];
               unsigned n = 0;
               n += g4p_mov_imm(prog + n, 0x0100, g4p_f16(1.0f));
               n += g4p_mov_imm(prog + n, 0x0102, (uint32_t)g4p_f16(1.0f) << 16);
               prog[n++] = 0x211c;
               prog[n++] = 0x0900;
               prog[n++] = 0x8200;
               prog[n++] = 0x8000;
               memcpy(m + ST_BG_USC2, prog, 2 * n);
               t[0] = sbase + ST_BG_USC2;
            }
            const uint16_t eot2[] = { emit0, 0x0900, 0x8200, 0x8000 };
            memcpy(m + ST_EOT_USC, eot2, sizeof(eot2));
            rgba8 = true;
            if (g4p_opt(WSIDBG))
               mesa_loge("g4p: render-pass load: program %#" PRIx64 ", %u shareds, %u temps, DMA ctl %08x", load_usc,
                         load_shareds, load_temps, mbg[2]);
            if (g4p_opt(WSIDBG) && col)
               for (unsigned k = 0; k + 4 <= MIN2(load_shareds, 24u); k += 4)
                  mesa_loge("g4p:   load constants %2u: %08x %08x %08x %08x", k, col[k], col[k + 1], col[k + 2], col[k + 3]);
         } else if (col && !(dbg && strstr(dbg, "r32"))) {
            /* RGBA8 unorm packed (Mesa's clear colour) -> two moves of f16 pairs into the outputs, emit two */
            float c4[4];
            uint16_t prog[8 * 7 + 4]; /* eight registers, a move of up to seven halfwords each, and the emit */
            unsigned n = 0;
            /* 9.67: Mesa packs the clear colour in the target's format */
            enum pipe_format pf = fmt0 ? vk_format_to_pipe_format(fmt0) : PIPE_FORMAT_NONE;
            /* Mesa packs these clears in their f16 accumulation format (Rogue's PBE accum for 10 / 11-bit channels) */
            const bool clear_srgb = pf != PIPE_FORMAT_NONE && util_format_is_srgb(pf);
            const bool clear_f16 =
               fmt0 == VK_FORMAT_A2B10G10R10_UNORM_PACK32 || fmt0 == VK_FORMAT_B10G11R11_UFLOAT_PACK32 || clear_srgb;
            if (clear_f16)
               pf = PIPE_FORMAT_R16G16B16A16_FLOAT; /* sRGB too: linear f16 */
            if (pf != PIPE_FORMAT_NONE && util_format_is_float(pf) | util_format_is_unorm(pf) | util_format_is_snorm(pf)) {
               util_format_unpack_rgba(pf, c4, col, 1);
               const struct util_format_description *d = util_format_description(pf);
               float v[4];
               for (unsigned k = 0; k < 4; k++) /* the target's channel order back to RGBA */
                  v[k] = d->swizzle[k] <= PIPE_SWIZZLE_W ? c4[k] : d->swizzle[k] == PIPE_SWIZZLE_1 ? 1.0f : 0.0f;
               memcpy(c4, v, sizeof(v));
               if (clear_srgb) /* stored encoded (the PBE does not encode, 9.67) */
                  for (unsigned k = 0; k < 3; k++)
                     c4[k] = util_format_linear_to_srgb_float(c4[k]);
               /*
                * the slot word swaps red and blue back: undoing the target-order unpack above. Not for the f16
                * accumulation formats, unpacked in RGBA order (2026-12-10: Vulkan image_clearing
                * clear_color_attachment b8g8r8a8_srgb came out with red and blue swapped)
                */
               if ((pbe_flags & 1) && !clear_f16) {
                  const float t = c4[0];
                  c4[0] = c4[2];
                  c4[2] = t;
               }
            } else {
               for (unsigned k = 0; k < 4; k++)
                  c4[k] = ((*col >> (8 * k)) & 0xff) / 255.0f;
            }

            if (fmt_raw16) { /* Mesa packs this clear as RGBA8: packed to the target's 16-bit layout for the raw store */
               float rgba[4];
               uint16_t packed = 0;
               for (unsigned k = 0; k < 4; k++)
                  rgba[k] = ((*col >> (8 * k)) & 0xff) / 255.0f;
               util_format_pack_rgba(vk_format_to_pipe_format(fmt0), &packed, rgba, 1);
               n += g4p_mov_imm(prog + n, 0x0100, packed);
            } else if (fmt_f32 && pf != PIPE_FORMAT_NONE && util_format_is_pure_integer(pf)) {
               /* 9.69: 32-bit integer targets: Mesa's packed clear words are the values, one register per channel */
               for (unsigned k = 0; k < fmt_regs; k++)
                  n += g4p_mov_imm(prog + n, (uint16_t)(0x0100 | 2 * k), col[k]);
            } else if (fmt_f32) { /* 32-bit outputs: one register per channel */
               for (unsigned k = 0; k < fmt_regs; k++)
                  n += g4p_mov_imm(prog + n, (uint16_t)(0x0100 | 2 * k), fui(c4[k]));
            } else {
               n += g4p_mov_imm(prog + n, 0x0100, g4p_f16(c4[0]) | (uint32_t)g4p_f16(c4[1]) << 16);
               if (fmt_regs > 1)
                  n += g4p_mov_imm(prog + n, 0x0102, g4p_f16(c4[2]) | (uint32_t)g4p_f16(c4[3]) << 16);
            }
            if (mrtn) { /* 9.69: every target's clear (Mesa's packed words) in its output registers */
               n = 0;
               /*
                * 2026-12-18: Mesa packs each cleared target's words one after the other, its accumulation format's
                * size each (pvr_arch_cmd_buffer.c, pvr_get_hw_clear_color): RG32 2, RGBA32 4, RGBA8 1. Read as one
                * word per target, every target after a wide one got the wrong words (g4pglmrt MRT_CLEAR=1 rgba8ui
                * rg16ui rg32ui rg32i, GLES3 draw_buffers_indexed). A target with as many words as output registers
                * takes them as they are (32-bit channels, 16-bit pairs). G4P_MRTCLEAR1=1: one word each, as before.
                */
               unsigned cw = 0;
               for (unsigned k = 0; k < nt; k++) {
                  const unsigned words =
                     g4p_opt(MRTCLEAR1) ? 1 : MAX2(1, DIV_ROUND_UP(pvr_get_pbe_accum_format_size_in_bytes(mt[k].fmt), 4));
                  const uint32_t v = col[cw];
                  const uint16_t o = (uint16_t)(0x0100 | 2 * mt[k].reg);
                  const unsigned first = cw;
                  cw += words;
                  uint32_t rv[4];
                  const unsigned nr = g4p_opt(MRTCLEAR1) ? 0 : g4p_mrt_clear_regs(&mt[k], &col[first], words, rv);
                  for (unsigned r = 0; r < nr; r++)
                     n += g4p_mov_imm(prog + n, (uint16_t)(o + 2 * r), rv[r]);
                  if (nr)
                     continue;
                  /* formats g4p_mrt_clear_regs() does not take (and G4P_MRTCLEAR1): the 9.69 forms */
                  if (words > 1 && words == mt[k].regs) {
                     for (unsigned r = 0; r < words; r++)
                        n += g4p_mov_imm(prog + n, (uint16_t)(o + 2 * r), col[first + r]);
                  } else if (mt[k].regs == 1) { /* R32: the value (float bits or integer) */
                     n += g4p_mov_imm(prog + n, o, v);
                  } else {
                     float d4[4];
                     for (unsigned c = 0; c < 4; c++)
                        d4[c] = ((v >> (8 * c)) & 0xff) / 255.0f;
                     if (mt[k].swap) {
                        const float t = d4[0];
                        d4[0] = d4[2];
                        d4[2] = t;
                     }
                     n += g4p_mov_imm(prog + n, o, g4p_f16(d4[0]) | (uint32_t)g4p_f16(d4[1]) << 16);
                     n += g4p_mov_imm(prog + n, (uint16_t)(o + 2), g4p_f16(d4[2]) | (uint32_t)g4p_f16(d4[3]) << 16);
                  }
               }
               if (g4p_opt(WSIDBG))
                  mesa_loge("g4p: multi-target clear %08x %08x %08x %08x", col[0], nt > 1 ? col[1] : 0,
                            nt > 2 ? col[2] : 0, nt > 3 ? col[3] : 0);
            }
            prog[n++] = emit0;
            prog[n++] = 0x0900;
            prog[n++] = 0x8200;
            prog[n++] = 0x8000;
            memcpy(m + ST_BG_USC2, prog, 2 * n);
            uint32_t *t = (uint32_t *)(m + ST_BG_TASK);
            t[0] = sbase + ST_BG_USC2;
            t[1] = 0x10;
            const uint16_t eot2[] = { g4p_opt(EOTEMIT) ? (uint16_t)strtoul(g4p_opt(EOTEMIT), NULL, 16) : emit0,
                                      0x0900, 0x8200, 0x8000 };
            memcpy(m + ST_EOT_USC, eot2, sizeof(eot2));
            rgba8 = true;
         }
         if ((dbg && strstr(dbg, "dumpcmd")) || (!col && g4p_opt(WSIDBG)))
            mesa_loge("g4p: clear colour DMA from %#" PRIx64 " ctl %08x: %08x", src, mbg[2], col ? *col : 0xdeadbeef);
      } else if (g4p_opt(WSIDBG)) {
         mesa_loge("g4p: background data %#x not readable (pds_bgnd %016" PRIx64 " %016" PRIx64 ")", bg_data, pds_bgnd[0],
                   pds_bgnd[1]);
      }
      if (!(dbg && strstr(dbg, "mesabg"))) {
      const uint64_t bg0 = (uint64_t)(sbase + ST_BG_CODE) << 32 | (sbase + ST_BG_TASK);
      w64(td, 0x0b0, bg0);
      w32(td, 0x0b8, 0);
      w32(td, 0x0c0, bg_data); /* the clear-colour DMA */
      /* shared size in units of 16 dwords at bit 55 (Mesa's BGRND3 high word: 0x0080 clears, 0x0100 a 20-dword load) */
      const uint64_t bgsize = load_usc ? (uint64_t)MAX2(DIV_ROUND_UP(load_shareds, 16), 1) << 55 | 0x00800000
                                       : 0x0080000000800000ULL;
      w64(td, 0x0c8, bgsize);
      w64(td, 0x5c0, bg0);
      w32(td, 0x5c8, 0);
      w32(td, 0x5d0, bg_data);
      w64(td, 0x5d8, bgsize);
      }
      w32(td, 0x5f0, sbase + (ms4 ? ST_EOT_TASK_MS : ST_EOT_TASK));
      w32(td, 0x5f4, sbase + ST_EOT_CODE);
      w32(td, 0x600, sbase + ST_T0);
      w32(td, 0x608, 0x1800000);
      w32(td, 0x60c, 0x800000);
      /*
       * 8-bit unorm targets from f16 outputs in RGBA order (iOS clearfmt-rgba8 / -bgra8): Mesa keeps BGRA targets
       * as RGBA in the shader and swaps in the PBE (flagged in the stream tail); on the A8 the 3D PBE slot word
       * does it, 0x60a00000 BGRA8 against 0x68800000 (9.05, 9.29). The page's format word does not affect the
       * stored order.
       */
      /*
       * 2026-12-11: not for a packed target 0 (pack8: the shader's raw word, its bytes already in the format's memory
       * order; swapped again, output_location array b8g8r8a8 came out red for blue)
       */
      const bool bgra = (pbe_flags & 1) && !(mrtn && t0_packed && !g4p_opt(PACK8SWAP));
      /*
       * 9.67: the 3D PBE slot word is the channel selectors (3 bits each from bit 20: R G B A, 4 = one, 5 = zero);
       * the pack follows the number of output registers emitted (fmt_regs: 1 for R / RG targets, iOS clearfmt-r8 /
       * rg8 / r16f). (The PBE page's format word 0 does not change the store.)
       */
      /*
       * 2026-12-11: a packed 32-bit target 0 (pack8) stores the shader's raw word: all four bytes (B10G11R11's RGB1
       * selectors made its top byte the integer one, output_location array b10g11r11 vec3). Smaller packed targets
       * keep their format's selectors. G4P_PACK8SLOT=1: the format's for every packed target.
       */
      const bool t0_rgba = mrtn && t0_packed && vk_format_get_blocksize(fmt0) == 4 && !g4p_opt(PACK8SLOT);
      uint32_t slot = tf0.slot && !t0_rgba ? tf0.slot : bgra ? G4P_SLOT_BGRA : G4P_SLOT_RGBA;
      if (g4p_opt(SLOTWORD))
         slot = (uint32_t)strtoul(g4p_opt(SLOTWORD), NULL, 16);
      if (g4p_opt(WSIDBG))
         mesa_loge("g4p: target format %d: %u output registers, slot %08x, format word %08x", fmt0, fmt_regs, slot,
                   fmt_word);
      if (rgba8)
         pb[0] = bgra ? (linear ? 0x60008864 : 0x60008861) : (linear ? 0x60000a64 : 0x60000a61);
      /*
       * 2026-12-20: the selector words replace REG_WORD0's low half, which holds the render area's min x clip (bits
       * 6..19, Mesa's pvr_pbe_pack_state): it was dropped, so a render area at x > 0 stored its rows from x = 0 (the
       * pixels left of it with the tile's clear / don't-care contents: renderpasses ...attachment.1.0 / 1.75, render
       * area (3, 17)). Kept now. G4P_NOMINCLIPX=1: dropped (old).
       */
      const uint32_t mcx_mask = g4p_opt(NOMINCLIPX) ? 0 : 0x3fffu << 6;
      for (unsigned sl = 0; sl < 3; sl++) {
         static const unsigned slots[3] = { 0x118, 0x4c0, 0x540 };
         w32(td, slots[sl], (!rgba8 ? 0x96800000 : slot) | ((uint32_t)pbe[0][0] & mcx_mask));
         for (unsigned k = 1; mrtn && k < nt; k++) /* the targets' channel selectors (their PBE register words: Mesa's) */
            w32(td, slots[sl] + 0x10 * k,
                (mt[k].slot ? mt[k].slot : mt[k].swap ? G4P_SLOT_BGRA : G4P_SLOT_RGBA) | ((uint32_t)pbe[k][0] & mcx_mask));
         /*
          * 9.69: targets the end of tile does not store (more than it takes): their slots empty, as for unused
          * targets (Mesa's register words there hung the GPU before the multi-target end of tile existed)
          */
         for (unsigned k = mrtn ? nt : 1; k < 8; k++) {
            w64(td, slots[sl] + 0x10 * k, 0x40);
            w64(td, slots[sl] + 0x10 * k + 8, (uint64_t)0x4000 << 32);
         }
      }
      /*
       * 2026-12-23: a tile holds every output register of the render, stored or not (Mesa's width, code 1 = four): a
       * render pass that keeps a copy of the depth beside one RG32 target emits four, and with the target's two each
       * pixel's third and fourth ran into its neighbour's colour (Vulkan rasterization_order_attachment_access
       * depth / stencil multi_draw_barriers). G4P_NOTILEREGS=1: the stored targets' only (old).
       */
      const unsigned tile_regs = (mesa_poc & 3) == 1 && fmt_regs <= 2 && !g4p_opt(NOTILEREGS) ? 4 : fmt_regs;
      pixel_output_ctrl = rgba8 ? tile_regs : 2;
      /*
       * 2026-12-18: over four output registers as iOS (cap1218 d18-mrt-mix4-*, 6 / 7 registers): +0x6a0 = 8 (4 below),
       * +0x3cc = 0x3e (0x1fd), +0x3c8 = 0x1500f (0x1700f)
       * 2026-12-26: +0x3cc is Rogue's USC_PIXEL_OUTPUT_CTRL (width 0..1, 4th partition 2, partition mask 3..) and
       * +0x3c8 ISP_CTL (tiles in flight - 1 in 12..15, never more than the partitions). At 4x only one partition of
       * this size works, so one tile in flight: 0x0e and 0x31007, found on the phone (no iOS capture of it). With two
       * or three partitions a draw's first pixels in the tile are lost at random (renderpasses multisample_resolve,
       * 8-register formats), with one partition and iOS's three tiles a shader that spills does not finish
       * (multisample.misc multi_renderpass random_71 / 167).
       */
      if (g4p_opt(WSIDBG))
         mesa_loge("g4p: Mesa's pixel output control %#x (8 registers %d), %u target registers", mesa_poc, mesa_poc8,
                   fmt_regs);
      /* the multi-target end of tile only: one stored target in 8 mode lost RG16I's load (attachment.4.543) */
      if (fmt_regs > 4 || (rgba8 && mrtn && mesa_poc8)) {
         pixel_output_ctrl = 8;
         if (!g4p_opt(3CC))
            w32(td, 0x3cc, ms4 ? 0x0e : 0x3e);
         if (!g4p_opt(3C8))
            w32(td, 0x3c8, ms4 ? 0x31007 : 0x1500f);
      }
      /* 9.69: two RGBA8 targets (four output registers) take the same 0x1fd (g4pvk MRT=1: 4096 / 4096 both) */
      if ((rgba8 && tile_regs > 2 && tile_regs <= 4 && !(mrtn && mesa_poc8)) || g4p_opt(3CC)) /* iOS clearfmt-rgba32f: +0x3cc 0x1fd (9.68) */
         w32(td, 0x3cc, g4p_opt(3CC) ? (uint32_t)strtoul(g4p_opt(3CC), NULL, 16) : 0x1fd);
      /*
       * 2026-12-27: not at 4x. A tile's output registers there take samples x the room: partitions x registers fit up
       * to about 14 (iOS's 7 x 2, and the 1 x 8 above), so three partitions of four, and as many tiles in flight. With
       * four or more, tiles ran into each other once a render had enough of them: RGBA32F at 64x64, blocks of one
       * triangle in another 16 rows away (multiview *.multisample.*.8 and 17 more; 16x16 renders pass either way).
       * Metal has no 4x RGBA32F, so this is from trials on the phone. G4P_MS4PART7=1: as at 1x (old).
       */
      if (ms4 && rgba8 && tile_regs > 2 && tile_regs <= 4 && !(mrtn && mesa_poc8) && !g4p_opt(MS4PART7)) {
         if (!g4p_opt(3CC))
            w32(td, 0x3cc, 0x3d);
         if (!g4p_opt(3C8))
            w32(td, 0x3c8, 0x32007);
      }
      mesa_logd("g4p: target %#" PRIx64 " %s pitch %u px", addr, linear ? "linear" : "twiddled", pitch_px);
   } else {
      w32(td, 0x5f4, eot_data ? sbase + ST_EOT_CODE : 0);
      w32(td, 0x600, eot_data);
      w32(td, 0x608, 0x1800000);
      w32(td, 0x60c, 0x800000);
   }
   /* 9.24: the TA starts with the cover draw (region clip / viewport for this size), then links to Mesa's stream */
   if (!(dbg && strstr(dbg, "nocover")) && !ms4) {
      struct g4p_winsys *g = to_g4p_ws(ws);
      uint8_t *m = g->static_map;
      uint32_t *st = (uint32_t *)(m + ST_CV_STREAM);
      unsigned n = 0, nc = 0;
      float fw = w, fh = h;
      uint32_t vp[9] = { 0x00000c00, 0x80000000 | (tx - 1), ty - 1 };
      memcpy(&vp[3], &(float){ fw / 2 }, 4);
      memcpy(&vp[4], &(float){ fw / 2 }, 4);
      memcpy(&vp[5], &(float){ fh / 2 }, 4);
      memcpy(&vp[6], &(float){ -fh / 2 }, 4);
      memcpy(&vp[7], &(float){ 0.0f }, 4);
      memcpy(&vp[8], &(float){ 1.0f }, 4);
      const uint32_t c_var[] = { 0x001c0000, 0, 0, 0 };
      const uint32_t c_pds[] = { 0x000000c0, sbase + ST_BG_TASK, sbase + ST_BG_CODE, 0x00800000, 0x00800000,
                                 sbase + ST_HLT + 0x40 };
      const uint32_t c_out[] = { 0x00020000, 0x04010000 };
      const uint32_t c_isp[] = { 0x0000001f, 0x03c40000, 0x00100000, 0x0000ff00, 0x00100000, 0x0000ff00 };
      const uint32_t c_ctl[] = { 0x00210000, 0x1e3ce508, 0x000006a0 };
      const uint32_t c_dbs[] = { 0x00000020, 0 };
      const struct { const uint32_t *w; unsigned n; } ch[] = {
         { c_var, 4 }, { c_pds, 6 }, { c_out, 2 }, { c_isp, 6 }, { vp, 9 }, { c_ctl, 3 }, { c_dbs, 2 },
      };
      uint64_t cva[ARRAY_SIZE(ch)];
      for (nc = 0; nc < ARRAY_SIZE(ch); nc++) {
         memcpy(m + ST_CV_PPP + 0x40 * nc, ch[nc].w, 4 * ch[nc].n);
         cva[nc] = G4P_STATIC_VA + ST_CV_PPP + 0x40 * nc;
      }
#define PPPW(i) st[n++] = ch[i].n << 8 | (uint32_t)(cva[i] >> 32), st[n++] = (uint32_t)cva[i]
      st[n++] = 0x44002f80; st[n++] = sbase + ST_CV_VSC; st[n++] = 4; st[n++] = 0x842;
      PPPW(0);
      st[n++] = 0x48002f80; st[n++] = sbase + ST_CV_VSD;
      for (unsigned i = 1; i < ARRAY_SIZE(ch); i++)
         PPPW(i);
#undef PPPW
      st[n++] = 0x6e000600; st[n++] = 3; st[n++] = 0; st[n++] = 0; /* TRI_LIST 3 */
      const uint32_t *ms = g4p_cpu_ptr(g, vdm_stream);
      if (ms && dbg && strstr(dbg, "ppp:"))
         g4p_fix_ppp(g, (uint32_t *)ms, m, sbase, dbg);
      if (dbg && strstr(dbg, "ourppp") && ms) {
         /*
          * bisect (9.27): Mesa's blocks except its PPP state, which is replaced by our proven chunks (output
          * selects for Mesa's vertex output size), then our PPP terminate
          */
         unsigned i = 0, vs_outputs = 4;
         for (unsigned guard = 0; guard < 256; guard++) {
            const uint32_t b = ms[i], t = b >> 29;
            if (t == 6)
               break;
            if (t == 0) { /* PPP_STATE: skip Mesa's */
               i += 2;
               continue;
            }
            if (t == 1) { /* PDS_STATE: 3 words */
               if (!strstr(dbg, "nopds")) {
                  st[n++] = ms[i]; st[n++] = ms[i + 1]; st[n++] = ms[i + 2];
               }
               i += 3;
               continue;
            }
            if (t == 2) { /* VDM_STATE (6XT sizes, 8.96): vs_data 1 word, vs_other 3 */
               unsigned k = 1 + ((b >> 28) & 1) + ((b >> 27) & 1) + 3 * ((b >> 26) & 1);
               if ((b >> 26) & 1)
                  vs_outputs = ms[i + k - 2] & 0xff;
               if (g4p_opt(WSIDBG))
                  mesa_loge("g4p: VDM state %08x: vs outputs %u (words %u)", b, vs_outputs, k);
               /* our chunks go in before the draw's vertex state */
               const uint32_t c_out2[] = { 0x00020000, vs_outputs << 24 | 0x00010000 };
               memcpy(m + ST_CV_PPP + 0x40 * 7, c_out2, sizeof(c_out2));
               for (unsigned u = 0; u < ARRAY_SIZE(ch); u++) {
                  uint64_t va = u == 2 ? G4P_STATIC_VA + ST_CV_PPP + 0x40 * 7 : cva[u];
                  if (u == 3) { /* ISP: always pass, no depth (9.10) */
                     const uint32_t isp[] = { 0x0000001f, 0x03c40000, 0x003e0f00, 0x0e000000, 0x00100f00, 0 };
                     memcpy(m + ST_CV_PPP + 0x40 * 8, isp, sizeof(isp));
                     va = G4P_STATIC_VA + ST_CV_PPP + 0x40 * 8;
                  }
                  st[n++] = ch[u].n << 8 | (uint32_t)(va >> 32);
                  st[n++] = (uint32_t)va;
               }
               for (unsigned u = 0; u < k; u++)
                  st[n++] = ms[i + u];
               if (strstr(dbg, "lowvs") && k == 5) {
                  /* Mesa's vertex shader and PDS data, copied low in the code window (bit-28 offset test, 9.27) */
                  const uint32_t *dw = g4p_cpu_ptr(g, 0x300000000ULL | st[n - 4]);
                  const uint32_t *uw = dw ? g4p_cpu_ptr(g, 0x300000000ULL + (dw[0] & ~3U)) : NULL;
                  if (uw) {
                     memcpy(m + 0x3000, uw, 0x100);
                     memcpy(m + 0x3100, dw, 0x60);
                     ((uint32_t *)(m + 0x3100))[0] = sbase + 0x3000;
                     if (strstr(dbg, "vcode"))
                        memcpy(m + 0x3000, m + ST_CV_VS, 0x80);
                     if (strstr(dbg, "vend3")) { /* Mesa's code, last write r3 -> output 3 */
                        ((uint16_t *)(m + 0x3000))[33] = 0xc106;
                        ((uint16_t *)(m + 0x3000))[34] = 0x0003;
                     }
                     if (strstr(dbg, "vout4")) /* our code, last write r3 -> output 4 */
                        ((uint16_t *)(m + 0x3000))[34] = 0x0004;
                     if (strstr(dbg, "vr4")) { /* Mesa's code, constant in r4 instead of r8 */
                        ((uint16_t *)(m + 0x3000))[11] = 0x0308;
                        ((uint16_t *)(m + 0x3000))[33] = 0xc108;
                     }
                     if (strstr(dbg, "vbig"))
                        ((uint32_t *)(m + 0x3100))[1] = 0x30;
                     if (strstr(dbg, "vtemps"))
                        ((uint32_t *)(m + 0x3100))[1] = 0x10;
                     if (strstr(dbg, "vbuf")) {
                        ((uint32_t *)(m + 0x3100))[4] = (uint32_t)(G4P_STATIC_VA + ST_CV_VB);
                        ((uint32_t *)(m + 0x3100))[5] = (uint32_t)((G4P_STATIC_VA + ST_CV_VB) >> 32);
                     }
                     st[n - 4] = sbase + 0x3100;
                  }
               }
               if (strstr(dbg, "ourvs") && k == 5) { /* our vertex PDS program + vertex shader (cover draw) */
                  st[n - 4] = sbase + ST_CV_VSD;
                  st[n - 3] = sbase + ST_CV_VSC;
               }
               if (strstr(dbg, "oursz") && ((b >> 26) & 1)) {
                  st[n - 2] = 4; /* our VDM_STATE size words (cover draw) */
                  st[n - 1] = 0x842;
               }
               i += k;
               continue;
            }
            if (t == 3 && strstr(dbg, "ouridx")) { /* our TRI_LIST form */
               st[n++] = 0x6e000600; st[n++] = ms[i + 1]; st[n++] = 0; st[n++] = 0;
               i += 2;
               continue;
            }
            if (t == 3) { /* INDEX_LIST */
               unsigned k = 1 + ((b >> 28) & 1) + ((b >> 27) & 1) + ((b >> 26) & 1) + ((b >> 25) & 1) + ((b >> 24) & 1);
               for (unsigned u = 0; u < k; u++)
                  st[n++] = ms[i + u];
               i += k;
               continue;
            }
            mesa_loge("g4p: ourppp: block type %u in Mesa's stream", t);
            break;
         }
         const uint32_t term[] = { 0x02000000, (tx - 1) << 18 | (ty - 1), 0 };
         memcpy(m + ST_CV_PPP + 0x40 * 9, term, sizeof(term));
         const uint64_t tva = G4P_STATIC_VA + ST_CV_PPP + 0x40 * 9;
         st[n++] = 3 << 8 | (uint32_t)(tva >> 32);
         st[n++] = (uint32_t)tva;
         st[n++] = 0xc0000000;
      } else {
         st[n++] = 4U << 29 | (uint32_t)(vdm_stream >> 32);        /* STREAM_LINK to Mesa's stream */
         st[n++] = (uint32_t)vdm_stream & ~3U;
      }
      __sync_synchronize();
      w64(ta, 0x0a0, G4P_STATIC_VA + ST_CV_STREAM);
   }

   /* the target program and the halt block (9.10) */
   w32(td, 0x3bc, sbase + ST_PBK);
   w32(td, 0x3c0, sbase + ST_T40);
   w32(td, 0x670, sbase + ST_T40);
   w32(td, 0x674, sbase + ST_PBK);
   w32(td, 0x684, sbase + ST_T40);
   w32(td, 0x688, sbase + ST_PBK);
   w32(td, 0x3d4, sbase + ST_HLT);
   w32(td, 0x6a0, g4p_opt(POC) ? (uint32_t)strtoul(g4p_opt(POC), NULL, 0) : pixel_output_ctrl);
   w32(td, 0x858, 1);
   w32(td, 0x87c, 0x10);
   w32(td, 0x8a0, 0x22b);

   /* debugging (2026-11-28): G4P_TDDUMP=FILE appends each render's 3D / TA command words and the static area */
   if (g4p_opt(TDDUMP)) {
      FILE *f = fopen(g4p_opt(TDDUMP), "a");
      if (f) {
         const uint32_t *sm = (const uint32_t *)to_g4p_ws(ws)->static_map;
         fprintf(f, "render\n");
         for (unsigned i = 0; i < ARRAY_SIZE(td); i++)
            if (td[i])
               fprintf(f, "td %03x %08x\n", 4 * i, td[i]);
         for (unsigned i = 0; i < ARRAY_SIZE(ta); i++)
            if (ta[i])
               fprintf(f, "ta %03x %08x\n", 4 * i, ta[i]);
         for (unsigned i = 0x600 / 4; i < 0x1600 / 4; i++)
            if (sm[i])
               fprintf(f, "st %04x %08x\n", 4 * i, sm[i]);
         fclose(f);
      }
   }

   if (dbg && strstr(dbg, "dumpcmd")) {
      {
         const uint32_t *vs = g4p_cpu_ptr(to_g4p_ws(ws), vdm_stream);
         if (vs) {
            char line[1024];
            unsigned len = 0;
            for (unsigned i = 0; i < 64; i++)
               len += snprintf(line + len, sizeof(line) - len, " %08x", vs[i]);
            mesa_loge("g4p: mesa vdm stream %#" PRIx64 ":%s", vdm_stream, line);
            for (unsigned i = 0; i < 64; i++) {
               if (vs[i] >> 29 == 6)
                  break;
               if (vs[i] >> 29 == 0) { /* PPP_STATE: dump the state block */
                  const uint64_t pva = (uint64_t)(vs[i] & 0xff) << 32 | vs[i + 1];
                  const unsigned cnt = (vs[i] >> 8) & 0xfff;
                  if (!cnt) {
                     i++;
                     continue;
                  }
                  const uint32_t *pw = g4p_cpu_ptr(to_g4p_ws(ws), pva);
                  len = 0;
                  for (unsigned u = 0; pw && u < cnt && u < 40; u++)
                     len += snprintf(line + len, sizeof(line) - len, " %08x", pw[u]);
                  mesa_loge("g4p: mesa ppp %#" PRIx64 " (%u):%s", pva, cnt, line);
                  for (unsigned u = 5; pw && u < 10 && u < cnt; u++) {
                     const uint32_t *q = g4p_cpu_ptr(to_g4p_ws(ws), 0x300000000ULL | pw[u]);
                     char l2[400];
                     unsigned n2 = 0;
                     for (unsigned v = 0; q && v < 16; v++)
                        n2 += snprintf(l2 + n2, sizeof(l2) - n2, " %08x", q[v]);
                     if (q)
                        mesa_loge("g4p:   ppp word %u -> %#x:%s", u, pw[u], l2);
                  }
                  i++;
               }
            }
            for (unsigned k = 0; k < 2; k++) {
               const uint64_t va = 0x300000000ULL | vs[k ? 7 : 6];
               const uint32_t *pw = g4p_cpu_ptr(to_g4p_ws(ws), va);
               len = 0;
               for (unsigned i = 0; pw && i < 24; i++)
                  len += snprintf(line + len, sizeof(line) - len, " %08x", pw[i]);
               mesa_loge("g4p: mesa vs pds %s %#" PRIx64 ":%s", k ? "code" : "data", va, line);
            }
            {
               const uint32_t *dw = g4p_cpu_ptr(to_g4p_ws(ws), 0x300000000ULL | vs[6]);
               if (dw) {
                  const uint64_t uva = 0x300000000ULL + (dw[0] & ~3U);
                  const uint32_t *uw = g4p_cpu_ptr(to_g4p_ws(ws), uva);
                  len = 0;
                  for (unsigned i = 0; uw && i < 24; i++)
                     len += snprintf(line + len, sizeof(line) - len, " %08x", uw[i]);
                  mesa_loge("g4p: mesa vs usc %#" PRIx64 " temps %u:%s", uva, (dw[1] >> 3) & 0x3f, line);
               }
            }
         }
      }
      mesa_loge("g4p: state words %s %08x %08x flags %x (fragment stream %u bytes, cursor at %u, last %08x %08x %08x)",
                have_state ? "yes" : "no", pbe_state[0], pbe_state[1], pbe_flags, info->fragment.fw_stream_len,
                (unsigned)((const uint8_t *)c.p - info->fragment.fw_stream),
                ((const uint32_t *)info->fragment.fw_stream)[info->fragment.fw_stream_len / 4 - 3],
                ((const uint32_t *)info->fragment.fw_stream)[info->fragment.fw_stream_len / 4 - 2],
                ((const uint32_t *)info->fragment.fw_stream)[info->fragment.fw_stream_len / 4 - 1]);
      for (unsigned k = 0; k < 2; k++) {
         const uint32_t *b = k ? td : ta;
         const unsigned n = k ? APPLE_G4P_3D_CMD_SIZE / 4 : APPLE_G4P_TA_CMD_SIZE / 4;
         char line[1024];
         unsigned len = 0;
         for (unsigned i = 0; i < n; i++) {
            if (!b[i])
               continue;
            len += snprintf(line + len, sizeof(line) - len, " %x:%x", 4 * i, b[i]);
            if (len > sizeof(line) - 32) {
               mesa_loge("g4p: %s%s", k ? "3D" : "TA", line);
               len = 0;
            }
         }
         if (len)
            mesa_loge("g4p: %s%s", k ? "3D" : "TA", line);
      }
   }
   result = g4p_wait_syncs(ws, waits, 2);
   if (result != VK_SUCCESS)
      return result;
   /*
    * 9.69: G4P_RENDER_TIMEOUT=<ms>: a longer wait than the kernel's 2 s (APPLE_G4P_RENDER_TIMEOUT; a kernel without
    * it refuses the flag, then the default). Not by default: the GLES3.1 draw_indirect 500 x 500 grids that ran
    * past 2 s fill the parameter buffer (no PB grow / partial renders yet: the TA stalls), more time does not help.
    */
   static int render_timeout_ok = 1;
   struct drm_apple_g4p_submit_render s = { .ta_cmd = (uintptr_t)ta, .td_cmd = (uintptr_t)td };
   if (render_timeout_ok && g4p_opt(RENDER_TIMEOUT)) {
      s.flags = APPLE_G4P_RENDER_TIMEOUT;
      s.timeout_ms = (uint32_t)atoi(g4p_opt(RENDER_TIMEOUT));
      int ret;
      do
         ret = ioctl(ws->render_fd, DRM_IOCTL_APPLE_G4P_SUBMIT_RENDER, &s);
      while (ret == -1 && (errno == EINTR || errno == EAGAIN));
      if (ret && errno == EINVAL) {
         render_timeout_ok = 0;
         s.flags = 0;
         s.timeout_ms = 0;
      } else if (ret) {
         mesa_loge("apple-g4p: render submit failed: %s", strerror(errno));
         return vk_error(NULL, VK_ERROR_DEVICE_LOST);
      } else {
         goto render_done;
      }
   }
   if (g4p_opt(TDDUMP)) { /* debug: the TA / 3D command words, for diffing two renders */
      for (unsigned i = 0; i < ARRAY_SIZE(ta); i += 8)
         mesa_loge("g4p: ta %03x: %08x %08x %08x %08x %08x %08x %08x %08x", i * 4, ta[i], ta[i + 1], ta[i + 2],
                   ta[i + 3], ta[i + 4], ta[i + 5], ta[i + 6], ta[i + 7]);
      for (unsigned i = 0; i < ARRAY_SIZE(td); i += 8)
         mesa_loge("g4p: td %03x: %08x %08x %08x %08x %08x %08x %08x %08x", i * 4, td[i], td[i + 1], td[i + 2],
                   td[i + 3], td[i + 4], td[i + 5], td[i + 6], td[i + 7]);
   }
   if (info->fragment.flags.apple_long_job) { /* 2026-12-27: a very large program */
      s.flags |= APPLE_G4P_RENDER_TIMEOUT;
      s.timeout_ms = 10000;
   }
   {
      struct g4p_winsys *g = to_g4p_ws(ws);
      if (g->async_render > 0 && g->rsync) {
         s.flags |= APPLE_G4P_RENDER_ASYNC;
         s.out_sync = g->rsync;
         int ret;
         do
            ret = ioctl(ws->render_fd, DRM_IOCTL_APPLE_G4P_SUBMIT_RENDER, &s);
         while (ret == -1 && (errno == EINTR || errno == EAGAIN));
         if (ret == 0) {
            /* the kernel's fence into the job's syncs; the next GPU / CPU job drains it */
            pthread_mutex_lock(&g->rlock);
            g->render_pending = true;
            g->ncovered = 0;
            for (unsigned i = 0; i < 2; i++) {
               if (!signals[i])
                  continue;
               const uint32_t h = vk_sync_as_drm_syncobj(signals[i])->syncobj;
               if (drmSyncobjTransfer(ws->render_fd, h, 0, g->rsync, 0, 0))
                  drmSyncobjSignal(ws->render_fd, &h, 1), mesa_loge("apple-g4p: fence transfer failed: %s",
                                                                     strerror(errno));
               else
                  g4p_cover(g, h);
            }
            pthread_mutex_unlock(&g->rlock);
            return VK_SUCCESS;
         }
         if (errno != EINVAL) {
            mesa_loge("apple-g4p: render submit failed: %s", strerror(errno));
            return vk_error(NULL, VK_ERROR_DEVICE_LOST);
         }
         g->async_render = -1; /* an older kernel: synchronous */
         s.flags &= ~APPLE_G4P_RENDER_ASYNC;
         s.out_sync = 0;
      }
   }
   result = g4p_ioctl(ws->render_fd, DRM_IOCTL_APPLE_G4P_SUBMIT_RENDER, &s, VK_ERROR_DEVICE_LOST);
   if (result != VK_SUCCESS)
      return result;
render_done:
   if (g4p_opt(WATCHVA)) { /* debug (9.69): which job changes 16 bytes at a GPU address */
      const uint32_t *w = g4p_cpu_ptr(to_g4p_ws(ws), strtoull(g4p_opt(WATCHVA), NULL, 0));
      if (w)
         mesa_loge("g4p watch: after render (stream %#" PRIx64 "): %08x %08x %08x %08x", vdm_stream, w[0], w[1], w[2],
                   w[3]);
   }
   if (s.status)
      return (mesa_loge("apple-g4p: render did not finish (%u)", s.status), vk_errorf(NULL, VK_ERROR_DEVICE_LOST, "apple-g4p: render did not finish (%u)", s.status));
   g4p_signal_syncs(ws, signals, 2);
   return VK_SUCCESS;
}

static VkResult g4p_compute_submit(const struct pvr_winsys_compute_ctx *ctx,
                                   const struct pvr_winsys_compute_submit_info *info,
                                   const struct pvr_device_info *dev_info, struct vk_sync *signal_sync)
{
   struct pvr_winsys *ws = ctx->ws;
   struct g4p_winsys *g = to_g4p_ws(ws);
   const char *dbg = g4p_opt(DEBUG);
   const bool dump = dbg && strstr(dbg, "cdm");
   /* its stream is read (and split) on the CPU; the kernel waits for the render anyway */
   VkResult drained = g4p_render_drain(g);
   if (drained != VK_SUCCESS)
      return drained;
   /* job image (g4p_boot.c C8): header {magic, version 1, flags, timeout_ms}, one STREAM record {2, 0, len} */
   uint32_t img[4 + 3 + G4P_CDM_STREAM_MAX / 4] = { 0x4a503447, 1, 0, 1000, 2, 0, 0 };
   if (info->flags.apple_long_job) /* 2026-12-02: chunks of a long stream too (their submits come before the sizing below) */
      img[3] = 10000;
   uint32_t *out = img + 7;
   unsigned n = 0, nk = 0, drop = dbg && strstr(dbg, "cdmdrop=") ? strtoul(strstr(dbg, "cdmdrop=") + 8, NULL, 0) : 0;
   struct stream_cursor c;
   VkResult result;
   bool waited = false;
   unsigned split_at = 0;
   uint64_t wgs = 0;

   /* fw stream (pvr_compute_job_ws_submit_info_init): header, TPU_BORDER_COLOUR_TABLE_CDM, CDM_CTRL_STREAM_BASE */
   c.p = (const uint32_t *)info->fw_stream + KMD_STREAM_HDR_DWORDS;
   rd64(&c);
   uint64_t va = rd64(&c);

   /*
    * 9.69: the stream's last kernel record (Mesa's end-of-job kernel before the terminate): every split chunk ends
    * with it too (without it the next chunk never started: stamp 0, a 1 s timeout, GLES3.1 precision compute cases)
    */
   uint32_t last_kernel[7];
   unsigned last_kernel_len = 0;
   {
      uint64_t pva = va;
      for (unsigned guard = 0; guard <= 4096; guard++) {
         const uint32_t *w = g4p_cpu_ptr(g, pva);
         if (!w)
            break;
         const unsigned type = w[0] >> 30;
         if (type == 1) {
            pva = (uint64_t)(w[0] & 0xff) << 32 | (w[1] & ~3U);
            continue;
         }
         if (type == 2)
            break;
         const unsigned len = type == 0 ? ((w[0] & (1U << 29)) ? 6 : 7) : 1;
         if (type == 0) {
            memcpy(last_kernel, w, 4 * len);
            last_kernel_len = len;
         }
         pva += 4 * len;
      }
   }

   /* the CDM control stream (csbgen rogue/cdm.xml), copied record by record, links followed */
   for (unsigned guard = 0;; guard++) {
      const uint32_t *w = g4p_cpu_ptr(g, va);
      if (!w || guard > 4096)
         return (mesa_loge("apple-g4p: CDM stream at %#" PRIx64 " not readable", va), vk_errorf(NULL, VK_ERROR_DEVICE_LOST, "apple-g4p: CDM stream at %#" PRIx64 " not readable", va));
      const unsigned type = w[0] >> 30;
      if (type == 1) { /* STREAM_LINK0 (addr msb 7:0), STREAM_LINK1 (addr lsb 31:2) */
         va = (uint64_t)(w[0] & 0xff) << 32 | (w[1] & ~3U);
         continue;
      }
      unsigned len = 1;
      if (type == 0) {
         if (w[0] & (3U << 27)) /* global offsets, event object: not generated for the A8 */
            return (mesa_loge("apple-g4p: CDM kernel %08x", w[0]), vk_errorf(NULL, VK_ERROR_FEATURE_NOT_PRESENT, "apple-g4p: CDM kernel %08x", w[0]));
         len = (w[0] & (1U << 29)) ? 6 : 7;
      }
      const unsigned cdm_max =
         g4p_opt(CDMMAX) ? MIN2(strtoul(g4p_opt(CDMMAX), NULL, 0), G4P_CDM_STREAM_MAX) : G4P_CDM_STREAM_MAX;
      /*
       * 9.69: longer than one job image: a STREAM_LINK to the rest of Mesa's stream where it is (GPU memory the job
       * reaches like its kernels' code and data): the CDM follows it to the stream's own links and terminate. The
       * split into several jobs (G4P_CDMSPLIT=1) left every job after the first unstarted (stamp 0, a 1 s timeout,
       * GLES3.1 precision compute cases).
       */
      if (4 * (n + len + 2) > cdm_max && !g4p_opt(CDMSPLIT) && !drop) {
         out[n++] = 1U << 30 | ((uint32_t)(va >> 32) & 0xff); /* STREAM_LINK0 */
         out[n++] = (uint32_t)va & ~3U;                      /* STREAM_LINK1 */
         if (dump)
            mesa_loge("g4p: cdm stream linked to %#" PRIx64 " after %u dwords", va, n);
         break;
      }
      if (g4p_opt(CDMSPLIT) && 4 * (n + len + 1 + last_kernel_len) > cdm_max) {
         /*
          * 9.69: longer than one job image (the kernel's G4P_JOB_STREAM_MAX): this chunk ends with a terminate record
          * and runs to completion first (stronger ordering than the stream's own), then collection continues
          * (GLES3.1's compute precision tests: "CDM stream too long", device lost)
          */
         /*
          * split right after a fence kernel (the 000c000c record Mesa puts after each dispatch): a chunk starting with
          * the fence of the previous chunk's dispatch hung the GPU; the records after the fence move to the next chunk
          */
         if (!split_at)
            return (mesa_loge("apple-g4p: CDM stream too long"), vk_errorf(NULL, VK_ERROR_OUT_OF_DEVICE_MEMORY, "apple-g4p: CDM stream too long"));
         uint32_t rest[G4P_CDM_STREAM_MAX / 4];
         const unsigned nrest = n - split_at;
         memcpy(rest, out + split_at, 4 * nrest);
         n = split_at;
         memcpy(out + n, last_kernel, 4 * last_kernel_len);
         n += last_kernel_len;
         out[n++] = 0x80000000; /* STREAM_TERMINATE */
         img[6] = 4 * n;
         if (!waited) {
            result = g4p_wait_syncs(ws, &info->wait, 1);
            if (result != VK_SUCCESS)
               return result;
            waited = true;
         }
         if (dump) { /* the chunk's records (9.69) */
            for (unsigned i = 0; i < n;) {
               const unsigned len = out[i] >> 30 == 1 ? 2 : out[i] >> 30 ? 1 : (out[i] & (1U << 29)) ? 6 : 7;
               mesa_loge("g4p: cdm chunk record %3u: %08x %08x %08x %08x", i, out[i], len > 1 ? out[i + 1] : 0,
                         len > 2 ? out[i + 2] : 0, len > 3 ? out[i + 3] : 0);
               i += len;
            }
         }
         struct drm_apple_g4p_submit cs = { .job = (uintptr_t)img, .job_size = 4 * 7 + img[6] };
         result = g4p_ioctl(ws->render_fd, DRM_IOCTL_APPLE_G4P_SUBMIT, &cs, VK_ERROR_DEVICE_LOST);
         if (dump)
            mesa_loge("g4p: cdm chunk of %u dwords: status %u, %u us, stamp %#x, fault %#" PRIx64, n, cs.status, cs.elapsed_us, cs.stamp, (uint64_t)cs.fault[0]);
         if (result != VK_SUCCESS)
            return result;
         if (cs.status)
            return (mesa_loge("apple-g4p: compute job did not finish (%u)", cs.status), vk_errorf(NULL, VK_ERROR_DEVICE_LOST, "apple-g4p: compute job did not finish (%u)", cs.status));
         memcpy(out, rest, 4 * nrest);
         n = nrest;
         split_at = 0;
      }
      if (type == 0 && (drop >> nk++) & 1) { /* G4P_DEBUG cdmdrop=<mask>: leave kernels out */
         va += 4 * len;
         continue;
      }
      memcpy(out + n, w, 4 * len);
      n += len;
      va += 4 * len;
      if (type == 0) /* the workgroups (words 3..5: count - 1 per axis) */
         wgs += ((uint64_t)w[3] + 1) * ((uint64_t)w[4] + 1) * ((uint64_t)w[5] + 1);
      if (type == 0 && w[0] == 0x000c000c) /* a fence kernel: a safe chunk boundary after it */
         split_at = n;
      if (type == 2)
         break;
      if (type != 0)
         return (mesa_loge("apple-g4p: CDM record %08x", w[0]), vk_errorf(NULL, VK_ERROR_DEVICE_LOST, "apple-g4p: CDM record %08x", w[0]));
   }
   img[6] = 4 * n;
   /*
    * 9.69: the job's timeout from its size: 1 s and 1 ms per 64 workgroups, at most 10 s (the kernel's cap): a
    * 500 x 500 grid (250000 workgroups, GLES3.1 draw_indirect.compute_interop.large) ran past the 1 s default and
    * lost the device. Workgroups in linked parts of the stream are not counted.
    */
   img[3] = (uint32_t)MIN2(1000 + wgs / 64, 10000);
   /*
    * 2026-12-02: memory spills (pvr_cmd_dispatch apple_long_job): the kernel's cap, 10 s. G4P_CSTIMEOUT=ms: every
    * compute job's deadline (100..10000)
    */
   if (info->flags.apple_long_job)
      img[3] = 10000;
   if (g4p_opt(CSTIMEOUT))
      img[3] = (uint32_t)CLAMP(atoi(g4p_opt(CSTIMEOUT)), 100, 10000);
   if (dump)
      mesa_loge("g4p: cdm %" PRIu64 " workgroups, timeout %u ms", wgs, img[3]);

   if (dump) {
      for (unsigned i = 0; i < n;) {
         const unsigned len = out[i] >> 30 == 1 ? 2 : out[i] >> 30 ? 1 : (out[i] & (1U << 29)) ? 6 : 7;
         char line[1600];
         unsigned l = 0;
         for (unsigned k = 0; k < len; k++)
            l += snprintf(line + l, sizeof(line) - l, " %08x", out[i + k]);
         mesa_loge("g4p: cdm record:%s", line);
         if (!(out[i] >> 30)) {
            const unsigned dsize = 4 * ((out[i] >> 2) & 0x3f);
            const uint32_t *code = g4p_cpu_ptr(g, G4P_CODE_BASE + (out[i + 2] & ~0xfU));
            const uint32_t *data = g4p_cpu_ptr(g, G4P_CODE_BASE + (out[i + 1] & ~0xfU));
            l = 0;
            for (unsigned k = 0; code && k < 24; k++)
               l += snprintf(line + l, sizeof(line) - l, " %08x", code[k]);
            mesa_loge("g4p:   pds code %#x:%s", out[i + 2] & ~0xfU, line);
            l = 0;
            for (unsigned k = 0; data && k < dsize && k < 32; k++)
               l += snprintf(line + l, sizeof(line) - l, " %08x", data[k]);
            mesa_loge("g4p:   pds data %#x (%u dw):%s", out[i + 1] & ~0xfU, dsize, line);
         }
         i += len;
      }
   }

   if (!waited) {
      result = g4p_wait_syncs(ws, &info->wait, 1);
      if (result != VK_SUCCESS)
         return result;
   }
   struct drm_apple_g4p_submit s = { .job = (uintptr_t)img, .job_size = 4 * 7 + img[6] };
   result = g4p_ioctl(ws->render_fd, DRM_IOCTL_APPLE_G4P_SUBMIT, &s, VK_ERROR_DEVICE_LOST);
   if (result != VK_SUCCESS)
      return result;
   if (dump)
      mesa_loge("g4p: compute status %u stamp %#x %u us fault %#" PRIx64 " %#" PRIx64, s.status, s.stamp,
                s.elapsed_us, (uint64_t)s.fault[0], (uint64_t)s.fault[1]);
   if (s.status)
      return (mesa_loge("apple-g4p: compute job did not finish (%u)", s.status), vk_errorf(NULL, VK_ERROR_DEVICE_LOST, "apple-g4p: compute job did not finish (%u)", s.status));
   g4p_signal_syncs(ws, &signal_sync, 1);
   return VK_SUCCESS;
}

/*
 * 9.69: transfers run on the CPU in Mesa (pvr_arch_job_transfer.c, A8 path); the submissions that reach the winsys
 * carry no commands and only wait / signal (jobs here are synchronous, so queue order is execution order)
 */
static VkResult g4p_transfer_submit(const struct pvr_winsys_transfer_ctx *ctx,
                                    const struct pvr_winsys_transfer_submit_info *info,
                                    const struct pvr_device_info *dev_info, struct vk_sync *signal_sync)
{
   if (info->cmd_count) {
      mesa_loge("apple-g4p: GPU transfer jobs not implemented (%u commands)", info->cmd_count);
      return vk_error(NULL, VK_ERROR_FEATURE_NOT_PRESENT);
   }
   VkResult result = g4p_wait_syncs(ctx->ws, &info->wait, 1);
   if (result != VK_SUCCESS)
      return result;
   result = g4p_render_drain(to_g4p_ws(ctx->ws)); /* the CPU transfer follows */
   if (result != VK_SUCCESS)
      return result;
   g4p_signal_syncs(ctx->ws, &signal_sync, 1);
   return VK_SUCCESS;
}

/* 9.69: a CPU pointer for @va: the bound buffer holding it, mapped now if it is not yet */
static void *g4p_apple_cpu_ptr(struct pvr_winsys *ws, uint64_t va, uint64_t *avail)
{
   struct g4p_winsys *g = to_g4p_ws(ws);
   struct pvr_winsys_bo *bo = NULL;
   uint64_t off = 0, left = 0;

   pthread_mutex_lock(&g->maps_lock);
   struct pvr_winsys_vma *v = g4p_maps_find(g, va);
   if (v) {
      const uint64_t virt = v->bo_offset & (v->heap->page_size - 1);
      const uint64_t start = v->dev_addr.addr + virt;

      if (v->bo && va >= start && va < start + v->mapped_size - virt) {
         bo = v->bo;
         off = v->bo_offset + (va - start);
         left = start + v->mapped_size - virt - va;
      }
   }
   pthread_mutex_unlock(&g->maps_lock);
   if (!bo)
      return NULL;
   /*
    * the application's mapping when there is one, otherwise a private one: setting bo->map made the next
    * vkMapMemory fail ("already mapped") and Zink crash on it
    */
   void *base = bo->map;
   if (!base) {
      struct g4p_bo *gb = to_g4p_bo(bo);
      if (bo->is_imported && !g4p_import_map_ok(gb))
         return NULL;
      if (!gb->apple_map) {
         void *m = bo->is_imported
                      ? mmap(NULL, bo->size, PROT_READ | PROT_WRITE, MAP_SHARED, gb->dmabuf_fd, 0)
                      : mmap(NULL, bo->size, PROT_READ | PROT_WRITE, MAP_SHARED, ws->render_fd, gb->mmap_offset);
         if (m == MAP_FAILED)
            return NULL;
         if (!p_atomic_cmpxchg(&gb->apple_map, NULL, m))
            ;
         else
            munmap(m, bo->size);
      }
      base = gb->apple_map;
   }
   if (avail)
      *avail = MIN2(left, bo->size > off ? bo->size - off : 0);
   return (uint8_t *)base + off;
}

/*
 * 2026-11-29: the application's semaphores with their timeline points: the kernel's timeline syncobjs
 * (DRIVER_SYNCOBJ_TIMELINE; Mesa's emulated timelines could not be exported: the CTS's external timeline semaphore
 * cases were not supported). Point 0 is a binary syncobj's fence. Without the kernel capability: binary, as before.
 */
static VkResult g4p_null_job_submit(struct pvr_winsys *ws, struct vk_sync_wait *waits, uint32_t wait_count,
                                    struct vk_sync_signal *signal_sync)
{
   const bool timeline = ws->syncobj_type.features & VK_SYNC_FEATURE_TIMELINE;
   struct g4p_winsys *g = to_g4p_ws(ws);
   /*
    * 2026-12-21: waits on the render in flight's syncs need no CPU wait: the signal gets the newest render's fence
    * (renders complete in order) instead of a CPU signal, and the submission returns while the GPU runs
    */
   bool chain = false;
   pthread_mutex_lock(&g->rlock);
   const bool pending = g->render_pending;
   pthread_mutex_unlock(&g->rlock);
   for (uint32_t i = 0; i < wait_count; i++) {
      if (pending && waits[i].sync) {
         const uint32_t h = vk_sync_as_drm_syncobj(waits[i].sync)->syncobj;
         pthread_mutex_lock(&g->rlock);
         const bool cov = g->render_pending && g4p_is_covered(g, h);
         pthread_mutex_unlock(&g->rlock);
         if (cov) {
            chain = true;
            continue;
         }
      }
      if (!timeline || !waits[i].sync) {
         VkResult result = g4p_wait_syncs(ws, &waits[i].sync, 1);
         if (result != VK_SUCCESS)
            return result;
         continue;
      }
      uint32_t h = vk_sync_as_drm_syncobj(waits[i].sync)->syncobj;
      uint64_t point = waits[i].wait_value;
      if (drmSyncobjTimelineWait(ws->render_fd, &h, &point, 1, INT64_MAX, DRM_SYNCOBJ_WAIT_FLAGS_WAIT_FOR_SUBMIT,
                                 NULL)) {
         mesa_loge("apple-g4p: timeline wait failed: %s", strerror(errno));
         return vk_error(NULL, VK_ERROR_DEVICE_LOST);
      }
   }
   if (signal_sync && signal_sync->sync && chain) {
      const uint32_t h = vk_sync_as_drm_syncobj(signal_sync->sync)->syncobj;
      const uint64_t point = timeline ? signal_sync->signal_value : 0;
      pthread_mutex_lock(&g->rlock);
      /* drained meanwhile: the render is done, rsync holds its signalled fence either way */
      const int ret = drmSyncobjTransfer(ws->render_fd, h, point, g->rsync, 0, 0);
      if (!ret && g->render_pending)
         g4p_cover(g, h);
      pthread_mutex_unlock(&g->rlock);
      if (!ret)
         return VK_SUCCESS;
      mesa_loge("apple-g4p: fence transfer failed: %s", strerror(errno));
      VkResult drained = g4p_render_drain(g);
      if (drained != VK_SUCCESS)
         return drained;
   }
   if (signal_sync && signal_sync->sync) {
      if (timeline) {
         uint32_t h = vk_sync_as_drm_syncobj(signal_sync->sync)->syncobj;
         uint64_t point = signal_sync->signal_value;
         if (drmSyncobjTimelineSignal(ws->render_fd, &h, &point, 1))
            mesa_loge("apple-g4p: timeline signal failed: %s", strerror(errno));
      } else {
         g4p_signal_syncs(ws, &signal_sync->sync, 1);
      }
   }
   return VK_SUCCESS;
}

/* ---------------------------------------------------------------- create / destroy */

static void g4p_destroy(struct pvr_winsys *ws)
{
   struct g4p_winsys *g = to_g4p_ws(ws);

   if (ws->display_fd >= 0 && ws->display_fd == g4p_wsi_display_fd)
      g4p_wsi_display_fd = -1;

   (void)g4p_render_drain(g);
   if (g->rsync)
      drmSyncobjDestroy(ws->render_fd, g->rsync);
   if (g->static_map)
      munmap(g->static_map, G4P_STATIC_SIZE);
   if (g->static_handle)
      g4p_gem_close(g, g->static_handle);
   pvr_winsys_helper_winsys_heap_finish(&g->general_heap);
   pvr_winsys_helper_winsys_heap_finish(&g->pds_heap);
   pvr_winsys_helper_winsys_heap_finish(&g->usc_heap);
   pvr_winsys_helper_winsys_heap_finish(&g->transfer_frag_heap);
   pvr_winsys_helper_winsys_heap_finish(&g->vis_test_heap);
   vk_free(ws->alloc, g);
}

/* the static buffer at the start of the code window: Mesa's pixel event code and the TA's PDS programs (9.10) */
static VkResult g4p_static_setup(struct g4p_winsys *g)
{
   struct pvr_pds_event_program eot = { 0 };
   uint64_t mmap_offset;
   uint8_t *m;
   VkResult result;

   result = g4p_bo_new(g, G4P_STATIC_SIZE, APPLE_G4P_BO_SEPARATE | APPLE_G4P_BO_NOMAP, &g->static_handle,
                       &mmap_offset, NULL);
   if (result != VK_SUCCESS)
      return result;
   struct drm_apple_g4p_vm_bind b = { .handle = g->static_handle, .op = APPLE_G4P_VM_BIND_MAP,
                                      .gpu_va = G4P_STATIC_VA };
   result = g4p_ioctl(g->base.render_fd, DRM_IOCTL_APPLE_G4P_VM_BIND, &b, VK_ERROR_INITIALIZATION_FAILED);
   if (result != VK_SUCCESS)
      return result;
   m = mmap(NULL, G4P_STATIC_SIZE, PROT_READ | PROT_WRITE, MAP_SHARED, g->base.render_fd, mmap_offset);
   if (m == MAP_FAILED)
      return vk_error(NULL, VK_ERROR_INITIALIZATION_FAILED);
   g->static_map = m;
   memset(m, 0, G4P_STATIC_SIZE);

   pvr_pds_generate_pixel_event(&eot, (uint32_t *)(m + ST_EOT_CODE), PDS_GENERATE_CODE_SEGMENT, &g->dev_info);

   /* the TA's programs: three DOUTs from zero data, halt at +0x20; a task block for an empty USC program */
   static const uint32_t ta_code[9] = { 0xf0040001, 0xf0050101, 0xf4000302, 0xd3000000, 0, 0, 0, 0, 0xd3000000 };
   memcpy(m + ST_TA_CODE, ta_code, sizeof(ta_code));
   uint32_t *task = (uint32_t *)(m + ST_TA_TASK);
   task[0] = (uint32_t)(G4P_STATIC_VA - G4P_CODE_BASE) + ST_TA_USC;
   task[1] = 0x10;
   task[8] = 0xf4000002;
   task[9] = 0xd3000000;
   task[16] = 0x1c0;
   uint16_t *usc = (uint16_t *)(m + ST_TA_USC);
   usc[0] = 0x0100;
   usc[1] = 0x0140; /* jump to the end instruction at +0x40 */
   usc[2] = 0x0000;
   for (unsigned i = 3; i < 32; i++)
      usc[i] = 0xc000;
   usc[32] = 0x015e;
   usc[33] = 0xa000;

   const uint32_t sb = (uint32_t)(G4P_STATIC_VA - G4P_CODE_BASE);
   static const uint16_t bg_usc[] = { 0x0198, 0x0100, 0x0181, 0x4100, 0x0154, 0x0038, /* mov o0, sh0 */
                                      0x111c, 0x0900, 0x8200, 0x8000 };                 /* emit, end */
   static const uint16_t eot_usc[] = { 0x111c, 0x0900, 0x8200, 0x8000 };
   static const uint32_t bg_code[] = { 0xf4020000, 0xd3000000 };
   static const uint32_t eot_code[] = { 0xf0060000, 0xf0080100, 0xf40a0200, 0xd3000000 };
   static const uint32_t pbk[17] = { 0xf0020000, 0xf4000202, 0xd3000000, [16] = 0xc0 };
   static const uint32_t hlt[17] = { 0x80, [16] = 0xd3000000 };
   uint16_t tau[33] = { 0x011e, 0x7000, 0x0100, 0x013c, 0x0000 };

   for (unsigned i = 5; i < 32; i++)
      tau[i] = 0xc000;
   tau[32] = 0x8000;
   memcpy(m + ST_BG_USC, bg_usc, sizeof(bg_usc));
   memcpy(m + ST_EOT_USC, eot_usc, sizeof(eot_usc));
   memcpy(m + ST_BG_CODE, bg_code, sizeof(bg_code));
   memcpy(m + ST_EOT_CODE, eot_code, sizeof(eot_code));
   memcpy(m + ST_PBK, pbk, sizeof(pbk));
   memcpy(m + ST_HLT, hlt, sizeof(hlt));
   memcpy(m + ST_TAU, tau, sizeof(tau));
   {
      static const uint16_t vs[] = { 0x141e, 0x151e, 0x0102, 0x0001, 0x151e, 0x0104, 0x0002, 0x0100, 0x0132, 0x0000 };
      uint16_t *v = (uint16_t *)(m + ST_CV_VS);
      memcpy(v, vs, sizeof(vs));
      for (unsigned i = ARRAY_SIZE(vs); i < 32; i++)
         v[i] = 0xc000;
      v[32] = 0x155e; /* r3 -> output 3, end */
      v[33] = 0xc106;
      v[34] = 0x0003;
      const uint64_t vb = G4P_STATIC_VA + ST_CV_VB;
      const uint32_t vsc[] = { 0xe0180002, 0xfc000102, 0xd3000000 };
      const uint32_t vsd[] = { (uint32_t)vb, (uint32_t)(vb >> 32), sb + ST_CV_VS, 0x10, 0x80000004, 0, 0x10, 0 };
      static const float cover[3][4] = { { -1, -1, 0, 1 }, { 3, -1, 0, 1 }, { -1, 3, 0, 1 } };
      memcpy(m + ST_CV_VSC, vsc, sizeof(vsc));
      memcpy(m + ST_CV_VSD, vsd, sizeof(vsd));
      memcpy(m + ST_CV_VB, cover, sizeof(cover));
   }
   for (unsigned k = 0; k < 3; k++) {
      uint32_t *t = (uint32_t *)(m + (k == 2 ? ST_EOT_TASK_MS : k ? ST_EOT_TASK : ST_BG_TASK));
      t[0] = sb + (k ? ST_EOT_USC : ST_BG_USC);
      t[1] = k == 2 ? 0x14 : 0x10;
      t[8] = 0xf4000002;
      t[16] = 0xc0;
   }
   return VK_SUCCESS;
}

static const struct pvr_winsys_ops g4p_winsys_ops = {
   .destroy = g4p_destroy,
   .device_info_init = g4p_device_info_init,
   .get_heaps_info = g4p_get_heaps_info,
   .buffer_create = g4p_buffer_create,
   .buffer_create_from_fd = g4p_buffer_create_from_fd,
   .buffer_destroy = g4p_buffer_destroy,
   .buffer_get_fd = g4p_buffer_get_fd,
   .buffer_map = g4p_buffer_map,
   .buffer_unmap = g4p_buffer_unmap,
   .heap_alloc = g4p_heap_alloc,
   .heap_free = g4p_heap_free,
   .vma_map = g4p_vma_map,
   .vma_unmap = g4p_vma_unmap,
   .free_list_create = g4p_free_list_create,
   .free_list_destroy = g4p_free_list_destroy,
   .render_target_dataset_create = g4p_rt_dataset_create,
   .render_target_dataset_destroy = g4p_rt_dataset_destroy,
   .render_ctx_create = g4p_render_ctx_create,
   .render_ctx_destroy = g4p_ctx_destroy,
   .render_submit = g4p_render_submit,
   .compute_ctx_create = g4p_compute_ctx_create,
   .compute_ctx_destroy = g4p_compute_ctx_destroy,
   .compute_submit = g4p_compute_submit,
   .transfer_ctx_create = g4p_transfer_ctx_create,
   .transfer_ctx_destroy = g4p_transfer_ctx_destroy,
   .transfer_submit = g4p_transfer_submit,
   .apple_cpu_ptr = g4p_apple_cpu_ptr,
   .apple_drain = g4p_apple_drain,
   .null_job_submit = g4p_null_job_submit,
};

VkResult pvr_g4p_winsys_create(int render_fd, int display_fd, const VkAllocationCallbacks *alloc,
                               struct pvr_winsys **const ws_out)
{
   struct g4p_winsys *g = vk_zalloc(alloc, sizeof(*g), 8, VK_SYSTEM_ALLOCATION_SCOPE_INSTANCE);
   VkResult result;

   if (!g)
      return vk_error(NULL, VK_ERROR_OUT_OF_HOST_MEMORY);
   g->base.ops = &g4p_winsys_ops;
   pthread_mutex_init(&g->maps_lock, NULL);
   rb_tree_init(&g->maps);
   pthread_mutex_init(&g->scr_lock, NULL);
   pthread_mutex_init(&g->rlock, NULL);
   g->base.render_fd = render_fd;
   if (g4p_opt(ASYNCRENDER) && !drmSyncobjCreate(render_fd, DRM_SYNCOBJ_CREATE_SIGNALED, &g->rsync))
      g->async_render = 1;
   g->base.display_fd = display_fd;
   if (display_fd >= 0 && g4p_wsi_display_fd < 0)
      g4p_wsi_display_fd = display_fd;
   if (g4p_opt(WSIDBG))
      mesa_loge("g4p: render fd %d, display fd %d", render_fd, display_fd);
   g->base.alloc = alloc;
   g->base.page_size = getpagesize();
   g->base.log2_page_size = util_logbase2(g->base.page_size);
   g->base.syncobj_type = vk_drm_syncobj_get_type(render_fd);
   g->base.sync_types[0] = &g->base.syncobj_type;
   g->base.sync_types[1] = NULL;
   if (!(g->base.syncobj_type.features & VK_SYNC_FEATURE_TIMELINE)) {
      /* timeline semaphores (Zink creates them) emulated on the binary syncobjs, as pvrsrvkm does */
      g->base.timeline_syncobj_type = vk_sync_timeline_get_type(&g->base.syncobj_type);
      g->base.sync_types[1] = &g->base.timeline_syncobj_type.sync;
      g->base.sync_types[2] = NULL;
   }
   g->base.features.frag_stream_pbe_state_tail = true;
   g->base.features.apple_usc = true;

   /*
    * No BVNC entry for the A8's GX6450-class core yet: the 6XT GX6250 (4.40.2.51) is the closest Mesa knows.
    * [M: cluster count, tiles in flight and USC sizes to be set from the A8]
    */
   if (pvr_device_info_init(&g->dev_info, PVR_BVNC_PACK(4, 40, 2, 51))) {
      result = vk_error(NULL, VK_ERROR_INCOMPATIBLE_DRIVER);
      goto err_free;
   }
   /*
    * 2026-11-28 (G4P_TILEBUF=1): four output registers per pixel (re/A8-GPU-MODEL.md section 12: the PBE source
    * field is 2 bits, 128 bits stored per pixel): targets past them go to tile buffers (copied out after the render)
    */
   /* 2026-12-01: device-wide only with1 cases); the allocators cap instead */
   /*
    * 2026-11-30: no render target arrays on the A8 (layer 0 only): GX6250's gs_rta_support sent multi-layer clears
    * through the layered geometry clear (TA did not finish: CTS image_clearing multiple_layers / cube_layers hung).
    * Without it Mesa's non-RTA paths apply (deferred transfer clears of the other layers). G4P_RTA=1: keep it.
    */
   if (!g4p_opt(RTA))
      g->dev_info.features.has_gs_rta_support = false;
   /*
    * 2026-12-09: the A8's float ALUs round to nearest even, not toward zero as GX6250's (no RNE feature) would say:
    * on the phone every fp32 RTZ float_controls / opfma case where the two modes differ (add, sub, mul, fma, dot,
    * the matrix products, int32 -> f32 "up") failed and those where they agree passed (var/cts-lists/vk-round32.txt).
    * The driver then advertises RTE instead of RTZ.
    */
   g->dev_info.features.has_usc_alu_roundingmode_rne = true;

   result = g4p_heap_init(g, &g->pds_heap, G4P_CODE_BASE, G4P_STATIC_VA + G4P_STATIC_SIZE, G4P_PDS_END);
   if (result == VK_SUCCESS)
      result = g4p_heap_init(g, &g->usc_heap, G4P_CODE_BASE, G4P_PDS_END, G4P_USC_END);
   if (result == VK_SUCCESS)
      result = g4p_heap_init(g, &g->transfer_frag_heap, G4P_CODE_BASE, G4P_USC_END, APPLE_G4P_CODE_VA_END);
   if (result == VK_SUCCESS)
      result = g4p_heap_init(g, &g->general_heap, APPLE_G4P_USER_VA_START, APPLE_G4P_USER_VA_START,
                             APPLE_G4P_USER_VA_END - G4P_VIS_SIZE);
   if (result == VK_SUCCESS)
      result = g4p_heap_init(g, &g->vis_test_heap, APPLE_G4P_USER_VA_END - G4P_VIS_SIZE,
                             APPLE_G4P_USER_VA_END - G4P_VIS_SIZE, APPLE_G4P_USER_VA_END);
   if (result == VK_SUCCESS)
      result = g4p_static_setup(g);
   if (result != VK_SUCCESS)
      goto err_destroy;

   *ws_out = &g->base;
   return VK_SUCCESS;

err_destroy:
   g4p_destroy(&g->base);
   return result;
err_free:
   vk_free(alloc, g);
   return result;
}
