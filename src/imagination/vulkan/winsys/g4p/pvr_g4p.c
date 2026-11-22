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
#include "util/macros.h"
#include "util/u_math.h"
#include "util/vma.h"
#include "vk_alloc.h"
#include "vk_drm_syncobj.h"
#include "vk_log.h"
#include "vk_sync.h"
#include "util/log.h"

#define G4P_CODE_BASE 0x300000000ULL
#define G4P_STATIC_VA APPLE_G4P_CODE_VA_START
#define G4P_STATIC_SIZE 0x10000ULL
#define G4P_PDS_END 0x310000000ULL
#define G4P_USC_END 0x318000000ULL
#define G4P_VIS_SIZE 0x01000000ULL

/* offsets in the static buffer */
#define ST_EOT_CODE 0x0000 /* Mesa's pixel event PDS code segment */
#define ST_TA_CODE 0x0400  /* the TA's own PDS programs (9.10) */
#define ST_TA_DATA 0x0480
#define ST_TA_TASK 0x0500
#define ST_TA_USC 0x0580

#define G4P_MAX_MAPS 4096

struct g4p_winsys {
   struct pvr_winsys base;
   /* 9.23: GPU VA -> buffer, to read Mesa's PDS data (the pixel-event emit words) on the CPU */
   pthread_mutex_t maps_lock;
   struct pvr_winsys_vma *maps[G4P_MAX_MAPS];
   unsigned nmaps;
   struct pvr_device_info dev_info;
   struct pvr_winsys_heap general_heap, pds_heap, usc_heap, transfer_frag_heap, vis_test_heap;
   uint32_t static_handle;
   void *static_map;
};

struct g4p_bo {
   struct pvr_winsys_bo base;
   uint32_t handle;
   uint64_t mmap_offset;
};

struct g4p_vma {
   struct pvr_winsys_vma base;
};

struct g4p_free_list {
   struct pvr_winsys_free_list base;
};

/* the TA / 3D scratch buffers (9.00): tile / region data, TA +0x038, +0x050.., 3D +0x068, +0x070 */
#define SCR_TB 0x000000
#define SCR_38 0x200000
#define SCR_50 0x208000
#define SCR_68 0x210000
#define SCR_70 0x220000
#define SCR_SIZE 0x230000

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

   if (result != VK_SUCCESS)
      return result;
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
   bo = vk_zalloc(ws->alloc, sizeof(*bo), 8, VK_SYSTEM_ALLOCATION_SCOPE_DEVICE);
   if (!bo)
      return vk_error(NULL, VK_ERROR_OUT_OF_HOST_MEMORY);

   if (type == PVR_WINSYS_BO_TYPE_DISPLAY && ws->display_fd >= 0) {
      /* a scanout buffer of the display driver, imported (9.15: one contiguous range) */
      uint32_t dhandle;
      struct drm_prime_handle ex = { .flags = DRM_CLOEXEC | DRM_RDWR };
      struct drm_prime_handle im = { 0 };

      result = pvr_winsys_helper_display_buffer_create(ws, size, &dhandle);
      if (result != VK_SUCCESS)
         goto err_free;
      ex.handle = dhandle;
      result = g4p_ioctl(ws->display_fd, DRM_IOCTL_PRIME_HANDLE_TO_FD, &ex, VK_ERROR_OUT_OF_DEVICE_MEMORY);
      if (result == VK_SUCCESS) {
         im.fd = ex.fd;
         result = g4p_ioctl(ws->render_fd, DRM_IOCTL_PRIME_FD_TO_HANDLE, &im, VK_ERROR_OUT_OF_DEVICE_MEMORY);
         close(ex.fd);
      }
      pvr_winsys_helper_display_buffer_destroy(ws, dhandle);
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
   bo->base.ws = ws;
   bo->base.size = size;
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
   bo->base.ws = ws;
   bo->base.size = size;
   bo->base.is_imported = true;
   bo->handle = im.handle;
   *bo_out = &bo->base;
   return VK_SUCCESS;
}

static void g4p_buffer_destroy(struct pvr_winsys_bo *pbo)
{
   struct g4p_bo *bo = to_g4p_bo(pbo);

   g4p_gem_close(to_g4p_ws(pbo->ws), bo->handle);
   vk_free(pbo->ws->alloc, bo);
}

static VkResult g4p_buffer_get_fd(struct pvr_winsys_bo *pbo, int *const fd_out)
{
   /* apple-g4p does not export its buffers yet */
   mesa_loge("apple-g4p: buffer export not supported");
   return vk_error(NULL, VK_ERROR_FEATURE_NOT_PRESENT);
}

static VkResult g4p_buffer_map(struct pvr_winsys_bo *pbo, void *addr)
{
   struct g4p_bo *bo = to_g4p_bo(pbo);
   void *map;
   VkResult result;

   if (pbo->is_imported)
      return vk_error(NULL, VK_ERROR_MEMORY_MAP_FAILED); /* no CPU mapping through apple-g4p */
   result = pvr_mmap(addr, pbo->size, PROT_READ | PROT_WRITE, MAP_SHARED, pbo->ws->render_fd, bo->mmap_offset,
                     &map);
   if (result != VK_SUCCESS)
      return result;
   pbo->map = map;
   return VK_SUCCESS;
}

static VkResult g4p_buffer_unmap(struct pvr_winsys_bo *pbo, bool reserve)
{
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
   if (result != VK_SUCCESS)
      return result;
   vma->bo = pbo;
   vma->bo_offset = offset;
   vma->mapped_size = aligned_size;
   {
      struct g4p_winsys *g = to_g4p_ws(pbo->ws);
      pthread_mutex_lock(&g->maps_lock);
      if (g->nmaps < G4P_MAX_MAPS)
         g->maps[g->nmaps++] = vma;
      pthread_mutex_unlock(&g->maps_lock);
   }
   if (dev_addr_out)
      *dev_addr_out = PVR_DEV_ADDR_OFFSET(vma->dev_addr, virt_offset);
   return VK_SUCCESS;
}

static void g4p_vma_unmap(struct pvr_winsys_vma *vma)
{
   struct g4p_bo *bo = to_g4p_bo(vma->bo);
   struct drm_apple_g4p_vm_bind b = { .handle = bo->handle, .op = APPLE_G4P_VM_BIND_UNMAP,
                                      .gpu_va = vma->dev_addr.addr };

   g4p_ioctl(vma->bo->ws->render_fd, DRM_IOCTL_APPLE_G4P_VM_BIND, &b, VK_ERROR_UNKNOWN);
   {
      struct g4p_winsys *g = to_g4p_ws(vma->bo->ws);
      pthread_mutex_lock(&g->maps_lock);
      for (unsigned i = 0; i < g->nmaps; i++)
         if (g->maps[i] == vma) {
            g->maps[i] = g->maps[--g->nmaps];
            break;
         }
      pthread_mutex_unlock(&g->maps_lock);
   }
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
   /* the TA / 3D scratch buffers (9.00): a buffer of ours in the general heap, zero-filled by the kernel */
   result = g4p_buffer_create(ws, SCR_SIZE, ws->page_size, PVR_WINSYS_BO_TYPE_GPU, 0, &rt->scratch);
   if (result != VK_SUCCESS)
      goto err_free;
   result = g4p_heap_alloc(&to_g4p_ws(ws)->general_heap, SCR_SIZE, ws->page_size, &rt->scratch_vma);
   if (result != VK_SUCCESS)
      goto err_bo;
   result = g4p_vma_map(rt->scratch_vma, rt->scratch, 0, SCR_SIZE, &addr);
   if (result != VK_SUCCESS)
      goto err_vma;
   rt->scratch_va = addr.addr;
   rt->base.ws = ws;
   rt->width = info->width;
   rt->height = info->height;
   *rt_out = &rt->base;
   return VK_SUCCESS;

err_vma:
   g4p_heap_free(rt->scratch_vma);
err_bo:
   g4p_buffer_destroy(rt->scratch);
err_free:
   vk_free(ws->alloc, rt);
   return result;
}

static void g4p_rt_dataset_destroy(struct pvr_winsys_rt_dataset *prt)
{
   struct g4p_rt_dataset *rt = to_g4p_rt(prt);

   g4p_vma_unmap(rt->scratch_vma);
   g4p_heap_free(rt->scratch_vma);
   g4p_buffer_destroy(rt->scratch);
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
      if (drmSyncobjWait(ws->render_fd, &h, 1, INT64_MAX, DRM_SYNCOBJ_WAIT_FLAGS_WAIT_FOR_SUBMIT, NULL))
         return vk_error(NULL, VK_ERROR_DEVICE_LOST);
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

/* ---------------------------------------------------------------- render submission */

/* CPU address of GPU VA @va in a mapped (CPU) buffer of ours, NULL if none */
static void *g4p_cpu_ptr(struct g4p_winsys *g, uint64_t va)
{
   void *p = NULL;

   pthread_mutex_lock(&g->maps_lock);
   for (unsigned i = 0; i < g->nmaps && !p; i++) {
      struct pvr_winsys_vma *v = g->maps[i];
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

static VkResult g4p_render_submit(const struct pvr_winsys_render_ctx *ctx,
                                  const struct pvr_winsys_render_submit_info *info,
                                  const struct pvr_device_info *dev_info, struct vk_sync *signal_sync_geom,
                                  struct vk_sync *signal_sync_frag)
{
   struct pvr_winsys *ws = ctx->ws;
   struct g4p_rt_dataset *rt = to_g4p_rt(info->rt_dataset);
   uint32_t ta[APPLE_G4P_TA_CMD_SIZE / 4] = { 0 }, td[APPLE_G4P_3D_CMD_SIZE / 4] = { 0 };
   const uint32_t w = rt->width, h = rt->height, tx = DIV_ROUND_UP(w, 32), ty = DIV_ROUND_UP(h, 32);
   const uint32_t mx = tx > 16 ? ALIGN_POT(tx, 16) : 16, my = ty > 16 ? ALIGN_POT(ty, 16) : 16;
   const uint64_t scr = rt->scratch_va;
   const uint32_t sbase = (uint32_t)(G4P_STATIC_VA - G4P_CODE_BASE);
   struct stream_cursor c;
   struct vk_sync *waits[2] = { info->geometry.wait, info->fragment.wait };
   struct vk_sync *signals[2] = { signal_sync_geom, signal_sync_frag };
   uint64_t vdm_stream, zlsctl, zload, sload, oclqry, pds_bgnd[3], pr_bgnd[3];
   uint64_t pbe[PVR_MAX_COLOR_ATTACHMENTS][ROGUE_NUM_PBESTATE_REG_WORDS];
   uint32_t pixel_output_ctrl, bgobjdepth, bgobjvals, eot_info, eot_data;
   VkResult result;

   /* geometry stream: header, VDM_CTRL_STREAM_BASE, TPU border colours, PPP_CTRL, TE_PSG, VDM PDS state, view */
   c.p = (const uint32_t *)info->geometry.fw_stream + KMD_STREAM_HDR_DWORDS;
   vdm_stream = rd64(&c);

   /* fragment stream (pvr_frag_state_stream_init) */
   c.p = (const uint32_t *)info->fragment.fw_stream + KMD_STREAM_HDR_DWORDS;
   rd64(&c); /* ISP_SCISSOR_BASE */
   rd64(&c); /* ISP_DBIAS_BASE */
   oclqry = rd64(&c);
   zlsctl = rd64(&c);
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
   bgobjdepth = rd32(&c);
   bgobjvals = rd32(&c);
   rd32(&c); /* ISP_AA */
   rd32(&c); /* ISP_CTL */
   eot_info = rd32(&c);
   if (PVR_HAS_FEATURE(dev_info, cluster_grouping))
      rd32(&c);
   rd32(&c); /* VIEW_IDX */
   eot_data = rd32(&c);
   (void)eot_info;

   /* TA command body (9.03, 9.10; the kernel fills the firmware words) */
   w32(ta, 0x004, 2);
   w32(ta, 0x028, 0x1e3ce508);
   w32(ta, 0x02c, 0x1e3ce508);
   w64(ta, 0x030, scr + SCR_TB);
   w64(ta, 0x038, scr + SCR_38);
   w32(ta, 0x048, 0x88);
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
   w32(ta, 0x3ac, 0x88);
   w32(ta, 0x3b0, 2);
   w32(ta, 0x3b4, (ALIGN_POT(w, 16) - 1) | (h - 1) << 16);
   w32(ta, 0x3b8, (tx - 1) | (ty - 1) << 12); /* TE_SCREEN */
   w32(ta, 0x3bc, mx << 16 | mx << 8 | mx * 3 / 4); /* TE_MTILE1 */
   w32(ta, 0x3c0, my << 16 | my << 8 | my * 3 / 4); /* TE_MTILE2 */
   w32(ta, 0x3c4, mx * my / 16);
   w32(ta, 0x3c8, 0x22000);
   w64(ta, 0x44c, scr + SCR_38);
   w32(ta, 0x454, 0x8000);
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
   w32(td, 0x028, 0x88);
   w32(td, 0x034, (mx / 4) << 16 | my / 4);
   w32(td, 0x038, 5 * mx * my / 16);
   w32(td, 0x060, 0x88);
   w64(td, 0x068, scr + SCR_68);
   w64(td, 0x070, scr + SCR_70);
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
   w32(td, 0x0a8, 5 * mx * my / 64);
   /* bring-up switches (9.23): G4P_DEBUG=nobg drops the background object, noeot the end-of-tile program */
   const char *dbg = getenv("G4P_DEBUG");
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
            w64(td, slots[s] + 0x10 * i, pbe[i][0]);
            w64(td, slots[s] + 0x10 * i + 8, pbe[i][1]);
         } else {
            w32(td, slots[s] + 0x10 * i, 0x40);
            w32(td, slots[s] + 0x10 * i + 12, 0x4000);
         }
      }
   }
   w32(td, 0x3a8, (mx / 4) << 16 | my / 4); /* ISP_MTILE_SIZE */
   w32(td, 0x3ac, bgobjdepth);
   w32(td, 0x698, bgobjdepth);
   w32(td, 0x3b0, bgobjvals);
   w32(td, 0x69c, bgobjvals);
   w32(td, 0x3b8, 0x1f);
   w32(td, 0x3c4, 0x202);
   w32(td, 0x3c8, 0x1700f);
   w32(td, 0x3cc, 0x1fc);
   w32(td, 0x678, 0x202);
   w32(td, 0x68c, 0x202);
   w64(td, 0x498, scr + SCR_70);
   w64(td, 0x4a8, scr + SCR_68);
   /* end of tile: Mesa's pixel event program (code from the static buffer, Mesa's data segment) [M] */
   w32(td, 0x5f4, eot_data ? sbase + ST_EOT_CODE : 0);
   w32(td, 0x600, eot_data);
   w32(td, 0x608, 0x1800000);
   w32(td, 0x60c, 0x800000);
   w32(td, 0x6a0, pixel_output_ctrl);
   w32(td, 0x858, 1);
   w32(td, 0x87c, 0x10);
   w32(td, 0x8a0, 0x22b);

   result = g4p_wait_syncs(ws, waits, 2);
   if (result != VK_SUCCESS)
      return result;
   struct drm_apple_g4p_submit_render s = { .ta_cmd = (uintptr_t)ta, .td_cmd = (uintptr_t)td };
   result = g4p_ioctl(ws->render_fd, DRM_IOCTL_APPLE_G4P_SUBMIT_RENDER, &s, VK_ERROR_DEVICE_LOST);
   if (result != VK_SUCCESS)
      return result;
   if (s.status)
      return vk_errorf(NULL, VK_ERROR_DEVICE_LOST, "apple-g4p: render did not finish (%u)", s.status);
   g4p_signal_syncs(ws, signals, 2);
   return VK_SUCCESS;
}

static VkResult g4p_compute_submit(const struct pvr_winsys_compute_ctx *ctx,
                                   const struct pvr_winsys_compute_submit_info *info,
                                   const struct pvr_device_info *dev_info, struct vk_sync *signal_sync)
{
   mesa_loge("apple-g4p: compute submission not implemented yet");
   return vk_error(NULL, VK_ERROR_FEATURE_NOT_PRESENT);
}

static VkResult g4p_transfer_submit(const struct pvr_winsys_transfer_ctx *ctx,
                                    const struct pvr_winsys_transfer_submit_info *info,
                                    const struct pvr_device_info *dev_info, struct vk_sync *signal_sync)
{
   mesa_loge("apple-g4p: transfer submission not implemented yet");
   return vk_error(NULL, VK_ERROR_FEATURE_NOT_PRESENT);
}

static VkResult g4p_null_job_submit(struct pvr_winsys *ws, struct vk_sync_wait *waits, uint32_t wait_count,
                                    struct vk_sync_signal *signal_sync)
{
   for (uint32_t i = 0; i < wait_count; i++) {
      VkResult result = g4p_wait_syncs(ws, &waits[i].sync, 1);
      if (result != VK_SUCCESS)
         return result;
   }
   if (signal_sync)
      g4p_signal_syncs(ws, &signal_sync->sync, 1);
   return VK_SUCCESS;
}

/* ---------------------------------------------------------------- create / destroy */

static void g4p_destroy(struct pvr_winsys *ws)
{
   struct g4p_winsys *g = to_g4p_ws(ws);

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
   g->base.render_fd = render_fd;
   g->base.display_fd = display_fd;
   g->base.alloc = alloc;
   g->base.page_size = getpagesize();
   g->base.log2_page_size = util_logbase2(g->base.page_size);
   g->base.syncobj_type = vk_drm_syncobj_get_type(render_fd);
   g->base.sync_types[0] = &g->base.syncobj_type;
   g->base.sync_types[1] = NULL;

   /*
    * No BVNC entry for the A8's GX6450-class core yet: the 6XT GX6250 (4.40.2.51) is the closest Mesa knows.
    * [M: cluster count, tiles in flight and USC sizes to be set from the A8]
    */
   if (pvr_device_info_init(&g->dev_info, PVR_BVNC_PACK(4, 40, 2, 51))) {
      result = vk_error(NULL, VK_ERROR_INCOMPATIBLE_DRIVER);
      goto err_free;
   }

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
