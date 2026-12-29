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

#ifndef PVR_DEVICE_H
#define PVR_DEVICE_H

#include <stdbool.h>
#include <stdlib.h>
#include <xf86drm.h>

#include "vk_device.h"
#include "vk_device_memory.h"
#include "vk_meta.h"
#include "vk_physical_device.h"

#include "wsi_common.h"

#include "util/mesa-blake3.h"
#include "util/u_dynarray.h"

#include "ds/pvr_driver_ds.h"
#include "pdsc/pdsc.h"
#include "pvr_bo.h"
#include "pvr_common.h"
#include "pvr_compile_cache.h"
#include "pvr_macros.h"
#include "pvr_pds.h"
#include "pvr_spm.h"
#include "pvr_usc.h"
#include "pvr_winsys.h"
#include "common/pvr_apple_options.h"

typedef struct _pco_ctx pco_ctx;
typedef struct _pdsc_program pdsc_program;

struct pvr_border_color_table;
struct pvr_device_static_clear_state;
struct pvr_instance;
struct pvr_queue;
struct pvr_render_target;

struct pvr_compute_query_shader {
   struct pvr_suballoc_bo *usc_bo;

   struct pvr_pds_upload pds_prim_code;
   uint32_t primary_data_size_dw;
   uint32_t primary_num_temps;

   struct pvr_pds_info info;
   struct pvr_pds_upload pds_sec_code;
};

struct pvr_device {
   struct vk_device vk;
   struct pvr_instance *instance;
   struct pvr_physical_device *pdevice;

   struct pvr_winsys *ws;
   struct pvr_winsys_heaps heaps;

   struct pvr_free_list *global_free_list;

   struct pvr_queue *queues;
   uint32_t queue_count;

   /* Running count of the number of job submissions across all queue. */
   uint32_t global_cmd_buffer_submit_count;

   /* Running count of the number of presentations across all queues. */
   uint32_t global_queue_present_count;

   uint32_t pixel_event_data_size_in_dwords;

   uint64_t input_attachment_sampler;

   struct pvr_pds_upload pds_compute_fence_program;
   struct pvr_pds_upload pds_compute_empty_program;

   /* Compute shaders for queries. */
   struct pvr_compute_query_shader availability_shader;
   struct pvr_compute_query_shader reset_queries_shader;
   struct pvr_compute_query_shader copy_results_shader;

   struct pvr_compile_cache compile_cache;

   struct pvr_suballocator suballoc_general;
   struct pvr_suballocator suballoc_pds;
   struct pvr_suballocator suballoc_transfer;
   struct pvr_suballocator suballoc_usc;
   struct pvr_suballocator suballoc_vis_test;

   struct {
      struct pvr_pds_upload pds;
      struct pvr_suballoc_bo *usc;
   } nop_program;

   /* Issue Data Fence, Wait for Data Fence state. */
   struct {
      uint32_t usc_shareds;
      struct pvr_suballoc_bo *usc;

      /* Buffer in which the IDF/WDF program performs store ops. */
      struct pvr_bo *store_bo;
      /* Contains the initialization values for the shared registers. */
      struct pvr_bo *shareds_bo;

      struct pvr_pds_upload pds;
      struct pvr_pds_upload sw_compute_barrier_pds;
   } idfwdf_state;

   struct pvr_device_static_clear_state *static_clear_state;

   struct {
      struct pvr_suballoc_bo *usc_programs;
      struct pvr_suballoc_bo *pds_programs;

      struct pvr_spm_per_load_program_state {
         pvr_dev_addr_t pds_pixel_program_offset;
         pvr_dev_addr_t pds_uniform_program_offset;

         uint32_t pds_texture_program_data_size;
         uint32_t pds_texture_program_temps_count;
      } load_program[PVR_NUM_SPM_LOAD_SHADERS];
   } spm_load_state;

   struct pvr_device_tile_buffer_state {
      simple_mtx_t mtx;

#define PVR_MAX_TILE_BUFFER_COUNT 7U
      struct pvr_bo *buffers[PVR_MAX_TILE_BUFFER_COUNT];
      uint32_t buffer_count;
   } tile_buffer_state;

   struct pvr_spm_scratch_buffer_store spm_scratch_buffer_store;

   struct pvr_bo_store *bo_store;

   /* apple-g4p: freed one-page BOs kept for reuse (a BO create is a kernel allocation + VM bind, 9.61) */
   simple_mtx_t page_cache_mutex;
   unsigned page_cache_n;
   struct {
      struct pvr_bo *bo;
      struct pvr_winsys_heap *heap;
      uint64_t flags;
   } page_cache[32];

   /*
    * apple-g4p (2026-12-03): render target datasets of freed render states kept for reuse (pvr_rt_dataset.c
    * pvr_rt_pool_*): a dataset is 6 BO allocations + VM binds, made for every dynamic render.
    */
   simple_mtx_t rt_pool_mutex;
   unsigned rt_pool_n;
   struct pvr_rt_dataset *rt_pool[16];

   struct pvr_bo *robustness_buffer;

   struct vk_sync *presignaled_sync;

   struct {
      struct pvr_bo *zero_bo;
      struct pvr_bo *null_bo;
   } null_state;

   struct pvr_border_color_table *border_color_table;

   /* Render target state for geometry-only kicks outside a render pass. */
   struct {
      struct pvr_rt_dataset *rt_dataset;
      struct pvr_suballoc_bo *ppp_state_bo;
      size_t ppp_state_size;
   } dummy_rt;

   struct {
      pdsc_program *set_view_index;
      struct pvr_pds_upload set_view_index_code;
      struct pvr_pds_upload set_view_index_data[PVR_MAX_MULTIVIEW];

      pdsc_program *compute_shader;
      struct pvr_pds_upload compute_shader_code;

      pdsc_program *xfb_init;
      pdsc_program *xfb_main;
      pdsc_program *xfb_end;
      pdsc_program *xfb_vertex_count;
      pdsc_program *xfb_query_begin;
      pdsc_program *xfb_query_end;
   } pdsc_precomp_programs;

   simple_mtx_t rs_mtx;

   /*
    * apple-g4p (2026-12-04): poly's driver kernels (pvr_poly.cl / pvr_poly_tess.cl) as compute pipelines, compiled on
    * first use (pvr_arch_apple_poly_kernel); NULL until then
    */
   simple_mtx_t apple_poly_kernel_mtx;
   /*
    * a program past PVR_APPLE_LONG_CODE was uploaded (pvr_gpu_upload_usc, never cleared): the jobs get the kernel's
    * longest deadline, 10 s for 1 s (compute) / 2 s (render)
    */
   bool apple_long_code;
   /*
    * apple-g4p (2026-12-25): the tessellation heap every tessellated draw allocates from on the GPU, one per device,
    * made by the first such draw (@apple_tess_mtx): a poly_heap at its end (@apple_tess_heap_B bytes in). It is
    * emptied before each render's pre-pass; a command buffer with tessellated draws holds @apple_tess_submit_mtx
    * while it is submitted, so another queue's pre-pass does not come between a pre-pass and its render.
    */
   simple_mtx_t apple_tess_mtx, apple_tess_submit_mtx;
   simple_mtx_t apple_job_mtx; /* pvr_apple_job_lock() */
   struct pvr_suballoc_bo *apple_tess_heap_bo;
   uint32_t apple_tess_heap_B;
   /*
    * VK_KHR_maintenance6: a VK_NULL_HANDLE index buffer reads zeros (nullDescriptor). Bound in its place: zeroed
    * memory made on first use (@apple_tess_mtx), described as a buffer for the draw paths (no Vulkan object).
    */
   struct pvr_suballoc_bo *null_index_bo;
   struct pvr_buffer *null_index_buffer;
   struct pvr_compute_pipeline *apple_poly_kernels[16][13 /* PVR_POLY_KERNEL_SPECS */];
   bool apple_poly_kernel_failed[16][13 /* PVR_POLY_KERNEL_SPECS */];
   struct {
      unsigned push_B, scratch_B, scratch_pc; /* struct pvr_poly_kernel_info */
   } apple_poly_kernel_info[16][13];
   struct list_head render_states;

   /* Data Source for GPU tracing */
   struct pvr_ds_device ds;

   /* apple-g4p (2026-12-03): transfers as vk_meta renders / dispatches (G4P_GPUXFER=1, rogue/pvr_g4p_meta.c) */
   struct vk_meta_device g4p_meta;
   bool g4p_meta_ready;
   /* the meta variants probed (rogue/pvr_g4p_meta.c g4p_meta_probe): refused ones stay on the CPU */
   simple_mtx_t g4p_meta_mtx;
   struct util_dynarray g4p_meta_variants;
   VkCommandPool g4p_meta_probe_pool;
};

struct pvr_device_memory {
   struct vk_device_memory vk;
   struct pvr_winsys_bo *bo;
};

VK_DEFINE_NONDISP_HANDLE_CASTS(pvr_device_memory,
                               vk.base,
                               VkDeviceMemory,
                               VK_OBJECT_TYPE_DEVICE_MEMORY)

VK_DEFINE_HANDLE_CASTS(pvr_device, vk.base, VkDevice, VK_OBJECT_TYPE_DEVICE)

static inline struct pvr_device *vk_to_pvr_device(struct vk_device *device)
{
   return container_of(device, struct pvr_device, vk);
}

VkResult pvr_device_tile_buffer_ensure_cap(struct pvr_device *device,
                                           uint32_t capacity);

static inline void pvr_device_free_tile_buffer_state(struct pvr_device *device)
{
   for (uint32_t i = 0; i < device->tile_buffer_state.buffer_count; i++)
      pvr_bo_free(device, device->tile_buffer_state.buffers[i]);
}

VkResult pvr_bind_memory(struct pvr_device *device,
                         struct pvr_device_memory *mem,
                         VkDeviceSize offset,
                         VkDeviceSize size,
                         VkDeviceSize alignment,
                         struct pvr_winsys_vma **const vma_out,
                         pvr_dev_addr_t *const dev_addr_out);
void pvr_unbind_memory(struct pvr_device *device, struct pvr_winsys_vma *vma);

VkResult pvr_gpu_upload(struct pvr_device *device,
                        struct pvr_winsys_heap *heap,
                        const void *data,
                        size_t size,
                        uint64_t alignment,
                        struct pvr_suballoc_bo **const pvr_bo_out);
VkResult pvr_gpu_upload_pds(struct pvr_device *device,
                            const uint32_t *data,
                            uint32_t data_size_dwords,
                            uint32_t data_alignment,
                            const uint32_t *code,
                            uint32_t code_size_dwords,
                            uint32_t code_alignment,
                            uint64_t min_alignment,
                            struct pvr_pds_upload *const pds_upload_out);
#define PVR_APPLE_LONG_CODE (64u * 1024u) /* bytes */

VkResult pvr_gpu_upload_usc(struct pvr_device *device,
                            const void *code,
                            size_t code_size,
                            uint64_t code_alignment,
                            struct pvr_suballoc_bo **const pvr_bo_out);

void pvr_rstate_entry_add(struct pvr_device *device,
                          struct pvr_render_state *rstate);

void pvr_rstate_entry_remove(struct pvr_device *device,
                             const struct pvr_render_state *rstate);

void pvr_render_targets_fini(struct pvr_render_target *render_targets,
                             uint32_t render_targets_count);

#ifdef PVR_PER_ARCH

VkResult PVR_PER_ARCH(create_device)(struct pvr_physical_device *pdevice,
                                     const VkDeviceCreateInfo *pCreateInfo,
                                     const VkAllocationCallbacks *pAllocator,
                                     VkDevice *pDevice);

void PVR_PER_ARCH(destroy_device)(struct pvr_device *device,
                                  const VkAllocationCallbacks *pAllocator);

uint32_t PVR_PER_ARCH(calc_fscommon_size_and_tiles_in_flight)(
   const struct pvr_device_info *dev_info,
   const struct pvr_device_runtime_info *dev_runtime_info,
   uint32_t fs_common_size,
   uint32_t min_tiles_in_flight);

#   define pvr_arch_calc_fscommon_size_and_tiles_in_flight \
      PVR_PER_ARCH(calc_fscommon_size_and_tiles_in_flight)

VkResult PVR_PER_ARCH(pds_compute_shader_create_and_upload)(
   struct pvr_device *device,
   struct pvr_pds_compute_shader_program *program,
   struct pvr_pds_upload *const pds_upload_out);

#   define pvr_arch_pds_compute_shader_create_and_upload \
      PVR_PER_ARCH(pds_compute_shader_create_and_upload)

/* apple-g4p (2026-12-02): G4P_POLYCHECK=1, pvr_arch_pipeline.c */
void PVR_PER_ARCH(poly_check_kernels)(struct pvr_device *device);

#   define pvr_arch_poly_check_kernels PVR_PER_ARCH(poly_check_kernels)

/* apple-g4p (2026-12-04): a poly driver kernel by name, compiled on first use; NULL: not encodable / not built */
struct pvr_poly_kernel_info;
struct pvr_poly_kernel_spec;
const struct pvr_compute_pipeline *PVR_PER_ARCH(apple_poly_kernel)(struct pvr_device *device, const char *name,
                                                                   const struct pvr_poly_kernel_spec *spec,
                                                                   struct pvr_poly_kernel_info *info);
void PVR_PER_ARCH(apple_poly_kernels_finish)(struct pvr_device *device);
void PVR_PER_ARCH(apple_tess_heap_reset)(struct pvr_device *device);
void PVR_PER_ARCH(apple_tess_heap_check)(struct pvr_device *device);

#   define pvr_arch_apple_poly_kernel PVR_PER_ARCH(apple_poly_kernel)
#   define pvr_arch_apple_poly_kernels_finish PVR_PER_ARCH(apple_poly_kernels_finish)
#   define pvr_arch_apple_tess_heap_reset PVR_PER_ARCH(apple_tess_heap_reset)
#   define pvr_arch_apple_tess_heap_check PVR_PER_ARCH(apple_tess_heap_check)

#endif /* PVR_PER_ARCH */

/*
 * apple-g4p (2026-12-03): geometry shaders through poly's compute emulation, on by default since the GLES3.1 sample
 * gained 144 passes with them (2868 -> 3012); G4P_NOPOLYGS=1 turns them off (G4P_POLYGS=1 was the opt-in).
 */
static inline bool pvr_apple_polygs(void)
{
   return !g4p_opt(NOPOLYGS);
}

/* apple-g4p (2026-12-04, M6; on by default since 2026-12-23): tessellation through poly; G4P_NOPOLYTESS=1 turns it off */
static inline bool pvr_apple_polytess(void)
{
   return !g4p_opt(NOPOLYTESS);
}

#endif /* PVR_DEVICE_H */
