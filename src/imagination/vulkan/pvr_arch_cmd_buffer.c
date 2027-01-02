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

#include "pvr_g4p_meta.h"
#include "pvr_cmd_buffer.h"

#include <assert.h>
#include <limits.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <string.h>
#include <vulkan/vulkan.h>

#include "hwdef/rogue_hw_defs.h"
#include "hwdef/rogue_hw_utils.h"
#include "pvr_blit.h"
#include "pvr_bo.h"
#include "pvr_buffer.h"
#include "pvr_clear.h"
#include "pvr_common.h"
#include "pvr_csb.h"
#include "pvr_csb_enum_helpers.h"
#include "pvr_descriptor_set.h"
#include "pvr_device.h"
#include "pvr_device_info.h"
#include "pvr_entrypoints.h"
#include "pvr_formats.h"
#include "pvr_framebuffer.h"
#include "pvr_hw_pass.h"
#include "pvr_image.h"
#include "pvr_job_common.h"
#include "pvr_job_render.h"
#include "pvr_iface.h"
#include "pvr_limits.h"
#include "pvr_macros.h"
#include "pvr_pass.h"
#include "pvr_physical_device.h"
#include "pvr_pipeline.h"
#include "pvr_query.h"
#include "pvr_rt_dataset.h"
#include "pvr_tex_state.h"
#include "pvr_types.h"
#include "pvr_usc.h"
#include "pvr_utrace.h"
#include "pvr_xfb.h"
#include "pvr_winsys.h"
#include "pdsc/pdsc_isa_pack.h"
#include "pdsc/pdsc_precomp_programs.h"
#include "poly/geometry.h"
#include "poly/tessellator.h"
#include "poly/prim.h"
#include "poly/pvr_poly.h"
#include "util/bitscan.h"
#include "util/bitset.h"
#include "util/compiler.h"
#include "util/list.h"
#include "util/macros.h"
#include "util/u_dynarray.h"
#include "util/u_math.h"
#include "util/u_pack_color.h"
#include "vk_alloc.h"
#include "vk_command_buffer.h"
#include "vk_command_pool.h"
#include "vk_common_entrypoints.h"
#include "vk_descriptor_update_template.h"
#include "vk_format.h"
#include "vk_graphics_state.h"
#include "vk_log.h"
#include "vk_object.h"
#include "vk_pipeline_layout.h"
#include "vk_synchronization.h"
#include "vk_util.h"

#include "pdsc/programs/pdsc_compute.h"
#include "common/pvr_apple_options.h"

/* apple-g4p (2027-01-02): the draw's fragment state and data: the current variant's, else the bound pipeline's */
static inline const struct pvr_fragment_shader_state *pvr_gfx_fs_state(const struct pvr_cmd_buffer_state *state)
{
   return state->apple_fs_variant ? &state->apple_fs_variant->state : &state->gfx_pipeline->shader_state.fragment;
}

static inline const pco_data *pvr_gfx_fs_data(const struct pvr_cmd_buffer_state *state)
{
   return state->apple_fs_variant ? &state->apple_fs_variant->fs_data : &state->gfx_pipeline->fs_data;
}

/* Structure used to pass data into pvr_compute_generate_control_stream()
 * function.
 */
struct pvr_compute_kernel_info {
   pvr_dev_addr_t indirect_buffer_addr;
   bool global_offsets_present;
   uint32_t usc_common_size;
   uint32_t usc_unified_size;
   uint32_t pds_temp_size;
   uint32_t pds_data_size;
   enum ROGUE_CDMCTRL_USC_TARGET usc_target;
   bool is_fence;
   uint32_t pds_data_offset;
   uint32_t pds_code_offset;
   enum ROGUE_CDMCTRL_SD_TYPE sd_type;
   bool usc_common_shared;
   uint32_t global_size[PVR_WORKGROUP_DIMENSIONS];
   uint32_t local_size[PVR_WORKGROUP_DIMENSIONS];
   uint32_t max_instances;
};

static void
pvr_dynamic_render_info_destroy(const struct pvr_device *device,
                                struct pvr_cmd_buffer *cmd_buffer,
                                struct pvr_dynamic_render_info *dr_info);

static void pvr_cmd_buffer_clear_values_free(struct pvr_cmd_buffer *cmd_buffer);

static void pvr_cmd_buffer_attachments_free(struct pvr_cmd_buffer *cmd_buffer);

struct pvr_renderpass_hwsetup_render *pvr_arch_pass_info_get_hw_render(
   const struct pvr_render_pass_info *render_pass_info,
   uint32_t idx)
{
   if (render_pass_info->apple_hw_render && render_pass_info->apple_hw_render_idx == idx)
      return render_pass_info->apple_hw_render;

   if (render_pass_info->dr_info)
      return &render_pass_info->dr_info->hw_render;

   return &render_pass_info->pass->hw_setup->renders[idx];
}

static void pvr_cmd_buffer_free_sub_cmd(struct pvr_cmd_buffer *cmd_buffer,
                                        struct pvr_sub_cmd *sub_cmd)
{
   bool secondary_cont;

   if (sub_cmd->owned) {
      switch (sub_cmd->type) {
      case PVR_SUB_CMD_TYPE_GRAPHICS:
         secondary_cont = cmd_buffer->vk.level ==
                             VK_COMMAND_BUFFER_LEVEL_SECONDARY &&
                          (cmd_buffer->usage_flags &
                           VK_COMMAND_BUFFER_USAGE_RENDER_PASS_CONTINUE_BIT);

         util_dynarray_fini(&sub_cmd->gfx.sec_query_indices);
         util_dynarray_fini(&sub_cmd->gfx.unbound_deferred_clears);
         util_dynarray_fini(&sub_cmd->gfx.apple_layer_words);
         util_dynarray_fini(&sub_cmd->gfx.apple_count_patches);
         util_dynarray_fini(&sub_cmd->gfx.apple_draw_patches);
         util_dynarray_fini(&sub_cmd->gfx.apple_tb_patches);
         util_dynarray_fini(&sub_cmd->gfx.apple_gsxfb_fixups);
         util_dynarray_fini(&sub_cmd->gfx.apple_clear_patches);
         util_dynarray_fini(&sub_cmd->gfx.apple_layer_jobs);
         pvr_csb_finish(&sub_cmd->gfx.control_stream);
         pvr_bo_free(cmd_buffer->device, sub_cmd->gfx.terminate_ctrl_stream);
         pvr_bo_free(cmd_buffer->device, sub_cmd->gfx.multiview_ctrl_stream);
         pvr_bo_suballoc_free(sub_cmd->gfx.depth_bias_bo);
         pvr_bo_suballoc_free(sub_cmd->gfx.scissor_bo);
         if (sub_cmd->is_dynamic_render && !secondary_cont) {
            pvr_rstate_entry_remove(cmd_buffer->device, sub_cmd->gfx.rstate);
            pvr_dynamic_render_info_destroy(cmd_buffer->device,
                                            cmd_buffer,
                                            sub_cmd->gfx.dr_info);
         }
         break;

      case PVR_SUB_CMD_TYPE_COMPUTE:
      case PVR_SUB_CMD_TYPE_QUERY:
         pvr_csb_finish(&sub_cmd->compute.control_stream);
         util_dynarray_fini(&sub_cmd->compute.apple_grid_patches);
         util_dynarray_fini(&sub_cmd->compute.apple_indirect_patches);
         util_dynarray_fini(&sub_cmd->compute.apple_tessgs_fixups);
         util_dynarray_fini(&sub_cmd->compute.apple_gsind_fixups);
         break;

      case PVR_SUB_CMD_TYPE_TRANSFER:
         list_for_each_entry_safe (struct pvr_transfer_cmd,
                                   transfer_cmd,
                                   sub_cmd->transfer.transfer_cmds,
                                   link) {
            list_del(&transfer_cmd->link);
            vk_free(&cmd_buffer->vk.pool->alloc, transfer_cmd);
         }
         break;

      case PVR_SUB_CMD_TYPE_EVENT:
         if (sub_cmd->event.type == PVR_EVENT_TYPE_WAIT)
            vk_free(&cmd_buffer->vk.pool->alloc, sub_cmd->event.wait.events);
         break;

      default:
         UNREACHABLE("Unsupported sub-command type");
      }
   }

   list_del(&sub_cmd->link);
   vk_free(&cmd_buffer->vk.pool->alloc, sub_cmd);
}

static void pvr_cmd_buffer_free_sub_cmds(struct pvr_cmd_buffer *cmd_buffer)
{
   list_for_each_entry_safe (struct pvr_sub_cmd,
                             sub_cmd,
                             &cmd_buffer->sub_cmds,
                             link) {
      pvr_cmd_buffer_free_sub_cmd(cmd_buffer, sub_cmd);
   }
}

static void pvr_cmd_buffer_free_resources(struct pvr_cmd_buffer *cmd_buffer)
{
   vk_free(&cmd_buffer->vk.pool->alloc,
           cmd_buffer->state.gfx_desc_state.push_set);
   vk_free(&cmd_buffer->vk.pool->alloc,
           cmd_buffer->state.compute_desc_state.push_set);
   pvr_cmd_buffer_attachments_free(cmd_buffer);
   pvr_cmd_buffer_clear_values_free(cmd_buffer);

   util_dynarray_fini(&cmd_buffer->state.query_indices);

   pvr_cmd_buffer_free_sub_cmds(cmd_buffer);

   list_for_each_entry_safe (struct pvr_suballoc_bo,
                             suballoc_bo,
                             &cmd_buffer->bo_list,
                             link) {
      list_del(&suballoc_bo->link);
      pvr_bo_suballoc_free(suballoc_bo);
   }

   /* At the end of any graphics job, all of these get moved elsewhere */
   assert(list_is_empty(&cmd_buffer->deferred_clears));

   util_dynarray_fini(&cmd_buffer->deferred_csb_commands);
   util_dynarray_fini(&cmd_buffer->scissor_array);
   util_dynarray_fini(&cmd_buffer->depth_bias_array);
   util_dynarray_fini(&cmd_buffer->apple_sec_clears);
}

static void pvr_cmd_buffer_reset(struct vk_command_buffer *vk_cmd_buffer,
                                 VkCommandBufferResetFlags flags)
{
   struct pvr_cmd_buffer *cmd_buffer =
      container_of(vk_cmd_buffer, struct pvr_cmd_buffer, vk);

   /* FIXME: For now we always free all resources as if
    * VK_COMMAND_BUFFER_RESET_RELEASE_RESOURCES_BIT was set.
    */
   pvr_cmd_buffer_free_resources(cmd_buffer);

   vk_command_buffer_reset(&cmd_buffer->vk);

   memset(&cmd_buffer->state, 0, sizeof(cmd_buffer->state));
   memset(&cmd_buffer->scissor_words, 0, sizeof(cmd_buffer->scissor_words));

   cmd_buffer->usage_flags = 0;
}

static void pvr_cmd_buffer_destroy(struct vk_command_buffer *vk_cmd_buffer)
{
   struct pvr_cmd_buffer *cmd_buffer =
      container_of(vk_cmd_buffer, struct pvr_cmd_buffer, vk);

   /* Cleanup command buffer tracing */
   pvr_cmd_buffer_utrace_fini(cmd_buffer);

   pvr_cmd_buffer_free_resources(cmd_buffer);
   vk_command_buffer_finish(&cmd_buffer->vk);
   vk_free(&cmd_buffer->vk.pool->alloc, cmd_buffer);
}

static const struct vk_command_buffer_ops cmd_buffer_ops = {
   .reset = pvr_cmd_buffer_reset,
   .destroy = pvr_cmd_buffer_destroy,
};

static VkResult pvr_cmd_buffer_create(struct pvr_device *device,
                                      struct vk_command_pool *pool,
                                      VkCommandBufferLevel level,
                                      VkCommandBuffer *pCommandBuffer)
{
   struct pvr_cmd_buffer *cmd_buffer;
   VkResult result;

   cmd_buffer = vk_zalloc(&pool->alloc,
                          sizeof(*cmd_buffer),
                          8U,
                          VK_SYSTEM_ALLOCATION_SCOPE_OBJECT);
   if (!cmd_buffer)
      return vk_error(device, VK_ERROR_OUT_OF_HOST_MEMORY);

   result =
      vk_command_buffer_init(pool, &cmd_buffer->vk, &cmd_buffer_ops, level);
   if (result != VK_SUCCESS) {
      vk_free(&pool->alloc, cmd_buffer);
      return result;
   }

   cmd_buffer->device = device;

   /* Initialize tracing for this command buffer */
   pvr_cmd_buffer_utrace_init(cmd_buffer);

   cmd_buffer->depth_bias_array = UTIL_DYNARRAY_INIT;
   cmd_buffer->scissor_array = UTIL_DYNARRAY_INIT;
   cmd_buffer->deferred_csb_commands = UTIL_DYNARRAY_INIT;
   cmd_buffer->apple_sec_clears = UTIL_DYNARRAY_INIT;

   list_inithead(&cmd_buffer->deferred_clears);
   list_inithead(&cmd_buffer->sub_cmds);
   list_inithead(&cmd_buffer->bo_list);

   cmd_buffer->state.cond_render_buffer_addr = 0;
   cmd_buffer->state.cond_render_invert = true;

   *pCommandBuffer = pvr_cmd_buffer_to_handle(cmd_buffer);

   return VK_SUCCESS;
}

VkResult PVR_PER_ARCH(AllocateCommandBuffers)(
   VkDevice _device,
   const VkCommandBufferAllocateInfo *pAllocateInfo,
   VkCommandBuffer *pCommandBuffers)
{
   VK_FROM_HANDLE(vk_command_pool, pool, pAllocateInfo->commandPool);
   VK_FROM_HANDLE(pvr_device, device, _device);
   VkResult result = VK_SUCCESS;
   uint32_t i;

   for (i = 0; i < pAllocateInfo->commandBufferCount; i++) {
      result = pvr_cmd_buffer_create(device,
                                     pool,
                                     pAllocateInfo->level,
                                     &pCommandBuffers[i]);
      if (result != VK_SUCCESS)
         break;
   }

   if (result != VK_SUCCESS) {
      while (i--) {
         VK_FROM_HANDLE(vk_command_buffer, cmd_buffer, pCommandBuffers[i]);
         pvr_cmd_buffer_destroy(cmd_buffer);
      }

      for (i = 0; i < pAllocateInfo->commandBufferCount; i++)
         pCommandBuffers[i] = VK_NULL_HANDLE;
   }

   return result;
}

static void pvr_cmd_buffer_update_barriers(struct pvr_cmd_buffer *cmd_buffer,
                                           enum pvr_sub_cmd_type type)
{
   struct pvr_cmd_buffer_state *state = &cmd_buffer->state;
   uint32_t barriers;

   switch (type) {
   case PVR_SUB_CMD_TYPE_GRAPHICS:
      barriers = PVR_PIPELINE_STAGE_GEOM_BIT | PVR_PIPELINE_STAGE_FRAG_BIT;
      break;

   case PVR_SUB_CMD_TYPE_COMPUTE:
      barriers = PVR_PIPELINE_STAGE_COMPUTE_BIT;
      break;

   case PVR_SUB_CMD_TYPE_QUERY:
   case PVR_SUB_CMD_TYPE_TRANSFER:
      /* Compute jobs are used for queries but to copy the results we
       * have to sync with transfer jobs because vkCmdCopyQueryPoolResults() is
       * deemed as a transfer operation by the spec.
       */
      barriers = PVR_PIPELINE_STAGE_TRANSFER_BIT;
      break;

   case PVR_SUB_CMD_TYPE_EVENT:
      barriers = 0;
      break;

   default:
      UNREACHABLE("Unsupported sub-command type");
   }

   for (uint32_t i = 0; i < ARRAY_SIZE(state->barriers_needed); i++)
      state->barriers_needed[i] |= barriers;
}

static VkResult
pvr_cmd_buffer_upload_tables(struct pvr_device *device,
                             struct pvr_cmd_buffer *cmd_buffer,
                             struct pvr_sub_cmd_gfx *const sub_cmd)
{
   const uint32_t cache_line_size =
      pvr_get_slc_cache_line_size(&device->pdevice->dev_info);
   VkResult result;

   assert(!sub_cmd->depth_bias_bo && !sub_cmd->scissor_bo);

   if (cmd_buffer->depth_bias_array.size > 0) {
      result =
         pvr_gpu_upload(device,
                        device->heaps.general_heap,
                        util_dynarray_begin(&cmd_buffer->depth_bias_array),
                        cmd_buffer->depth_bias_array.size,
                        cache_line_size,
                        &sub_cmd->depth_bias_bo);
      if (result != VK_SUCCESS)
         return result;
   }

   if (cmd_buffer->scissor_array.size > 0) {
      result = pvr_gpu_upload(device,
                              device->heaps.general_heap,
                              util_dynarray_begin(&cmd_buffer->scissor_array),
                              cmd_buffer->scissor_array.size,
                              cache_line_size,
                              &sub_cmd->scissor_bo);
      if (result != VK_SUCCESS)
         goto err_free_depth_bias_bo;
   }

   util_dynarray_clear(&cmd_buffer->depth_bias_array);
   util_dynarray_clear(&cmd_buffer->scissor_array);

   return VK_SUCCESS;

err_free_depth_bias_bo:
   pvr_bo_suballoc_free(sub_cmd->depth_bias_bo);
   sub_cmd->depth_bias_bo = NULL;

   return result;
}

static VkResult
pvr_cmd_buffer_emit_ppp_state(const struct pvr_cmd_buffer *const cmd_buffer,
                              struct pvr_csb *const csb,
                              bool geom_only)
{
   pvr_dev_addr_t ppp_addr;
   uint32_t ppp_size;

   assert(csb->stream_type == PVR_CMD_STREAM_TYPE_GRAPHICS ||
          csb->stream_type == PVR_CMD_STREAM_TYPE_GRAPHICS_DEFERRED);

   if (geom_only) {
      /* Geometry-only kicks have no render state, so use the PPP state built
       * for the dummy render target.
       */
      const struct pvr_device *const device = cmd_buffer->device;

      ppp_addr = device->dummy_rt.ppp_state_bo->dev_addr;
      ppp_size = device->dummy_rt.ppp_state_size;
   } else {
      const struct pvr_render_state *const rstate =
         cmd_buffer->state.render_pass_info.rstate;

      ppp_addr = rstate->ppp_state_bo->dev_addr;
      ppp_size = rstate->ppp_state_size;
   }

   pvr_csb_set_relocation_mark(csb);

   pvr_csb_emit (csb, VDMCTRL_PPP_STATE0, state0) {
      state0.addrmsb = ppp_addr;
      state0.word_count = ppp_size;
   }

   pvr_csb_emit (csb, VDMCTRL_PPP_STATE1, state1) {
      state1.addrlsb = ppp_addr;
   }

   pvr_csb_clear_relocation_mark(csb);

   return csb->status;
}

VkResult
pvr_arch_cmd_buffer_upload_general(struct pvr_cmd_buffer *const cmd_buffer,
                                   const void *const data,
                                   const size_t size,
                                   struct pvr_suballoc_bo **const pvr_bo_out)
{
   struct pvr_device *const device = cmd_buffer->device;
   const uint32_t cache_line_size =
      pvr_get_slc_cache_line_size(&device->pdevice->dev_info);
   struct pvr_suballoc_bo *suballoc_bo;
   VkResult result;

   result = pvr_gpu_upload(device,
                           device->heaps.general_heap,
                           data,
                           size,
                           cache_line_size,
                           &suballoc_bo);
   if (result != VK_SUCCESS)
      return pvr_cmd_buffer_set_error_unwarned(cmd_buffer, result);

   list_add(&suballoc_bo->link, &cmd_buffer->bo_list);

   *pvr_bo_out = suballoc_bo;

   return VK_SUCCESS;
}

static VkResult
pvr_cmd_buffer_upload_usc(struct pvr_cmd_buffer *const cmd_buffer,
                          const void *const code,
                          const size_t code_size,
                          uint64_t code_alignment,
                          struct pvr_suballoc_bo **const pvr_bo_out)
{
   struct pvr_device *const device = cmd_buffer->device;
   const uint32_t cache_line_size =
      pvr_get_slc_cache_line_size(&device->pdevice->dev_info);
   struct pvr_suballoc_bo *suballoc_bo;
   VkResult result;

   code_alignment = MAX2(code_alignment, cache_line_size);

   result =
      pvr_gpu_upload_usc(device, code, code_size, code_alignment, &suballoc_bo);
   if (result != VK_SUCCESS)
      return pvr_cmd_buffer_set_error_unwarned(cmd_buffer, result);

   list_add(&suballoc_bo->link, &cmd_buffer->bo_list);

   *pvr_bo_out = suballoc_bo;

   return VK_SUCCESS;
}

VkResult
pvr_arch_cmd_buffer_upload_pds(struct pvr_cmd_buffer *const cmd_buffer,
                               const uint32_t *data,
                               uint32_t data_size_dwords,
                               uint32_t data_alignment,
                               const uint32_t *code,
                               uint32_t code_size_dwords,
                               uint32_t code_alignment,
                               uint64_t min_alignment,
                               struct pvr_pds_upload *const pds_upload_out)
{
   struct pvr_device *const device = cmd_buffer->device;
   VkResult result;

   result = pvr_gpu_upload_pds(device,
                               data,
                               data_size_dwords,
                               data_alignment,
                               code,
                               code_size_dwords,
                               code_alignment,
                               min_alignment,
                               pds_upload_out);
   if (result != VK_SUCCESS)
      return pvr_cmd_buffer_set_error_unwarned(cmd_buffer, result);

   list_add(&pds_upload_out->pvr_bo->link, &cmd_buffer->bo_list);

   return VK_SUCCESS;
}

static inline VkResult
pvr_cmd_buffer_upload_pds_data(struct pvr_cmd_buffer *const cmd_buffer,
                               const uint32_t *data,
                               uint32_t data_size_dwords,
                               uint32_t data_alignment,
                               struct pvr_pds_upload *const pds_upload_out)
{
   return pvr_arch_cmd_buffer_upload_pds(cmd_buffer,
                                         data,
                                         data_size_dwords,
                                         data_alignment,
                                         NULL,
                                         0,
                                         0,
                                         data_alignment,
                                         pds_upload_out);
}

/* pbe_cs_words must be an array of length emit_count with
 * ROGUE_NUM_PBESTATE_STATE_WORDS entries
 */
static VkResult pvr_sub_cmd_gfx_per_job_fragment_programs_create_and_upload(
   struct pvr_cmd_buffer *const cmd_buffer,
   const uint32_t emit_count,
   const uint32_t *pbe_cs_words,
   const unsigned *tile_buffer_ids,
   unsigned long *layer_size,
   unsigned pixel_output_width,
   struct pvr_pds_upload *const pds_upload_out)
{
   struct pvr_pds_event_program pixel_event_program = {
      /* No data to DMA, just a DOUTU needed. */
      .num_emit_word_pairs = 0,
   };
   const uint32_t staging_buffer_size =
      PVR_DW_TO_BYTES(cmd_buffer->device->pixel_event_data_size_in_dwords);
   const VkAllocationCallbacks *const allocator = &cmd_buffer->vk.pool->alloc;
   struct pvr_device *const device = cmd_buffer->device;
   const struct pvr_device_tile_buffer_state *tile_buffer_state =
      &device->tile_buffer_state;
   struct pvr_suballoc_bo *usc_eot_program = NULL;
   struct pvr_eot_props props = {
      .emit_count = emit_count,
      .shared_words = false,
      .state_words = pbe_cs_words,
   };
   uint32_t *staging_buffer;
   uint32_t usc_temp_count;
   pco_shader *eot;
   VkResult result;

   bool has_tile_buffers = false;
   for (unsigned u = 0; u < emit_count; ++u) {
      props.rta_element_stride[u] =
         layer_size[u] / ROGUE_PBESTATE_STATE_WORD0_ADDRESS_LOW_ALIGNMENT;

      unsigned tile_buffer_id = tile_buffer_ids[u];
      if (tile_buffer_id == ~0)
         continue;

      assert(tile_buffer_id < tile_buffer_state->buffer_count);
      props.tile_buffer_addrs[u] =
         tile_buffer_state->buffers[tile_buffer_id]->vma->dev_addr.addr;
      has_tile_buffers = true;
   }

   if (has_tile_buffers) {
      props.num_output_regs = pixel_output_width;
      props.msaa_samples =
         cmd_buffer->vk.dynamic_graphics_state.ms.rasterization_samples;

      if (!props.msaa_samples)
         props.msaa_samples = 1;
   }

   eot =
      pvr_usc_eot(device->pdevice->pco_ctx, &props, &device->pdevice->dev_info);
   usc_temp_count = pco_shader_data(eot)->common.temps;

   result = pvr_cmd_buffer_upload_usc(cmd_buffer,
                                      pco_shader_binary_data(eot),
                                      pco_shader_binary_size(eot),
                                      4,
                                      &usc_eot_program);

   ralloc_free(eot);

   if (result != VK_SUCCESS)
      return result;

   pvr_pds_setup_doutu(&pixel_event_program.task_control,
                       usc_eot_program->dev_addr.addr,
                       usc_temp_count,
                       ROGUE_PDSINST_DOUTU_SAMPLE_RATE_INSTANCE,
                       false);

   /* TODO: We could skip allocating this and generate directly into the device
    * buffer thus removing one allocation and memcpy() per job. Would this
    * speed up things in a noticeable way?
    */
   staging_buffer = vk_alloc(allocator,
                             staging_buffer_size,
                             8,
                             VK_SYSTEM_ALLOCATION_SCOPE_COMMAND);
   if (!staging_buffer) {
      result = vk_error(device, VK_ERROR_OUT_OF_HOST_MEMORY);
      goto err_free_usc_pixel_program;
   }

   /* Generate the data segment. The code segment was uploaded earlier when
    * setting up the PDS static heap data.
    */
   pvr_pds_generate_pixel_event_data_segment(&pixel_event_program,
                                             staging_buffer,
                                             &device->pdevice->dev_info);

   result = pvr_cmd_buffer_upload_pds_data(
      cmd_buffer,
      staging_buffer,
      cmd_buffer->device->pixel_event_data_size_in_dwords,
      4,
      pds_upload_out);

   vk_free(allocator, staging_buffer);

   return result;

err_free_usc_pixel_program:
   list_del(&usc_eot_program->link);
   pvr_bo_suballoc_free(usc_eot_program);

   return result;
}

static VkResult pvr_sub_cmd_gfx_build_terminate_ctrl_stream(
   struct pvr_device *const device,
   const struct pvr_cmd_buffer *const cmd_buffer,
   struct pvr_sub_cmd_gfx *const gfx_sub_cmd)
{
   struct list_head bo_list;
   struct pvr_csb csb;
   VkResult result;

   pvr_csb_init(device, PVR_CMD_STREAM_TYPE_GRAPHICS, &csb);

   result = pvr_cmd_buffer_emit_ppp_state(cmd_buffer, &csb, false);
   if (result != VK_SUCCESS)
      goto err_csb_finish;

   result = pvr_arch_csb_emit_terminate(&csb);
   if (result != VK_SUCCESS)
      goto err_csb_finish;

   result = pvr_csb_bake(&csb, &bo_list);
   if (result != VK_SUCCESS)
      goto err_csb_finish;

   /* This is a trivial control stream, there's no reason it should ever require
    * more memory than a single bo can provide.
    */
   assert(list_is_singular(&bo_list));
   gfx_sub_cmd->terminate_ctrl_stream =
      list_first_entry(&bo_list, struct pvr_bo, link);

   return VK_SUCCESS;

err_csb_finish:
   pvr_csb_finish(&csb);

   return result;
}

static VkResult pvr_setup_texture_state_words(
   struct pvr_device *device,
   struct pvr_combined_image_sampler_descriptor *descriptor,
   const struct pvr_image_view *image_view,
   uint32_t view_index)
{
   const struct pvr_image *image = vk_to_pvr_image(image_view->vk.image);
   const struct pvr_image_plane *plane = pvr_single_plane_const(image);
   /* a slice of an A8 twiddled volume: the state is the whole volume's, the slice (view_index too) its z below */
   const bool slice_3d =
      pvr_apple_load_3d_slice(device->ws->features.apple_usc, image, image_view->vk.view_type);
   /*
    * 2026-12-24: the layers of a linear 3D image are its slices, those of a twiddled one no address at all: the whole
    * volume times view_index read past the image (a layered replay render's load: GLES3 texsubimage3d_pbo.*_3d kept
    * garbage around the upload).
    */
   uint64_t view_stride = plane->layer_size;
   if (device->ws->features.apple_usc && image->vk.image_type == VK_IMAGE_TYPE_3D)
      view_stride = slice_3d ? 0 : pvr_image_subresource_stride(image, plane, image_view->vk.base_mip_level);

   STATIC_ASSERT(sizeof(descriptor->image) ==
                 sizeof(image_view->image_state[PVR_TEXTURE_STATE_SAMPLE]));
   memcpy(&descriptor->image,
          &image_view->image_state[PVR_TEXTURE_STATE_SAMPLE],
          sizeof(descriptor->image));

   const struct ROGUE_TEXSTATE_IMAGE_WORD1 image_word1 = pvr_csb_unpack(
      &descriptor->image.words[1],
      TEXSTATE_IMAGE_WORD1);

   pvr_csb_pack (&descriptor->image.words[1],
                 TEXSTATE_IMAGE_WORD1,
                 word1) {
      word1 = image_word1;
      word1.texaddr =
         PVR_DEV_ADDR_OFFSET(word1.texaddr, view_stride * view_index);
   }

   if ((image_view->vk.view_type == VK_IMAGE_VIEW_TYPE_2D || slice_3d) &&
       image->vk.image_type == VK_IMAGE_TYPE_3D) {
      descriptor->image.meta[PCO_IMAGE_META_Z_SLICE] =
         fui(image_view->vk.base_array_layer);
      /*
       * 2026-12-16: the A8's load samples normalised (below): the slice's centre over the level's depth. Non-zero,
       * which also tells the winsys this load is a 3D one (pvr_g4p.c: Mesa's load program, Apple's is 2D).
       */
      if (slice_3d)
         descriptor->image.meta[PCO_IMAGE_META_Z_SLICE] =
            fui((image_view->vk.base_array_layer + view_index + 0.5f) /
                MAX2(u_minify(image->vk.extent.depth, image_view->vk.base_mip_level), 1));
   }

   pvr_csb_pack (&descriptor->sampler.words[0],
                 TEXSTATE_SAMPLER_WORD0,
                 sampler) {
      sampler.non_normalized_coords = true;
      sampler.addrmode_v = ROGUE_TEXSTATE_ADDRMODE_CLAMP_TO_EDGE;
      sampler.addrmode_u = ROGUE_TEXSTATE_ADDRMODE_CLAMP_TO_EDGE;
      sampler.minfilter = ROGUE_TEXSTATE_FILTER_POINT;
      sampler.magfilter = ROGUE_TEXSTATE_FILTER_POINT;
      sampler.dadjust = ROGUE_TEXSTATE_DADJUST_ZERO_UINT;
   }

   pvr_csb_pack (&descriptor->sampler.words[1],
                 TEXSTATE_SAMPLER_WORD1,
                 sampler) {}

   if (device->ws->features.apple_usc) {
      /*
       * apple-g4p (9.62): the A8's sampler words (nearest, clamp to edge: pvr_arch_sampler.c) and, for the load
       * program's normalised sample at the pixel position (iOS samples normalised), 1 / width and 1 / height in the
       * meta words a 2D colour load does not use
       */
      /*
       * 2026-12-07: an array view's load (layered replay renders) samples pixel coordinates unnormalised, the meta
       * scale 1.0 (the load program multiplies by it): the normalised sample of a 16 / 64-bit integer array view
       * read the texel at x + 0.5 of a 1-texel-wide image (GLES3 texsubimage3d_pbo r16ui / rgba16i 2d_array, the
       * texture's pixels outside the upload).
       */
      const bool unnorm = image_view->vk.view_type == VK_IMAGE_VIEW_TYPE_2D_ARRAY && !slice_3d;
      /* bit 17 of word 1: unnormalised coordinates (Apple's load program's sampler, 00000fff 02022400) */
      descriptor->sampler.words[0] =
         (uint64_t)(0x02000000u | 2u << 12 | 2u << 9 | (unnorm ? 1u << 17 : 0)) << 32 | 0xfff;
      descriptor->sampler.words[1] = 0;
      descriptor->image.meta[PCO_IMAGE_META_BUFFER_ELEMS] =
         fui(unnorm ? 1.0f : 1.0f / MAX2(image_view->vk.extent.width, 1));
      descriptor->image.meta[PCO_IMAGE_META_PCK_INFO] =
         fui(unnorm ? 1.0f : 1.0f / MAX2(image_view->vk.extent.height, 1));
      if (g4p_opt(SMPMETA)) /* debugging (2026-11-28): the sampler words also at shared 4..7 */
         memcpy(descriptor->image.meta, descriptor->sampler.words, 16);
   }

   return VK_SUCCESS;
}

void pvr_tile_buffer_write_addr(struct pvr_cmd_buffer *cmd_buffer, uint32_t *words, uint32_t tile_buffer)
{
   struct pvr_device *device = cmd_buffer->device;

   if (device->ws->features.apple_usc) {
      const struct pvr_apple_tb_patch patch = { .words = words, .buffer = tile_buffer };

      words[0] = words[1] = 0;
      util_dynarray_append(&cmd_buffer->state.current_sub_cmd->gfx.apple_tb_patches, patch);
      return;
   }

   assert(tile_buffer < device->tile_buffer_state.buffer_count);
   const uint64_t addr = device->tile_buffer_state.buffers[tile_buffer]->vma->dev_addr.addr;
   words[0] = (uint32_t)addr;
   words[1] = addr >> 32;
}

static VkResult
pvr_load_op_constants_create_and_upload(struct pvr_cmd_buffer *cmd_buffer,
                                        const struct pvr_load_op *load_op,
                                        uint32_t view_index,
                                        pvr_dev_addr_t *const addr_out)
{
   const struct pvr_render_pass_info *render_pass_info =
      &cmd_buffer->state.render_pass_info;
   const struct pvr_render_pass *pass = render_pass_info->pass;
   struct pvr_suballoc_bo *clear_bo;
   uint32_t attachment_count;
   bool has_depth_clear;
   bool has_depth_load;
   VkResult result;

   struct pvr_combined_image_sampler_descriptor
      texture_states[PVR_LOAD_OP_CLEARS_LOADS_MAX_RTS];
   uint32_t texture_count = 0;
   uint32_t hw_clear_value[PVR_LOAD_OP_CLEARS_LOADS_MAX_RTS *
                           PVR_CLEAR_COLOR_ARRAY_SIZE];
   uint32_t next_clear_consts = 0;
   uint32_t tb_clear[ARRAY_SIZE(hw_clear_value)], tb_words = 0;
   unsigned buffer_size;
   uint8_t *buffer;

   if (load_op->is_hw_object)
      attachment_count = load_op->hw_render->color_init_count;
   else
      attachment_count = load_op->subpass->color_count;

   for (uint32_t i = 0; i < attachment_count; i++) {
      struct pvr_image_view *image_view;
      uint32_t attachment_idx;
      const VkClearValue *clear_value;

      if (load_op->is_hw_object)
         attachment_idx = load_op->hw_render->color_init[i].index;
      else
         attachment_idx = load_op->subpass->color_attachments[i];

      image_view = render_pass_info->attachments[attachment_idx];
      clear_value = &render_pass_info->clear_values[attachment_idx];

      assert((load_op->clears_loads_state.rt_load_mask &
              load_op->clears_loads_state.rt_clear_mask) == 0);
      if (load_op->clears_loads_state.rt_load_mask & BITFIELD_BIT(i)) {
         result = pvr_setup_texture_state_words(cmd_buffer->device,
                                                &texture_states[texture_count],
                                                image_view,
                                                view_index);
         if (result != VK_SUCCESS)
            return result;

         texture_count++;
      } else if (load_op->clears_loads_state.rt_clear_mask & BITFIELD_BIT(i)) {
         const uint32_t accum_fmt_size =
            pvr_get_pbe_accum_format_size_in_bytes(image_view->vk.format);

         assert(next_clear_consts +
                   vk_format_get_blocksize(image_view->vk.format) <=
                ARRAY_SIZE(hw_clear_value));

         /* FIXME: do this at the point we store the clear values? */
         pvr_get_hw_clear_color(image_view->vk.format,
                                clear_value->color,
                                &hw_clear_value[next_clear_consts]);

         uint32_t words = DIV_ROUND_UP(accum_fmt_size, sizeof(uint32_t));
         uint32_t native[4];
         const uint32_t native_words = pvr_apple_loadop_clear_words(load_op, i, clear_value->color, native);
         if (native_words) {
            memcpy(&hw_clear_value[next_clear_consts], native, native_words * sizeof(uint32_t));
            words = native_words;
         }
         /*
          * apple-g4p (2026-12-24): a target in a tile buffer (cleared by its copy-in) goes behind the others: the
          * background program the winsys builds for a render that loads nothing walks the register targets only, so
          * every target after one in a tile buffer took the wrong words (GLES3 draw_buffers_indexed.random
          * max_required_draw_buffers.10). With loads, the load op's own program reads them in this order.
          */
         if (cmd_buffer->device->ws->features.apple_usc && !load_op->clears_loads_state.rt_load_mask &&
             load_op->clears_loads_state.mrt_setup &&
             load_op->clears_loads_state.mrt_setup->mrt_resources[i].type == USC_MRT_RESOURCE_TYPE_MEMORY) {
            memcpy(&tb_clear[tb_words], &hw_clear_value[next_clear_consts], words * sizeof(uint32_t));
            tb_words += words;
            continue;
         }
         next_clear_consts += words;
      }
   }
   memcpy(&hw_clear_value[next_clear_consts], tb_clear, tb_words * sizeof(uint32_t));
   next_clear_consts += tb_words;

   has_depth_load = false;
   for (uint32_t i = 0;
        i < ARRAY_SIZE(load_op->clears_loads_state.dest_vk_format);
        i++) {
      switch (load_op->clears_loads_state.dest_vk_format[i]) {
      case VK_FORMAT_D16_UNORM:
      case VK_FORMAT_X8_D24_UNORM_PACK32:
      case VK_FORMAT_D32_SFLOAT:
      case VK_FORMAT_D24_UNORM_S8_UINT:
      case VK_FORMAT_D32_SFLOAT_S8_UINT:
         has_depth_load = true;
         break;

      default:
         break;
      }

      if (has_depth_load)
         break;
   }

   has_depth_clear = load_op->clears_loads_state.depth_clear_to_reg != -1;

   assert(!(has_depth_clear && has_depth_load));

   if (has_depth_load) {
      const struct pvr_render_pass_attachment *attachment;
      const struct pvr_image_view *image_view;

      assert(load_op->subpass->depth_stencil_attachment !=
             VK_ATTACHMENT_UNUSED);
      assert(!load_op->is_hw_object);
      attachment =
         &pass->attachments[load_op->subpass->depth_stencil_attachment];

      image_view = render_pass_info->attachments[attachment->index];

      result = pvr_setup_texture_state_words(cmd_buffer->device,
                                             &texture_states[texture_count],
                                             image_view,
                                             view_index);
      if (result != VK_SUCCESS)
         return result;

      texture_count++;
   } else if (has_depth_clear) {
      const struct pvr_render_pass_attachment *attachment;
      VkClearValue clear_value;

      assert(load_op->subpass->depth_stencil_attachment !=
             VK_ATTACHMENT_UNUSED);
      attachment =
         &pass->attachments[load_op->subpass->depth_stencil_attachment];

      clear_value = render_pass_info->clear_values[attachment->index];

      assert(next_clear_consts < ARRAY_SIZE(hw_clear_value));
      hw_clear_value[next_clear_consts++] = fui(clear_value.depthStencil.depth);
   }

   buffer_size = next_clear_consts * sizeof(hw_clear_value[0]);
   if (texture_count > 0)
      buffer_size = ALIGN_POT(buffer_size, 4 * sizeof(uint32_t));
   unsigned words = buffer_size;
   buffer_size +=
      texture_count * sizeof(struct pvr_combined_image_sampler_descriptor);

   unsigned tile_buffer_offset = buffer_size;
   buffer_size += load_op->num_tile_buffers * sizeof(uint64_t);

   assert(!(buffer_size % sizeof(uint32_t)));
   /*
    * apple-g4p (9.69): the constants differed from what the load program reads (GLES3 color_clear.masked_rgba:
    * an assertion, the whole dEQP process lost): the buffer is the program's size, zero-filled. On the A8 the program
    * runs only for a render that loads a target (apple_load_usc); one that only clears takes the packed clear words
    * from the background program the winsys builds (RGBA8: 1 word here, 2 f16 registers in the program, unused).
    */
   const unsigned want_size = MAX2(buffer_size, load_op->shareds_count * sizeof(uint32_t));
   if (buffer_size / sizeof(uint32_t) != load_op->shareds_count) {
      if (!cmd_buffer->device->ws->features.apple_usc)
         assert(buffer_size / sizeof(uint32_t) == load_op->shareds_count);
      else if (load_op->clears_loads_state.rt_load_mask)
         pvr_g4p_not_done("load op constants: %u dwords for a program reading %u (zero-filled)", buffer_size / 4,
                          load_op->shareds_count);
   }

   result =
      pvr_arch_cmd_buffer_alloc_mem(cmd_buffer,
                                    cmd_buffer->device->heaps.general_heap,
                                    want_size,
                                    &clear_bo);
   if (result != VK_SUCCESS)
      return result;

   buffer = (uint8_t *)pvr_bo_suballoc_get_map_addr(clear_bo);
   memset(buffer, 0, want_size);
   memcpy(&buffer[0],
          hw_clear_value,
          next_clear_consts * sizeof(hw_clear_value[0]));

   memcpy(&buffer[words],
          texture_states,
          texture_count * sizeof(struct pvr_combined_image_sampler_descriptor));

   uint32_t *tile_buffers = (uint32_t *)&buffer[tile_buffer_offset];
   for (unsigned u = 0; u < load_op->num_tile_buffers; ++u)
      pvr_tile_buffer_write_addr(cmd_buffer, &tile_buffers[2 * u], u);

   *addr_out = clear_bo->dev_addr;

   return VK_SUCCESS;
}

static VkResult pvr_load_op_pds_data_create_and_upload(
   struct pvr_cmd_buffer *cmd_buffer,
   const struct pvr_load_op *load_op,
   pvr_dev_addr_t constants_addr,
   struct pvr_pds_upload *const pds_upload_out)
{
   struct pvr_device *device = cmd_buffer->device;
   const struct pvr_device_info *dev_info = &device->pdevice->dev_info;
   struct pvr_pds_pixel_shader_sa_program program = { 0 };
   uint32_t staging_buffer_size;
   uint32_t *staging_buffer;
   VkResult result;

   program.num_texture_dma_kicks = 1;

   pvr_csb_pack (&program.texture_dma_address[0],
                 PDSINST_DOUT_FIELDS_DOUTD_SRC0,
                 value) {
      value.sbase = constants_addr;
   }

   pvr_csb_pack (&program.texture_dma_control[0],
                 PDSINST_DOUT_FIELDS_DOUTD_SRC1,
                 value) {
      value.dest = ROGUE_PDSINST_DOUTD_DEST_COMMON_STORE;
      value.bsize = load_op->shareds_count;
   }

   pvr_pds_set_sizes_pixel_shader_sa_texture_data(&program, dev_info);

   staging_buffer_size = PVR_DW_TO_BYTES(program.data_size);

   staging_buffer = vk_alloc(&cmd_buffer->vk.pool->alloc,
                             staging_buffer_size,
                             8,
                             VK_SYSTEM_ALLOCATION_SCOPE_COMMAND);
   if (!staging_buffer)
      return vk_error(device, VK_ERROR_OUT_OF_HOST_MEMORY);

   pvr_pds_generate_pixel_shader_sa_texture_state_data(&program,
                                                       staging_buffer,
                                                       dev_info);

   result = pvr_cmd_buffer_upload_pds_data(cmd_buffer,
                                           staging_buffer,
                                           program.data_size,
                                           1,
                                           pds_upload_out);
   if (result != VK_SUCCESS) {
      vk_free(&cmd_buffer->vk.pool->alloc, staging_buffer);
      return result;
   }

   vk_free(&cmd_buffer->vk.pool->alloc, staging_buffer);

   return VK_SUCCESS;
}

/* FIXME: Should this function be specific to the HW background object, in
 * which case its name should be changed, or should it have the load op
 * structure passed in?
 */
static VkResult
pvr_load_op_data_create_and_upload(struct pvr_cmd_buffer *cmd_buffer,
                                   const struct pvr_load_op *load_op,
                                   uint32_t view_index,
                                   struct pvr_pds_upload *const pds_upload_out)
{
   pvr_dev_addr_t constants_addr;
   VkResult result;

   result = pvr_load_op_constants_create_and_upload(cmd_buffer,
                                                    load_op,
                                                    view_index,
                                                    &constants_addr);
   if (result != VK_SUCCESS)
      return result;

   return pvr_load_op_pds_data_create_and_upload(cmd_buffer,
                                                 load_op,
                                                 constants_addr,
                                                 pds_upload_out);
}

static void pvr_pds_bgnd_pack_state(
   const struct pvr_load_op *load_op,
   const struct pvr_pds_upload *load_op_program,
   uint64_t pds_reg_values[static const ROGUE_NUM_CR_PDS_BGRND_WORDS])
{
   pvr_csb_pack (&pds_reg_values[0], CR_PDS_BGRND0_BASE, value) {
      value.shader_addr = PVR_DEV_ADDR(load_op->pds_frag_prog.data_offset);
      value.texunicode_addr =
         PVR_DEV_ADDR(load_op->pds_tex_state_prog.code_offset);
   }

   pvr_csb_pack (&pds_reg_values[1], CR_PDS_BGRND1_BASE, value) {
      value.texturedata_addr = PVR_DEV_ADDR(load_op_program->data_offset);
   }

   pvr_csb_pack (&pds_reg_values[2], CR_PDS_BGRND3_SIZEINFO, value) {
      value.usc_sharedsize =
         DIV_ROUND_UP(load_op->const_shareds_count,
                      ROGUE_CR_PDS_BGRND3_SIZEINFO_USC_SHAREDSIZE_UNIT_SIZE);
      value.pds_texturestatesize = DIV_ROUND_UP(
         load_op_program->data_size,
         ROGUE_CR_PDS_BGRND3_SIZEINFO_PDS_TEXTURESTATESIZE_UNIT_SIZE);
      value.pds_tempsize =
         DIV_ROUND_UP(load_op->temps_count,
                      ROGUE_CR_PDS_BGRND3_SIZEINFO_PDS_TEMPSIZE_UNIT_SIZE);
   }
}

static inline VkResult pvr_load_op_state_data_create_and_upload_for_view(
   struct pvr_cmd_buffer *cmd_buffer,
   const struct pvr_load_op *load_op,
   uint32_t view_index,
   uint64_t pds_reg_values[static const ROGUE_NUM_CR_PDS_BGRND_WORDS])
{
   struct pvr_pds_upload load_op_program;
   VkResult result;

   /* FIXME: Should we free the PDS pixel event data or let it be freed
    * when the pool gets emptied?
    */
   result = pvr_load_op_data_create_and_upload(cmd_buffer,
                                               load_op,
                                               view_index,
                                               &load_op_program);
   if (result != VK_SUCCESS)
      return result;

   pvr_pds_bgnd_pack_state(load_op, &load_op_program, pds_reg_values);

   return VK_SUCCESS;
}

static VkResult pvr_load_op_state_data_create_and_upload(
   struct pvr_cmd_buffer *cmd_buffer,
   const struct pvr_load_op_state *load_op_state,
   struct pvr_view_state *view_state)
{
   for (uint32_t i = 0; i < load_op_state->load_op_count; i++) {
      const struct pvr_load_op *load_op = &load_op_state->load_ops[i];
      uint32_t view_index = load_op->view_indices[0];
      uint64_t *pds_reg_values;
      VkResult result;

      pds_reg_values = view_state->view[view_index].pds_bgnd_reg_values;
      result =
         pvr_load_op_state_data_create_and_upload_for_view(cmd_buffer,
                                                           load_op,
                                                           view_index,
                                                           pds_reg_values);
      if (result != VK_SUCCESS)
         return result;

      pds_reg_values = view_state->view[view_index].pr_pds_bgnd_reg_values;
      result =
         pvr_load_op_state_data_create_and_upload_for_view(cmd_buffer,
                                                           load_op,
                                                           view_index,
                                                           pds_reg_values);
      if (result != VK_SUCCESS)
         return result;
   }

   return VK_SUCCESS;
}

/**
 * \brief Calculates the stride in pixels based on the pitch in bytes and pixel
 * format.
 *
 * \param[in] pitch     Width pitch in bytes.
 * \param[in] vk_format Vulkan image format.
 * \return Stride in pixels.
 */
static inline uint32_t pvr_stride_from_pitch(uint32_t pitch, VkFormat vk_format)
{
   const unsigned int cpp = vk_format_get_blocksize(vk_format);

   assert(pitch % cpp == 0);

   return pitch / cpp;
}

static void pvr_setup_pbe_state(
   const struct pvr_device_info *dev_info,
   const struct pvr_render_state *rstate,
   uint32_t mrt_index,
   const struct usc_mrt_resource *mrt_resource,
   const struct pvr_image_view *const iview,
   const VkRect2D *render_area,
   const bool down_scale,
   const uint32_t samples,
   uint32_t pbe_cs_words[static const ROGUE_NUM_PBESTATE_STATE_WORDS],
   uint64_t pbe_reg_words[static const ROGUE_NUM_PBESTATE_REG_WORDS],
   uint32_t view_index,
   const struct pvr_apple_tbcopy *bounce /* apple-g4p: stored here instead of in the image (or NULL) */)
{
   const struct pvr_image *image = pvr_image_view_get_image(iview);
   const struct pvr_image_plane *plane = pvr_view_plane_const(image, iview->vk.aspects);
   uint32_t level_pitch = bounce ? bounce->bounce_pitch : plane->mip_levels[iview->vk.base_mip_level].pitch;

   struct pvr_pbe_surf_params surface_params;
   struct pvr_pbe_render_params render_params;
   bool with_packed_usc_channel;
   const uint8_t *swizzle;
   uint32_t position;

   /* down_scale should be true when performing a resolve, in which case there
    * should be more than one sample.
    */
   assert((down_scale && samples > 1U) || (!down_scale && samples == 1U));

   /* Setup surface parameters. */

   if (PVR_HAS_FEATURE(dev_info, usc_f16sop_u8)) {
      with_packed_usc_channel = vk_format_is_unorm(iview->vk.format) ||
                                vk_format_is_snorm(iview->vk.format);
   } else {
      with_packed_usc_channel = false;
   }

   swizzle = pvr_get_format_swizzle(iview->vk.format);
   memcpy(surface_params.swizzle, swizzle, sizeof(surface_params.swizzle));

   pvr_arch_pbe_get_src_format_and_gamma(iview->vk.format,
                                         PVR_PBE_GAMMA_NONE,
                                         with_packed_usc_channel,
                                         &surface_params.source_format,
                                         &surface_params.gamma);

   surface_params.is_normalized =
      pvr_vk_format_is_fully_normalized(iview->vk.format);
   surface_params.pbe_packmode = pvr_arch_get_pbe_packmode(iview->vk.format);
   surface_params.nr_components = vk_format_get_nr_components(iview->vk.format);

   if (image->memlayout == PVR_MEMLAYOUT_LINEAR) {
      /*
       * apple-g4p (9.69): linear images (all of the A8's): the subresource's address for every image type
       * (pvr_image_subresource_offset(): array layers in both layouts, a 3D level's z slices; re/A8-GPU-MODEL.md 1)
       */
      /*
       * the 3D slice once (9.69): a 2D view of a 3D image has the slice as its base array layer and as its storage
       * z slice offset both; the sum put slice n at 2n slices, past the image from the middle (GLES3.1 copy_image
       * ..._to_texture3d: renders into slices 7 / 8 of a 65x65x9 image wrote into the next buffer, a VDM stream: hang)
       */
      const uint32_t slice = iview->vk.view_type == VK_IMAGE_VIEW_TYPE_3D ? iview->vk.storage.z_slice_offset
                                                                         : iview->vk.base_array_layer;
      const uint32_t index = (image->vk.image_type == VK_IMAGE_TYPE_3D ? slice : iview->vk.base_array_layer) + view_index;
      /* + plane->offset (apple-g4p 2026-12-06): a single-plane view of a multi-planar image (0 otherwise) */
      surface_params.addr = PVR_DEV_ADDR_OFFSET(
         image->vma->dev_addr,
         plane->addr_offset + pvr_image_subresource_offset(image, plane, iview->vk.base_mip_level, index));
   } else {
      /*
       * apple-g4p (G4P_LAYERREPLAY=1): a layer of a 3D image's 2D-array view is a z slice (the PBE's slice below),
       * not an image layer: layer_size * view_index went past the image (geometry.layered.3d)
       */
      const bool apple_slice = image->vk.image_type == VK_IMAGE_TYPE_3D && view_index &&
                               container_of(image->vk.base.device, struct pvr_device, vk)->ws->features.apple_usc;
      /* FIXME: Should we have an inline function to return the address of a mip
       * level?
       */
      surface_params.addr = PVR_DEV_ADDR_OFFSET(
         image->vma->dev_addr,
         plane->addr_offset + (apple_slice ? 0 : plane->layer_size * view_index) +
            plane->mip_levels[iview->vk.base_mip_level].offset);
      if (!iview->vk.storage.z_slice_offset) {
         surface_params.addr =
            PVR_DEV_ADDR_OFFSET(surface_params.addr,
                                iview->vk.base_array_layer * plane->layer_size);
      }
   }

   if (bounce)
      surface_params.addr = PVR_DEV_ADDR(bounce->bounce);

   surface_params.mem_layout = image->memlayout;
   surface_params.stride = pvr_stride_from_pitch(level_pitch, iview->vk.format);
   surface_params.depth = iview->vk.extent.depth;
   surface_params.width = iview->vk.extent.width;
   surface_params.height = iview->vk.extent.height;
   surface_params.z_only_render = false;
   surface_params.down_scale = down_scale;

   /* Setup render parameters. */

   if (mrt_resource->type == USC_MRT_RESOURCE_TYPE_MEMORY) {
      position = mrt_resource->mem.offset_dw;
   } else {
      assert(mrt_resource->type == USC_MRT_RESOURCE_TYPE_OUTPUT_REG);
      assert(mrt_resource->reg.offset == 0);

      position = mrt_resource->reg.output_reg;
   }

   assert(position <= 3 || PVR_HAS_FEATURE(dev_info, eight_output_registers));

   switch (position) {
   case 0:
   case 4:
      render_params.source_start = PVR_PBE_STARTPOS_BIT0;
      break;
   case 1:
   case 5:
      render_params.source_start = PVR_PBE_STARTPOS_BIT32;
      break;
   case 2:
   case 6:
      render_params.source_start = PVR_PBE_STARTPOS_BIT64;
      break;
   case 3:
   case 7:
      render_params.source_start = PVR_PBE_STARTPOS_BIT96;
      break;
   default:
      assert(!"Invalid output register");
      break;
   }

#define PVR_DEC_IF_NOT_ZERO(_v) (((_v) > 0) ? (_v) - 1 : 0)

   render_params.min_x_clip = MAX2(0, render_area->offset.x);
   render_params.min_y_clip = MAX2(0, render_area->offset.y);
   render_params.max_x_clip = MIN2(
      rstate->width - 1,
      PVR_DEC_IF_NOT_ZERO(render_area->offset.x + render_area->extent.width));
   render_params.max_y_clip = MIN2(
      rstate->height - 1,
      PVR_DEC_IF_NOT_ZERO(render_area->offset.y + render_area->extent.height));

#undef PVR_DEC_IF_NOT_ZERO

   /*
    * apple-g4p (9.69): a linear image's surface address above already holds the 3D slice: the PBE's zslice must not
    * add it again.
    */
   render_params.slice = image->memlayout == PVR_MEMLAYOUT_LINEAR &&
                               container_of(image->vk.base.device, struct pvr_device, vk)->ws->features.apple_usc
                            ? 0
                            : iview->vk.storage.z_slice_offset;
   if (image->memlayout != PVR_MEMLAYOUT_LINEAR && image->vk.image_type == VK_IMAGE_TYPE_3D && view_index &&
       container_of(image->vk.base.device, struct pvr_device, vk)->ws->features.apple_usc)
      render_params.slice += view_index; /* G4P_LAYERREPLAY=1: the layer's z slice (above) */
   if (g4p_opt(PBEDBG)) /* debug (9.69): the target's subresource and address */
      mesa_loge("g4p pbe: image %s %ux%ux%u levels %u layers %u bo %#" PRIx64 "+%#" PRIx64 " view type %d level %u "
                "layer %u z_slice_offset %u view_index %u -> addr %#" PRIx64 " stride %u depth %u size %ux%u",
                image->vk.image_type == VK_IMAGE_TYPE_3D ? "3D" : "2D", image->vk.extent.width, image->vk.extent.height,
                image->vk.extent.depth, image->vk.mip_levels, image->vk.array_layers, image->vma->dev_addr.addr,
                (uint64_t)image->vma->size, iview->vk.view_type, iview->vk.base_mip_level, iview->vk.base_array_layer,
                iview->vk.storage.z_slice_offset, view_index, surface_params.addr.addr, surface_params.stride,
                surface_params.depth, surface_params.width, surface_params.height);
   if (g4p_opt(PBEDBG))
      mesa_loge("g4p pbe: plane size %#" PRIx64 " layer_size %#" PRIx64 " physical %ux%ux%u level %u pitch %u height_pitch %u "
                "size %#x offset %#x", (uint64_t)plane->size, (uint64_t)plane->layer_size, plane->physical_extent.width,
                plane->physical_extent.height, plane->physical_extent.depth, iview->vk.base_mip_level,
                plane->mip_levels[iview->vk.base_mip_level].pitch, plane->mip_levels[iview->vk.base_mip_level].height_pitch,
                (unsigned)plane->mip_levels[iview->vk.base_mip_level].size,
                (unsigned)plane->mip_levels[iview->vk.base_mip_level].offset);

   render_params.mrt_index = mrt_index;

   pvr_arch_pbe_pack_state(dev_info,
                           &surface_params,
                           &render_params,
                           pbe_cs_words,
                           pbe_reg_words);
}

static struct pvr_render_target *
pvr_get_render_target(const struct pvr_renderpass_hwsetup_render *hw_render,
                      const struct pvr_render_state *rstate)
{
   uint32_t rt_idx = 0;

   switch (hw_render->sample_count) {
   case 1:
   case 2:
   case 4:
   case 8:
      rt_idx = util_logbase2(hw_render->sample_count);
      break;

   default:
      UNREACHABLE("Unsupported sample count");
      break;
   }

   return &rstate->render_targets[rt_idx];
}

static uint32_t pvr_get_pixel_output_width(
   const struct pvr_renderpass_hwsetup_render *hw_render,
   const struct pvr_device_info *dev_info)
{
   /* Default value based on the maximum value found in all existing cores. The
    * maximum is used as this is being treated as a lower bound, making it a
    * "safer" choice than the minimum value found in all existing cores.
    */
   const uint32_t min_output_regs =
      PVR_GET_FEATURE_VALUE(dev_info, usc_min_output_registers_per_pix, 2U);
   const uint32_t width = MAX2(hw_render->output_regs_count, min_output_regs);

   return util_next_power_of_two(width);
}

static inline bool
pvr_ds_attachment_requires_zls(const struct pvr_ds_attachment *attachment)
{
   bool zls_used;

   zls_used = attachment->load.d || attachment->load.s;
   zls_used |= attachment->store.d || attachment->store.s;

   return zls_used;
}

/**
 * \brief If depth and/or stencil attachment dimensions are not tile-aligned,
 * then we may need to insert some additional transfer subcommands.
 *
 * It's worth noting that we check whether the dimensions are smaller than a
 * tile here, rather than checking whether they're tile-aligned - this relies
 * on the assumption that we can safely use any attachment with dimensions
 * larger than a tile. If the attachment is twiddled, it will be over-allocated
 * to the nearest power-of-two (which will be tile-aligned). If the attachment
 * is not twiddled, we don't need to worry about tile-alignment at all.
 */
static bool pvr_sub_cmd_gfx_requires_ds_subtile_alignment(
   const struct pvr_device_info *dev_info,
   const struct pvr_render_job *job)
{
   const struct pvr_image *const ds_image =
      pvr_image_view_get_image(job->ds.iview);
   const struct pvr_image_plane *const ds_plane =
      pvr_single_plane_const(ds_image);
   uint32_t zls_tile_size_x;
   uint32_t zls_tile_size_y;

   rogue_get_zls_tile_size_xy(dev_info, &zls_tile_size_x, &zls_tile_size_y);

   if (ds_plane->physical_extent.width >= zls_tile_size_x &&
       ds_plane->physical_extent.height >= zls_tile_size_y) {
      return false;
   }

   /* If we have the zls_subtile feature, we can skip the alignment iff:
    *  - The attachment is not multisampled, and
    *  - The depth and stencil attachments are the same.
    */
   if (PVR_HAS_FEATURE(dev_info, zls_subtile) &&
       ds_image->vk.samples == VK_SAMPLE_COUNT_1_BIT &&
       job->has_stencil_attachment == job->has_depth_attachment) {
      return false;
   }

   /* No ZLS functions enabled; nothing to do. */
   if ((!job->has_depth_attachment && !job->has_stencil_attachment) ||
       !pvr_ds_attachment_requires_zls(&job->ds)) {
      return false;
   }

   return true;
}

static VkResult
pvr_sub_cmd_gfx_align_ds_subtiles(struct pvr_cmd_buffer *const cmd_buffer,
                                  struct pvr_sub_cmd_gfx *const gfx_sub_cmd)
{
   struct pvr_sub_cmd *const prev_sub_cmd =
      container_of(gfx_sub_cmd, struct pvr_sub_cmd, gfx);
   struct pvr_ds_attachment *const ds = &gfx_sub_cmd->job.ds;
   const struct pvr_image *const ds_image = pvr_image_view_get_image(ds->iview);
   const struct pvr_image_plane *const ds_plane =
      pvr_single_plane_const(ds_image);
   const VkFormat copy_format = pvr_get_raw_copy_format(ds_image->vk.format);

   struct pvr_suballoc_bo *buffer;
   uint32_t buffer_layer_size;
   VkBufferImageCopy2 region;
   VkExtent2D zls_tile_size;
   VkExtent2D rounded_size;
   uint32_t buffer_size;
   VkExtent2D scale;
   VkResult result;

   /* The operations below assume the last command in the buffer was the target
    * gfx subcommand. Assert that this is the case.
    */
   assert(list_last_entry(&cmd_buffer->sub_cmds, struct pvr_sub_cmd, link) ==
          prev_sub_cmd);
   assert(prev_sub_cmd == cmd_buffer->state.current_sub_cmd);

   if (!pvr_ds_attachment_requires_zls(ds))
      return VK_SUCCESS;

   rogue_get_zls_tile_size_xy(&cmd_buffer->device->pdevice->dev_info,
                              &zls_tile_size.width,
                              &zls_tile_size.height);
   rogue_get_isp_scale_xy_from_samples(ds_image->vk.samples,
                                       &scale.width,
                                       &scale.height);

   rounded_size = (VkExtent2D){
      .width = ALIGN_POT(ds_plane->physical_extent.width, zls_tile_size.width),
      .height =
         ALIGN_POT(ds_plane->physical_extent.height, zls_tile_size.height),
   };

   buffer_layer_size = vk_format_get_blocksize(ds_image->vk.format) *
                       rounded_size.width * rounded_size.height * scale.width *
                       scale.height;

   if (ds->iview->vk.layer_count > 1)
      buffer_layer_size = ALIGN_POT(buffer_layer_size, ds_image->alignment);

   buffer_size = buffer_layer_size * ds->iview->vk.layer_count;

   result =
      pvr_arch_cmd_buffer_alloc_mem(cmd_buffer,
                                    cmd_buffer->device->heaps.general_heap,
                                    buffer_size,
                                    &buffer);
   if (result != VK_SUCCESS)
      return result;

   region = (VkBufferImageCopy2){
      .sType = VK_STRUCTURE_TYPE_BUFFER_IMAGE_COPY_2,
      .pNext = NULL,
      .bufferOffset = 0,
      .bufferRowLength = rounded_size.width,
      .bufferImageHeight = rounded_size.height,
      .imageSubresource = {
         .aspectMask = VK_IMAGE_ASPECT_DEPTH_BIT | VK_IMAGE_ASPECT_STENCIL_BIT,
         .mipLevel = ds->iview->vk.base_mip_level,
         .baseArrayLayer = ds->iview->vk.base_array_layer,
         .layerCount = ds->iview->vk.layer_count,
      },
      .imageOffset = { 0 },
      .imageExtent = {
         .width = ds->iview->vk.extent.width,
         .height = ds->iview->vk.extent.height,
         .depth = 1,
      },
   };

   if (ds->load.d || ds->load.s) {
      struct pvr_sub_cmd *new_sub_cmd;

      cmd_buffer->state.current_sub_cmd = NULL;

      result = pvr_arch_cmd_buffer_start_sub_cmd(cmd_buffer,
                                                 PVR_SUB_CMD_TYPE_TRANSFER);
      if (result != VK_SUCCESS)
         return result;

      new_sub_cmd = cmd_buffer->state.current_sub_cmd;

      result = pvr_copy_image_to_buffer_region_format(cmd_buffer,
                                                      ds_image,
                                                      buffer->dev_addr,
                                                      ds_image->alignment,
                                                      &region,
                                                      copy_format,
                                                      copy_format);
      if (result != VK_SUCCESS)
         return result;

      new_sub_cmd->transfer.serialize_with_frag = true;

      result = pvr_arch_cmd_buffer_end_sub_cmd(cmd_buffer);
      if (result != VK_SUCCESS)
         return result;

      /* Now we have to fiddle with cmd_buffer to place this transfer command
       * *before* the target gfx subcommand.
       *
       * Note the doc for list_move_to() is subtly wrong - item is placed
       * directly *after* loc in the list, not "in front of".
       */
      list_move_to(&new_sub_cmd->link, prev_sub_cmd->link.prev);

      cmd_buffer->state.current_sub_cmd = prev_sub_cmd;
   }

   if (ds->store.d || ds->store.s) {
      cmd_buffer->state.current_sub_cmd = NULL;

      result = pvr_arch_cmd_buffer_start_sub_cmd(cmd_buffer,
                                                 PVR_SUB_CMD_TYPE_TRANSFER);
      if (result != VK_SUCCESS)
         return result;

      result = pvr_copy_buffer_to_image_region_format(cmd_buffer,
                                                      buffer->dev_addr,
                                                      ds_image->alignment,
                                                      ds_image,
                                                      &region,
                                                      copy_format,
                                                      copy_format,
                                                      0);
      if (result != VK_SUCCESS)
         return result;

      cmd_buffer->state.current_sub_cmd->transfer.serialize_with_frag = true;

      result = pvr_arch_cmd_buffer_end_sub_cmd(cmd_buffer);
      if (result != VK_SUCCESS)
         return result;

      cmd_buffer->state.current_sub_cmd = prev_sub_cmd;
   }

   /* Finally, patch up the target graphics sub_cmd to use the correctly-strided
    * buffer.
    */
   ds->has_alignment_transfers = true;
   ds->addr = buffer->dev_addr;
   ds->base_array_layer = 0;
   ds->physical_extent = rounded_size;
   ds->layer_size = buffer_layer_size;

   gfx_sub_cmd->wait_on_previous_transfer = true;

   return VK_SUCCESS;
}

struct pvr_emit_state {
   uint32_t pbe_cs_words[PVR_MAX_COLOR_ATTACHMENTS]
                        [ROGUE_NUM_PBESTATE_STATE_WORDS];

   /* apple-g4p: the first emit's format has red and blue swapped (BGRA) */
   bool swap_rb0;
   /* apple-g4p: the first emit's format (the winsys picks the A8 end-of-tile words from it, 9.67) */
   VkFormat format0;
   /* apple-g4p (9.69): every emit's (the multi-target end of tile) */
   bool swap_rbn[PVR_MAX_COLOR_ATTACHMENTS];
   VkFormat formatn[PVR_MAX_COLOR_ATTACHMENTS];
   uint32_t out_reg[PVR_MAX_COLOR_ATTACHMENTS]; /* apple-g4p: its first output register, ~0: in a tile buffer */
   uint32_t apple_packed; /* apple-g4p: bit per emit, usc_mrt_resource::apple_packed */

   uint64_t pbe_reg_words[PVR_MAX_COLOR_ATTACHMENTS]
                         [ROGUE_NUM_PBESTATE_REG_WORDS];

   unsigned tile_buffer_ids[PVR_MAX_COLOR_ATTACHMENTS];

   unsigned long layer_size[PVR_MAX_COLOR_ATTACHMENTS];

   struct pvr_apple_tbcopy apple_tbcopy[PVR_MAX_COLOR_ATTACHMENTS];
   uint32_t apple_tbcopy_count;

   uint32_t emit_count;
};

static VkResult
pvr_setup_emit_state(struct pvr_cmd_buffer *cmd_buffer,
                     const struct pvr_device_info *dev_info,
                     const struct pvr_renderpass_hwsetup_render *hw_render,
                     struct pvr_render_pass_info *render_pass_info,
                     uint32_t view_index,
                     struct pvr_emit_state *emit_state)
{
   assert(hw_render->pbe_emits <= PVR_NUM_PBE_EMIT_REGS);

   if (hw_render->eot_surface_count == 0) {
      emit_state->emit_count = 1;
      pvr_csb_pack (&emit_state->pbe_cs_words[0][1],
                    PBESTATE_STATE_WORD1,
                    state) {
         state.emptytile = true;
      }
      return VK_SUCCESS;
   }

   static_assert(USC_MRT_RESOURCE_TYPE_OUTPUT_REG + 1 ==
                    USC_MRT_RESOURCE_TYPE_MEMORY,
                 "The loop below needs adjusting.");

   emit_state->emit_count = 0;
   emit_state->apple_packed = 0;
   for (uint32_t resource_type = USC_MRT_RESOURCE_TYPE_OUTPUT_REG;
        resource_type <= USC_MRT_RESOURCE_TYPE_MEMORY;
        resource_type++) {
      for (uint32_t i = 0; i < hw_render->eot_surface_count; i++) {
         const struct pvr_render_state *rstate = render_pass_info->rstate;
         const struct pvr_renderpass_hwsetup_eot_surface *surface =
            &hw_render->eot_surfaces[i];
         const struct pvr_image_view *iview =
            render_pass_info->attachments[surface->attachment_idx];
         const struct usc_mrt_resource *mrt_resource =
            &hw_render->eot_setup.mrt_resources[surface->mrt_idx];
         uint32_t samples = 1;

         if (mrt_resource->type != resource_type)
            continue;

         const struct pvr_image *image = pvr_image_view_get_image(iview);

         if (PVR_HAS_FEATURE(dev_info, gs_rta_support) &&
             rstate->layers > 1 &&
             image->memlayout != PVR_MEMLAYOUT_3DTWIDDLED) {
            /*
             * apple-g4p (2026-12-06): a view of one plane of a multi-planar image (ycbcr render_attachment): that
             * plane's layer stride (pvr_single_plane_const asserted)
             */
            const struct pvr_image_plane *plane = pvr_view_plane_const(image, iview->vk.aspects);

            emit_state->layer_size[emit_state->emit_count] = plane->layer_size;
         }

         if (surface->need_resolve) {
            const struct pvr_image_view *resolve_src =
               render_pass_info->attachments[surface->src_attachment_idx];

            /* Attachments that are the destination of resolve operations must
             * be loaded before their next use.
             */
            render_pass_info->enable_bg_tag = true;
            render_pass_info->process_empty_tiles = true;

            if (surface->resolve_type != PVR_RESOLVE_TYPE_PBE)
               continue;

            samples = (uint32_t)resolve_src->vk.image->samples;
         }

         assert(emit_state->emit_count < ARRAY_SIZE(emit_state->pbe_cs_words));
         assert(emit_state->emit_count < ARRAY_SIZE(emit_state->pbe_reg_words));

         emit_state->tile_buffer_ids[emit_state->emit_count] =
            mrt_resource->type == USC_MRT_RESOURCE_TYPE_MEMORY
               ? mrt_resource->mem.tile_buffer
               : ~0;

         if (emit_state->emit_count == 0) {
            emit_state->swap_rb0 = pvr_get_format_swizzle(iview->vk.format)[0] == PIPE_SWIZZLE_Z;
            emit_state->format0 = iview->vk.format;
         }
         emit_state->swap_rbn[emit_state->emit_count] = pvr_get_format_swizzle(iview->vk.format)[0] == PIPE_SWIZZLE_Z;
         struct pvr_apple_tbcopy *bounce = NULL;
         {
            const struct pvr_image *img = pvr_image_view_get_image(iview);
            const struct pvr_image_plane *pl = &img->planes[0];
            const struct pvr_mip_level *ml = &pl->mip_levels[iview->vk.base_mip_level];
            const uint64_t a = img->dev_addr.addr + pl->addr_offset +
                               pvr_image_subresource_offset(img, pl, iview->vk.base_mip_level,
                                                            iview->vk.base_array_layer);
            if (mrt_resource->type == USC_MRT_RESOURCE_TYPE_MEMORY &&
                emit_state->apple_tbcopy_count < PVR_MAX_COLOR_ATTACHMENTS) {
               emit_state->apple_tbcopy[emit_state->apple_tbcopy_count++] = (struct pvr_apple_tbcopy){
                  .tile_buffer = mrt_resource->mem.tile_buffer,
                  .offset_dw = mrt_resource->mem.offset_dw,
                  .addr = a,
                  /* the buffer holds the framebuffer's pixels, the view can be larger */
                  .width = MIN2(iview->vk.extent.width, rstate->width),
                  .height = MIN2(iview->vk.extent.height, rstate->height),
                  .stride = pvr_stride_from_pitch(ml->pitch, iview->vk.format),
                  .format = iview->vk.format,
                  .layout = img->memlayout,
               };
               /* the attachment's load op and clear colour (render passes and dynamic rendering) */
               const struct pvr_render_pass_attachment *pa =
                  render_pass_info->pass ? &render_pass_info->pass->attachments[surface->attachment_idx]
                  : render_pass_info->dr_info ? &render_pass_info->dr_info->attachments[surface->attachment_idx]
                                              : NULL;
               struct pvr_apple_tbcopy *tc = &emit_state->apple_tbcopy[emit_state->apple_tbcopy_count - 1];
               if (pa && pa->load_op == VK_ATTACHMENT_LOAD_OP_CLEAR && render_pass_info->clear_values) {
                  tc->clear = true;
                  memcpy(tc->clear_raw, render_pass_info->clear_values[surface->attachment_idx].color.uint32,
                         sizeof(tc->clear_raw));
               }
               /*
                * 2026-11-30: a target in a tile buffer is copied out after the render (the A8's end of tile stores
                * the output registers only): no end-of-tile emit, so the winsys counts the register targets alone
                * (it saw 3 targets / 6 registers for 2 + 1 and stored the first only).
                */
               continue;
            }
            /* rows or a base the end of tile cannot store (MMU fault, hung GPU): into a buffer, copied after the render */
            if (cmd_buffer->device->ws->features.apple_usc && img->memlayout == PVR_MEMLAYOUT_LINEAR &&
                (ml->pitch % 16 || a % 64) && emit_state->apple_tbcopy_count < PVR_MAX_COLOR_ATTACHMENTS) {
               const uint32_t cpp = vk_format_get_blocksize(iview->vk.format);
               const uint32_t bounce_pitch = cpp * align(iview->vk.extent.width, 32);
               struct pvr_suballoc_bo *bo;
               const VkResult result =
                  pvr_arch_cmd_buffer_alloc_mem(cmd_buffer, cmd_buffer->device->heaps.general_heap,
                                                (uint64_t)bounce_pitch * align(iview->vk.extent.height, 32), &bo);
               if (result != VK_SUCCESS)
                  return result;
               bounce = &emit_state->apple_tbcopy[emit_state->apple_tbcopy_count++];
               *bounce = (struct pvr_apple_tbcopy){
                  .tile_buffer = ~0U,
                  .addr = a - pvr_image_subresource_offset(img, pl, iview->vk.base_mip_level, iview->vk.base_array_layer) +
                          pvr_image_subresource_offset(img, pl, iview->vk.base_mip_level,
                                                       iview->vk.base_array_layer + view_index),
                  .width = iview->vk.extent.width,
                  .height = iview->vk.extent.height,
                  .bounce = bo->dev_addr.addr,
                  .bounce_pitch = bounce_pitch,
                  .pitch = ml->pitch,
                  .row_B = cpp * iview->vk.extent.width,
               };
            }
         }
         emit_state->formatn[emit_state->emit_count] = iview->vk.format;
         emit_state->out_reg[emit_state->emit_count] =
            mrt_resource->type == USC_MRT_RESOURCE_TYPE_OUTPUT_REG ? mrt_resource->reg.output_reg : ~0U;
         if (mrt_resource->type == USC_MRT_RESOURCE_TYPE_OUTPUT_REG && mrt_resource->apple_packed)
            emit_state->apple_packed |= BITFIELD_BIT(emit_state->emit_count);

         pvr_setup_pbe_state(dev_info,
                             rstate,
                             emit_state->emit_count,
                             mrt_resource,
                             iview,
                             &render_pass_info->render_area,
                             surface->need_resolve,
                             samples,
                             emit_state->pbe_cs_words[emit_state->emit_count],
                             emit_state->pbe_reg_words[emit_state->emit_count],
                             view_index,
                             bounce);
         emit_state->emit_count += 1;
      }
   }

   return VK_SUCCESS;
}

static inline bool
pvr_is_render_area_tile_aligned(const struct pvr_cmd_buffer *cmd_buffer,
                                const struct pvr_image_view *iview)
{
   const VkRect2D *render_area =
      &cmd_buffer->state.render_pass_info.render_area;

   return render_area->offset.x == 0 && render_area->offset.y == 0 &&
          render_area->extent.height == iview->vk.extent.height &&
          render_area->extent.width == iview->vk.extent.width;
}

static VkResult pvr_render_targets_dataset_init(
   struct pvr_device *device,
   struct pvr_render_state *rstate,
   const struct pvr_renderpass_hwsetup_render *hw_render);

/*
 * apple-g4p (2026-12-03, G4P_LAYERREPLAY=1): layered rendering by one render per framebuffer layer. The A8 has no
 * render target arrays (no gs_rta_support): a render draws one layer. A render of a layered framebuffer with draws of
 * layered geometry shader pipelines (their rast VS culls the primitives of other layers than PVR_POLY_PC_LAYER) is
 * submitted once per layer by pvr_arch_queue.c, as multiview submits once per view: here each layer's targets (PBE
 * state words with the layer's address, and its end-of-tile program), and its background, the load op's constants
 * for the layer (a load samples the layer: pvr_setup_texture_state_words' view offset; a clear has the same values).
 * The deferred transfer clears of layers past 0 made at the start of the render are dropped: every layer's render
 * clears itself as layer 0's does. Not for: multiview, SPM barrier renders, tile-buffer targets, subpass load ops,
 * suspended renders without their store and load (each is a whole render,
 * pvr_arch_CmdBeginRendering, 2026-12-26: random.seed35_geometry_multiview). Draws of other pipelines in the same render (no gl_Layer: layer 0) are drawn
 * into every layer (warned); attachment clears inside the render stay deferred transfers after it (not ordered with
 * the layered draws).
 */
static VkResult pvr_apple_layer_jobs_init(const struct pvr_device_info *dev_info,
                                          struct pvr_cmd_buffer *cmd_buffer,
                                          struct pvr_sub_cmd_gfx *sub_cmd,
                                          const struct pvr_renderpass_hwsetup_render *hw_render)
{
   struct pvr_render_pass_info *render_pass_info = &cmd_buffer->state.render_pass_info;
   struct pvr_render_job *job = &sub_cmd->job;
   const struct pvr_render_state *rstate = render_pass_info->rstate;
   const bool dbg = g4p_opt(WSIDBG) || g4p_opt(LAYERDBG);
   const char *why = NULL;

   sub_cmd->apple_layers = 0;
   if (!cmd_buffer->device->ws->features.apple_usc || !rstate || rstate->layers <= 1 ||
       !sub_cmd->apple_layered_draws)
      return VK_SUCCESS;

   if (hw_render->view_mask != 1 || sub_cmd->multiview_enabled)
      why = "multiview";
   else if (sub_cmd->barrier_store || sub_cmd->barrier_load)
      why = "SPM barrier render";
   else if (job->apple_tbcopy_count)
      why = "tile-buffer targets";
   for (uint32_t i = 0; !why && hw_render->subpasses && i < hw_render->subpass_count; i++) {
      if (hw_render->subpasses[i].load_op)
         why = "subpass load op";
   }
   /* a load samples the layer at a layer offset, a 3D image's at its slice (pvr_setup_texture_state_words,
    * 2026-12-24; before, GLES3 texsubimage3d_pbo.*_3d uploaded slice 0 only) */
   if (why) {
      pvr_g4p_not_done("layered geometry shader output drawn into layer 0 only (%s)", why);
      return VK_SUCCESS;
   }

   const uint32_t layers = MIN2(rstate->layers, 256U);
   util_dynarray_clear(&sub_cmd->apple_layer_jobs);
   if (!util_dynarray_resize(&sub_cmd->apple_layer_jobs, struct pvr_apple_layer_job, layers))
      return vk_error(cmd_buffer, VK_ERROR_OUT_OF_HOST_MEMORY);
   struct pvr_apple_layer_job *lj = util_dynarray_begin(&sub_cmd->apple_layer_jobs);

   const unsigned pixel_output_width = pvr_get_pixel_output_width(hw_render, dev_info);
   const struct pvr_load_op_state *load_op_state = sub_cmd->apple_split_load && hw_render->apple_reload_state
                                                       ? hw_render->apple_reload_state
                                                       : hw_render->load_op_state;

   for (uint32_t layer = 0; layer < layers; layer++) {
      struct pvr_apple_layer_job *l = &lj[layer];

      memset(l, 0, sizeof(*l));
      if (layer == 0) {
         /* layer 0's render is the one set up above */
         memcpy(l->pbe_cs_words[0], job->pbe_cs_words0, sizeof(l->pbe_cs_words[0]));
         for (unsigned k = 1; k < 4; k++)
            memcpy(l->pbe_cs_words[k], job->pbe_cs_wordsn[k - 1], sizeof(l->pbe_cs_words[k]));
         l->pds_pixel_event_data_offset = job->view_state.view[0].pds_pixel_event_data_offset;
         memcpy(l->pbe_reg_words, job->pbe_reg_words, sizeof(l->pbe_reg_words));
         memcpy(l->pds_bgnd_reg_values, job->view_state.view[0].pds_bgnd_reg_values, sizeof(l->pds_bgnd_reg_values));
         memcpy(l->pr_pds_bgnd_reg_values, job->view_state.view[0].pr_pds_bgnd_reg_values,
                sizeof(l->pr_pds_bgnd_reg_values));
      } else {
         struct pvr_emit_state emit_state = { 0 };
         struct pvr_pds_upload pds_pixel_event_program;
         VkResult result;

         memset(emit_state.tile_buffer_ids, ~0, sizeof(emit_state.tile_buffer_ids));
         result = pvr_setup_emit_state(cmd_buffer, dev_info, hw_render, render_pass_info, layer, &emit_state);
         if (result != VK_SUCCESS)
            return result;
         if (emit_state.emit_count != job->pbe_emit_count && hw_render->eot_surface_count) {
            pvr_g4p_not_done("layer %u: %u targets, layer 0 %u: layered output drawn into layer 0 only", layer,
                           emit_state.emit_count, job->pbe_emit_count);
            util_dynarray_clear(&sub_cmd->apple_layer_jobs);
            return VK_SUCCESS;
         }

         result = pvr_sub_cmd_gfx_per_job_fragment_programs_create_and_upload(cmd_buffer,
                                                                              emit_state.emit_count,
                                                                              emit_state.pbe_cs_words[0],
                                                                              emit_state.tile_buffer_ids,
                                                                              emit_state.layer_size,
                                                                              pixel_output_width,
                                                                              &pds_pixel_event_program);
         if (result != VK_SUCCESS)
            return result;
         l->pds_pixel_event_data_offset = pds_pixel_event_program.data_offset;
         for (unsigned k = 0; k < MIN2(emit_state.emit_count, 4); k++)
            memcpy(l->pbe_cs_words[k], emit_state.pbe_cs_words[k], sizeof(l->pbe_cs_words[k]));
         memcpy(l->pbe_reg_words, emit_state.pbe_reg_words, sizeof(l->pbe_reg_words));

         /*
          * the background: the load op's constants for this layer (a background never left empty when layer 0 has
          * one: a render without valid background data read address 0, 9.69)
          */
         if (load_op_state && load_op_state->load_op_count) {
            result = pvr_load_op_state_data_create_and_upload_for_view(cmd_buffer,
                                                                       &load_op_state->load_ops[0],
                                                                       layer,
                                                                       l->pds_bgnd_reg_values);
            if (result != VK_SUCCESS)
               return result;
            result = pvr_load_op_state_data_create_and_upload_for_view(cmd_buffer,
                                                                       &load_op_state->load_ops[0],
                                                                       layer,
                                                                       l->pr_pds_bgnd_reg_values);
            if (result != VK_SUCCESS)
               return result;
         }
      }

      if (dbg)
         mesa_loge("g4p layers: render layer %u / %u: target %08x %08x reg1 %016" PRIx64 " (%u targets), end of tile %#x, "
                   "background %016" PRIx64 " %016" PRIx64 " %016" PRIx64 "%s",
                   layer, layers, l->pbe_cs_words[0][0], l->pbe_cs_words[0][1], l->pbe_reg_words[0][1], job->pbe_emit_count,
                   l->pds_pixel_event_data_offset, l->pds_bgnd_reg_values[0], l->pds_bgnd_reg_values[1],
                   l->pds_bgnd_reg_values[2], job->apple_load_usc ? ", load" : "");
   }

   if (sub_cmd->apple_draws > sub_cmd->apple_layered_draws)
      pvr_g4p_not_done("draws without gl_Layer in a layered geometry shader render are drawn into every layer");

   /* the start-of-render deferred clears of layers past 0: each layer's render clears itself */
   if (sub_cmd->apple_ri_count) {
      uint32_t idx = 0, dropped = 0;
      list_for_each_entry_safe (struct pvr_transfer_cmd, transfer_cmd, &cmd_buffer->deferred_clears, link) {
         if (idx >= sub_cmd->apple_ri_skip && idx < sub_cmd->apple_ri_skip + sub_cmd->apple_ri_count) {
            list_del(&transfer_cmd->link);
            vk_free(&cmd_buffer->vk.pool->alloc, transfer_cmd);
            dropped++;
         }
         idx++;
      }
      if (dbg)
         mesa_loge("g4p layers: %u start-of-render deferred layer clears dropped", dropped);
      sub_cmd->apple_ri_count = 0;
   }

   /* and the later ones the stream has too: they run in each layer's render, in order with its draws */
   list_for_each_entry_safe (struct pvr_transfer_cmd, transfer_cmd, &cmd_buffer->deferred_clears, link) {
      if (transfer_cmd->apple_layers_covered) {
         list_del(&transfer_cmd->link);
         vk_free(&cmd_buffer->vk.pool->alloc, transfer_cmd);
      }
   }

   sub_cmd->apple_layers = layers;
   sub_cmd->apple_layer_pr_pbe = !hw_render->requires_frag_pr;
   if (dbg)
      mesa_loge("g4p layers: render of %u layers, %u layered draws (%u words), %u other draws", layers,
                sub_cmd->apple_layered_draws,
                (unsigned)util_dynarray_num_elements(&sub_cmd->apple_layer_words, uint32_t *),
                sub_cmd->apple_draws - sub_cmd->apple_layered_draws);
   return VK_SUCCESS;
}

static VkResult pvr_sub_cmd_gfx_job_init(const struct pvr_device_info *dev_info,
                                         struct pvr_cmd_buffer *cmd_buffer,
                                         struct pvr_sub_cmd_gfx *sub_cmd)
{
   static const VkClearDepthStencilValue default_ds_clear_value = {
      .depth = 1.0f,
      .stencil = 0xFFFFFFFF,
   };

   const struct vk_dynamic_graphics_state *dynamic_state =
      &cmd_buffer->vk.dynamic_graphics_state;
   struct pvr_render_pass_info *render_pass_info =
      &cmd_buffer->state.render_pass_info;
   const struct pvr_renderpass_hwsetup_render *hw_render =
      pvr_arch_pass_info_get_hw_render(render_pass_info,
                                       sub_cmd->hw_render_idx);
   struct pvr_render_job *job = &sub_cmd->job;
   struct pvr_render_state *rstate = render_pass_info->rstate;
   struct pvr_spm_bgobj_state *spm_bgobj_state =
      &rstate->spm_bgobj_state_per_render[sub_cmd->hw_render_idx];
   struct pvr_spm_eot_state *spm_eot_state =
      &rstate->spm_eot_state_per_render[sub_cmd->hw_render_idx];
   struct pvr_render_target *render_target;
   VkResult result;

   /* Unless for barrier_{store,load}, where the index defaults to zero, the
    * view index associated with a gfx job is known and set only at submission
    * time.
    */
   job->view_state.view_index = 0;

   if (sub_cmd->barrier_store) {
      /* Store to the SPM scratch buffer. */

      /* The scratch buffer is always needed and allocated to avoid data loss in
       * case SPM is hit so set the flag unconditionally.
       */
      job->requires_spm_scratch_buffer = true;

      /* There can only ever be one frag job running on the hardware at any one
       * time, and a context switch is not allowed mid-tile, so instead of
       * allocating a new scratch buffer we can reuse the SPM scratch buffer to
       * perform the store.
       * So use the SPM EOT program with the SPM PBE reg words in order to store
       * the render to the SPM scratch buffer.
       */

      memcpy(job->pbe_reg_words,
             &spm_eot_state->pbe_reg_words,
             sizeof(job->pbe_reg_words));

      /* Configure the job view state for a barrier store */
      assert(!job->view_state.view_index);

      job->view_state.view[0].pds_pixel_event_data_offset =
         spm_eot_state->pixel_event_program_data_offset;
      job->view_state.force_pds_pixel_event_data_offset_zero = true;
   } else {
      struct pvr_pds_upload pds_pixel_event_program;
      struct pvr_emit_state emit_state = { 0 };
      memset(emit_state.tile_buffer_ids,
             ~0,
             sizeof(emit_state.tile_buffer_ids));

      u_foreach_bit (view_idx, hw_render->view_mask) {
         result = pvr_setup_emit_state(cmd_buffer, dev_info, hw_render, render_pass_info, view_idx, &emit_state);
         if (result != VK_SUCCESS)
            return result;

         unsigned pixel_output_width =
            pvr_get_pixel_output_width(hw_render, dev_info);

         result = pvr_sub_cmd_gfx_per_job_fragment_programs_create_and_upload(
            cmd_buffer,
            emit_state.emit_count,
            emit_state.pbe_cs_words[0],
            emit_state.tile_buffer_ids,
            emit_state.layer_size,
            pixel_output_width,
            &pds_pixel_event_program);
         if (result != VK_SUCCESS)
            return result;

         /* Configure the job view state */
         job->view_state.view[view_idx].pds_pixel_event_data_offset =
            pds_pixel_event_program.data_offset;
         /*
          * apple-g4p (2026-12-15): the winsys stores through the stream tail's PBE state words, not this view's pixel
          * event program: keep each view's words (they hold its layer's address). Only the last view's were kept, so
          * every view of a multiview render stored to the last view's layer (multiview view_mask_iteration.15:
          * layers 0..2 empty).
          */
         for (unsigned k = 0; k < MIN2(emit_state.emit_count, 4); k++)
            memcpy(job->view_state.view[view_idx].apple_pbe_cs_words[k],
                   emit_state.pbe_cs_words[k],
                   sizeof(job->view_state.view[view_idx].apple_pbe_cs_words[k]));
      }
      job->view_state.apple_pbe_cs_per_view =
         cmd_buffer->device->ws->features.frag_stream_pbe_state_tail && util_bitcount(hw_render->view_mask) > 1;

      job->z_only_render = !hw_render->eot_surface_count &&
                           !sub_cmd->frag_has_side_effects &&
                           !sub_cmd->has_depth_feedback;

      memcpy(job->pbe_reg_words,
             emit_state.pbe_reg_words,
             sizeof(job->pbe_reg_words));
      job->has_pbe_cs_words0 = emit_state.emit_count > 0;
      job->pbe_swap_rb0 = emit_state.swap_rb0;
      job->pbe_format0 = emit_state.format0;
      if (job->has_pbe_cs_words0)
         memcpy(job->pbe_cs_words0,
                emit_state.pbe_cs_words[0],
                sizeof(job->pbe_cs_words0));
      job->apple_tb_pitch = ALIGN_POT(rstate->width, 32);
      job->apple_tb_rows = ALIGN_POT(rstate->height, 32);
      job->pbe_emit_count = emit_state.emit_count;
      for (unsigned k = 0; k < 4; k++)
         job->pbe_out_reg[k] = k < emit_state.emit_count && hw_render->eot_surface_count ? emit_state.out_reg[k] : ~0U;
      job->pbe_packed = emit_state.apple_packed;
      job->apple_tbcopy_count = emit_state.apple_tbcopy_count;
      memcpy(job->apple_tbcopy, emit_state.apple_tbcopy, sizeof(job->apple_tbcopy));
      for (unsigned k = 1; k < MIN2(emit_state.emit_count, 4); k++) {
         job->pbe_swap_rbn[k - 1] = emit_state.swap_rbn[k];
         job->pbe_formatn[k - 1] = emit_state.formatn[k];
         memcpy(job->pbe_cs_wordsn[k - 1], emit_state.pbe_cs_words[k], sizeof(job->pbe_cs_wordsn[k - 1]));
      }
   }

   if (sub_cmd->barrier_load) {
      job->enable_bg_tag = true;
      job->process_empty_tiles = true;

      /* Load the previously stored render from the SPM scratch buffer. */

      STATIC_ASSERT(ARRAY_SIZE(job->view_state.view[0].pds_bgnd_reg_values) ==
                    ARRAY_SIZE(spm_bgobj_state->pds_reg_values));
      typed_memcpy(job->view_state.view[0].pds_bgnd_reg_values,
                   spm_bgobj_state->pds_reg_values,
                   ARRAY_SIZE(spm_bgobj_state->pds_reg_values));

      STATIC_ASSERT(
         ARRAY_SIZE(job->view_state.view[0].pr_pds_bgnd_reg_values) ==
         ARRAY_SIZE(spm_bgobj_state->pds_reg_values));
      typed_memcpy(job->view_state.view[0].pr_pds_bgnd_reg_values,
                   spm_bgobj_state->pds_reg_values,
                   ARRAY_SIZE(spm_bgobj_state->pds_reg_values));

      /* Configure the job view state for a barrier load */
      assert(!job->view_state.view_index);
      job->view_state.force_pds_bgnd_reg_values_zero = true;
   } else if (hw_render->load_op_state) {
      const struct pvr_load_op_state *load_op_state = sub_cmd->apple_split_load && hw_render->apple_reload_state
                                                          ? hw_render->apple_reload_state
                                                          : hw_render->load_op_state;

      /* We always have at least 1 bit set in the view_mask */
      assert(load_op_state->load_op_count);

      /* Recalculate Background Object(s). */

      result = pvr_load_op_state_data_create_and_upload(cmd_buffer,
                                                        load_op_state,
                                                        &job->view_state);
      if (result != VK_SUCCESS)
         return result;

      job->apple_load_usc = 0;
      if (cmd_buffer->device->ws->features.apple_usc &&
          load_op_state->load_ops[0].clears_loads_state.rt_load_mask &&
          load_op_state->load_ops[0].usc_frag_prog_bo) {
         job->apple_load_usc = load_op_state->load_ops[0].usc_frag_prog_bo->dev_addr.addr;
         job->apple_load_shareds = load_op_state->load_ops[0].shareds_count;
         job->apple_load_temps = load_op_state->load_ops[0].temps_count;
      }

      job->enable_bg_tag = render_pass_info->enable_bg_tag || sub_cmd->apple_split_load;
      job->process_empty_tiles = render_pass_info->process_empty_tiles || sub_cmd->apple_split_load;
   }

   if (!hw_render->requires_frag_pr) {
      memcpy(job->pr_pbe_reg_words,
             job->pbe_reg_words,
             sizeof(job->pbe_reg_words));
      job->view_state.use_pds_pixel_event_data_offset = true;
   } else {
      memcpy(job->pr_pbe_reg_words,
             &spm_eot_state->pbe_reg_words,
             sizeof(job->pbe_reg_words));
      job->pr_pds_pixel_event_data_offset =
         spm_eot_state->pixel_event_program_data_offset;
   }

   render_target = pvr_get_render_target(hw_render, rstate);
   job->view_state.rt_datasets = &render_target->rt_dataset[0];

   if (cmd_buffer->state.current_sub_cmd->is_dynamic_render &&
       !cmd_buffer->state.current_sub_cmd->is_resume) {
      result =
         pvr_render_targets_dataset_init(cmd_buffer->device, rstate, hw_render);
      if (result != VK_SUCCESS) {
         vk_command_buffer_set_error(&cmd_buffer->vk, result);
         return result;
      }
   }

   job->ctrl_stream_addr = pvr_csb_get_start_address(&sub_cmd->control_stream);

   if (sub_cmd->depth_bias_bo)
      job->depth_bias_table_addr = sub_cmd->depth_bias_bo->dev_addr;
   else
      job->depth_bias_table_addr = PVR_DEV_ADDR_INVALID;

   if (sub_cmd->scissor_bo)
      job->scissor_table_addr = sub_cmd->scissor_bo->dev_addr;
   else
      job->scissor_table_addr = PVR_DEV_ADDR_INVALID;

   job->pixel_output_width = pvr_get_pixel_output_width(hw_render, dev_info);

   /* Setup depth/stencil job information. */
   if (hw_render->ds_attach_idx != VK_ATTACHMENT_UNUSED) {
      struct pvr_image_view *ds_iview =
         render_pass_info->attachments[hw_render->ds_attach_idx];
      const struct pvr_image *ds_image = pvr_image_view_get_image(ds_iview);
      const struct pvr_image_plane *ds_plane = pvr_single_plane_const(ds_image);

      job->has_depth_attachment = vk_format_has_depth(ds_image->vk.format);
      job->has_stencil_attachment = vk_format_has_stencil(ds_image->vk.format);

      if (job->has_depth_attachment || job->has_stencil_attachment) {
         uint32_t level_pitch =
            ds_plane->mip_levels[ds_iview->vk.base_mip_level].pitch;
         const bool render_area_is_tile_aligned =
            pvr_is_render_area_tile_aligned(cmd_buffer, ds_iview);
         bool store_was_optimised_out = false;
         bool d_store = false, s_store = false;
         bool d_load = false, s_load = false;

         job->ds.iview = ds_iview;
         job->ds.addr = ds_image->dev_addr;

         job->ds.stride =
            pvr_stride_from_pitch(level_pitch, ds_iview->vk.format);
         job->ds.height = ds_iview->vk.extent.height;
         job->ds.physical_extent = (VkExtent2D){
            .width = u_minify(ds_plane->physical_extent.width,
                              ds_iview->vk.base_mip_level),
            .height = u_minify(ds_plane->physical_extent.height,
                               ds_iview->vk.base_mip_level),
         };
         job->ds.base_array_layer = ds_iview->vk.base_array_layer;
         job->ds.layer_size = ds_plane->layer_size;

         job->ds_clear_value = default_ds_clear_value;

         if (hw_render->ds_attach_idx < render_pass_info->clear_value_count) {
            const VkClearDepthStencilValue *const clear_values =
               &render_pass_info->clear_values[hw_render->ds_attach_idx]
                   .depthStencil;

            if (job->has_depth_attachment)
               job->ds_clear_value.depth = clear_values->depth;

            if (job->has_stencil_attachment)
               job->ds_clear_value.stencil = clear_values->stencil;
         }

         switch (ds_iview->vk.format) {
         case VK_FORMAT_D16_UNORM:
            job->ds.zls_format = ROGUE_CR_ZLS_FORMAT_TYPE_16BITINT;
            break;

         case VK_FORMAT_S8_UINT:
         case VK_FORMAT_D32_SFLOAT:
            job->ds.zls_format = ROGUE_CR_ZLS_FORMAT_TYPE_F32Z;
            break;

         case VK_FORMAT_D24_UNORM_S8_UINT:
         case VK_FORMAT_X8_D24_UNORM_PACK32:
            job->ds.zls_format = ROGUE_CR_ZLS_FORMAT_TYPE_24BITINT;
            break;

         case VK_FORMAT_D32_SFLOAT_S8_UINT:
            job->ds.zls_format = ROGUE_CR_ZLS_FORMAT_TYPE_F64Z;
            break;

         default:
            UNREACHABLE("Unsupported depth stencil format");
         }

         job->ds.memlayout = ds_image->memlayout;

         if (job->has_depth_attachment) {
            if (hw_render->depth_store || sub_cmd->barrier_store || sub_cmd->apple_split_store) {
               const bool depth_init_is_clear = hw_render->depth_init ==
                                                VK_ATTACHMENT_LOAD_OP_CLEAR;

               d_store = true;

               if (hw_render->depth_store && render_area_is_tile_aligned &&
                   !(sub_cmd->modifies_depth || depth_init_is_clear)) {
                  d_store = false;
                  store_was_optimised_out = true;
               }
            }

            if (d_store && !render_area_is_tile_aligned) {
               d_load = true;
            } else if (hw_render->depth_init == VK_ATTACHMENT_LOAD_OP_LOAD) {
               enum pvr_depth_stencil_usage depth_usage = sub_cmd->depth_usage;
               d_load = (depth_usage != PVR_DEPTH_STENCIL_USAGE_NEVER);
            } else {
               d_load = sub_cmd->barrier_load || sub_cmd->apple_split_load;
            }
         }

         if (job->has_stencil_attachment) {
            if (hw_render->stencil_store || sub_cmd->barrier_store || sub_cmd->apple_split_store) {
               const bool stencil_init_is_clear = hw_render->stencil_init ==
                                                  VK_ATTACHMENT_LOAD_OP_CLEAR;

               s_store = true;

               if (hw_render->stencil_store && render_area_is_tile_aligned &&
                   !(sub_cmd->modifies_stencil || stencil_init_is_clear)) {
                  s_store = false;
                  store_was_optimised_out = true;
               }
            }

            if (s_store && !render_area_is_tile_aligned) {
               s_load = true;
            } else if (hw_render->stencil_init == VK_ATTACHMENT_LOAD_OP_LOAD) {
               enum pvr_depth_stencil_usage stencil_usage =
                  sub_cmd->stencil_usage;
               s_load = (stencil_usage != PVR_DEPTH_STENCIL_USAGE_NEVER);
            } else {
               s_load = sub_cmd->barrier_load || sub_cmd->apple_split_load;
            }
         }

         job->ds.load.d = d_load;
         job->ds.load.s = s_load;
         job->ds.store.d = d_store;
         job->ds.store.s = s_store;

         /* ZLS can't do masked writes for packed depth stencil formats so if
          * we store anything, we have to store everything.
          */
         if ((job->ds.store.d || job->ds.store.s) &&
             pvr_zls_format_type_is_packed(job->ds.zls_format)) {
            job->ds.store.d = true;
            job->ds.store.s = true;

            /* In case we are only operating on one aspect of the attachment we
             * need to load the unused one in order to preserve its contents due
             * to the forced store which might otherwise corrupt it.
             */
            if (hw_render->depth_init != VK_ATTACHMENT_LOAD_OP_CLEAR)
               job->ds.load.d = true;

            if (hw_render->stencil_init != VK_ATTACHMENT_LOAD_OP_CLEAR)
               job->ds.load.s = true;
         }

         if (pvr_ds_attachment_requires_zls(&job->ds) ||
             store_was_optimised_out) {
            job->process_empty_tiles = true;
         }

         if (pvr_sub_cmd_gfx_requires_ds_subtile_alignment(dev_info, job)) {
            result = pvr_sub_cmd_gfx_align_ds_subtiles(cmd_buffer, sub_cmd);
            if (result != VK_SUCCESS)
               return result;
         }
      }
   } else {
      job->has_depth_attachment = false;
      job->has_stencil_attachment = false;
      job->ds_clear_value = default_ds_clear_value;
   }

   if (hw_render->ds_attach_idx != VK_ATTACHMENT_UNUSED) {
      struct pvr_image_view *iview =
         render_pass_info->attachments[hw_render->ds_attach_idx];
      const struct pvr_image *image = pvr_image_view_get_image(iview);

      /* If the HW render pass has a valid depth/stencil surface, determine the
       * sample count from the attachment's image.
       */
      job->samples = image->vk.samples;
   } else if (hw_render->output_regs_count) {
      /* If the HW render pass has output registers, we have color attachments
       * to write to, so determine the sample count from the count specified for
       * every color attachment in this render.
       */
      job->samples = hw_render->sample_count;
   } else if (!dynamic_state->rs.rasterizer_discard_enable) {
      /* If the HW render pass has no color or depth/stencil attachments, we
       * determine the sample count from the count given during pipeline
       * creation.
       */
      job->samples = dynamic_state->ms.rasterization_samples;
   } else if (render_pass_info->pass->attachment_count > 0) {
      /* If we get here, we have a render pass with subpasses containing no
       * attachments. The next best thing is largest of the sample counts
       * specified by the render pass attachment descriptions.
       */
      job->samples = render_pass_info->pass->max_sample_count;
   } else {
      /* No appropriate framebuffer attachment is available. */
      mesa_logw("Defaulting render job sample count to 1.");
      job->samples = VK_SAMPLE_COUNT_1_BIT;
   }

   if (sub_cmd->max_tiles_in_flight ==
       PVR_GET_FEATURE_VALUE(dev_info, isp_max_tiles_in_flight, 1U)) {
      /* Use the default limit based on the partition store. */
      job->max_tiles_in_flight = 0U;
   } else {
      job->max_tiles_in_flight = sub_cmd->max_tiles_in_flight;
   }

   job->frag_uses_atomic_ops = sub_cmd->frag_uses_atomic_ops;
   job->apple_long_job = sub_cmd->apple_has_loop;
   job->disable_compute_overlap = false;
   job->max_shared_registers = cmd_buffer->state.max_shared_regs;

   if (!cmd_buffer->state.current_sub_cmd->is_suspend) {
      assert(cmd_buffer->state.current_sub_cmd->type ==
             PVR_SUB_CMD_TYPE_GRAPHICS);
      job->geometry_terminate = true;
      job->run_frag = true;
   }

   /* TODO: Enable pixel merging when it's safe to do. */
   job->disable_pixel_merging = true;

   /* apple-g4p (G4P_LAYERREPLAY=1): one render per framebuffer layer */
   if (sub_cmd->apple_layered_draws) {
      result = pvr_apple_layer_jobs_init(dev_info, cmd_buffer, sub_cmd, hw_render);
      if (result != VK_SUCCESS)
         return result;
   }

   return VK_SUCCESS;
}

static void
pvr_sub_cmd_compute_job_init(const struct pvr_physical_device *pdevice,
                             struct pvr_cmd_buffer *cmd_buffer,
                             struct pvr_sub_cmd_compute *sub_cmd)
{
   sub_cmd->num_shared_regs = MAX2(cmd_buffer->device->idfwdf_state.usc_shareds,
                                   cmd_buffer->state.max_shared_regs);

   cmd_buffer->state.max_shared_regs = 0U;
}

#define PIXEL_ALLOCATION_SIZE_MAX_IN_BLOCKS \
   (1024 / ROGUE_CDMCTRL_KERNEL0_USC_COMMON_SIZE_UNIT_SIZE)

static uint32_t
pvr_compute_flat_slot_size(const struct pvr_physical_device *pdevice,
                           uint32_t coeff_regs_count,
                           bool use_barrier,
                           uint32_t total_workitems)
{
   const struct pvr_device_runtime_info *dev_runtime_info =
      &pdevice->dev_runtime_info;
   const struct pvr_device_info *dev_info = &pdevice->dev_info;
   uint32_t max_workgroups_per_task = ROGUE_CDM_MAX_PACKED_WORKGROUPS_PER_TASK;
   uint32_t max_avail_coeff_regs =
      dev_runtime_info->cdm_max_local_mem_size_regs;
   uint32_t localstore_chunks_count =
      DIV_ROUND_UP(PVR_DW_TO_BYTES(coeff_regs_count),
                   ROGUE_CDMCTRL_KERNEL0_USC_COMMON_SIZE_UNIT_SIZE);

   /* Ensure that we cannot have more workgroups in a slot than the available
    * number of coefficients allow us to have.
    */
   if (coeff_regs_count > 0U) {
      /* If the geometry or fragment jobs can overlap with the compute job, or
       * if there is a vertex shader already running then we need to consider
       * this in calculating max allowed work-groups.
       */
      if (PVR_HAS_QUIRK(dev_info, 52354) &&
          (PVR_HAS_FEATURE(dev_info, compute_overlap) ||
           PVR_HAS_FEATURE(dev_info, gs_rta_support))) {
         /* Solve for n (number of work-groups per task). All values are in
          * size of common store alloc blocks:
          *
          * n + (2n + 7) * (local_memory_size_max - 1) =
          * 	(coefficient_memory_pool_size) - (7 * pixel_allocation_size_max)
          * ==>
          * n + 2n * (local_memory_size_max - 1) =
          * 	(coefficient_memory_pool_size) - (7 * pixel_allocation_size_max)
          * 	- (7 * (local_memory_size_max - 1))
          * ==>
          * n * (1 + 2 * (local_memory_size_max - 1)) =
          * 	(coefficient_memory_pool_size) - (7 * pixel_allocation_size_max)
          * 	- (7 * (local_memory_size_max - 1))
          * ==>
          * n = ((coefficient_memory_pool_size) -
          * 	(7 * pixel_allocation_size_max) -
          * 	(7 * (local_memory_size_max - 1)) / (1 +
          * 2 * (local_memory_size_max - 1)))
          */
         uint32_t max_common_store_blocks =
            DIV_ROUND_UP(max_avail_coeff_regs * 4U,
                         ROGUE_CDMCTRL_KERNEL0_USC_COMMON_SIZE_UNIT_SIZE);

         /* (coefficient_memory_pool_size) - (7 * pixel_allocation_size_max)
          */
         max_common_store_blocks -= ROGUE_MAX_OVERLAPPED_PIXEL_TASK_INSTANCES *
                                    PIXEL_ALLOCATION_SIZE_MAX_IN_BLOCKS;

         /* - (7 * (local_memory_size_max - 1)) */
         max_common_store_blocks -= (ROGUE_MAX_OVERLAPPED_PIXEL_TASK_INSTANCES *
                                     (localstore_chunks_count - 1U));

         /* Divide by (1 + 2 * (local_memory_size_max - 1)) */
         max_workgroups_per_task = max_common_store_blocks /
                                   (1U + 2U * (localstore_chunks_count - 1U));

         max_workgroups_per_task =
            MIN2(max_workgroups_per_task,
                 ROGUE_CDM_MAX_PACKED_WORKGROUPS_PER_TASK);

      } else {
         max_workgroups_per_task =
            MIN2((max_avail_coeff_regs / coeff_regs_count),
                 max_workgroups_per_task);
      }
   }

   /* max_workgroups_per_task should at least be one. */
   assert(max_workgroups_per_task >= 1U);

   if (total_workitems >= ROGUE_MAX_INSTANCES_PER_TASK) {
      /* In this case, the work group size will have been padded up to the
       * next ROGUE_MAX_INSTANCES_PER_TASK so we just set max instances to be
       * ROGUE_MAX_INSTANCES_PER_TASK.
       */
      return ROGUE_MAX_INSTANCES_PER_TASK;
   }

   /* In this case, the number of instances in the slot must be clamped to
    * accommodate whole work-groups only.
    */
   if (PVR_HAS_QUIRK(dev_info, 49032) || use_barrier) {
      max_workgroups_per_task =
         MIN2(max_workgroups_per_task,
              ROGUE_MAX_INSTANCES_PER_TASK / total_workitems);
      return total_workitems * max_workgroups_per_task;
   }

   return MIN2(total_workitems * max_workgroups_per_task,
               ROGUE_MAX_INSTANCES_PER_TASK);
}

static void
pvr_compute_generate_control_stream(struct pvr_csb *csb,
                                    struct pvr_sub_cmd_compute *sub_cmd,
                                    const struct pvr_compute_kernel_info *info)
{
   pvr_csb_set_relocation_mark(csb);

   /* Compute kernel 0. */
   pvr_csb_emit (csb, CDMCTRL_KERNEL0, kernel0) {
      kernel0.indirect_present = !!info->indirect_buffer_addr.addr;
      kernel0.global_offsets_present = info->global_offsets_present;
      kernel0.usc_common_size = info->usc_common_size;
      kernel0.usc_unified_size = info->usc_unified_size;
      kernel0.pds_temp_size = info->pds_temp_size;
      kernel0.pds_data_size = info->pds_data_size;
      kernel0.usc_target = info->usc_target;
      kernel0.fence = info->is_fence;
   }

   /* Compute kernel 1. */
   pvr_csb_emit (csb, CDMCTRL_KERNEL1, kernel1) {
      kernel1.data_addr = PVR_DEV_ADDR(info->pds_data_offset);
      kernel1.sd_type = info->sd_type;
      kernel1.usc_common_shared = info->usc_common_shared;
   }

   /* Compute kernel 2. */
   pvr_csb_emit (csb, CDMCTRL_KERNEL2, kernel2) {
      kernel2.code_addr = PVR_DEV_ADDR(info->pds_code_offset);
   }

   if (info->indirect_buffer_addr.addr) {
      /* Compute kernel 6. */
      pvr_csb_emit (csb, CDMCTRL_KERNEL6, kernel6) {
         kernel6.indirect_addrmsb = info->indirect_buffer_addr;
      }

      /* Compute kernel 7. */
      pvr_csb_emit (csb, CDMCTRL_KERNEL7, kernel7) {
         kernel7.indirect_addrlsb = info->indirect_buffer_addr;
      }
   } else {
      /* Compute kernel 3. */
      pvr_csb_emit (csb, CDMCTRL_KERNEL3, kernel3) {
         assert(info->global_size[0U] > 0U);
         kernel3.workgroup_x = info->global_size[0U] - 1U;
      }

      /* Compute kernel 4. */
      pvr_csb_emit (csb, CDMCTRL_KERNEL4, kernel4) {
         assert(info->global_size[1U] > 0U);
         kernel4.workgroup_y = info->global_size[1U] - 1U;
      }

      /* Compute kernel 5. */
      pvr_csb_emit (csb, CDMCTRL_KERNEL5, kernel5) {
         assert(info->global_size[2U] > 0U);
         kernel5.workgroup_z = info->global_size[2U] - 1U;
      }
   }

   /* Compute kernel 8. */
   pvr_csb_emit (csb, CDMCTRL_KERNEL8, kernel8) {
      if (info->max_instances == ROGUE_MAX_INSTANCES_PER_TASK)
         kernel8.max_instances = 0U;
      else
         kernel8.max_instances = info->max_instances;

      assert(info->local_size[0U] > 0U);
      kernel8.workgroup_size_x = info->local_size[0U] - 1U;
      assert(info->local_size[1U] > 0U);
      kernel8.workgroup_size_y = info->local_size[1U] - 1U;
      assert(info->local_size[2U] > 0U);
      kernel8.workgroup_size_z = info->local_size[2U] - 1U;
   }

   pvr_csb_clear_relocation_mark(csb);

   /*
    * apple-g4p (M6): where KERNEL3 is, for a grid patched at submission (struct pvr_apple_grid_patch): KERNEL3, 4, 5, 8
    * end the packet. Only now: a packet that does not fit the stream's buffer moves to a new one as a whole (2026-12-27:
    * taken between its words, about one draw in 72 of a tess + GS multi-draw kept its placeholder grid).
    */
   if (!info->indirect_buffer_addr.addr && csb->status == VK_SUCCESS)
      sub_cmd->apple_last_kernel3 = (uint32_t *)csb->next - 4;

   /* Track the highest amount of shared registers usage in this dispatch.
    * This is used by the FW for context switching, so must be large enough
    * to contain all the shared registers that might be in use for this compute
    * job. Coefficients don't need to be included as the context switch will not
    * happen within the execution of a single workgroup, thus nothing needs to
    * be preserved.
    */
   if (info->usc_common_shared) {
      sub_cmd->num_shared_regs =
         MAX2(sub_cmd->num_shared_regs, info->usc_common_size);
   }
}

/* TODO: This can be pre-packed and uploaded directly. Would that provide any
 * speed up?
 */
static void
pvr_compute_generate_idfwdf(struct pvr_cmd_buffer *cmd_buffer,
                            struct pvr_sub_cmd_compute *const sub_cmd)
{
   struct pvr_cmd_buffer_state *state = &cmd_buffer->state;
   bool *const is_sw_barrier_required =
      &state->current_sub_cmd->compute.pds_sw_barrier_requires_clearing;
   const struct pvr_physical_device *pdevice = cmd_buffer->device->pdevice;
   struct pvr_csb *csb = &sub_cmd->control_stream;
   const struct pvr_pds_upload *program;

   /*
    * apple-g4p (2026-12-23): not on the A8. Its USC program is precompiled Rogue code (usclib cs_idfwdf_common): the A8
    * ran it as garbage at every compute barrier, and each run leaked something until a firmware reboot: the ~70th hung
    * ("compute job did not finish", CTS image.load_store *_single_layer). The fence after it orders the dispatches.
    */
   if (cmd_buffer->device->ws->features.apple_usc)
      return;

   if (PVR_NEED_SW_COMPUTE_PDS_BARRIER(&pdevice->dev_info) &&
       *is_sw_barrier_required) {
      *is_sw_barrier_required = false;
      program = &cmd_buffer->device->idfwdf_state.sw_compute_barrier_pds;
   } else {
      program = &cmd_buffer->device->idfwdf_state.pds;
   }

   struct pvr_compute_kernel_info info = {
      .indirect_buffer_addr = PVR_DEV_ADDR_INVALID,
      .global_offsets_present = false,
      .usc_common_size = DIV_ROUND_UP(
         PVR_DW_TO_BYTES(cmd_buffer->device->idfwdf_state.usc_shareds),
         ROGUE_CDMCTRL_KERNEL0_USC_COMMON_SIZE_UNIT_SIZE),
      .usc_unified_size = 0U,
      .pds_temp_size = 0U,
      .pds_data_size =
         DIV_ROUND_UP(PVR_DW_TO_BYTES(program->data_size),
                      ROGUE_CDMCTRL_KERNEL0_PDS_DATA_SIZE_UNIT_SIZE),
      .usc_target = ROGUE_CDMCTRL_USC_TARGET_ALL,
      .is_fence = false,
      .pds_data_offset = program->data_offset,
      .sd_type = ROGUE_CDMCTRL_SD_TYPE_USC,
      .usc_common_shared = true,
      .pds_code_offset = program->code_offset,
      .global_size = { 1U, 1U, 1U },
      .local_size = { 1U, 1U, 1U },
   };

   /* We don't need to pad work-group size for this case. */

   info.max_instances =
      pvr_compute_flat_slot_size(pdevice,
                                 cmd_buffer->device->idfwdf_state.usc_shareds,
                                 false,
                                 1U);

   pvr_compute_generate_control_stream(csb, sub_cmd, &info);
}

/* TODO: This can be pre-packed and uploaded directly. Would that provide any
 * speed up?
 */
void pvr_arch_compute_generate_fence(struct pvr_cmd_buffer *cmd_buffer,
                                     struct pvr_sub_cmd_compute *const sub_cmd,
                                     bool deallocate_shareds)
{
   const struct pvr_pds_upload *program =
      &cmd_buffer->device->pds_compute_fence_program;
   const struct pvr_physical_device *pdevice = cmd_buffer->device->pdevice;
   struct pvr_csb *csb = &sub_cmd->control_stream;

   struct pvr_compute_kernel_info info = {
      .indirect_buffer_addr = PVR_DEV_ADDR_INVALID,
      .global_offsets_present = false,
      .usc_common_size = 0U,
      .usc_unified_size = 0U,
      .pds_temp_size = 0U,
      .pds_data_size =
         DIV_ROUND_UP(PVR_DW_TO_BYTES(program->data_size),
                      ROGUE_CDMCTRL_KERNEL0_PDS_DATA_SIZE_UNIT_SIZE),
      .usc_target = ROGUE_CDMCTRL_USC_TARGET_ANY,
      .is_fence = true,
      .pds_data_offset = program->data_offset,
      .sd_type = ROGUE_CDMCTRL_SD_TYPE_PDS,
      .usc_common_shared = deallocate_shareds,
      .pds_code_offset = program->code_offset,
      .global_size = { 1U, 1U, 1U },
      .local_size = { 1U, 1U, 1U },
   };

   /* We don't need to pad work-group size for this case. */
   /* Here we calculate the slot size. This can depend on the use of barriers,
    * local memory, BRN's or other factors.
    */
   info.max_instances = pvr_compute_flat_slot_size(pdevice, 0U, false, 1U);

   pvr_compute_generate_control_stream(csb, sub_cmd, &info);
}

static VkResult
pvr_cmd_buffer_process_deferred_clears(struct pvr_cmd_buffer *cmd_buffer)
{
   list_for_each_entry_safe (struct pvr_transfer_cmd,
                             transfer_cmd,
                             &cmd_buffer->deferred_clears,
                             link) {
      VkResult result;

      list_del(&transfer_cmd->link);
      result = pvr_arch_cmd_buffer_add_transfer_cmd(cmd_buffer, transfer_cmd);
      if (result != VK_SUCCESS)
         return result;

      cmd_buffer->state.current_sub_cmd->transfer.serialize_with_frag = true;
   }

   return VK_SUCCESS;
}

static VkResult
pvr_csb_gfx_build_view_index_ctrl_stream(struct pvr_device *const device,
                                         pvr_dev_addr_t addr,
                                         struct pvr_bo **bo,
                                         uint32_t *stride)
{
   unsigned temp_size =
      pdsc_program_temps_used(device->pdsc_precomp_programs.set_view_index);
   unsigned data_size = DIV_ROUND_UP(
      pdsc_program_data_size(device->pdsc_precomp_programs.set_view_index),
      ROGUE_VDMCTRL_PDS_STATE0_PDS_DATA_SIZE_UNIT_SIZE);
   uint64_t code_addr =
      device->pdsc_precomp_programs.set_view_index_code.pvr_bo->dev_addr.addr;
   struct list_head bo_list;
   struct pvr_csb csb;
   VkResult result;

   pvr_csb_init(device, PVR_CMD_STREAM_TYPE_GRAPHICS, &csb);

   for (unsigned u = 0;
        u < ARRAY_SIZE(device->pdsc_precomp_programs.set_view_index_data);
        ++u) {
      pvr_csb_set_relocation_mark(&csb);

      pvr_csb_emit (&csb, VDMCTRL_PDS_STATE0, state_update0) {
         state_update0.block_type = ROGUE_VDMCTRL_BLOCK_TYPE_PDS_STATE_UPDATE;
         state_update0.dm_target = ROGUE_VDMCTRL_DM_TARGET_VDM;
         state_update0.usc_target = ROGUE_VDMCTRL_USC_TARGET_ALL;
         state_update0.usc_common_size = 0;
         state_update0.usc_unified_size = 0;
         state_update0.pds_temp_size = temp_size;
         state_update0.pds_data_size = data_size;
      }

      pvr_csb_emit (&csb, VDMCTRL_PDS_STATE1, state_update1) {
         state_update1.pds_data_addr =
            device->pdsc_precomp_programs.set_view_index_data[u]
               .pvr_bo->dev_addr;
         state_update1.sd_type = ROGUE_VDMCTRL_SD_TYPE_PDS;
         state_update1.sd_next_type = ROGUE_VDMCTRL_SD_TYPE_USC;
      }

      pvr_csb_emit (&csb, VDMCTRL_PDS_STATE2, state_update2) {
         state_update2.pds_code_addr.addr = code_addr;
      }

      pvr_csb_clear_relocation_mark(&csb);

      pvr_arch_csb_emit_link(&csb, addr, false);
   }

   result = pvr_csb_bake(&csb, &bo_list);
   if (result != VK_SUCCESS)
      goto err_csb_finish;

   assert(list_is_singular(&bo_list));
   *bo = list_first_entry(&bo_list, struct pvr_bo, link);

   /* This needs to be kept in sync with the instructions emitted above. */
   *stride = pvr_cmd_length(VDMCTRL_PDS_STATE0) +
             pvr_cmd_length(VDMCTRL_PDS_STATE1) +
             pvr_cmd_length(VDMCTRL_PDS_STATE2) +
             pvr_cmd_length(VDMCTRL_STREAM_LINK0) +
             pvr_cmd_length(VDMCTRL_STREAM_LINK1);

   return VK_SUCCESS;

err_csb_finish:
   pvr_csb_finish(&csb);

   return result;
}

/* Job setup for a geometry-only kick issued outside of a render pass, e.g. to
 * run a transform feedback query program. There are no attachments and no
 * fragment phase.
 */
static void
pvr_sub_cmd_gfx_geom_only_job_init(struct pvr_cmd_buffer *cmd_buffer,
                                   struct pvr_sub_cmd_gfx *sub_cmd)
{
   struct pvr_render_job *const job = &sub_cmd->job;

   job->view_state.view_index = 0;
   job->view_state.rt_datasets = &cmd_buffer->device->dummy_rt.rt_dataset;

   job->ctrl_stream_addr = pvr_csb_get_start_address(&sub_cmd->control_stream);

   if (sub_cmd->depth_bias_bo)
      job->depth_bias_table_addr = sub_cmd->depth_bias_bo->dev_addr;
   else
      job->depth_bias_table_addr = PVR_DEV_ADDR_INVALID;

   if (sub_cmd->scissor_bo)
      job->scissor_table_addr = sub_cmd->scissor_bo->dev_addr;
   else
      job->scissor_table_addr = PVR_DEV_ADDR_INVALID;

   job->has_depth_attachment = false;
   job->has_stencil_attachment = false;
   job->ds_clear_value = (VkClearDepthStencilValue){
      .depth = 1.0f,
      .stencil = 0xFFFFFFFF,
   };

   job->samples = VK_SAMPLE_COUNT_1_BIT;
   job->max_tiles_in_flight = 0U;
   job->frag_uses_atomic_ops = sub_cmd->frag_uses_atomic_ops;
   job->disable_compute_overlap = false;
   job->disable_pixel_merging = true;
   job->max_shared_registers = cmd_buffer->state.max_shared_regs;

   job->geometry_terminate = false;
   job->run_frag = false;
}

/*
 * apple-g4p (2026-12-02, M3): the compute sub-command before a render (pvr_apple_poly_draw's dispatches) closed when
 * the render's graphics sub-command ends, as a compute sub-command ends
 */
static VkResult pvr_apple_poly_pre_finish(struct pvr_cmd_buffer *cmd_buffer, struct pvr_sub_cmd_gfx *gfx_sub_cmd)
{
   VkResult result = VK_SUCCESS;

   for (unsigned i = 0; i < 2; i++) {
      struct pvr_sub_cmd *sub = i ? gfx_sub_cmd->apple_poly_pre2 : gfx_sub_cmd->apple_poly_pre;
      if (!sub)
         continue;
      struct pvr_sub_cmd_compute *const pre = &sub->compute;
      pvr_arch_compute_generate_fence(cmd_buffer, pre, true);
      const VkResult r = pvr_arch_csb_emit_terminate(&pre->control_stream);
      if (result == VK_SUCCESS)
         result = r;
      /* the shared registers the dispatches needed, kept here while recording (pvr_apple_poly_dispatch) */
      pre->num_shared_regs = MAX2(cmd_buffer->device->idfwdf_state.usc_shareds, pre->num_shared_regs);
   }
   gfx_sub_cmd->apple_poly_pre = NULL;
   gfx_sub_cmd->apple_poly_pre2 = NULL;
   return result;
}

VkResult pvr_arch_cmd_buffer_end_sub_cmd(struct pvr_cmd_buffer *cmd_buffer)
{
   struct pvr_cmd_buffer_state *state = &cmd_buffer->state;
   struct pvr_sub_cmd *sub_cmd = state->current_sub_cmd;
   struct pvr_device *device = cmd_buffer->device;
   const struct pvr_query_pool *query_pool = NULL;
   struct pvr_suballoc_bo *query_bo = NULL;
   size_t query_indices_size = 0;
   bool suspend, dynamic_render;
   VkResult result;

   /* FIXME: Is this NULL check required because this function is called from
    * pvr_resolve_unemitted_resolve_attachments()? See comment about this
    * function being called twice in a row in pvr_CmdEndRenderPass().
    */
   if (!sub_cmd)
      return VK_SUCCESS;

   if (!sub_cmd->owned) {
      state->current_sub_cmd = NULL;
      return VK_SUCCESS;
   }

   switch (sub_cmd->type) {
   case PVR_SUB_CMD_TYPE_GRAPHICS: {
      struct pvr_sub_cmd_gfx *const gfx_sub_cmd = &sub_cmd->gfx;
      if (gfx_sub_cmd->apple_poly_pre) {
         result = pvr_apple_poly_pre_finish(cmd_buffer, gfx_sub_cmd);
         if (result != VK_SUCCESS)
            return pvr_cmd_buffer_set_error_unwarned(cmd_buffer, result);
      }
      const bool secondary_cont =
         cmd_buffer->vk.level == VK_COMMAND_BUFFER_LEVEL_SECONDARY &&
         cmd_buffer->usage_flags &
            VK_COMMAND_BUFFER_USAGE_RENDER_PASS_CONTINUE_BIT;

      query_indices_size =
         util_dynarray_num_elements(&state->query_indices, char);

      if (query_indices_size > 0) {
         assert(gfx_sub_cmd->query_pool);

         if (secondary_cont) {
            util_dynarray_append_dynarray(&gfx_sub_cmd->sec_query_indices,
                                          &state->query_indices);
         } else {
            const void *data = util_dynarray_begin(&state->query_indices);

            result = pvr_arch_cmd_buffer_upload_general(cmd_buffer,
                                                        data,
                                                        query_indices_size,
                                                        &query_bo);
            if (result != VK_SUCCESS)
               return pvr_cmd_buffer_set_error_unwarned(cmd_buffer, result);

            query_pool = gfx_sub_cmd->query_pool;
         }

         dynamic_render = sub_cmd->is_dynamic_render;
         suspend = sub_cmd->is_suspend;
         gfx_sub_cmd->has_query = true;

         util_dynarray_clear(&state->query_indices);
      }

      if (secondary_cont) {
         result = pvr_arch_csb_emit_return(&gfx_sub_cmd->control_stream);
         if (result != VK_SUCCESS)
            return pvr_cmd_buffer_set_error_unwarned(cmd_buffer, result);

         break;
      }

      /* TODO: Check if the sub_cmd can be skipped based on
       * sub_cmd->gfx.empty_cmd flag and if dynamic rendering isn't enabled.
       * NOTE: Do NOT skip geometry-only kicks (protect with
       * !gfx_sub_cmd->geom_only) as they have XFB query side effects.
       */

      /* TODO: Set the state in the functions called with the command buffer
       * instead of here.
       */

      result = pvr_cmd_buffer_upload_tables(device, cmd_buffer, gfx_sub_cmd);
      if (result != VK_SUCCESS)
         return pvr_cmd_buffer_set_error_unwarned(cmd_buffer, result);

      result = pvr_cmd_buffer_emit_ppp_state(cmd_buffer,
                                             &gfx_sub_cmd->control_stream,
                                             gfx_sub_cmd->geom_only);
      if (result != VK_SUCCESS)
         return pvr_cmd_buffer_set_error_unwarned(cmd_buffer, result);

      result = pvr_arch_csb_emit_terminate(&gfx_sub_cmd->control_stream);
      if (result != VK_SUCCESS)
         return pvr_cmd_buffer_set_error_unwarned(cmd_buffer, result);

      if (gfx_sub_cmd->view_index_wanted) {
         result = pvr_csb_gfx_build_view_index_ctrl_stream(
            device,
            pvr_csb_get_start_address(&gfx_sub_cmd->control_stream),
            &gfx_sub_cmd->multiview_ctrl_stream,
            &gfx_sub_cmd->multiview_ctrl_stream_stride);
         if (result != VK_SUCCESS)
            return pvr_cmd_buffer_set_error_unwarned(cmd_buffer, result);
      }

      if (gfx_sub_cmd->geom_only) {
         pvr_sub_cmd_gfx_geom_only_job_init(cmd_buffer, gfx_sub_cmd);
         state->render_pass_info.apple_hw_render = NULL;
      } else {
         result = pvr_sub_cmd_gfx_job_init(&device->pdevice->dev_info,
                                           cmd_buffer,
                                           gfx_sub_cmd);
         state->render_pass_info.apple_hw_render = NULL;
         if (result != VK_SUCCESS)
            return pvr_cmd_buffer_set_error_unwarned(cmd_buffer, result);
      }

      if (pvr_sub_cmd_gfx_requires_split_submit(gfx_sub_cmd)) {
         result = pvr_sub_cmd_gfx_build_terminate_ctrl_stream(device,
                                                              cmd_buffer,
                                                              gfx_sub_cmd);
         if (result != VK_SUCCESS)
            return pvr_cmd_buffer_set_error_unwarned(cmd_buffer, result);
      }

      break;
   }

   case PVR_SUB_CMD_TYPE_QUERY:
   case PVR_SUB_CMD_TYPE_COMPUTE: {
      struct pvr_sub_cmd_compute *const compute_sub_cmd = &sub_cmd->compute;

      pvr_arch_compute_generate_fence(cmd_buffer, compute_sub_cmd, true);

      result = pvr_arch_csb_emit_terminate(&compute_sub_cmd->control_stream);
      if (result != VK_SUCCESS)
         return pvr_cmd_buffer_set_error_unwarned(cmd_buffer, result);

      pvr_sub_cmd_compute_job_init(device->pdevice,
                                   cmd_buffer,
                                   compute_sub_cmd);
      break;
   }

   case PVR_SUB_CMD_TYPE_TRANSFER:
      break;

   case PVR_SUB_CMD_TYPE_EVENT:
      break;

   default:
      UNREACHABLE("Unsupported sub-command type");
   }

   state->current_sub_cmd = NULL;

   /* pvr_cmd_buffer_process_deferred_clears() must be called with a NULL
    * current_sub_cmd.
    *
    * We can start a sub_cmd of a different type from the current sub_cmd only
    * after having ended the current sub_cmd. However, we can't end the current
    * sub_cmd if this depends on starting sub_cmd(s) of a different type. Hence,
    * don't try to start transfer sub_cmd(s) with
    * pvr_cmd_buffer_process_deferred_clears() until the current hasn't ended.
    * Failing to do so we will cause a circular dependency between
    * pvr_cmd_buffer_{end,start}_cmd and blow the stack.
    */
   if (sub_cmd->type == PVR_SUB_CMD_TYPE_GRAPHICS) {
      result = pvr_cmd_buffer_process_deferred_clears(cmd_buffer);
      if (result != VK_SUCCESS)
         return pvr_cmd_buffer_set_error_unwarned(cmd_buffer, result);
   }

   if (query_pool) {
      struct pvr_query_info query_info;

      assert(query_bo);
      assert(query_indices_size);

      query_info.type = PVR_QUERY_TYPE_AVAILABILITY_WRITE;

      /* sizeof(uint32_t) is for the size of single query. */
      query_info.availability_write.num_query_indices =
         query_indices_size / sizeof(uint32_t);
      query_info.availability_write.index_bo = query_bo;

      query_info.availability_write.num_queries = query_pool->query_count;
      query_info.availability_write.availability_bo =
         query_pool->availability_buffer;

      query_info.is_dynamic_render = dynamic_render;
      query_info.is_suspend = suspend;

      /* Insert a barrier after the graphics sub command and before the
       * query sub command so that the availability write program waits for the
       * fragment shader to complete.
       */

      result =
         pvr_arch_cmd_buffer_start_sub_cmd(cmd_buffer, PVR_SUB_CMD_TYPE_EVENT);
      if (result != VK_SUCCESS)
         return result;

      cmd_buffer->state.current_sub_cmd->event = (struct pvr_sub_cmd_event){
         .type = PVR_EVENT_TYPE_BARRIER,
         .barrier = {
            .wait_for_stage_mask =
               query_pool->query_type ==
                     VK_QUERY_TYPE_TRANSFORM_FEEDBACK_STREAM_EXT
                  ? PVR_PIPELINE_STAGE_GEOM_BIT
                  : PVR_PIPELINE_STAGE_FRAG_BIT,
            .wait_at_stage_mask = PVR_PIPELINE_STAGE_QUERY_BIT,
         },
      };

      return pvr_arch_add_query_program(cmd_buffer, &query_info);
   }

   return VK_SUCCESS;
}

void pvr_arch_reset_graphics_dirty_state(struct pvr_cmd_buffer *const cmd_buffer,
                                         bool start_geom)
{
   struct vk_dynamic_graphics_state *const dynamic_state =
      &cmd_buffer->vk.dynamic_graphics_state;

   if (start_geom) {
      /*
       * Initial geometry phase state.
       * It's the driver's responsibility to ensure that the state of the
       * hardware is correctly initialized at the start of every geometry
       * phase. This is required to prevent stale state from a previous
       * geometry phase erroneously affecting the next geometry phase.
       *
       * If a geometry phase does not contain any geometry, this restriction
       * can be ignored. If the first draw call in a geometry phase will only
       * update the depth or stencil buffers i.e. ISP_TAGWRITEDISABLE is set
       * in the ISP State Control Word, the PDS State Pointers
       * (TA_PRES_PDSSTATEPTR*) in the first PPP State Update do not need to
       * be supplied, since they will never reach the PDS in the fragment
       * phase.
       */

      cmd_buffer->state.emit_header = (struct ROGUE_TA_STATE_HEADER){
         .pres_stream_out_size = true,
         .pres_ppp_ctrl = true,
         .pres_varying_word2 = true,
         .pres_varying_word1 = true,
         .pres_varying_word0 = true,
         .pres_outselects = true,
         .pres_wclamp = true,
         .pres_viewport = true,
         .pres_region_clip = true,
         .pres_pds_state_ptr0 = true,
         .pres_ispctl_fb = true,
         .pres_ispctl = true,
      };
   } else {
      struct ROGUE_TA_STATE_HEADER *const emit_header =
         &cmd_buffer->state.emit_header;

      emit_header->pres_ppp_ctrl = true;
      emit_header->pres_varying_word1 = true;
      emit_header->pres_varying_word0 = true;
      emit_header->pres_outselects = true;
      emit_header->pres_viewport = true;
      emit_header->pres_region_clip = true;
      emit_header->pres_pds_state_ptr0 = true;
      emit_header->pres_ispctl_fb = true;
      emit_header->pres_ispctl = true;
   }

   memset(&cmd_buffer->state.ppp_state,
          0U,
          sizeof(cmd_buffer->state.ppp_state));

   cmd_buffer->state.dirty.vertex_bindings = true;
   cmd_buffer->state.dirty.gfx_pipeline_binding = true;

   BITSET_SET(dynamic_state->dirty, MESA_VK_DYNAMIC_VP_VIEWPORTS);
   BITSET_SET(dynamic_state->dirty, MESA_VK_DYNAMIC_VP_VIEWPORT_COUNT);
}

static inline bool
pvr_cmd_uses_deferred_cs_cmds(const struct pvr_cmd_buffer *const cmd_buffer)
{
   const VkCommandBufferUsageFlags deferred_control_stream_flags =
      VK_COMMAND_BUFFER_USAGE_RENDER_PASS_CONTINUE_BIT |
      VK_COMMAND_BUFFER_USAGE_SIMULTANEOUS_USE_BIT;

   return cmd_buffer->vk.level == VK_COMMAND_BUFFER_LEVEL_SECONDARY &&
          (cmd_buffer->usage_flags & deferred_control_stream_flags) ==
             deferred_control_stream_flags;
}

static inline uint32_t
pvr_render_pass_info_get_view_mask(const struct pvr_render_pass_info *rp_info)
{
   const uint32_t hw_render_idx = rp_info->current_hw_subpass;
   const struct pvr_renderpass_hwsetup_render *hw_render =
      pvr_arch_pass_info_get_hw_render(rp_info, hw_render_idx);

   return hw_render->view_mask;
}

static inline bool
pvr_cmd_buffer_in_render_pass(const struct pvr_cmd_buffer *const cmd_buffer)
{
   const struct pvr_render_pass_info *const rp_info =
      &cmd_buffer->state.render_pass_info;

   /* Secondaries that continue a render pass are inside one throughout. */
   if (cmd_buffer->vk.level == VK_COMMAND_BUFFER_LEVEL_SECONDARY &&
       (cmd_buffer->usage_flags &
        VK_COMMAND_BUFFER_USAGE_RENDER_PASS_CONTINUE_BIT)) {
      return true;
   }

   return rp_info->pass || rp_info->dynamic_render;
}

VkResult pvr_arch_cmd_buffer_start_sub_cmd(struct pvr_cmd_buffer *cmd_buffer,
                                           enum pvr_sub_cmd_type type)
{
   struct pvr_cmd_buffer_state *state = &cmd_buffer->state;
   struct pvr_device *device = cmd_buffer->device;
   struct pvr_sub_cmd *sub_cmd;
   VkResult result;

   /* Check the current status of the buffer. */
   if (vk_command_buffer_has_error(&cmd_buffer->vk))
      return vk_command_buffer_get_record_result(&cmd_buffer->vk);

   pvr_cmd_buffer_update_barriers(cmd_buffer, type);

   /* TODO: Add proper support for joining consecutive event sub_cmd? */
   if (state->current_sub_cmd) {
      if (state->current_sub_cmd->type == type) {
         /* Continue adding to the current sub command. */
         return VK_SUCCESS;
      }

      /* End the current sub command. */
      result = pvr_arch_cmd_buffer_end_sub_cmd(cmd_buffer);
      if (result != VK_SUCCESS)
         return result;
   }

   sub_cmd = vk_zalloc(&cmd_buffer->vk.pool->alloc,
                       sizeof(*sub_cmd),
                       8,
                       VK_SYSTEM_ALLOCATION_SCOPE_COMMAND);
   if (!sub_cmd) {
      return vk_command_buffer_set_error(&cmd_buffer->vk,
                                         VK_ERROR_OUT_OF_HOST_MEMORY);
   }

   sub_cmd->type = type;
   sub_cmd->owned = true;

   switch (type) {
   case PVR_SUB_CMD_TYPE_GRAPHICS:
      sub_cmd->gfx.depth_usage = PVR_DEPTH_STENCIL_USAGE_UNDEFINED;
      sub_cmd->gfx.stencil_usage = PVR_DEPTH_STENCIL_USAGE_UNDEFINED;
      sub_cmd->gfx.modifies_depth = false;
      sub_cmd->gfx.modifies_stencil = false;
      sub_cmd->gfx.max_tiles_in_flight =
         PVR_GET_FEATURE_VALUE(&device->pdevice->dev_info,
                               isp_max_tiles_in_flight,
                               1);
      sub_cmd->gfx.rstate = state->render_pass_info.rstate;
      sub_cmd->gfx.empty_cmd = true;
      sub_cmd->gfx.geom_only = !pvr_cmd_buffer_in_render_pass(cmd_buffer);

      /* Check if this is a geometry-only kick (graphics sub-cmd outside render pass). */
      if (sub_cmd->gfx.geom_only) {
         sub_cmd->gfx.rstate = NULL;
         sub_cmd->gfx.view_mask = 1; /* Single view for geometry-only. */
         sub_cmd->gfx.multiview_enabled = false;
      } else {
         sub_cmd->gfx.view_mask =
            pvr_render_pass_info_get_view_mask(&state->render_pass_info);
         if (state->render_pass_info.dynamic_render) {
            sub_cmd->is_suspend = state->render_pass_info.suspend;
            sub_cmd->is_resume = state->render_pass_info.resume;
            sub_cmd->is_dynamic_render = true;
            sub_cmd->gfx.hw_render = state->render_pass_info.hw_render;
            sub_cmd->gfx.multiview_enabled =
               state->render_pass_info.hw_render->multiview_enabled;
            sub_cmd->gfx.hw_render_idx = 0;
            sub_cmd->gfx.dr_info = state->render_pass_info.dr_info;
         } else {
            sub_cmd->gfx.hw_render_idx =
               state->render_pass_info.current_hw_subpass;
            sub_cmd->gfx.multiview_enabled =
               state->render_pass_info.pass
                  ? state->render_pass_info.pass->multiview_enabled
                  : false;
         }
      }
      sub_cmd->gfx.view_index_wanted = sub_cmd->gfx.multiview_enabled;

      if (state->vis_test_enabled) {
         sub_cmd->gfx.query_pool =
            state->query_pools[PVR_QUERY_POOL_INDEX_OCCLUSION];
      }

      pvr_arch_reset_graphics_dirty_state(cmd_buffer, true);

      if (pvr_cmd_uses_deferred_cs_cmds(cmd_buffer)) {
         pvr_csb_init(device,
                      PVR_CMD_STREAM_TYPE_GRAPHICS_DEFERRED,
                      &sub_cmd->gfx.control_stream);
      } else {
         pvr_csb_init(device,
                      PVR_CMD_STREAM_TYPE_GRAPHICS,
                      &sub_cmd->gfx.control_stream);
      }

      sub_cmd->gfx.sec_query_indices = UTIL_DYNARRAY_INIT;
      sub_cmd->gfx.unbound_deferred_clears = UTIL_DYNARRAY_INIT;
      sub_cmd->gfx.apple_layer_words = UTIL_DYNARRAY_INIT;
      sub_cmd->gfx.apple_count_patches = UTIL_DYNARRAY_INIT;
      sub_cmd->gfx.apple_draw_patches = UTIL_DYNARRAY_INIT;
      sub_cmd->gfx.apple_tb_patches = UTIL_DYNARRAY_INIT;
      sub_cmd->gfx.apple_gsxfb_fixups = UTIL_DYNARRAY_INIT;
      sub_cmd->gfx.apple_clear_patches = UTIL_DYNARRAY_INIT;
      sub_cmd->gfx.apple_layer_jobs = UTIL_DYNARRAY_INIT;
      break;

   case PVR_SUB_CMD_TYPE_QUERY:
   case PVR_SUB_CMD_TYPE_COMPUTE:
      pvr_csb_init(device,
                   PVR_CMD_STREAM_TYPE_COMPUTE,
                   &sub_cmd->compute.control_stream);
      break;

   case PVR_SUB_CMD_TYPE_TRANSFER:
      sub_cmd->transfer.transfer_cmds = &sub_cmd->transfer.transfer_cmds_priv;
      list_inithead(sub_cmd->transfer.transfer_cmds);
      break;

   case PVR_SUB_CMD_TYPE_EVENT:
      break;

   default:
      UNREACHABLE("Unsupported sub-command type");
   }

   list_addtail(&sub_cmd->link, &cmd_buffer->sub_cmds);
   state->current_sub_cmd = sub_cmd;

   return VK_SUCCESS;
}

VkResult
pvr_arch_cmd_buffer_alloc_mem(struct pvr_cmd_buffer *cmd_buffer,
                              struct pvr_winsys_heap *heap,
                              uint64_t size,
                              struct pvr_suballoc_bo **const pvr_bo_out)
{
   const uint32_t cache_line_size =
      pvr_get_slc_cache_line_size(&cmd_buffer->device->pdevice->dev_info);
   struct pvr_suballoc_bo *suballoc_bo;
   struct pvr_suballocator *allocator;
   VkResult result;

   if (heap == cmd_buffer->device->heaps.general_heap)
      allocator = &cmd_buffer->device->suballoc_general;
   else if (heap == cmd_buffer->device->heaps.pds_heap)
      allocator = &cmd_buffer->device->suballoc_pds;
   else if (heap == cmd_buffer->device->heaps.transfer_frag_heap)
      allocator = &cmd_buffer->device->suballoc_transfer;
   else if (heap == cmd_buffer->device->heaps.usc_heap)
      allocator = &cmd_buffer->device->suballoc_usc;
   else
      UNREACHABLE("Unknown heap type");

   result =
      pvr_bo_suballoc(allocator, size, cache_line_size, false, &suballoc_bo);
   if (result != VK_SUCCESS)
      return pvr_cmd_buffer_set_error_unwarned(cmd_buffer, result);

   list_add(&suballoc_bo->link, &cmd_buffer->bo_list);

   *pvr_bo_out = suballoc_bo;

   return VK_SUCCESS;
}

static void pvr_cmd_bind_compute_pipeline(
   const struct pvr_compute_pipeline *const compute_pipeline,
   struct pvr_cmd_buffer *const cmd_buffer)
{
   cmd_buffer->state.compute_pipeline = compute_pipeline;
   cmd_buffer->state.dirty.compute_pipeline_binding = true;
}

static void pvr_cmd_bind_graphics_pipeline(
   const struct pvr_graphics_pipeline *const gfx_pipeline,
   struct pvr_cmd_buffer *const cmd_buffer)
{
   cmd_buffer->state.gfx_pipeline = gfx_pipeline;
   cmd_buffer->state.dirty.gfx_pipeline_binding = true;

   vk_cmd_set_dynamic_graphics_state(&cmd_buffer->vk,
                                     &gfx_pipeline->dynamic_state);
}

void PVR_PER_ARCH(CmdBindPipeline)(VkCommandBuffer commandBuffer,
                                   VkPipelineBindPoint pipelineBindPoint,
                                   VkPipeline _pipeline)
{
   VK_FROM_HANDLE(pvr_cmd_buffer, cmd_buffer, commandBuffer);
   VK_FROM_HANDLE(pvr_pipeline, pipeline, _pipeline);

   switch (pipelineBindPoint) {
   case VK_PIPELINE_BIND_POINT_COMPUTE:
      pvr_cmd_bind_compute_pipeline(to_pvr_compute_pipeline(pipeline),
                                    cmd_buffer);
      break;

   case VK_PIPELINE_BIND_POINT_GRAPHICS:
      pvr_cmd_bind_graphics_pipeline(to_pvr_graphics_pipeline(pipeline),
                                     cmd_buffer);
      break;

   default:
      UNREACHABLE("Invalid bind point.");
      break;
   }
}

#if MESA_DEBUG
static void check_viewport_quirk_70165(const struct pvr_device *device,
                                       const VkViewport *pViewport)
{
   const struct pvr_device_info *dev_info = &device->pdevice->dev_info;
   float min_vertex_x, max_vertex_x, min_vertex_y, max_vertex_y;
   float min_screen_space_value, max_screen_space_value;
   float sign_to_unsigned_offset, fixed_point_max;
   float guardband_width, guardband_height;

   if (PVR_HAS_FEATURE(dev_info, simple_internal_parameter_format)) {
      /* Max representable value in 13.4 fixed point format.
       * Round-down to avoid precision issues.
       * Calculated as (2 ** 13) - 2*(2 ** -4)
       */
      fixed_point_max = 8192.0f - 2.0f / 16.0f;

      if (PVR_HAS_FEATURE(dev_info, screen_size8K)) {
         if (pViewport->width <= 4096 && pViewport->height <= 4096) {
            guardband_width = pViewport->width / 4.0f;
            guardband_height = pViewport->height / 4.0f;

            /* 2k of the range is negative */
            sign_to_unsigned_offset = 2048.0f;
         } else {
            guardband_width = 0.0f;
            guardband_height = 0.0f;

            /* For > 4k renders, the entire range is positive */
            sign_to_unsigned_offset = 0.0f;
         }
      } else {
         guardband_width = pViewport->width / 4.0f;
         guardband_height = pViewport->height / 4.0f;

         /* 2k of the range is negative */
         sign_to_unsigned_offset = 2048.0f;
      }
   } else {
      /* Max representable value in 16.8 fixed point format
       * Calculated as (2 ** 16) - (2 ** -8)
       */
      fixed_point_max = 65535.99609375f;
      guardband_width = pViewport->width / 4.0f;
      guardband_height = pViewport->height / 4.0f;

      /* 4k/20k of the range is negative */
      sign_to_unsigned_offset = (float)PVR_MAX_NEG_OFFSCREEN_OFFSET;
   }

   min_screen_space_value = -sign_to_unsigned_offset;
   max_screen_space_value = fixed_point_max - sign_to_unsigned_offset;

   min_vertex_x = pViewport->x - guardband_width;
   max_vertex_x = pViewport->x + pViewport->width + guardband_width;
   min_vertex_y = pViewport->y - guardband_height;
   max_vertex_y = pViewport->y + pViewport->height + guardband_height;
   if (min_vertex_x < min_screen_space_value ||
       max_vertex_x > max_screen_space_value ||
       min_vertex_y < min_screen_space_value ||
       max_vertex_y > max_screen_space_value) {
      mesa_logw("Viewport is affected by BRN70165, geometry outside "
                "the viewport could be corrupted");
   }
}
#endif

void PVR_PER_ARCH(CmdSetViewport)(VkCommandBuffer commandBuffer,
                                  uint32_t firstViewport,
                                  uint32_t viewportCount,
                                  const VkViewport *pViewports)
{
   VK_FROM_HANDLE(pvr_cmd_buffer, cmd_buffer, commandBuffer);
   const uint32_t total_count = firstViewport + viewportCount;

   assert(firstViewport < PVR_MAX_VIEWPORTS && viewportCount > 0);
   assert(total_count >= 1 && total_count <= PVR_MAX_VIEWPORTS);

   PVR_CHECK_COMMAND_BUFFER_BUILDING_STATE(cmd_buffer);

#if MESA_DEBUG
   if (PVR_HAS_QUIRK(&cmd_buffer->device->pdevice->dev_info, 70165)) {
      for (uint32_t viewport = 0; viewport < viewportCount; viewport++) {
         check_viewport_quirk_70165(cmd_buffer->device, &pViewports[viewport]);
      }
   }
#endif

   vk_common_CmdSetViewport(commandBuffer,
                            firstViewport,
                            viewportCount,
                            pViewports);
}

void PVR_PER_ARCH(CmdSetDepthBounds)(VkCommandBuffer commandBuffer,
                                     float minDepthBounds,
                                     float maxDepthBounds)
{
   mesa_logd("No support for depth bounds testing.");
}

static struct pvr_push_descriptor_set *
pvr_get_push_descriptors(struct pvr_cmd_buffer *cmd,
                         struct pvr_descriptor_state *desc,
                         uint32_t set)
{
   assert(set < PVR_MAX_DESCRIPTOR_SETS);
   if (unlikely(desc->push_set == NULL)) {
      desc->push_set = vk_zalloc(&cmd->vk.pool->alloc,
                                 sizeof(*desc->push_set), 8,
                                 VK_SYSTEM_ALLOCATION_SCOPE_OBJECT);
      if (unlikely(desc->push_set == NULL)) {
         vk_command_buffer_set_error(&cmd->vk, VK_ERROR_OUT_OF_HOST_MEMORY);
         return NULL;
      }
   }

   /* Pushing descriptors replaces the set that was bound */
   desc->sets[set] = NULL;
   desc->push_set_dirty = true;
   return desc->push_set;
}

static void
pvr_cmd_push_descriptor_set(struct pvr_cmd_buffer *cmd_buffer,
                            const VkPushDescriptorSetInfoKHR *info,
                            VkPipelineBindPoint bind_point)
{
   struct pvr_device *device = cmd_buffer->device;
   VK_FROM_HANDLE(vk_pipeline_layout, pipe_layout, info->layout);
   struct pvr_descriptor_state *desc_state =
      pvr_get_descriptors_state(cmd_buffer, bind_point);
   struct pvr_push_descriptor_set *push_set =
      pvr_get_push_descriptors(cmd_buffer, desc_state, info->set);
   struct pvr_descriptor_set_layout *layout =
      (struct pvr_descriptor_set_layout *)pipe_layout->set_layouts[info->set];

   if (unlikely(push_set == NULL))
      return;

   desc_state->sets[info->set] = &push_set->instantiate_set;
   PVR_PER_ARCH(push_descriptor_set_update)(push_set, layout, info->descriptorWriteCount,
                                            info->pDescriptorWrites, &device->pdevice->dev_info);
}

static void
pvr_cmd_push_descriptor_set_template(struct pvr_cmd_buffer *cmd_buffer,
                                     const VkPushDescriptorSetWithTemplateInfoKHR *info,
                                     VkPipelineBindPoint bind_point)
{
   VK_FROM_HANDLE(vk_pipeline_layout, pipe_layout, info->layout);

   struct pvr_device *device = cmd_buffer->device;
   struct pvr_descriptor_state *desc_state =
      pvr_get_descriptors_state(cmd_buffer, bind_point);
   struct pvr_push_descriptor_set *push_set =
      pvr_get_push_descriptors(cmd_buffer, desc_state, info->set);
   struct pvr_descriptor_set_layout *layout =
      (struct pvr_descriptor_set_layout *)pipe_layout->set_layouts[info->set];

   if (unlikely(push_set == NULL))
      return;

   desc_state->sets[info->set] = &push_set->instantiate_set;

   PVR_PER_ARCH(push_descriptor_set_update_template)(push_set, layout, info,
                                                     &device->pdevice->dev_info);
}

void PVR_PER_ARCH(CmdPushDescriptorSet2KHR)(VkCommandBuffer commandBuffer,
                                            const VkPushDescriptorSetInfoKHR *pPushDescriptorSetInfo)
{
   VK_FROM_HANDLE(pvr_cmd_buffer, cmd_buffer, commandBuffer);

   if (pPushDescriptorSetInfo->stageFlags & VK_SHADER_STAGE_COMPUTE_BIT) {
      pvr_cmd_push_descriptor_set(cmd_buffer, pPushDescriptorSetInfo,
                                  VK_PIPELINE_BIND_POINT_COMPUTE);
      cmd_buffer->state.dirty.compute_desc_dirty = true;
   }

   if (pPushDescriptorSetInfo->stageFlags & VK_SHADER_STAGE_ALL_GRAPHICS) {
      pvr_cmd_push_descriptor_set(cmd_buffer, pPushDescriptorSetInfo,
                                  VK_PIPELINE_BIND_POINT_GRAPHICS);
      cmd_buffer->state.dirty.gfx_desc_dirty = true;
   }
}

void PVR_PER_ARCH(CmdPushDescriptorSetWithTemplate2KHR)(VkCommandBuffer commandBuffer,
                                            const VkPushDescriptorSetWithTemplateInfoKHR *pPushDescriptorSetInfo)
{
   VK_FROM_HANDLE(pvr_cmd_buffer, cmd_buffer, commandBuffer);
   VK_FROM_HANDLE(vk_descriptor_update_template, template,
                  pPushDescriptorSetInfo->descriptorUpdateTemplate);

   pvr_cmd_push_descriptor_set_template(cmd_buffer, pPushDescriptorSetInfo,
                                        template->bind_point);

   if (template->bind_point == VK_PIPELINE_BIND_POINT_COMPUTE)
      cmd_buffer->state.dirty.compute_desc_dirty = true;
   else
      cmd_buffer->state.dirty.gfx_desc_dirty = true;
}

void PVR_PER_ARCH(CmdBindDescriptorSets2KHR)(VkCommandBuffer commandBuffer,
                                             const VkBindDescriptorSetsInfoKHR *pBindDescriptorSetsInfo)
{
   VK_FROM_HANDLE(pvr_cmd_buffer, cmd_buffer, commandBuffer);
   VK_FROM_HANDLE(vk_pipeline_layout,
                  pipeline_layout,
                  pBindDescriptorSetsInfo->layout);
   unsigned dyn_off = 0;
   const bool has_dyn_offs = pBindDescriptorSetsInfo->dynamicOffsetCount > 0;

   PVR_CHECK_COMMAND_BUFFER_BUILDING_STATE(cmd_buffer);

   struct pvr_descriptor_state *graphics_desc_state =
      &cmd_buffer->state.gfx_desc_state;
   struct pvr_descriptor_state *compute_desc_state =
      &cmd_buffer->state.compute_desc_state;

   for (unsigned u = 0; u < pBindDescriptorSetsInfo->descriptorSetCount; ++u) {
      VK_FROM_HANDLE(pvr_descriptor_set,
                     set,
                     pBindDescriptorSetsInfo->pDescriptorSets[u]);
      unsigned desc_set = u + pBindDescriptorSetsInfo->firstSet;

      /*
       * 2026-12-30: with VK_EXT_graphics_pipeline_library a layout's set layout and the set itself may be null
       * (independent sets): the set's own layout then, and nothing bound for a null set
       */
      const struct pvr_descriptor_set_layout *set_layout =
         pipeline_layout->set_layouts[desc_set] ? vk_to_pvr_descriptor_set_layout(pipeline_layout->set_layouts[desc_set])
         : set                                  ? set->layout
                                                : NULL;

      for (unsigned u = 0; set && set_layout && u < set_layout->dynamic_buffer_count; ++u) {
         set->dynamic_buffers[u].offset =
            has_dyn_offs ? pBindDescriptorSetsInfo->pDynamicOffsets[dyn_off++]
                         : 0;
      }

      if (pBindDescriptorSetsInfo->stageFlags & VK_SHADER_STAGE_ALL_GRAPHICS) {
         if (graphics_desc_state->sets[desc_set] != set) {
            graphics_desc_state->sets[desc_set] = set;
            graphics_desc_state->dirty_sets |= BITFIELD_BIT(desc_set);
         }
      }

      if (pBindDescriptorSetsInfo->stageFlags & VK_SHADER_STAGE_COMPUTE_BIT) {
         if (compute_desc_state->sets[desc_set] != set) {
            compute_desc_state->sets[desc_set] = set;
            compute_desc_state->dirty_sets |= BITFIELD_BIT(desc_set);
         }
      }
   }

   assert(dyn_off == pBindDescriptorSetsInfo->dynamicOffsetCount);

   if (pBindDescriptorSetsInfo->stageFlags & VK_SHADER_STAGE_ALL_GRAPHICS)
      cmd_buffer->state.dirty.gfx_desc_dirty = true;

   if (pBindDescriptorSetsInfo->stageFlags & VK_SHADER_STAGE_COMPUTE_BIT)
      cmd_buffer->state.dirty.compute_desc_dirty = true;
}

void PVR_PER_ARCH(CmdBindVertexBuffers2)(VkCommandBuffer commandBuffer,
                                         uint32_t firstBinding,
                                         uint32_t bindingCount,
                                         const VkBuffer *pBuffers,
                                         const VkDeviceSize *pOffsets,
                                         const VkDeviceSize *pSizes,
                                         const VkDeviceSize *pStrides)
{
   VK_FROM_HANDLE(pvr_cmd_buffer, cmd_buffer, commandBuffer);
   struct pvr_vertex_binding *const vb = cmd_buffer->state.vertex_bindings;

   assert(firstBinding < PVR_MAX_VERTEX_INPUT_BINDINGS &&
          bindingCount <= PVR_MAX_VERTEX_INPUT_BINDINGS);

   PVR_CHECK_COMMAND_BUFFER_BUILDING_STATE(cmd_buffer);

   for (uint32_t i = 0; i < bindingCount; i++) {
      VK_FROM_HANDLE(pvr_buffer, buffer, pBuffers[i]);
      const uint64_t size = pSizes ? pSizes[i] : VK_WHOLE_SIZE;

      /* nullDescriptor (robustness2): a VK_NULL_HANDLE binding reads as zeros, size 0 sends its attributes to the
       * robustness buffer */
      vb[firstBinding + i] = (struct pvr_vertex_binding){
         .buffer = buffer,
         .offset = buffer ? pOffsets[i] : 0,
         .size = buffer ? vk_buffer_range(&buffer->vk, pOffsets[i], size) : 0,
      };
   }

   if (pStrides != NULL) {
      vk_cmd_set_vertex_binding_strides(&cmd_buffer->vk,
                                        firstBinding,
                                        bindingCount,
                                        pStrides);
   }

   cmd_buffer->state.dirty.vertex_bindings = true;
}

/* PVR_NULL_INDEX_BYTES of zeros as a buffer, made on first use; NULL: no memory */
#define PVR_NULL_INDEX_BYTES (1u << 20)
static struct pvr_buffer *pvr_null_index_buffer(struct pvr_device *device)
{
   simple_mtx_lock(&device->apple_tess_mtx);
   if (!device->null_index_buffer) {
      struct pvr_suballoc_bo *bo = NULL;
      struct pvr_buffer *b = vk_zalloc(&device->vk.alloc, sizeof(*b), 8, VK_SYSTEM_ALLOCATION_SCOPE_DEVICE);
      if (b && pvr_bo_suballoc(&device->suballoc_general, PVR_NULL_INDEX_BYTES,
                               pvr_get_slc_cache_line_size(&device->pdevice->dev_info), true, &bo) == VK_SUCCESS) {
         memset(pvr_bo_suballoc_get_map_addr(bo), 0, PVR_NULL_INDEX_BYTES);
         b->vk.size = PVR_NULL_INDEX_BYTES;
         b->dev_addr = bo->dev_addr;
         device->null_index_bo = bo;
         device->null_index_buffer = b;
      } else {
         vk_free(&device->vk.alloc, b);
      }
   }
   struct pvr_buffer *b = device->null_index_buffer;
   simple_mtx_unlock(&device->apple_tess_mtx);
   return b;
}

void PVR_PER_ARCH(CmdBindIndexBuffer2)(VkCommandBuffer commandBuffer,
                                       VkBuffer buffer,
                                       VkDeviceSize offset,
                                       ASSERTED VkDeviceSize size,
                                       VkIndexType indexType)
{
   VK_FROM_HANDLE(pvr_cmd_buffer, cmd_buffer, commandBuffer);
   VK_FROM_HANDLE(pvr_buffer, index_buffer, buffer);
   struct pvr_cmd_buffer_state *const state = &cmd_buffer->state;

   /* VK_KHR_maintenance6: no buffer, every index reads zero (the device's zeroed stand-in, from its start) */
   if (!index_buffer) {
      index_buffer = pvr_null_index_buffer(cmd_buffer->device);
      if (!index_buffer) {
         vk_command_buffer_set_error(&cmd_buffer->vk, VK_ERROR_OUT_OF_DEVICE_MEMORY);
         return;
      }
      offset = 0;
      size = VK_WHOLE_SIZE;
   }

   assert(offset < index_buffer->vk.size);
   assert(size == VK_WHOLE_SIZE || offset + size <= index_buffer->vk.size);
   assert(indexType == VK_INDEX_TYPE_UINT32 ||
          indexType == VK_INDEX_TYPE_UINT16 ||
          indexType == VK_INDEX_TYPE_UINT8_KHR);

   PVR_CHECK_COMMAND_BUFFER_BUILDING_STATE(cmd_buffer);

   state->index_buffer_binding.buffer = index_buffer;
   state->index_buffer_binding.offset = offset;
   state->index_buffer_binding.type = indexType;
   state->dirty.index_buffer_binding = true;
}

static void update_push_constants(struct pvr_push_constants *push_consts,
                                  uint32_t offset,
                                  uint32_t size,
                                  const void *data)
{
   memcpy(&push_consts->data[offset], data, size);
   push_consts->bytes_updated = MAX2(push_consts->bytes_updated, offset + size);
   push_consts->dirty = true;
}

void PVR_PER_ARCH(CmdPushConstants2KHR)(
   VkCommandBuffer commandBuffer,
   const VkPushConstantsInfoKHR *pPushConstantsInfo)
{
   VK_FROM_HANDLE(pvr_cmd_buffer, cmd_buffer, commandBuffer);
   struct pvr_cmd_buffer_state *const state = &cmd_buffer->state;

   /* apple-g4p (2026-12-02): the geometry stage's with the vertex stage's (G4P_POLYGS=1: its variants read them) */
   if (pPushConstantsInfo->stageFlags & (VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_GEOMETRY_BIT)) {
      update_push_constants(
         &state->push_consts[PVR_STAGE_ALLOCATION_VERTEX_GEOMETRY],
         pPushConstantsInfo->offset,
         pPushConstantsInfo->size,
         pPushConstantsInfo->pValues);
   }

   if (pPushConstantsInfo->stageFlags & VK_SHADER_STAGE_FRAGMENT_BIT) {
      update_push_constants(&state->push_consts[PVR_STAGE_ALLOCATION_FRAGMENT],
                            pPushConstantsInfo->offset,
                            pPushConstantsInfo->size,
                            pPushConstantsInfo->pValues);
   }

   if (pPushConstantsInfo->stageFlags & VK_SHADER_STAGE_COMPUTE_BIT) {
      update_push_constants(&state->push_consts[PVR_STAGE_ALLOCATION_COMPUTE],
                            pPushConstantsInfo->offset,
                            pPushConstantsInfo->size,
                            pPushConstantsInfo->pValues);
   }
}

static void pvr_cmd_buffer_attachments_free(struct pvr_cmd_buffer *cmd_buffer)
{
   struct pvr_cmd_buffer_state *state = &cmd_buffer->state;

   if (!state->render_pass_info.attachments) {
      assert(!state->render_pass_info.attachment_count);
      return;
   }

   vk_free(&cmd_buffer->vk.pool->alloc, state->render_pass_info.attachments);
   state->render_pass_info.attachment_count = 0;
   state->render_pass_info.attachments = NULL;
}

static VkResult
pvr_cmd_buffer_attachments_alloc(struct pvr_cmd_buffer *cmd_buffer,
                                 uint32_t attachment_count)
{
   struct pvr_cmd_buffer_state *state = &cmd_buffer->state;
   struct pvr_render_pass_info *info = &state->render_pass_info;

   /* Free any previously allocated attachments. */
   pvr_cmd_buffer_attachments_free(cmd_buffer);

   state->render_pass_info.attachment_count = attachment_count;
   if (attachment_count == 0) {
      info->attachments = NULL;
      return VK_SUCCESS;
   }

   const size_t size = attachment_count * sizeof(*info->attachments);

   info->attachments = vk_zalloc(&cmd_buffer->vk.pool->alloc,
                                 size,
                                 8,
                                 VK_SYSTEM_ALLOCATION_SCOPE_OBJECT);
   if (!info->attachments) {
      return vk_command_buffer_set_error(&cmd_buffer->vk,
                                         VK_ERROR_OUT_OF_HOST_MEMORY);
   }

   return VK_SUCCESS;
}

static VkResult pvr_cmd_buffer_attachments_setup(
   struct pvr_cmd_buffer *cmd_buffer,
   const struct pvr_render_pass *pass,
   const struct pvr_framebuffer *framebuffer,
   const VkRenderPassBeginInfo *pRenderPassBeginInfo)
{
   const VkRenderPassAttachmentBeginInfo *pImageless =
      vk_find_struct_const(pRenderPassBeginInfo->pNext,
                           RENDER_PASS_ATTACHMENT_BEGIN_INFO);
   struct pvr_render_pass_info *info = &cmd_buffer->state.render_pass_info;

   VkResult result;

   if (!pImageless)
      assert(pass->attachment_count == framebuffer->attachment_count);

   result =
      pvr_cmd_buffer_attachments_alloc(cmd_buffer, pass->attachment_count);
   if (result != VK_SUCCESS)
      return result;

   for (uint32_t i = 0; i < pass->attachment_count; i++) {
      if (pImageless && pImageless->attachmentCount) {
         assert(pImageless->attachmentCount == pass->attachment_count);
         VK_FROM_HANDLE(pvr_image_view, img_view, pImageless->pAttachments[i]);
         info->attachments[i] = img_view;
      } else {
         info->attachments[i] = framebuffer->attachments[i];
      }
   }

   return result;
}

static inline VkResult pvr_render_targets_datasets_create(
   struct pvr_device *device,
   struct pvr_render_state *rstate,
   const struct pvr_renderpass_hwsetup_render *hw_render,
   struct pvr_render_target *render_target)
{
   const struct pvr_device_info *const dev_info = &device->pdevice->dev_info;
   const uint32_t layers =
      PVR_HAS_FEATURE(dev_info, gs_rta_support) ? rstate->layers : 1;

   pthread_mutex_lock(&render_target->mutex);

   u_foreach_bit (view_idx, hw_render->view_mask) {
      struct pvr_rt_dataset *rt_dataset;
      VkResult result;

      if (render_target->valid_mask & BITFIELD_BIT(view_idx))
         continue;

      /* apple-g4p (2026-12-03): a pooled dataset of this size first (pvr_rt_dataset.c pvr_rt_pool_get) */
      rt_dataset = pvr_rt_pool_get(device, rstate->width, rstate->height, hw_render->sample_count, layers);
      result = rt_dataset ? VK_SUCCESS
                          : pvr_arch_render_target_dataset_create(device,
                                                                  rstate->width,
                                                                  rstate->height,
                                                                  hw_render->sample_count,
                                                                  layers,
                                                                  &rt_dataset);
      if (result != VK_SUCCESS) {
         pvr_render_targets_datasets_destroy(render_target);
         pthread_mutex_unlock(&render_target->mutex);
         return result;
      }

      render_target->valid_mask |= BITFIELD_BIT(view_idx);
      render_target->rt_dataset[view_idx] = rt_dataset;
   }

   pthread_mutex_unlock(&render_target->mutex);

   return VK_SUCCESS;
}

static VkResult pvr_render_targets_dataset_init(
   struct pvr_device *device,
   struct pvr_render_state *rstate,
   const struct pvr_renderpass_hwsetup_render *hw_render)
{
   struct pvr_render_target *render_target =
      pvr_get_render_target(hw_render, rstate);

   return pvr_render_targets_datasets_create(device,
                                             rstate,
                                             hw_render,
                                             render_target);
}

static VkResult
pvr_render_targets_init_for_render(struct pvr_device *device,
                                   struct pvr_render_pass *pass,
                                   struct pvr_framebuffer *framebuffer)
{
   for (uint32_t i = 0; i < pass->hw_setup->render_count; i++) {
      const struct pvr_renderpass_hwsetup_render *hw_render =
         &pass->hw_setup->renders[i];
      VkResult result;

      result = pvr_render_targets_dataset_init(device,
                                               framebuffer->rstate,
                                               hw_render);
      if (result != VK_SUCCESS)
         return result;
   }

   return VK_SUCCESS;
}

const struct pvr_renderpass_hwsetup_subpass *
pvr_arch_get_hw_subpass(const struct pvr_render_pass *pass,
                        const uint32_t subpass)
{
   const struct pvr_renderpass_hw_map *map =
      &pass->hw_setup->subpass_map[subpass];

   return &pass->hw_setup->renders[map->render].subpasses[map->subpass];
}

static void
pvr_perform_start_of_render_attachment_clear(struct pvr_cmd_buffer *cmd_buffer,
                                             uint32_t layers,
                                             uint32_t index,
                                             bool is_depth_stencil,
                                             uint32_t *index_list_clear_mask,
                                             bool resume_render)
{
   ASSERTED static const VkImageAspectFlags dsc_aspect_flags =
      VK_IMAGE_ASPECT_DEPTH_BIT | VK_IMAGE_ASPECT_STENCIL_BIT |
      VK_IMAGE_ASPECT_COLOR_BIT;
   struct pvr_render_pass_info *info = &cmd_buffer->state.render_pass_info;
   const struct pvr_render_pass *pass = info->pass;
   const struct pvr_renderpass_hwsetup *hw_setup = pass ? pass->hw_setup : NULL;
   const uint32_t hw_render_idx =
      hw_setup ? hw_setup->subpass_map[info->subpass_idx].render : 0;
   const struct pvr_renderpass_hwsetup_render *hw_render =
      pvr_arch_pass_info_get_hw_render(info, hw_render_idx);
   VkImageAspectFlags image_aspect;
   const struct pvr_image *image;
   struct pvr_image_view *iview;
   VkFormat vk_format;
   uint32_t iview_idx;

   if (is_depth_stencil) {
      assert(hw_render->ds_attach_idx != VK_ATTACHMENT_UNUSED);
      iview_idx = hw_render->ds_attach_idx;
   } else {
      assert(index != VK_ATTACHMENT_UNUSED);
      iview_idx = hw_render->color_init[index].index;
   }

   assert(iview_idx != VK_ATTACHMENT_UNUSED);

   iview = info->attachments[iview_idx];
   image = pvr_image_view_get_image(iview);
   vk_format = image->vk.format;

   if (is_depth_stencil) {
      bool stencil_clear;
      bool depth_clear;
      bool is_stencil;
      bool is_depth;

      assert(index == 0);

      depth_clear = hw_render->depth_init == VK_ATTACHMENT_LOAD_OP_CLEAR;
      stencil_clear = hw_render->stencil_init == VK_ATTACHMENT_LOAD_OP_CLEAR;
      is_stencil = vk_format_has_stencil(vk_format);
      is_depth = vk_format_has_depth(vk_format);

      /* Attempt to clear the ds attachment. Do not erroneously discard an
       * attachment that has no depth clear but has a stencil attachment.
       */
      /* if not (a ∧ c) ∨ (b ∧ d) */
      if (!((is_depth && depth_clear) || (is_stencil && stencil_clear)))
         return;
   } else if (hw_render->color_init[index].op != VK_ATTACHMENT_LOAD_OP_CLEAR) {
      return;
   }

   /* FIXME: It would be nice if this function and pvr_sub_cmd_gfx_job_init()
    * were doing the same check (even if it's just an assert) to determine if a
    * clear is needed.
    */
   /* If this is single-layer fullscreen, we already do the clears in
    * pvr_sub_cmd_gfx_job_init().
    */
   const bool tile_aligned = pvr_is_render_area_tile_aligned(cmd_buffer, iview);
   if (tile_aligned && layers == 1) {
      return;
   }
   /* apple-g4p (2026-12-02): G4P_RIDEFER=1: layered clear load ops by background + deferred fills (pvr_blit.c) */
   const bool apple_defer = cmd_buffer->device->ws->features.apple_usc && tile_aligned && layers > 1 &&
                            g4p_opt(RIDEFER);

   image_aspect = vk_format_aspects(vk_format);
   assert((image_aspect & ~dsc_aspect_flags) == 0);

   if (image_aspect & VK_IMAGE_ASPECT_DEPTH_BIT &&
       hw_render->depth_init != VK_ATTACHMENT_LOAD_OP_CLEAR) {
      image_aspect &= ~VK_IMAGE_ASPECT_DEPTH_BIT;
   }

   if (image_aspect & VK_IMAGE_ASPECT_STENCIL_BIT &&
       hw_render->stencil_init != VK_ATTACHMENT_LOAD_OP_CLEAR) {
      image_aspect &= ~VK_IMAGE_ASPECT_STENCIL_BIT;
   }

   if (image_aspect != VK_IMAGE_ASPECT_NONE && !resume_render) {
      VkClearAttachment clear_attachment = {
         .aspectMask = image_aspect,
         .colorAttachment = index,
         .clearValue = info->clear_values[iview_idx],
      };
      VkClearRect rect = {
         .rect = info->render_area,
         .baseArrayLayer = 0,
         /* TODO:
          *
          * Verify where layers should come from, info->framebuffer
          * vs layers (function argument). Aren't they the same?
          * If they are, drop the argument altogether.
          */
         .layerCount = info->rstate->layers,
      };

      assert(iview_idx < info->clear_value_count);

      if (apple_defer) {
         /* layer 0 stays with the background clear: the index-list bit is not set */
         pvr_clear_attachments_render_init_layers(cmd_buffer, &clear_attachment, &rect);
         return;
      }

      pvr_clear_attachments_render_init(cmd_buffer, &clear_attachment, &rect);

      *index_list_clear_mask |= (1 << index);
   }
}

static void
pvr_perform_start_of_render_clears(struct pvr_cmd_buffer *cmd_buffer,
                                   bool resume_render)
{
   struct pvr_render_pass_info *info = &cmd_buffer->state.render_pass_info;
   const struct pvr_renderpass_hwsetup_render *hw_render;
   const struct pvr_render_pass *pass = info->pass;

   if (pass) {
      const struct pvr_renderpass_hwsetup *hw_setup = pass->hw_setup;

      hw_render =
         &hw_setup->renders[hw_setup->subpass_map[info->subpass_idx].render];
   } else {
      hw_render = pvr_arch_pass_info_get_hw_render(info, 0);
   }

   /* Mask of attachment clears using index lists instead of background object
    * to clear.
    */
   uint32_t index_list_clear_mask = 0;

   /*
    * apple-g4p (G4P_LAYERREPLAY=1): the deferred clears of layers past 0 added below; if the render is submitted once
    * per layer, each layer's render clears itself and these are dropped (pvr_apple_layer_jobs_init): as transfers after
    * the render they would clear the drawn layers again
    */
   struct pvr_sub_cmd *const ri_sub = cmd_buffer->state.current_sub_cmd;
   const bool ri_track = ri_sub && ri_sub->type == PVR_SUB_CMD_TYPE_GRAPHICS &&
                         cmd_buffer->device->ws->features.apple_usc;
   const uint32_t ri_before = ri_track ? list_length(&cmd_buffer->deferred_clears) : 0;

   for (uint32_t i = 0; i < hw_render->color_init_count; i++) {
      pvr_perform_start_of_render_attachment_clear(cmd_buffer,
                                                   info->rstate->layers,
                                                   i,
                                                   false,
                                                   &index_list_clear_mask,
                                                   resume_render);
   }

   info->enable_bg_tag = !!hw_render->color_init_count;

   /* If we're not using index list for all clears/loads then we need to run
    * the background object on empty tiles.
    */
   if (hw_render->color_init_count &&
       index_list_clear_mask != ((1u << hw_render->color_init_count) - 1u)) {
      info->process_empty_tiles = true;
   } else {
      info->process_empty_tiles = false;
   }

   if (hw_render->ds_attach_idx != VK_ATTACHMENT_UNUSED) {
      uint32_t ds_index_list = 0;

      pvr_perform_start_of_render_attachment_clear(cmd_buffer,
                                                   info->rstate->layers,
                                                   0,
                                                   true,
                                                   &ds_index_list,
                                                   resume_render);
   }

   if (ri_track && cmd_buffer->state.current_sub_cmd == ri_sub) {
      ri_sub->gfx.apple_ri_skip = ri_before;
      ri_sub->gfx.apple_ri_count = list_length(&cmd_buffer->deferred_clears) - ri_before;
   }
}

static void pvr_stash_depth_format(struct pvr_cmd_buffer_state *state,
                                   struct pvr_sub_cmd_gfx *const sub_cmd)
{
   const struct pvr_renderpass_hwsetup_render *hw_render =
      pvr_arch_pass_info_get_hw_render(&state->render_pass_info,
                                       sub_cmd->hw_render_idx);

   if (hw_render->ds_attach_idx != VK_ATTACHMENT_UNUSED) {
      struct pvr_image_view **iviews = state->render_pass_info.attachments;

      state->depth_format = iviews[hw_render->ds_attach_idx]->vk.format;
   }
}

static bool pvr_loadops_contain_clear(struct pvr_renderpass_hwsetup *hw_setup)
{
   for (uint32_t i = 0; i < hw_setup->render_count; i++) {
      struct pvr_renderpass_hwsetup_render *hw_render = &hw_setup->renders[i];
      uint32_t render_targets_count = hw_render->init_setup.num_render_targets;

      for (uint32_t j = 0;
           j < (hw_render->color_init_count * render_targets_count);
           j += render_targets_count) {
         for (uint32_t k = 0; k < hw_render->init_setup.num_render_targets;
              k++) {
            if (hw_render->color_init[j + k].op ==
                VK_ATTACHMENT_LOAD_OP_CLEAR) {
               return true;
            }
         }
      }
      if (hw_render->depth_init == VK_ATTACHMENT_LOAD_OP_CLEAR ||
          hw_render->stencil_init == VK_ATTACHMENT_LOAD_OP_CLEAR) {
         return true;
      }
   }

   return false;
}

static void pvr_cmd_buffer_clear_values_free(struct pvr_cmd_buffer *cmd_buffer)
{
   struct pvr_cmd_buffer_state *state = &cmd_buffer->state;

   if (!state->render_pass_info.clear_values) {
      assert(!state->render_pass_info.clear_value_count);
      return;
   }

   vk_free(&cmd_buffer->vk.pool->alloc, state->render_pass_info.clear_values);
   state->render_pass_info.clear_value_count = 0;
   state->render_pass_info.clear_values = NULL;
}

static VkResult
pvr_cmd_buffer_clear_values_alloc(struct pvr_cmd_buffer *cmd_buffer,
                                  uint32_t clear_value_count)
{
   struct pvr_cmd_buffer_state *state = &cmd_buffer->state;

   /* Free any previously allocated clear values. */
   pvr_cmd_buffer_clear_values_free(cmd_buffer);

   state->render_pass_info.clear_value_count = clear_value_count;
   if (!clear_value_count) {
      state->render_pass_info.clear_values = NULL;
      return VK_SUCCESS;
   }

   const size_t size =
      clear_value_count * sizeof(*state->render_pass_info.clear_values);

   state->render_pass_info.clear_values =
      vk_zalloc(&cmd_buffer->vk.pool->alloc,
                size,
                8,
                VK_SYSTEM_ALLOCATION_SCOPE_COMMAND);
   if (!state->render_pass_info.clear_values) {
      return vk_command_buffer_set_error(&cmd_buffer->vk,
                                         VK_ERROR_OUT_OF_HOST_MEMORY);
   }

   return VK_SUCCESS;
}

static VkResult
pvr_cmd_buffer_set_clear_values(struct pvr_cmd_buffer *cmd_buffer,
                                const VkRenderPassBeginInfo *pRenderPassBegin)
{
   struct pvr_cmd_buffer_state *state = &cmd_buffer->state;
   const size_t size = pRenderPassBegin->clearValueCount *
                       sizeof(*state->render_pass_info.clear_values);
   VkResult result;

   result =
      pvr_cmd_buffer_clear_values_alloc(cmd_buffer,
                                        pRenderPassBegin->clearValueCount);
   if (result != VK_SUCCESS)
      return result;

   memcpy(state->render_pass_info.clear_values,
          pRenderPassBegin->pClearValues,
          size);

   return result;
}

/**
 * \brief Indicates whether to use the large or normal clear state words.
 *
 * If the current render area can fit within a quarter of the max framebuffer
 * that the device is capable of, we can use the normal clear state words,
 * otherwise the large clear state words are needed.
 *
 * The requirement of a quarter of the max framebuffer comes from the index
 * count used in the normal clear state words and the vertices uploaded at
 * device creation.
 *
 * \param[in] cmd_buffer The command buffer for the clear.
 * \return true if large clear state words are required.
 */
static bool
pvr_is_large_clear_required(const struct pvr_cmd_buffer *const cmd_buffer)
{
   const struct pvr_device_info *const dev_info =
      &cmd_buffer->device->pdevice->dev_info;
   const VkRect2D render_area = cmd_buffer->state.render_pass_info.render_area;
   const uint32_t vf_max_x = rogue_get_param_vf_max_x(dev_info);
   const uint32_t vf_max_y = rogue_get_param_vf_max_x(dev_info);

   return (render_area.extent.width > (vf_max_x / 2) - 1) ||
          (render_area.extent.height > (vf_max_y / 2) - 1);
}

static void pvr_emit_clear_words(struct pvr_cmd_buffer *const cmd_buffer,
                                 struct pvr_sub_cmd_gfx *const sub_cmd)
{
   struct pvr_device *device = cmd_buffer->device;
   struct pvr_csb *csb = &sub_cmd->control_stream;
   uint32_t vdm_state_size_in_dw;
   const uint32_t *vdm_state;
   uint32_t *stream;

   vdm_state_size_in_dw =
      pvr_clear_vdm_state_get_size_in_dw(&device->pdevice->dev_info, 1);

   pvr_csb_set_relocation_mark(csb);

   stream = pvr_arch_csb_alloc_dwords(csb, vdm_state_size_in_dw);
   if (!stream) {
      pvr_cmd_buffer_set_error_unwarned(cmd_buffer, csb->status);
      return;
   }

   if (pvr_is_large_clear_required(cmd_buffer))
      vdm_state = device->static_clear_state->large_clear_vdm_words;
   else
      vdm_state = device->static_clear_state->vdm_words;

   memcpy(stream, vdm_state, PVR_DW_TO_BYTES(vdm_state_size_in_dw));

   pvr_csb_clear_relocation_mark(csb);
}

static VkResult pvr_cs_write_load_op_for_view(struct pvr_cmd_buffer *cmd_buffer,
                                              struct pvr_sub_cmd_gfx *sub_cmd,
                                              struct pvr_load_op *load_op,
                                              uint32_t view_index,
                                              uint32_t isp_userpass)
{
   const struct pvr_device *device = cmd_buffer->device;
   struct pvr_static_clear_ppp_template template =
      device->static_clear_state->ppp_templates[VK_IMAGE_ASPECT_COLOR_BIT];
   uint32_t pds_state[PVR_PDS_STATE_LENGTH];
   struct pvr_pds_upload shareds_update_program;
   struct pvr_suballoc_bo *pvr_bo;
   VkResult result;

   result = pvr_load_op_data_create_and_upload(cmd_buffer,
                                               load_op,
                                               view_index,
                                               &shareds_update_program);
   if (result != VK_SUCCESS)
      return result;

   template.config.ispctl.upass = isp_userpass;

   /* It might look odd that we aren't specifying the code segment's
    * address anywhere. This is because the hardware always assumes that the
    * data size is 2 128bit words and the code segments starts after that.
    */
   pvr_csb_pack (&pds_state[PVR_STATIC_CLEAR_PPP_PDS_TYPE_SHADERBASE],
                 TA_STATE_PDS_SHADERBASE,
                 shaderbase) {
      shaderbase.addr = PVR_DEV_ADDR(load_op->pds_frag_prog.data_offset);
   }

   pvr_csb_pack (&pds_state[PVR_STATIC_CLEAR_PPP_PDS_TYPE_TEXUNICODEBASE],
                 TA_STATE_PDS_TEXUNICODEBASE,
                 texunicodebase) {
      texunicodebase.addr =
         PVR_DEV_ADDR(load_op->pds_tex_state_prog.code_offset);
   }

   pvr_csb_pack (&pds_state[PVR_STATIC_CLEAR_PPP_PDS_TYPE_SIZEINFO1],
                 TA_STATE_PDS_SIZEINFO1,
                 sizeinfo1) {
      /* Dummy coefficient loading program. */
      sizeinfo1.pds_varyingsize = 0;

      sizeinfo1.pds_texturestatesize = DIV_ROUND_UP(
         shareds_update_program.data_size,
         ROGUE_TA_STATE_PDS_SIZEINFO1_PDS_TEXTURESTATESIZE_UNIT_SIZE);

      sizeinfo1.pds_tempsize =
         DIV_ROUND_UP(load_op->temps_count,
                      ROGUE_TA_STATE_PDS_SIZEINFO1_PDS_TEMPSIZE_UNIT_SIZE);
   }

   pvr_csb_pack (&pds_state[PVR_STATIC_CLEAR_PPP_PDS_TYPE_SIZEINFO2],
                 TA_STATE_PDS_SIZEINFO2,
                 sizeinfo2) {
      sizeinfo2.usc_sharedsize =
         DIV_ROUND_UP(load_op->const_shareds_count,
                      ROGUE_TA_STATE_PDS_SIZEINFO2_USC_SHAREDSIZE_UNIT_SIZE);
   }

   /* Dummy coefficient loading program. */
   pds_state[PVR_STATIC_CLEAR_PPP_PDS_TYPE_VARYINGBASE] = 0;

   pvr_csb_pack (&pds_state[PVR_STATIC_CLEAR_PPP_PDS_TYPE_TEXTUREDATABASE],
                 TA_STATE_PDS_TEXTUREDATABASE,
                 texturedatabase) {
      texturedatabase.addr = PVR_DEV_ADDR(shareds_update_program.data_offset);
   }

   template.config.pds_state = &pds_state;

   pvr_emit_ppp_from_template(&sub_cmd->control_stream, &template, &pvr_bo);
   list_add(&pvr_bo->link, &cmd_buffer->bo_list);

   pvr_emit_clear_words(cmd_buffer, sub_cmd);

   pvr_arch_reset_graphics_dirty_state(cmd_buffer, false);

   return VK_SUCCESS;
}

static VkResult pvr_cs_write_load_op(struct pvr_cmd_buffer *cmd_buffer,
                                     struct pvr_sub_cmd_gfx *sub_cmd,
                                     struct pvr_load_op *load_op,
                                     uint32_t isp_userpass)
{
   assert(load_op->view_count);

   for (uint32_t i = 0; i < load_op->view_count; i++) {
      const uint32_t view_index = load_op->view_indices[i];
      VkResult result;

      result = pvr_cs_write_load_op_for_view(cmd_buffer,
                                             sub_cmd,
                                             load_op,
                                             view_index,
                                             isp_userpass);
      if (result != VK_SUCCESS)
         return result;
   }

   return VK_SUCCESS;
}

static inline enum pvr_resolve_op
pvr_resolve_mode_to_op(enum VkResolveModeFlagBits mode)
{
   switch (mode) {
   default:
      UNREACHABLE("invalid resolve mode");
      FALLTHROUGH;
   case VK_RESOLVE_MODE_AVERAGE_BIT:
      return PVR_RESOLVE_BLEND;
   case VK_RESOLVE_MODE_SAMPLE_ZERO_BIT:
      return PVR_RESOLVE_SAMPLE0;
   case VK_RESOLVE_MODE_MIN_BIT:
      return PVR_RESOLVE_MIN;
   case VK_RESOLVE_MODE_MAX_BIT:
      return PVR_RESOLVE_MAX;
   }
}

static inline void
pvr_resolve_subresource_layer_init(const struct pvr_image_view *const iview,
                                   VkImageSubresourceLayers *subresource)
{
   *subresource = (VkImageSubresourceLayers){
      .mipLevel = iview->vk.base_mip_level,
      .baseArrayLayer = iview->vk.base_array_layer,
      .layerCount = iview->vk.layer_count,
   };
}

static inline void
pvr_resolve_offset_init(const struct pvr_render_pass_info *const info,
                        VkOffset3D *offset)
{
   *offset = (VkOffset3D){
      .x = info->render_area.offset.x,
      .y = info->render_area.offset.y,
   };
}

/* clang-format off */
static inline void
pvr_resolve_image_copy_region_init(const struct pvr_image_view *const src_view,
                                   const struct pvr_image_view *const dst_view,
                                   const struct pvr_render_pass_info *const info,
                                   VkImageCopy2 *region)
{
   pvr_resolve_subresource_layer_init(src_view, &region->srcSubresource);
   pvr_resolve_subresource_layer_init(dst_view, &region->dstSubresource);
   pvr_resolve_offset_init(info, &region->srcOffset);
   pvr_resolve_offset_init(info, &region->dstOffset);

   region->extent = (VkExtent3D){
      .width = info->render_area.extent.width,
      .height = info->render_area.extent.height,
      .depth = 1
   };
}
/* clang-format on */

static VkResult
pvr_resolve_unemitted_resolve_attachments(struct pvr_cmd_buffer *cmd_buffer,
                                          struct pvr_render_pass_info *info)
{
   struct pvr_cmd_buffer_state *state = &cmd_buffer->state;
   const struct pvr_renderpass_hwsetup_render *hw_render =
      pvr_arch_pass_info_get_hw_render(&state->render_pass_info,
                                       info->current_hw_subpass);

   for (uint32_t i = 0U; i < hw_render->eot_surface_count; i++) {
      const struct pvr_renderpass_hwsetup_eot_surface *surface =
         &hw_render->eot_surfaces[i];
      const uint32_t color_attach_idx = surface->src_attachment_idx;
      const uint32_t resolve_attach_idx = surface->attachment_idx;
      struct pvr_image_view *dst_view;
      struct pvr_image_view *src_view;
      VkFormat src_format;
      VkFormat dst_format;
      VkImageCopy2 region;
      VkResult result;

      if (!surface->need_resolve ||
          surface->resolve_type != PVR_RESOLVE_TYPE_TRANSFER) {
         continue;
      }

      dst_view = info->attachments[resolve_attach_idx];
      src_view = info->attachments[color_attach_idx];

      pvr_resolve_image_copy_region_init(src_view, dst_view, info, &region);
      region.srcSubresource.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
      region.dstSubresource.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;

      /* TODO: if ERN_46863 is supported, Depth and stencil are sampled
       * separately from images with combined depth+stencil. Add logic here to
       * handle it using appropriate format from image view.
       */
      src_format = src_view->vk.image->format;
      dst_format = dst_view->vk.image->format;
      src_view->vk.image->format = src_view->vk.format;
      dst_view->vk.image->format = dst_view->vk.format;

      result = pvr_copy_or_resolve_color_image_region(
         cmd_buffer,
         vk_to_pvr_image(src_view->vk.image),
         vk_to_pvr_image(dst_view->vk.image),
         &region);

      src_view->vk.image->format = src_format;
      dst_view->vk.image->format = dst_format;

      state->current_sub_cmd->transfer.serialize_with_frag = true;

      if (result != VK_SUCCESS)
         return result;
   }

   if (hw_render->stencil_resolve_mode || hw_render->depth_resolve_mode) {
      const struct pvr_image_view *dst_view =
         info->attachments[hw_render->ds_attach_resolve_idx];
      const struct pvr_image_view *src_view =
         info->attachments[hw_render->ds_attach_idx];
      const VkClearValue *resolve_clear_values =
         &state->render_pass_info.clear_values[hw_render->ds_attach_resolve_idx];
      const bool both_stencil = vk_format_has_stencil(dst_view->vk.format) &&
                                vk_format_has_stencil(src_view->vk.format);
      const bool both_depth = vk_format_has_depth(dst_view->vk.format) &&
                              vk_format_has_depth(src_view->vk.format);
      struct pvr_render_pass_attachment resolve_attachment;
      bool clear_depth = false, clear_stencil = false;
      VkClearDepthStencilValue clear_values;
      VkImageCopy2 region;

      pvr_resolve_image_copy_region_init(src_view, dst_view, info, &region);

      if (!info->dr_info) {
         resolve_attachment =
            info->pass->attachments[hw_render->ds_attach_resolve_idx];

         if (both_depth && !hw_render->depth_resolve_mode &&
             resolve_attachment.store_op == VK_ATTACHMENT_STORE_OP_STORE &&
             resolve_attachment.load_op == VK_ATTACHMENT_LOAD_OP_CLEAR) {
            clear_values.depth = resolve_clear_values->depthStencil.depth;
            clear_depth = true;
         }

         if (both_stencil && !hw_render->stencil_resolve_mode &&
             resolve_attachment.stencil_store_op ==
                VK_ATTACHMENT_STORE_OP_STORE &&
             resolve_attachment.stencil_load_op ==
                VK_ATTACHMENT_LOAD_OP_CLEAR) {
            clear_values.stencil = resolve_clear_values->depthStencil.stencil;
            clear_stencil = true;
         }
      }

      /* Resolve depth and if it can clear stencil */
      if (both_depth && hw_render->depth_resolve_mode) {
         region.srcSubresource.aspectMask = VK_IMAGE_ASPECT_DEPTH_BIT;
         region.dstSubresource.aspectMask = VK_IMAGE_ASPECT_DEPTH_BIT;

         pvr_copy_or_resolve_depth_stencil_region(
            cmd_buffer,
            vk_to_pvr_image(src_view->vk.image),
            vk_to_pvr_image(dst_view->vk.image),
            pvr_resolve_mode_to_op(hw_render->depth_resolve_mode),
            clear_stencil,
            &clear_values,
            &region);

         state->current_sub_cmd->transfer.serialize_with_frag = true;
         clear_stencil = false;
      }

      /* Resolve stencil and if it can clear depth */
      if (both_stencil && hw_render->stencil_resolve_mode) {
         region.srcSubresource.aspectMask = VK_IMAGE_ASPECT_STENCIL_BIT;
         region.dstSubresource.aspectMask = VK_IMAGE_ASPECT_STENCIL_BIT;

         pvr_copy_or_resolve_depth_stencil_region(
            cmd_buffer,
            vk_to_pvr_image(src_view->vk.image),
            vk_to_pvr_image(dst_view->vk.image),
            pvr_resolve_mode_to_op(hw_render->stencil_resolve_mode),
            clear_depth,
            &clear_values,
            &region);

         state->current_sub_cmd->transfer.serialize_with_frag = true;
         clear_depth = false;
      }

      /* Clear what it couldn't be cleared yet */
      if (clear_stencil || clear_depth) {
         const VkImageAspectFlagBits aspect =
            (clear_depth ? VK_IMAGE_ASPECT_DEPTH_BIT : 0) |
            (clear_stencil ? VK_IMAGE_ASPECT_STENCIL_BIT : 0);
         VkImageSubresourceRange range = (VkImageSubresourceRange){
            .aspectMask = aspect,
            .baseMipLevel = dst_view->vk.base_mip_level,
            .levelCount = 1,
            .baseArrayLayer = dst_view->vk.base_array_layer,
            .layerCount = dst_view->vk.layer_count,
         };

         pvr_clear_depth_stencil_image(cmd_buffer,
                                       vk_to_pvr_image(dst_view->vk.image),
                                       &clear_values,
                                       1,
                                       &range);

         state->current_sub_cmd->transfer.serialize_with_frag = true;
      }
   }

   return pvr_arch_cmd_buffer_end_sub_cmd(cmd_buffer);
}

void PVR_PER_ARCH(CmdBeginRenderPass2)(
   VkCommandBuffer commandBuffer,
   const VkRenderPassBeginInfo *pRenderPassBeginInfo,
   const VkSubpassBeginInfo *pSubpassBeginInfo)
{
   VK_FROM_HANDLE(pvr_framebuffer,
                  framebuffer,
                  pRenderPassBeginInfo->framebuffer);
   VK_FROM_HANDLE(pvr_render_pass, pass, pRenderPassBeginInfo->renderPass);
   VK_FROM_HANDLE(pvr_cmd_buffer, cmd_buffer, commandBuffer);
   const struct pvr_renderpass_hwsetup_subpass *hw_subpass;
   struct pvr_cmd_buffer_state *state = &cmd_buffer->state;
   VkResult result;

   PVR_CHECK_COMMAND_BUFFER_BUILDING_STATE(cmd_buffer);

   assert(!state->render_pass_info.pass);
   assert(cmd_buffer->vk.level == VK_COMMAND_BUFFER_LEVEL_PRIMARY);

   /* FIXME: Create a separate function for everything using pass->subpasses,
    * look at cmd_buffer_begin_subpass() for example. */
   state->render_pass_info.pass = pass;
   state->render_pass_info.framebuffer = framebuffer;
   state->render_pass_info.rstate = framebuffer->rstate;
   state->render_pass_info.subpass_idx = 0;
   state->render_pass_info.render_area = pRenderPassBeginInfo->renderArea;
   state->render_pass_info.current_hw_subpass = 0;
   state->render_pass_info.pipeline_bind_point =
      pass->subpasses[0].pipeline_bind_point;
   state->render_pass_info.isp_userpass = pass->subpasses[0].isp_userpass;
   state->dirty.isp_userpass = true;

   result = pvr_cmd_buffer_attachments_setup(cmd_buffer,
                                             pass,
                                             framebuffer,
                                             pRenderPassBeginInfo);
   if (result != VK_SUCCESS)
      return;

   result =
      pvr_render_targets_init_for_render(cmd_buffer->device, pass, framebuffer);
   if (result != VK_SUCCESS) {
      pvr_cmd_buffer_set_error_unwarned(cmd_buffer, result);
      return;
   }

   result = pvr_cmd_buffer_set_clear_values(cmd_buffer, pRenderPassBeginInfo);
   if (result != VK_SUCCESS)
      return;

   assert(pass->subpasses[0].pipeline_bind_point ==
          VK_PIPELINE_BIND_POINT_GRAPHICS);

   result =
      pvr_arch_cmd_buffer_start_sub_cmd(cmd_buffer, PVR_SUB_CMD_TYPE_GRAPHICS);
   if (result != VK_SUCCESS)
      return;

   /* Run subpass 0 "soft" background object after the actual background
    * object.
    */
   hw_subpass = pvr_arch_get_hw_subpass(pass, 0);
   if (hw_subpass->load_op) {
      result = pvr_cs_write_load_op(cmd_buffer,
                                    &cmd_buffer->state.current_sub_cmd->gfx,
                                    hw_subpass->load_op,
                                    0);
      if (result != VK_SUCCESS)
         return;
   }

   pvr_perform_start_of_render_clears(cmd_buffer, false);
   pvr_stash_depth_format(&cmd_buffer->state,
                          &cmd_buffer->state.current_sub_cmd->gfx);
}

static inline bool
pvr_can_pbe_resolve_attachment(const struct pvr_device_info *dev_info,
                               VkFormat vk_format,
                               VkResolveModeFlagBits resolve_mode)
{
   /* On cores without gs_rta_support, PBE resolves might depend on writes
    * that occur within the deferred RTA clears that happen after the PBE has
    * written. Since the driver doesn't know at CmdBeginRendering whether
    * RTA clears are needed, PBE resolves can't be used.
    */
   if (!PVR_HAS_FEATURE(dev_info, gs_rta_support))
      return false;

   if (resolve_mode != VK_RESOLVE_MODE_AVERAGE_BIT)
      return false;

   return pvr_arch_format_is_pbe_downscalable(dev_info, vk_format);
}

static void pvr_dynamic_rendering_output_attachments_cleanup(
   const struct pvr_device *device,
   const VkAllocationCallbacks *const allocator,
   struct pvr_dynamic_render_info *dr_info)
{
   if (!dr_info)
      return;

   pvr_arch_mrt_load_op_state_cleanup(device,
                                      allocator,
                                      dr_info->hw_render.load_op_state);

   pvr_arch_destroy_mrt_setup(device, &dr_info->hw_render.eot_setup);
   pvr_arch_destroy_mrt_setup(device, &dr_info->hw_render.init_setup);
   pvr_arch_destroy_mrt_setup(device, dr_info->mrt_setup);

   vk_free2(&device->vk.alloc, allocator, dr_info->hw_render.eot_surfaces);
   vk_free2(&device->vk.alloc, allocator, dr_info->hw_render.color_init);
   vk_free2(&device->vk.alloc, allocator, dr_info->color_attachments);
}

static VkResult pvr_dynamic_rendering_output_attachments_setup(
   struct pvr_cmd_buffer *cmd_buffer,
   const VkRenderingInfo *pRenderingInfo,
   struct pvr_dynamic_render_info *dr_info,
   uint32_t *attach_idx)
{
   VkFormat attachment_formats[pRenderingInfo->colorAttachmentCount];
   uint32_t mrt_attachment_map[pRenderingInfo->colorAttachmentCount];
   uint32_t mrt_count = 0, eot_mrt_count = 0, eot_mrt_idx = 0,
            eot_surface_idx = 0, color_idx = 0, pbe_emits = 0,
            init_setup_idx = 0;
   struct pvr_cmd_buffer_state *state = &cmd_buffer->state;
   struct pvr_device *device = cmd_buffer->device;
   struct usc_mrt_setup mrt_setup;
   VkResult result;

   dr_info->color_attachment_count = pRenderingInfo->colorAttachmentCount;

   if (dr_info->color_attachment_count) {
      const uint32_t size =
         sizeof(*dr_info->color_attachments) * dr_info->color_attachment_count;

      dr_info->color_attachments = vk_zalloc(&device->vk.alloc,
                                             size,
                                             8,
                                             VK_SYSTEM_ALLOCATION_SCOPE_OBJECT);
      if (!dr_info->color_attachments) {
         return vk_command_buffer_set_error(&cmd_buffer->vk,
                                            VK_ERROR_OUT_OF_HOST_MEMORY);
      }
   }

   for (uint32_t i = 0; i < pRenderingInfo->colorAttachmentCount; i++) {
      uint32_t cur_attach_idx = *attach_idx;
      struct pvr_render_pass_attachment *attachment =
         &dr_info->attachments[cur_attach_idx];
      const VkRenderingAttachmentInfo *attachment_info =
         &pRenderingInfo->pColorAttachments[i];
      const struct pvr_image *image;
      struct pvr_image_view *iview;

      /* Start off clean */
      dr_info->color_attachments[i].index_color = VK_ATTACHMENT_UNUSED;
      dr_info->color_attachments[i].index_resolve = VK_ATTACHMENT_UNUSED;
      attachment_formats[mrt_count] = VK_FORMAT_UNDEFINED;
      mrt_attachment_map[i] = VK_ATTACHMENT_UNUSED;

      if (attachment_info->imageView)
         iview = pvr_image_view_from_handle(attachment_info->imageView);
      else if (attachment_info->resolveImageView)
         iview = pvr_image_view_from_handle(attachment_info->resolveImageView);
      else
         continue;

      /* We have an output color attachment */
      image = pvr_image_view_get_image(iview);

      state->render_pass_info.attachments[cur_attach_idx] = iview;
      state->render_pass_info.rstate->height =
         MIN2(state->render_pass_info.rstate->height, image->vk.extent.height);
      state->render_pass_info.rstate->width =
         MIN2(state->render_pass_info.rstate->width, image->vk.extent.width);

      mrt_attachment_map[i] = mrt_count;
      attachment_formats[mrt_count++] = iview->vk.view_format;

      attachment->index = cur_attach_idx;
      attachment->vk_format = iview->vk.view_format;
      attachment->sample_count = image->vk.samples;
      attachment->resolve_target = VK_ATTACHMENT_UNUSED;
      attachment->load_op = attachment_info->loadOp;
      attachment->store_op = attachment_info->storeOp;
      attachment->resolve_mode = attachment_info->resolveMode;
      attachment->stencil_load_op = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
      attachment->stencil_store_op = VK_ATTACHMENT_STORE_OP_DONT_CARE;
      attachment->stencil_resolve_mode = VK_RESOLVE_MODE_NONE;
      attachment->need_eot = true;
      /* TODO: verify logic for is_pbe_downscalable */
      attachment->is_pbe_downscalable = pvr_can_pbe_resolve_attachment(
         &cmd_buffer->device->pdevice->dev_info,
         iview->vk.view_format,
         attachment_info->resolveMode);

      dr_info->color_attachments[i].index_color = cur_attach_idx;
      dr_info->hw_render.sample_count =
         MAX2(dr_info->hw_render.sample_count, attachment->sample_count);

      *attach_idx += 1;

      if (attachment->resolve_mode &&
          cur_attach_idx < dr_info->attachment_count) {
         const uint32_t resolve_attach_idx = *attach_idx;
         struct pvr_render_pass_attachment *resolve_attach =
            &dr_info->attachments[resolve_attach_idx];
         struct pvr_image_view *resolve_iview =
            pvr_image_view_from_handle(attachment_info->resolveImageView);

         assert(resolve_iview &&
                resolve_attach_idx <= dr_info->attachment_count);

         state->render_pass_info.attachments[resolve_attach_idx] =
            resolve_iview;

         attachment->resolve_target = resolve_attach_idx;

         dr_info->color_attachments[i].index_resolve = resolve_attach_idx;
         dr_info->hw_render.has_side_effects = true;
         dr_info->hw_render.requires_frag_pr = true;
         dr_info->hw_render.eot_surface_count++;

         resolve_attach->sample_count = image->vk.samples;
         resolve_attach->index = resolve_attach_idx;
         resolve_attach->vk_format = resolve_iview->vk.view_format;
         resolve_attach->load_op = resolve_attach->stencil_load_op =
            VK_ATTACHMENT_LOAD_OP_DONT_CARE;
         resolve_attach->store_op = resolve_attach->stencil_store_op =
            VK_ATTACHMENT_STORE_OP_DONT_CARE;
         resolve_attach->resolve_mode = resolve_attach->stencil_resolve_mode =
            VK_RESOLVE_MODE_NONE;
         resolve_attach->resolve_target = VK_ATTACHMENT_UNUSED;

         /* If resolving with a tranfer, then always store the source */
         if (!attachment->is_pbe_downscalable)
            attachment->store_op = VK_ATTACHMENT_STORE_OP_STORE;

         *attach_idx += 1;
      }

      if (attachment->load_op == VK_ATTACHMENT_LOAD_OP_CLEAR) {
         VkClearColorValue *clear_value =
            &state->render_pass_info.clear_values[cur_attach_idx].color;

         *clear_value = attachment_info->clearValue.color;

         if (attachment->store_op == VK_ATTACHMENT_STORE_OP_STORE)
            dr_info->hw_render.has_side_effects = true;
      }

      if (attachment->load_op == VK_ATTACHMENT_LOAD_OP_CLEAR ||
          attachment->load_op == VK_ATTACHMENT_LOAD_OP_LOAD) {
         dr_info->hw_render.color_init_count++;
      }

      if (attachment->store_op == VK_ATTACHMENT_STORE_OP_STORE)
         dr_info->hw_render.eot_surface_count++;
      else
         dr_info->hw_render.requires_frag_pr = true;

      if (attachment->store_op == VK_ATTACHMENT_STORE_OP_STORE ||
          attachment->resolve_mode) {
         eot_mrt_count++;
      }
   }

   if (dr_info->hw_render.color_init_count) {
      const uint32_t size = dr_info->hw_render.color_init_count *
                            sizeof(*dr_info->hw_render.color_init);

      dr_info->hw_render.color_init =
         vk_zalloc(&device->vk.alloc,
                   size,
                   8,
                   VK_SYSTEM_ALLOCATION_SCOPE_OBJECT);
      if (!dr_info->hw_render.color_init) {
         result = vk_command_buffer_set_error(&cmd_buffer->vk,
                                              VK_ERROR_OUT_OF_HOST_MEMORY);
         goto err_free_color_attachments;
      }
   }

   if (mrt_count) {
      /* apple-g4p (2026-12-27): room for every attachment's store (apple_split_store_all) */
      const uint32_t size = (dr_info->hw_render.eot_surface_count + mrt_count) *
                            sizeof(*dr_info->hw_render.eot_surfaces);

      dr_info->hw_render.eot_surfaces =
         vk_zalloc(&device->vk.alloc,
                   size,
                   8,
                   VK_SYSTEM_ALLOCATION_SCOPE_OBJECT);
      if (!dr_info->hw_render.eot_surfaces) {
         result = vk_command_buffer_set_error(&cmd_buffer->vk,
                                              VK_ERROR_OUT_OF_HOST_MEMORY);
         goto err_free_hw_render_color_init;
      }
   }

   result = pvr_arch_init_usc_mrt_setup(device,
                                        mrt_count,
                                        attachment_formats,
                                        &mrt_setup);
   if (result != VK_SUCCESS) {
      vk_command_buffer_set_error(&cmd_buffer->vk, result);
      goto err_free_hw_render_eot_surface;
   }

   dr_info->hw_render.tile_buffers_count = mrt_setup.num_tile_buffers;
   dr_info->hw_render.output_regs_count = mrt_setup.num_output_regs;

   result =
      pvr_arch_mrt_setup_partial_init(cmd_buffer->device,
                                      dr_info->mrt_setup,
                                      pRenderingInfo->colorAttachmentCount,
                                      dr_info->hw_render.output_regs_count,
                                      dr_info->hw_render.tile_buffers_count);
   if (result != VK_SUCCESS) {
      pvr_arch_destroy_mrt_setup(device, &mrt_setup);
      vk_command_buffer_set_error(&cmd_buffer->vk, result);
      goto err_free_hw_render_eot_surface;
   }

   /* We fully initialised only a mrt_count number of render targets,
    * now scatter gather them over the whole number of attachments.
    * This is necessary because render targets are attachment-indexed
    * throughout the driver.
    */
   for (uint32_t i = 0; i < pRenderingInfo->colorAttachmentCount; i++) {
      if (mrt_attachment_map[i] != VK_ATTACHMENT_UNUSED) {
         memcpy(&dr_info->mrt_setup->mrt_resources[i],
                &mrt_setup.mrt_resources[mrt_attachment_map[i]],
                sizeof(mrt_setup.mrt_resources[0]));
      }
   }

   result =
      pvr_arch_mrt_setup_partial_init(cmd_buffer->device,
                                      &dr_info->hw_render.init_setup,
                                      dr_info->hw_render.color_init_count,
                                      dr_info->hw_render.output_regs_count,
                                      dr_info->hw_render.tile_buffers_count);
   if (result != VK_SUCCESS) {
      pvr_arch_destroy_mrt_setup(device, &mrt_setup);
      vk_command_buffer_set_error(&cmd_buffer->vk, result);
      goto err_finish_mrt_setup;
   }

   result =
      pvr_arch_mrt_setup_partial_init(cmd_buffer->device,
                                      &dr_info->hw_render.eot_setup,
                                      eot_mrt_count + mrt_count,
                                      dr_info->hw_render.output_regs_count,
                                      dr_info->hw_render.tile_buffers_count);
   if (result != VK_SUCCESS) {
      pvr_arch_destroy_mrt_setup(device, &mrt_setup);
      vk_command_buffer_set_error(&cmd_buffer->vk, result);
      goto err_finish_mrt_init_setup;
   }
   dr_info->hw_render.eot_setup.num_render_targets = eot_mrt_count;

   for (uint32_t i = 0; i < dr_info->attachment_count; i++) {
      struct pvr_render_pass_attachment *attachment = &dr_info->attachments[i];
      bool need_eot_setup = false;

      if (!attachment->need_eot)
         continue;

      if (attachment->load_op == VK_ATTACHMENT_LOAD_OP_CLEAR ||
          attachment->load_op == VK_ATTACHMENT_LOAD_OP_LOAD) {
         dr_info->hw_render.color_init[init_setup_idx].index = i;
         dr_info->hw_render.color_init[init_setup_idx].op = attachment->load_op;
         dr_info->hw_render.init_setup.mrt_resources[init_setup_idx] =
            mrt_setup.mrt_resources[color_idx];
         init_setup_idx++;
      }

      if (attachment->store_op == VK_ATTACHMENT_STORE_OP_STORE ||
          (attachment->resolve_mode && !attachment->is_pbe_downscalable)) {
         struct pvr_renderpass_hwsetup_eot_surface *surface =
            &dr_info->hw_render.eot_surfaces[eot_surface_idx];

         surface->src_attachment_idx = VK_ATTACHMENT_UNUSED;
         surface->resolve_type = PVR_RESOLVE_TYPE_INVALID;
         surface->mrt_idx = eot_mrt_idx;
         surface->attachment_idx = i;

         need_eot_setup = true;
         eot_surface_idx++;
         pbe_emits++;
      }

      if (attachment->resolve_mode) {
         struct pvr_renderpass_hwsetup_eot_surface *surface =
            &dr_info->hw_render.eot_surfaces[eot_surface_idx]; /* next surface
                                                                */

         surface->src_attachment_idx = i;
         surface->mrt_idx = eot_mrt_idx;
         surface->need_resolve = true;
         surface->attachment_idx = attachment->resolve_target;

         if ((attachment->store_op == VK_ATTACHMENT_STORE_OP_DONT_CARE ||
              attachment->store_op == VK_ATTACHMENT_STORE_OP_NONE) &&
             attachment->is_pbe_downscalable) {
            surface->resolve_type = PVR_RESOLVE_TYPE_PBE;
            pbe_emits++;
         } else if (!attachment->is_pbe_downscalable) {
            surface->resolve_type = PVR_RESOLVE_TYPE_TRANSFER;
         } else if (pvr_apple_f16_outputs) {
            /* apple-g4p (2026-11-30): the source stored too: a transfer resolve (pvr_arch_hw_pass.c, the same rule) */
            surface->resolve_type = PVR_RESOLVE_TYPE_TRANSFER;
         } else {
            surface->resolve_type = PVR_RESOLVE_TYPE_INVALID;
         }

         need_eot_setup = true;
         eot_surface_idx++;
      }

      if (need_eot_setup) {
         dr_info->hw_render.eot_setup.mrt_resources[eot_mrt_idx++] =
            mrt_setup.mrt_resources[color_idx];
      }

      color_idx++;
   }

   assert(dr_info->hw_render.eot_surface_count == eot_surface_idx);
   assert(pbe_emits <= PVR_MAX_COLOR_ATTACHMENTS);

   for (uint32_t i = 0; i < eot_surface_idx; i++) {
      struct pvr_renderpass_hwsetup_eot_surface *surface =
         &dr_info->hw_render.eot_surfaces[i];
      struct pvr_render_pass_attachment *attachment;

      if (!surface->need_resolve ||
          surface->resolve_type != PVR_RESOLVE_TYPE_INVALID) {
         continue;
      }

      assert(surface->src_attachment_idx != VK_ATTACHMENT_UNUSED);

      attachment = &dr_info->attachments[surface->src_attachment_idx];
      if (attachment->resolve_mode) {
         if (pbe_emits < PVR_MAX_COLOR_ATTACHMENTS) {
            surface->resolve_type = PVR_RESOLVE_TYPE_PBE;
            pbe_emits++;
         } else {
            surface->resolve_type = PVR_RESOLVE_TYPE_TRANSFER;
         }
      }
   }

   dr_info->hw_render.pbe_emits = pbe_emits;

   pvr_arch_destroy_mrt_setup(device, &mrt_setup);

   return VK_SUCCESS;

err_finish_mrt_init_setup:
   pvr_arch_destroy_mrt_setup(device, &dr_info->hw_render.init_setup);

err_finish_mrt_setup:
   pvr_arch_destroy_mrt_setup(device, dr_info->mrt_setup);

err_free_hw_render_eot_surface:
   vk_free(&device->vk.alloc, dr_info->hw_render.eot_surfaces);

err_free_hw_render_color_init:
   vk_free(&device->vk.alloc, dr_info->hw_render.color_init);

err_free_color_attachments:
   vk_free(&device->vk.alloc, dr_info->color_attachments);

   return result;
}

static void
pvr_dynamic_render_info_destroy(const struct pvr_device *device,
                                struct pvr_cmd_buffer *cmd_buffer,
                                struct pvr_dynamic_render_info *dr_info)
{
   pvr_dynamic_rendering_output_attachments_cleanup(device,
                                                    &device->vk.alloc,
                                                    dr_info);

   pvr_cmd_buffer_clear_values_free(cmd_buffer);
   pvr_cmd_buffer_attachments_free(cmd_buffer);

   if (dr_info)
      vk_free(&device->vk.alloc, dr_info->attachments);

   vk_free(&device->vk.alloc, dr_info);
}

static VkResult
pvr_dynamic_render_info_create(struct pvr_cmd_buffer *cmd_buffer,
                               const VkRenderingInfo *pRenderingInfo,
                               struct pvr_dynamic_render_info **dr_info_out)
{
   const bool has_stencil_resolve_iview =
      pRenderingInfo->pStencilAttachment &&
      pRenderingInfo->pStencilAttachment->resolveMode &&
      pRenderingInfo->pStencilAttachment->resolveImageView;
   const bool has_depth_resolve_iview =
      pRenderingInfo->pDepthAttachment &&
      pRenderingInfo->pDepthAttachment->resolveMode &&
      pRenderingInfo->pDepthAttachment->resolveImageView;
   const bool has_stencil_iview = pRenderingInfo->pStencilAttachment &&
                                  pRenderingInfo->pStencilAttachment->imageView;
   const bool has_depth_iview = pRenderingInfo->pDepthAttachment &&
                                pRenderingInfo->pDepthAttachment->imageView;
   struct pvr_cmd_buffer_state *state = &cmd_buffer->state;
   struct pvr_device *device = cmd_buffer->device;
   struct pvr_dynamic_render_info *dr_info;
   struct pvr_render_state *rstate;
   struct usc_mrt_setup *mrt_setup;
   uint32_t attach_idx = 0;
   VkResult result;

   VK_MULTIALLOC(ma);
   vk_multialloc_add(&ma, &dr_info, __typeof__(*dr_info), 1);
   vk_multialloc_add(&ma, &mrt_setup, __typeof__(*mrt_setup), 1);
   if (!vk_multialloc_zalloc(&ma,
                             &device->vk.alloc,
                             VK_SYSTEM_ALLOCATION_SCOPE_OBJECT)) {
      return vk_command_buffer_set_error(&cmd_buffer->vk,
                                         VK_ERROR_OUT_OF_HOST_MEMORY);
   }

   for (uint32_t i = 0; i < pRenderingInfo->colorAttachmentCount; i++) {
      const VkRenderingAttachmentInfo *attachment_info =
         &pRenderingInfo->pColorAttachments[i];

      if (attachment_info->imageView)
         dr_info->attachment_count++;

      if (attachment_info->resolveMode && attachment_info->resolveImageView)
         dr_info->attachment_count++;
   }

   dr_info->attachment_count += has_depth_iview || has_stencil_iview;
   dr_info->attachment_count += has_depth_resolve_iview ||
                                has_stencil_resolve_iview;
   dr_info->mrt_setup = mrt_setup;

   rstate = vk_zalloc(&device->vk.alloc,
                      sizeof(*rstate),
                      8,
                      VK_SYSTEM_ALLOCATION_SCOPE_OBJECT);
   if (!rstate) {
      result = vk_command_buffer_set_error(&cmd_buffer->vk,
                                           VK_ERROR_OUT_OF_HOST_MEMORY);
      goto err_free_dr_info;
   }

   *rstate = (struct pvr_render_state){
      .width = UINT32_MAX,
      .height = UINT32_MAX,
      .width_alignment = 1,
      .height_alignment = 1,
   };

   state->render_pass_info.rstate = rstate;

   if (dr_info->attachment_count) {
      dr_info->attachments =
         vk_zalloc(&device->vk.alloc,
                   sizeof(*dr_info->attachments) * dr_info->attachment_count,
                   8,
                   VK_SYSTEM_ALLOCATION_SCOPE_OBJECT);
      if (!dr_info->attachments) {
         result = vk_command_buffer_set_error(&cmd_buffer->vk,
                                              VK_ERROR_OUT_OF_HOST_MEMORY);
         goto err_free_rstate;
      }

      result = pvr_cmd_buffer_attachments_alloc(cmd_buffer,
                                                dr_info->attachment_count);
      if (result != VK_SUCCESS) {
         result = vk_command_buffer_set_error(&cmd_buffer->vk, result);
         goto err_free_dr_info_attachments;
      }

      result = pvr_cmd_buffer_clear_values_alloc(cmd_buffer,
                                                 dr_info->attachment_count);
      if (result != VK_SUCCESS) {
         result = vk_command_buffer_set_error(&cmd_buffer->vk, result);
         goto err_free_cmd_buffer_attachments;
      }
   } else {
      pvr_cmd_buffer_clear_values_free(cmd_buffer);
      pvr_cmd_buffer_attachments_free(cmd_buffer);
   }

   dr_info->hw_render = (struct pvr_renderpass_hwsetup_render){
      .ds_attach_resolve_idx = VK_ATTACHMENT_UNUSED,
      .ds_attach_idx = VK_ATTACHMENT_UNUSED,
      .depth_init = VK_ATTACHMENT_LOAD_OP_DONT_CARE,
      .stencil_init = VK_ATTACHMENT_LOAD_OP_DONT_CARE,
      .multiview_enabled = !!pRenderingInfo->viewMask,
      .view_mask = MAX2(1, pRenderingInfo->viewMask),
      .sample_count = 1,
   };

   if (has_depth_iview || has_stencil_iview) {
      struct pvr_render_pass_attachment *ds_attach =
         &dr_info->attachments[attach_idx];
      VkClearDepthStencilValue *clear_value;
      const struct pvr_image *image;
      struct pvr_image_view *iview;

      ds_attach->index = attach_idx;

      ds_attach->load_op = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
      ds_attach->store_op = VK_ATTACHMENT_STORE_OP_DONT_CARE;
      if (has_depth_iview) {
         iview = pvr_image_view_from_handle(
            pRenderingInfo->pDepthAttachment->imageView);
         ds_attach->is_depth = true;
         ds_attach->load_op = pRenderingInfo->pDepthAttachment->loadOp;
         ds_attach->store_op = pRenderingInfo->pDepthAttachment->storeOp;
         ds_attach->resolve_mode =
            pRenderingInfo->pDepthAttachment->resolveMode;
      }

      ds_attach->stencil_load_op = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
      ds_attach->stencil_store_op = VK_ATTACHMENT_STORE_OP_DONT_CARE;
      if (has_stencil_iview) {
         iview = pvr_image_view_from_handle(
            pRenderingInfo->pStencilAttachment->imageView);
         ds_attach->is_stencil = true;
         ds_attach->stencil_load_op =
            pRenderingInfo->pStencilAttachment->loadOp;
         ds_attach->stencil_store_op =
            pRenderingInfo->pStencilAttachment->storeOp;
         ds_attach->stencil_resolve_mode =
            pRenderingInfo->pStencilAttachment->resolveMode;
      }

      image = pvr_image_view_get_image(iview);

      ds_attach->vk_format = iview->vk.view_format;
      ds_attach->sample_count = image->vk.samples;
      ds_attach->resolve_target = VK_ATTACHMENT_UNUSED;

      state->render_pass_info.attachments[attach_idx] = iview;
      state->render_pass_info.rstate->height =
         MIN2(state->render_pass_info.rstate->height, image->vk.extent.height);
      state->render_pass_info.rstate->width =
         MIN2(state->render_pass_info.rstate->width, image->vk.extent.width);

      dr_info->hw_render.ds_attach_idx = attach_idx;
      dr_info->hw_render.depth_init = ds_attach->load_op;
      dr_info->hw_render.depth_store = ds_attach->store_op ==
                                       VK_ATTACHMENT_STORE_OP_STORE;
      dr_info->hw_render.depth_resolve_mode = ds_attach->resolve_mode;

      dr_info->hw_render.stencil_init = ds_attach->stencil_load_op;
      dr_info->hw_render.stencil_store = ds_attach->stencil_store_op ==
                                         VK_ATTACHMENT_STORE_OP_STORE;
      dr_info->hw_render.sample_count =
         MAX2(dr_info->hw_render.sample_count, ds_attach->sample_count);
      dr_info->hw_render.stencil_resolve_mode = ds_attach->stencil_resolve_mode;

      clear_value =
         &state->render_pass_info.clear_values[attach_idx].depthStencil;

      if (ds_attach->load_op == VK_ATTACHMENT_LOAD_OP_CLEAR) {
         clear_value->depth =
            pRenderingInfo->pDepthAttachment->clearValue.depthStencil.depth;
         if (ds_attach->store_op == VK_ATTACHMENT_STORE_OP_STORE)
            dr_info->hw_render.has_side_effects = true;
      }

      if (ds_attach->stencil_load_op == VK_ATTACHMENT_LOAD_OP_CLEAR) {
         clear_value->stencil =
            pRenderingInfo->pStencilAttachment->clearValue.depthStencil.stencil;
         if (ds_attach->stencil_store_op == VK_ATTACHMENT_STORE_OP_STORE)
            dr_info->hw_render.has_side_effects = true;
      }

      attach_idx++;

      if (ds_attach->resolve_mode || ds_attach->stencil_resolve_mode) {
         struct pvr_render_pass_attachment *resolve_ds_attach =
            &dr_info->attachments[attach_idx];
         struct pvr_image_view *resolve_iview;

         ds_attach->resolve_target = attach_idx;

         if (has_depth_resolve_iview) {
            resolve_iview = pvr_image_view_from_handle(
               pRenderingInfo->pDepthAttachment->resolveImageView);
         } else if (has_stencil_resolve_iview) {
            resolve_iview = pvr_image_view_from_handle(
               pRenderingInfo->pStencilAttachment->resolveImageView);
         } else {
            UNREACHABLE("invalid image view for DS resolve attachment");
         }

         state->render_pass_info.attachments[attach_idx] = resolve_iview;

         dr_info->hw_render.ds_attach_resolve_idx = attach_idx;
         dr_info->hw_render.has_side_effects = true;

         assert(iview->vk.view_format == resolve_iview->vk.view_format);

         resolve_ds_attach->vk_format = ds_attach->vk_format;
         resolve_ds_attach->sample_count = 1;
         resolve_ds_attach->index = attach_idx;
         resolve_ds_attach->resolve_target = VK_ATTACHMENT_UNUSED;
         resolve_ds_attach->is_stencil = ds_attach->is_stencil;
         resolve_ds_attach->store_op = ds_attach->store_op;
         resolve_ds_attach->stencil_store_op = ds_attach->stencil_store_op;
         resolve_ds_attach->load_op = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
         resolve_ds_attach->stencil_load_op = VK_ATTACHMENT_LOAD_OP_DONT_CARE;

         attach_idx++;
      }
   }

   result = pvr_dynamic_rendering_output_attachments_setup(cmd_buffer,
                                                           pRenderingInfo,
                                                           dr_info,
                                                           &attach_idx);
   if (result != VK_SUCCESS) {
      vk_command_buffer_set_error(&cmd_buffer->vk, result);
      goto err_free_cmd_buffer_clear_values;
   }

   if (state->render_pass_info.rstate->height == UINT32_MAX) {
      state->render_pass_info.rstate->height =
         pRenderingInfo->renderArea.offset.y +
         pRenderingInfo->renderArea.extent.height;
   }

   if (state->render_pass_info.rstate->width == UINT32_MAX) {
      state->render_pass_info.rstate->width =
         pRenderingInfo->renderArea.offset.x +
         pRenderingInfo->renderArea.extent.width;
   }

   *dr_info_out = dr_info;

   /* FIXME: When adding support for caching rt datasets and render states,
    * remove this and handle it with a proper hash table.
    */
   pvr_rstate_entry_add(device, rstate);

   return VK_SUCCESS;

err_free_cmd_buffer_clear_values:
   pvr_cmd_buffer_clear_values_free(cmd_buffer);

err_free_cmd_buffer_attachments:
   pvr_cmd_buffer_attachments_free(cmd_buffer);

err_free_dr_info_attachments:
   vk_free(&device->vk.alloc, dr_info->attachments);

err_free_rstate:
   vk_free(&device->vk.alloc, rstate);

err_free_dr_info:
   vk_free(&device->vk.alloc, dr_info);

   return result;
}

static inline uint64_t pvr_render_pass_info_get_scratch_buffer_size(
   struct pvr_device *device,
   const struct pvr_render_pass_info *info)
{
   return pvr_arch_spm_scratch_buffer_calc_required_size(
      &info->dr_info->hw_render,
      1,
      info->dr_info->hw_render.sample_count,
      info->rstate->width,
      info->rstate->height);
}

/*
 * apple-g4p (2026-12-23): whether the depth / stencil attachment of a dynamic rendering can be read as an input
 * attachment in it (VK_KHR_dynamic_rendering_local_read): barriers may then split it (pvr_apple_split_rendering)
 */
static bool pvr_apple_ds_local_read(const struct pvr_device *device, const VkRenderingInfo *info)
{
   if (!device->ws->features.apple_usc || !device->vk.enabled_features.dynamicRenderingLocalRead)
      return false;
   const VkRenderingAttachmentInfo *const ds[2] = { info->pDepthAttachment, info->pStencilAttachment };
   for (unsigned i = 0; i < ARRAY_SIZE(ds); i++) {
      if (!ds[i] || ds[i]->imageView == VK_NULL_HANDLE)
         continue;
      VK_FROM_HANDLE(pvr_image_view, v, ds[i]->imageView);
      if (v->vk.image->usage & VK_IMAGE_USAGE_INPUT_ATTACHMENT_BIT)
         return true;
   }
   return false;
}

void PVR_PER_ARCH(CmdBeginRendering)(VkCommandBuffer commandBuffer,
                                     const VkRenderingInfo *pRenderingInfo)
{
   VK_FROM_HANDLE(pvr_cmd_buffer, cmd_buffer, commandBuffer);
   struct pvr_cmd_buffer_state *state = &cmd_buffer->state;
   struct pvr_device *const device = cmd_buffer->device;
   struct pvr_dynamic_render_info *dr_info = NULL;
   struct pvr_sub_cmd_gfx *sub_cmd;
   bool resume, suspend;
   VkResult result;

   PVR_CHECK_COMMAND_BUFFER_BUILDING_STATE(cmd_buffer);

   /* apple-g4p (9.69): remember the rendering for clears after draws (rogue/pvr_blit.c apple_split_clear) */
   if (device->ws->features.apple_usc && pRenderingInfo->colorAttachmentCount <= PVR_MAX_COLOR_ATTACHMENTS) {
      state->apple_ri.valid = true;
      state->apple_ri.info = *pRenderingInfo;
      state->apple_ri.info.pNext = NULL;
      for (uint32_t i = 0; i < pRenderingInfo->colorAttachmentCount; i++) {
         state->apple_ri.color[i] = pRenderingInfo->pColorAttachments[i];
         state->apple_ri.color[i].pNext = NULL;
      }
      state->apple_ri.info.pColorAttachments = state->apple_ri.color;
      if (pRenderingInfo->pDepthAttachment) {
         state->apple_ri.depth = *pRenderingInfo->pDepthAttachment;
         state->apple_ri.depth.pNext = NULL;
         state->apple_ri.info.pDepthAttachment = &state->apple_ri.depth;
      }
      if (pRenderingInfo->pStencilAttachment) {
         state->apple_ri.stencil = *pRenderingInfo->pStencilAttachment;
         state->apple_ri.stencil.pNext = NULL;
         state->apple_ri.info.pStencilAttachment = &state->apple_ri.stencil;
      }
   }

   /* TODO: Check not in renderpass? */

   suspend = pRenderingInfo->flags & VK_RENDERING_SUSPENDING_BIT_KHR;
   resume = pRenderingInfo->flags & VK_RENDERING_RESUMING_BIT_KHR;

   if (state->current_sub_cmd && resume) {
      assert(state->current_sub_cmd->type == PVR_SUB_CMD_TYPE_GRAPHICS);
      assert(state->current_sub_cmd->is_dynamic_render);
      assert(state->current_sub_cmd->is_suspend);

      if (!suspend)
         state->current_sub_cmd->is_suspend = false;

      return;
   }

   /*
    * apple-g4p (2026-12-20): the A8 winsys runs every submit as a whole render (pvr_arch_queue.c), so a suspended
    * render and the one resuming it are two renders: the suspended one stores what it drew, the resuming one loads it
    * instead of applying the load op again (its CLEAR wiped the suspended part's draws: renderpasses
    * dynamic_rendering random.seed0).
    */
   VkRenderingInfo apple_sr_info;
   VkRenderingAttachmentInfo apple_sr_color[PVR_MAX_COLOR_ATTACHMENTS], apple_sr_depth, apple_sr_stencil;
   /* a barrier may split it later: everything stored */
   const bool may_split = pvr_apple_ds_local_read(device, pRenderingInfo);
   if (device->ws->features.apple_usc && (suspend || resume || may_split) &&
       pRenderingInfo->colorAttachmentCount <= PVR_MAX_COLOR_ATTACHMENTS) {
      apple_sr_info = *pRenderingInfo;
      for (uint32_t i = 0; i < pRenderingInfo->colorAttachmentCount; i++) {
         apple_sr_color[i] = pRenderingInfo->pColorAttachments[i];
         if (resume)
            apple_sr_color[i].loadOp = VK_ATTACHMENT_LOAD_OP_LOAD;
         if (suspend || may_split)
            apple_sr_color[i].storeOp = VK_ATTACHMENT_STORE_OP_STORE;
      }
      apple_sr_info.pColorAttachments = apple_sr_color;
      if (pRenderingInfo->pDepthAttachment) {
         apple_sr_depth = *pRenderingInfo->pDepthAttachment;
         if (resume)
            apple_sr_depth.loadOp = VK_ATTACHMENT_LOAD_OP_LOAD;
         if (suspend || may_split)
            apple_sr_depth.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
         apple_sr_info.pDepthAttachment = &apple_sr_depth;
      }
      if (pRenderingInfo->pStencilAttachment) {
         apple_sr_stencil = *pRenderingInfo->pStencilAttachment;
         if (resume)
            apple_sr_stencil.loadOp = VK_ATTACHMENT_LOAD_OP_LOAD;
         if (suspend || may_split)
            apple_sr_stencil.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
         apple_sr_info.pStencilAttachment = &apple_sr_stencil;
      }
      pRenderingInfo = &apple_sr_info;
   }

   result =
      pvr_dynamic_render_info_create(cmd_buffer, pRenderingInfo, &dr_info);
   if (result != VK_SUCCESS) {
      vk_command_buffer_set_error(&cmd_buffer->vk, result);
      return;
   }

   state->render_pass_info.dr_info = dr_info;
   state->render_pass_info.hw_render = &dr_info->hw_render;
   state->render_pass_info.render_area = (VkRect2D){
      .extent = pRenderingInfo->renderArea.extent,
      .offset =
         (VkOffset2D){
            .x = MAX2(0, pRenderingInfo->renderArea.offset.x),
            .y = MAX2(0, pRenderingInfo->renderArea.offset.y),
         },
   };
   state->render_pass_info.pipeline_bind_point =
      VK_PIPELINE_BIND_POINT_GRAPHICS;
   state->render_pass_info.dynamic_render = true;
   state->render_pass_info.suspend = suspend;
   state->render_pass_info.resume = resume;
   state->render_pass_info.current_hw_subpass = -1;

   if (dr_info->hw_render.tile_buffers_count) {
      result = pvr_device_tile_buffer_ensure_cap(
         device,
         dr_info->hw_render.tile_buffers_count);
      if (result != VK_SUCCESS) {
         vk_command_buffer_set_error(&cmd_buffer->vk, result);
         goto err_destroy_dynamic_render_info;
      }
   }

   if (pRenderingInfo->pDepthAttachment &&
       pRenderingInfo->pDepthAttachment->imageView) {
      struct pvr_image_view *iview = pvr_image_view_from_handle(
         pRenderingInfo->pDepthAttachment->imageView);
      state->depth_format = iview->vk.format;
   } else if (pRenderingInfo->pStencilAttachment &&
              pRenderingInfo->pStencilAttachment->imageView) {
      struct pvr_image_view *iview = pvr_image_view_from_handle(
         pRenderingInfo->pStencilAttachment->imageView);
      state->depth_format = iview->vk.format;
   } else {
      state->depth_format = VK_FORMAT_UNDEFINED;
   }

   if (dr_info->color_attachment_count ||
       dr_info->hw_render.ds_attach_idx != VK_ATTACHMENT_UNUSED) {
      state->render_pass_info.sample_count = dr_info->hw_render.sample_count;
   }

   state->render_pass_info.rstate->layers =
      !pRenderingInfo->viewMask ? pRenderingInfo->layerCount : 1;
   state->render_pass_info.rstate->scratch_buffer_size =
      pvr_render_pass_info_get_scratch_buffer_size(device,
                                                   &state->render_pass_info);

   result = pvr_arch_render_state_setup(device,
                                        NULL,
                                        state->render_pass_info.rstate,
                                        1,
                                        &dr_info->hw_render);
   if (result != VK_SUCCESS) {
      vk_command_buffer_set_error(&cmd_buffer->vk, result);
      goto err_cleanup_tile_buffers;
   }

   result =
      pvr_arch_cmd_buffer_start_sub_cmd(cmd_buffer, PVR_SUB_CMD_TYPE_GRAPHICS);
   if (result != VK_SUCCESS) {
      vk_command_buffer_set_error(&cmd_buffer->vk, result);
      goto err_cleanup_render_state;
   }

   sub_cmd = &state->current_sub_cmd->gfx;
   sub_cmd->rstate = state->render_pass_info.rstate;
   sub_cmd->dr_info = dr_info;
   assert(sub_cmd->dr_info);

   result = pvr_arch_mrt_load_ops_setup(cmd_buffer,
                                        &cmd_buffer->vk.pool->alloc,
                                        &dr_info->hw_render.load_op_state);
   if (result != VK_SUCCESS) {
      vk_command_buffer_set_error(&cmd_buffer->vk, result);
      goto err_cleanup_render_state;
   }

   pvr_perform_start_of_render_clears(cmd_buffer, resume);

   return;

err_cleanup_render_state:
   pvr_render_state_cleanup(device, &device->vk.alloc, state->render_pass_info.rstate);

err_cleanup_tile_buffers:
   pvr_device_free_tile_buffer_state(device);

err_destroy_dynamic_render_info:
   pvr_dynamic_render_info_destroy(device, cmd_buffer, dr_info);
}

static VkResult
pvr_resolve_unemitted_resolve_attachments(struct pvr_cmd_buffer *cmd_buffer,
                                          struct pvr_render_pass_info *info);

/*
 * apple-g4p (2026-12-27): the dynamic rendering is about to be split (rogue/pvr_blit.c: a clear after draws, a barrier):
 * the next part loads every attachment, so this part stores them all, those with storeOp DONT_CARE too (their contents
 * were lost at the split: suballocation.attachment_allocation.shrink.12, 13, 53, 55, 56). Before CmdEndRendering, which
 * builds the end of tile from hw_render; the arrays have room for every attachment.
 */
void PVR_PER_ARCH(apple_split_store_all)(struct pvr_cmd_buffer *cmd_buffer)
{
   struct pvr_cmd_buffer_state *state = &cmd_buffer->state;
   struct pvr_dynamic_render_info *dr_info = state->render_pass_info.dr_info;

   if (!dr_info || !state->current_sub_cmd || state->current_sub_cmd->type != PVR_SUB_CMD_TYPE_GRAPHICS)
      return;

   struct pvr_renderpass_hwsetup_render *hw_render = &dr_info->hw_render;
   state->current_sub_cmd->gfx.apple_split_store = true; /* depth / stencil */

   for (uint32_t i = 0; i < dr_info->color_attachment_count; i++) {
      const uint32_t att = dr_info->color_attachments[i].index_color;
      if (att == VK_ATTACHMENT_UNUSED)
         continue;

      struct pvr_render_pass_attachment *attachment = &dr_info->attachments[att];
      if (attachment->store_op == VK_ATTACHMENT_STORE_OP_STORE)
         continue;

      /* the source stored: its resolve is a transfer (the rule of the output attachments' setup) */
      bool stored = false;
      for (uint32_t s = 0; s < hw_render->eot_surface_count; s++) {
         struct pvr_renderpass_hwsetup_eot_surface *surface = &hw_render->eot_surfaces[s];
         stored |= !surface->need_resolve && surface->attachment_idx == att;
         if (surface->need_resolve && surface->src_attachment_idx == att &&
             surface->resolve_type == PVR_RESOLVE_TYPE_PBE) {
            surface->resolve_type = PVR_RESOLVE_TYPE_TRANSFER;
            hw_render->pbe_emits--;
         }
      }
      attachment->store_op = VK_ATTACHMENT_STORE_OP_STORE;
      if (stored)
         continue;

      const uint32_t mrt_idx = hw_render->eot_setup.num_render_targets++;
      hw_render->eot_setup.mrt_resources[mrt_idx] = dr_info->mrt_setup->mrt_resources[i];
      hw_render->eot_surfaces[hw_render->eot_surface_count++] = (struct pvr_renderpass_hwsetup_eot_surface){
         .mrt_idx = mrt_idx,
         .attachment_idx = att,
         .src_attachment_idx = VK_ATTACHMENT_UNUSED,
         .resolve_type = PVR_RESOLVE_TYPE_INVALID,
      };
      hw_render->pbe_emits++;
      /* a clear with nothing drawn after it is kept (only a stored one counted) */
      hw_render->has_side_effects |= attachment->load_op == VK_ATTACHMENT_LOAD_OP_CLEAR;
   }
   hw_render->has_side_effects |= hw_render->depth_init == VK_ATTACHMENT_LOAD_OP_CLEAR ||
                                  hw_render->stencil_init == VK_ATTACHMENT_LOAD_OP_CLEAR;
}

void PVR_PER_ARCH(CmdEndRendering)(VkCommandBuffer commandBuffer)
{
   VK_FROM_HANDLE(pvr_cmd_buffer, cmd_buffer, commandBuffer);
   struct pvr_cmd_buffer_state *state = &cmd_buffer->state;
   VkResult result;

   PVR_CHECK_COMMAND_BUFFER_BUILDING_STATE(cmd_buffer);

   state->apple_ri.valid = false;

   if (state->current_sub_cmd && state->current_sub_cmd->is_suspend) {
      return;
   }

   result = pvr_arch_cmd_buffer_end_sub_cmd(cmd_buffer);
   if (result != VK_SUCCESS) {
      vk_command_buffer_set_error(&cmd_buffer->vk, result);
      goto exit_teardown_render;
   }

   result = pvr_resolve_unemitted_resolve_attachments(cmd_buffer,
                                                      &state->render_pass_info);
   if (result != VK_SUCCESS) {
      vk_command_buffer_set_error(&cmd_buffer->vk, result);
      goto exit_teardown_render;
   }

exit_teardown_render:
   state->render_pass_info.dynamic_render = false;
   pvr_cmd_buffer_clear_values_free(cmd_buffer);
   pvr_cmd_buffer_attachments_free(cmd_buffer);
}

static void pvr_cmd_buffer_state_from_dynamic_inheritance(
   struct pvr_cmd_buffer *cmd_buffer,
   const VkCommandBufferInheritanceRenderingInfo *inheritance_info)
{
   const bool has_stencil = inheritance_info->stencilAttachmentFormat !=
                            VK_FORMAT_UNDEFINED;
   const bool has_depth = inheritance_info->depthAttachmentFormat !=
                          VK_FORMAT_UNDEFINED;
   VkFormat attachment_formats[inheritance_info->colorAttachmentCount];
   uint32_t mrt_attachment_map[inheritance_info->colorAttachmentCount];
   struct pvr_device *const device = cmd_buffer->device;
   struct pvr_dynamic_render_info *dr_info;
   uint32_t attach_idx = 0, mrt_count = 0;
   struct usc_mrt_setup mrt_setup, *setup;
   VkResult result;

   VK_MULTIALLOC(ma);
   vk_multialloc_add(&ma, &dr_info, __typeof__(*dr_info), 1);
   vk_multialloc_add(&ma, &setup, __typeof__(*setup), 1);
   if (!vk_multialloc_zalloc(&ma,
                             &device->vk.alloc,
                             VK_SYSTEM_ALLOCATION_SCOPE_OBJECT)) {
      vk_command_buffer_set_error(&cmd_buffer->vk, VK_ERROR_OUT_OF_HOST_MEMORY);
   }

   dr_info->hw_render.sample_count = inheritance_info->rasterizationSamples;
   dr_info->hw_render.multiview_enabled = !!inheritance_info->viewMask;
   dr_info->hw_render.view_mask = MAX2(1, inheritance_info->viewMask);
   dr_info->attachment_count = has_depth || has_stencil;
   dr_info->mrt_setup = setup;

   for (uint32_t i = 0; i < inheritance_info->colorAttachmentCount; i++)
      if (inheritance_info->pColorAttachmentFormats[i] != VK_FORMAT_UNDEFINED)
         dr_info->attachment_count++;

   if (dr_info->attachment_count) {
      dr_info->attachments =
         vk_zalloc(&cmd_buffer->vk.pool->alloc,
                   sizeof(*dr_info->attachments) * dr_info->attachment_count,
                   8,
                   VK_SYSTEM_ALLOCATION_SCOPE_OBJECT);
      if (!dr_info->attachments) {
         vk_command_buffer_set_error(&cmd_buffer->vk,
                                     VK_ERROR_OUT_OF_HOST_MEMORY);
         goto err_free_dr_info;
      }
   }

   dr_info->color_attachment_count = inheritance_info->colorAttachmentCount;
   if (dr_info->color_attachment_count) {
      dr_info->color_attachments = vk_zalloc(
         &device->vk.alloc,
         sizeof(*dr_info->color_attachments) * dr_info->color_attachment_count,
         8,
         VK_SYSTEM_ALLOCATION_SCOPE_OBJECT);
      if (!dr_info->color_attachments) {
         vk_command_buffer_set_error(&cmd_buffer->vk,
                                     VK_ERROR_OUT_OF_HOST_MEMORY);
         goto err_free_attachments;
      }
   }

   assert(inheritance_info->stencilAttachmentFormat == VK_FORMAT_UNDEFINED ||
          inheritance_info->depthAttachmentFormat == VK_FORMAT_UNDEFINED ||
          inheritance_info->depthAttachmentFormat ==
             inheritance_info->stencilAttachmentFormat);

   dr_info->hw_render.ds_attach_idx = VK_ATTACHMENT_UNUSED;

   if (has_depth || has_stencil) {
      struct pvr_render_pass_attachment *ds_attachment =
         &dr_info->attachments[attach_idx];
      const VkFormat vk_format = has_depth
                                    ? inheritance_info->depthAttachmentFormat
                                    : inheritance_info->stencilAttachmentFormat;

      dr_info->hw_render.ds_attach_idx = attach_idx;
      dr_info->hw_render.stencil_store = has_stencil;
      dr_info->hw_render.depth_store = has_depth;

      ds_attachment->index = attach_idx;
      ds_attachment->vk_format = vk_format;
      ds_attachment->is_depth = dr_info->hw_render.depth_store;
      ds_attachment->is_stencil = dr_info->hw_render.stencil_store;
      ds_attachment->sample_count = inheritance_info->rasterizationSamples;
      ds_attachment->resolve_target = VK_ATTACHMENT_UNUSED;
      ds_attachment->load_op = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
      ds_attachment->store_op = VK_ATTACHMENT_STORE_OP_DONT_CARE;
      ds_attachment->stencil_load_op = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
      ds_attachment->stencil_store_op = VK_ATTACHMENT_STORE_OP_DONT_CARE;

      attach_idx++;
   }

   for (uint32_t i = 0; i < inheritance_info->colorAttachmentCount; i++) {
      struct pvr_render_pass_attachment *attachment;

      dr_info->color_attachments[i].index_color = VK_ATTACHMENT_UNUSED;
      dr_info->color_attachments[i].index_resolve = VK_ATTACHMENT_UNUSED;
      attachment_formats[mrt_count] = VK_FORMAT_UNDEFINED;
      mrt_attachment_map[i] = VK_ATTACHMENT_UNUSED;

      if (inheritance_info->pColorAttachmentFormats[i] == VK_FORMAT_UNDEFINED)
         continue;

      dr_info->color_attachments[i].index_color = attach_idx;
      mrt_attachment_map[i] = mrt_count;
      attachment_formats[mrt_count++] =
         inheritance_info->pColorAttachmentFormats[i];

      attachment = &dr_info->attachments[attach_idx];
      attachment->index = attach_idx;
      attachment->vk_format = inheritance_info->pColorAttachmentFormats[i];
      attachment->sample_count = inheritance_info->rasterizationSamples;
      attachment->resolve_target = VK_ATTACHMENT_UNUSED;
      attachment->load_op = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
      attachment->store_op = VK_ATTACHMENT_STORE_OP_DONT_CARE;
      attachment->stencil_load_op = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
      attachment->stencil_store_op = VK_ATTACHMENT_STORE_OP_DONT_CARE;
      attachment->stencil_resolve_mode = VK_RESOLVE_MODE_NONE;
      attach_idx++;
   }

   result = pvr_arch_init_usc_mrt_setup(device,
                                        mrt_count,
                                        attachment_formats,
                                        &mrt_setup);
   if (result != VK_SUCCESS) {
      vk_command_buffer_set_error(&cmd_buffer->vk, result);
      goto err_free_attachments;
   }

   result =
      pvr_arch_mrt_setup_partial_init(cmd_buffer->device,
                                      dr_info->mrt_setup,
                                      inheritance_info->colorAttachmentCount,
                                      mrt_setup.num_output_regs,
                                      mrt_setup.num_tile_buffers);
   if (result != VK_SUCCESS) {
      pvr_arch_destroy_mrt_setup(device, &mrt_setup);
      vk_command_buffer_set_error(&cmd_buffer->vk, result);
      goto err_free_attachments;
   }

   /* We fully initialised only a mrt_count number of render targets,
    * now scatter gather them over the whole number of attachments.
    * This is necessary because render targets are attachment-indexed
    * throughout the driver.
    */
   for (uint32_t i = 0; i < inheritance_info->colorAttachmentCount; i++) {
      if (mrt_attachment_map[i] != VK_ATTACHMENT_UNUSED) {
         memcpy(&dr_info->mrt_setup->mrt_resources[i],
                &mrt_setup.mrt_resources[mrt_attachment_map[i]],
                sizeof(mrt_setup.mrt_resources[0]));
      }
   }

   pvr_arch_destroy_mrt_setup(device, &mrt_setup);

   if (dr_info->mrt_setup->num_tile_buffers) {
      result = pvr_device_tile_buffer_ensure_cap(
         device,
         dr_info->mrt_setup->num_tile_buffers);
      if (result != VK_SUCCESS) {
         vk_command_buffer_set_error(&cmd_buffer->vk, result);
         goto err_destroy_mrt_setup;
      }
   }

   cmd_buffer->state.render_pass_info.hw_render = &dr_info->hw_render;
   cmd_buffer->state.render_pass_info.dr_info = dr_info;

   /* For setting the depth_format, first check stencil and then override */
   if (has_stencil)
      cmd_buffer->state.depth_format =
         inheritance_info->stencilAttachmentFormat;

   if (has_depth)
      cmd_buffer->state.depth_format = inheritance_info->depthAttachmentFormat;

   return;

err_destroy_mrt_setup:
   pvr_arch_destroy_mrt_setup(device, dr_info->mrt_setup);

err_free_attachments:
   vk_free(&device->vk.alloc, dr_info->attachments);

err_free_dr_info:
   vk_free(&device->vk.alloc, dr_info);
}

static inline void pvr_cmd_buffer_state_from_render_pass_inheritance(
   struct pvr_cmd_buffer_state *state,
   const VkCommandBufferInheritanceInfo *inheritance_info)
{
   struct pvr_render_pass *pass =
      pvr_render_pass_from_handle(inheritance_info->renderPass);

   state->render_pass_info.pass = pass;
   state->render_pass_info.framebuffer =
      pvr_framebuffer_from_handle(inheritance_info->framebuffer);
   state->render_pass_info.subpass_idx = inheritance_info->subpass;
   state->render_pass_info.isp_userpass =
      pass->subpasses[inheritance_info->subpass].isp_userpass;
}

VkResult
PVR_PER_ARCH(BeginCommandBuffer)(VkCommandBuffer commandBuffer,
                                 const VkCommandBufferBeginInfo *pBeginInfo)
{
   VK_FROM_HANDLE(pvr_cmd_buffer, cmd_buffer, commandBuffer);
   struct pvr_cmd_buffer_state *state;
   VkResult result;

   vk_command_buffer_begin(&cmd_buffer->vk, pBeginInfo);

   cmd_buffer->usage_flags = pBeginInfo->flags;
   state = &cmd_buffer->state;

   /* VK_COMMAND_BUFFER_USAGE_RENDER_PASS_CONTINUE_BIT must be ignored for
    * primary level command buffers.
    *
    * From the Vulkan 1.0 spec:
    *
    *    VK_COMMAND_BUFFER_USAGE_RENDER_PASS_CONTINUE_BIT specifies that a
    *    secondary command buffer is considered to be entirely inside a render
    *    pass. If this is a primary command buffer, then this bit is ignored.
    */
   if (cmd_buffer->vk.level == VK_COMMAND_BUFFER_LEVEL_PRIMARY) {
      cmd_buffer->usage_flags &=
         ~VK_COMMAND_BUFFER_USAGE_RENDER_PASS_CONTINUE_BIT;
   }

   if (cmd_buffer->vk.level == VK_COMMAND_BUFFER_LEVEL_SECONDARY) {
      if (cmd_buffer->usage_flags &
          VK_COMMAND_BUFFER_USAGE_RENDER_PASS_CONTINUE_BIT) {
         const VkCommandBufferInheritanceRenderingInfo *dyn_inheritance_info =
            vk_find_struct_const(pBeginInfo->pInheritanceInfo->pNext,
                                 COMMAND_BUFFER_INHERITANCE_RENDERING_INFO);
         if (!pBeginInfo->pInheritanceInfo->renderPass) {
            assert(dyn_inheritance_info);
            pvr_cmd_buffer_state_from_dynamic_inheritance(cmd_buffer,
                                                          dyn_inheritance_info);
         } else {
            pvr_cmd_buffer_state_from_render_pass_inheritance(
               state,
               pBeginInfo->pInheritanceInfo);
         }

         result = pvr_arch_cmd_buffer_start_sub_cmd(cmd_buffer,
                                                    PVR_SUB_CMD_TYPE_GRAPHICS);
         if (result != VK_SUCCESS)
            return result;

         state->vis_test_enabled =
            pBeginInfo->pInheritanceInfo->occlusionQueryEnable;

         if (!pBeginInfo->pInheritanceInfo->renderPass)
            state->current_sub_cmd->is_dynamic_render = true;
      }

      state->dirty.isp_userpass = true;
   }

   /* apple-g4p (2026-12-30): inherited conditional rendering (pvr_apple_cond_inherit at vkCmdExecuteCommands) */
   state->apple_cond = NULL;
   state->apple_cond_inherit = false;
   if (cmd_buffer->vk.level == VK_COMMAND_BUFFER_LEVEL_SECONDARY && pBeginInfo->pInheritanceInfo &&
       cmd_buffer->device->ws->features.apple_usc) {
      const VkCommandBufferInheritanceConditionalRenderingInfoEXT *cr =
         vk_find_struct_const(pBeginInfo->pInheritanceInfo->pNext,
                              COMMAND_BUFFER_INHERITANCE_CONDITIONAL_RENDERING_INFO_EXT);
      state->apple_cond_inherit = cr && cr->conditionalRenderingEnable;
   }

   state->query_indices = UTIL_DYNARRAY_INIT;

   memset(state->barriers_needed,
          0xFF,
          sizeof(*state->barriers_needed) * ARRAY_SIZE(state->barriers_needed));

   state->gfx_desc_state.push_set_dirty = false;
   state->compute_desc_state.push_set_dirty = false;

   return VK_SUCCESS;
}

VkResult
pvr_arch_cmd_buffer_add_transfer_cmd(struct pvr_cmd_buffer *cmd_buffer,
                                     struct pvr_transfer_cmd *transfer_cmd)
{
   struct pvr_sub_cmd_transfer *sub_cmd;
   VkResult result;

   result =
      pvr_arch_cmd_buffer_start_sub_cmd(cmd_buffer, PVR_SUB_CMD_TYPE_TRANSFER);
   if (result != VK_SUCCESS)
      return result;

   sub_cmd = &cmd_buffer->state.current_sub_cmd->transfer;

   list_addtail(&transfer_cmd->link, sub_cmd->transfer_cmds);

   return VK_SUCCESS;
}

static VkResult
pvr_setup_vertex_buffers(struct pvr_cmd_buffer *cmd_buffer,
                         const struct pvr_graphics_pipeline *const gfx_pipeline)
{
   const struct pvr_vertex_shader_state *const vertex_state =
      &gfx_pipeline->shader_state.vertex;
   struct pvr_cmd_buffer_state *const state = &cmd_buffer->state;
   const struct pvr_pds_info *const pds_info = state->pds_shader.info;
   struct pvr_suballoc_bo *pvr_bo;
   const uint8_t *entries;
   uint32_t *dword_buffer;
   uint64_t *qword_buffer;
   VkResult result;

   result = pvr_arch_cmd_buffer_alloc_mem(
      cmd_buffer,
      cmd_buffer->device->heaps.pds_heap,
      PVR_DW_TO_BYTES(pds_info->data_size_in_dwords),
      &pvr_bo);
   if (result != VK_SUCCESS)
      return result;

   dword_buffer = (uint32_t *)pvr_bo_suballoc_get_map_addr(pvr_bo);
   qword_buffer = (uint64_t *)pvr_bo_suballoc_get_map_addr(pvr_bo);

   entries = (uint8_t *)pds_info->entries;

   for (uint32_t i = 0; i < pds_info->entry_count; i++) {
      const struct pvr_const_map_entry *const entry_header =
         (struct pvr_const_map_entry *)entries;

      switch (entry_header->type) {
      case PVR_PDS_CONST_MAP_ENTRY_TYPE_LITERAL32: {
         const struct pvr_const_map_entry_literal32 *const literal =
            (struct pvr_const_map_entry_literal32 *)entries;

         PVR_WRITE(dword_buffer,
                   literal->literal_value,
                   literal->const_offset,
                   pds_info->data_size_in_dwords);

         entries += sizeof(*literal);
         break;
      }

      case PVR_PDS_CONST_MAP_ENTRY_TYPE_DOUTU_ADDRESS: {
         const struct pvr_const_map_entry_doutu_address *const doutu_addr =
            (struct pvr_const_map_entry_doutu_address *)entries;

         const pco_data *const vs_data = &state->gfx_pipeline->vs_data;
         const pvr_dev_addr_t exec_addr =
            PVR_DEV_ADDR_OFFSET(vertex_state->shader_bo->dev_addr,
                                vs_data->common.entry_offset);
         uint64_t addr = 0ULL;

         pvr_set_usc_execution_address64(&addr, exec_addr.addr);

         PVR_WRITE(qword_buffer,
                   addr | doutu_addr->doutu_control,
                   doutu_addr->const_offset,
                   pds_info->data_size_in_dwords);

         entries += sizeof(*doutu_addr);
         break;
      }

      case PVR_PDS_CONST_MAP_ENTRY_TYPE_BASE_INSTANCE: {
         const struct pvr_const_map_entry_base_instance *const base_instance =
            (struct pvr_const_map_entry_base_instance *)entries;

         PVR_WRITE(dword_buffer,
                   state->draw_state.base_instance,
                   base_instance->const_offset,
                   pds_info->data_size_in_dwords);
         if (state->apple_patch_draw)
            state->apple_patch_base_instance = &dword_buffer[base_instance->const_offset];

         entries += sizeof(*base_instance);
         break;
      }

      case PVR_PDS_CONST_MAP_ENTRY_TYPE_BASE_VERTEX: {
         const struct pvr_const_map_entry_base_instance *const base_instance =
            (struct pvr_const_map_entry_base_instance *)entries;

         PVR_WRITE(dword_buffer,
                   state->draw_state.base_vertex,
                   base_instance->const_offset,
                   pds_info->data_size_in_dwords);
         if (state->apple_patch_draw)
            state->apple_patch_base_vertex = &dword_buffer[base_instance->const_offset];

         entries += sizeof(*base_instance);
         break;
      }

      case PVR_PDS_CONST_MAP_ENTRY_TYPE_DRAW_INDEX: {
         const struct pvr_const_map_entry_draw_index *const draw_index =
            (struct pvr_const_map_entry_draw_index *)entries;

         PVR_WRITE(dword_buffer,
                   state->draw_state.draw_index,
                   draw_index->const_offset,
                   pds_info->data_size_in_dwords);

         entries += sizeof(*draw_index);
         break;
      }

      case PVR_PDS_CONST_MAP_ENTRY_TYPE_VERTEX_ATTRIBUTE_ADDRESS: {
         const struct pvr_const_map_entry_vertex_attribute_address
            *const attribute =
               (struct pvr_const_map_entry_vertex_attribute_address *)entries;
         const struct pvr_vertex_binding *const binding =
            &state->vertex_bindings[attribute->binding_index];
         /* In relation to the Vulkan spec. 22.4. Vertex Input Address
          * Calculation:
          *    Adding binding->offset corresponds to calculating the
          *    `bufferBindingAddress`. Adding attribute->offset corresponds to
          *    adding the `attribDesc.offset`. The `effectiveVertexOffset` is
          *    taken care by the PDS program itself with a DDMAD which will
          *    multiply the vertex/instance idx with the binding's stride and
          *    add that to the address provided here.
          */
         /* a null binding: the robustness buffer (zeros) */
         const pvr_dev_addr_t addr =
            binding->buffer ? PVR_DEV_ADDR_OFFSET(binding->buffer->dev_addr, binding->offset + attribute->offset)
                            : cmd_buffer->device->robustness_buffer->vma->dev_addr;

         PVR_WRITE(qword_buffer,
                   addr.addr,
                   attribute->const_offset,
                   pds_info->data_size_in_dwords);

         entries += sizeof(*attribute);
         break;
      }

      case PVR_PDS_CONST_MAP_ENTRY_TYPE_ROBUST_VERTEX_ATTRIBUTE_ADDRESS: {
         const struct pvr_const_map_entry_robust_vertex_attribute_address
            *const attribute =
               (struct pvr_const_map_entry_robust_vertex_attribute_address *)
                  entries;
         const struct pvr_vertex_binding *const binding =
            &state->vertex_bindings[attribute->binding_index];
         pvr_dev_addr_t addr;

         if (!binding->buffer || binding->size <
             (attribute->offset + attribute->attrib_size_in_bytes)) {
            /* Replace with load from robustness buffer when no attribute is in
             * range
             */
            addr = PVR_DEV_ADDR_OFFSET(
               cmd_buffer->device->robustness_buffer->vma->dev_addr,
               attribute->robustness_buffer_offset);
         } else {
            addr = PVR_DEV_ADDR_OFFSET(binding->buffer->dev_addr,
                                       binding->offset + attribute->offset);
         }

         PVR_WRITE(qword_buffer,
                   addr.addr,
                   attribute->const_offset,
                   pds_info->data_size_in_dwords);

         entries += sizeof(*attribute);
         break;
      }

      case PVR_PDS_CONST_MAP_ENTRY_TYPE_ROBUSTNESS_BUFFER_ADDRESS: {
         const struct pvr_const_map_entry_robust_vertex_attribute_address *const attribute =
            (struct pvr_const_map_entry_robust_vertex_attribute_address *)entries;
         const pvr_dev_addr_t addr = PVR_DEV_ADDR_OFFSET(cmd_buffer->device->robustness_buffer->vma->dev_addr,
                                                         attribute->robustness_buffer_offset);

         PVR_WRITE(qword_buffer, addr.addr, attribute->const_offset, pds_info->data_size_in_dwords);
         entries += sizeof(*attribute);
         break;
      }

      case PVR_PDS_CONST_MAP_ENTRY_TYPE_VERTEX_ATTR_DDMADT_OOB_BUFFER_SIZE: {
         const struct pvr_pds_const_map_entry_vertex_attr_ddmadt_oob_buffer_size
            *ddmadt_src3 =
               (struct pvr_pds_const_map_entry_vertex_attr_ddmadt_oob_buffer_size
                   *)entries;
         const struct pvr_vertex_binding *const binding =
            &state->vertex_bindings[ddmadt_src3->binding_index];

         const struct vk_dynamic_graphics_state *dynamic_state =
            &cmd_buffer->vk.dynamic_graphics_state;
         uint32_t stride =
            dynamic_state->vi_binding_strides[ddmadt_src3->binding_index];
         uint32_t valid_buffer_size =
            binding->buffer ? binding->buffer->vk.size - binding->offset - ddmadt_src3->offset : 0;
         uint32_t attrib_size = ddmadt_src3->attrib_size_in_bytes;
         uint32_t dma_size = ddmadt_src3->size_in_dwords * 4;
         uint64_t control_qword;
         uint32_t control_dword;

         assert(PVR_HAS_FEATURE(&cmd_buffer->device->pdevice->dev_info,
                                pds_ddmadt));

         /* The DMA should cover the whole attribute, but do not overread
          * more than the headroom when allocating memory for buffers.
          */
         assert(dma_size >= attrib_size);
         assert(dma_size <= attrib_size + PVR_BUFFER_MEMORY_PADDING_SIZE);

         /* DDMADT checks whether the whole DMA request (size indicated by
          * the sizes_in_dwords field) is out of the regions set by msize.
          * Set the buffer size to the last valid vertex DMA address plus
          * the size of one DMA request.
          *
          * This also ensures at least one valid inbound DDMAD is possible.
          * In case the original buffer isn't big enough for one DMA, the
          * DDMADT source_address should have been already redirected to the
          * robust buffer when setting up ROBUST_VERTEX_ATTRIBUTE_ADDRESS.
          *
          * See also the pseudocode in pvr_pds_generate_vertex_primary_program()
          * before the "LAST DDMAD" mark, which explains how DDMAD(T) works.
          */
         if (stride == 0) {
            /* All DMA requests happen on the same address */
            valid_buffer_size = 0;
         } else {
            uint32_t buffer_tail_size = valid_buffer_size % stride;
            valid_buffer_size -= buffer_tail_size;
            if (buffer_tail_size < attrib_size && valid_buffer_size != 0) {
               /* The buffer tail isn't big enough for a vertex attribute fetch
                * operation so the last valid DMA happens on the last whole
                * stride.
                */
               valid_buffer_size -= stride;
            }
         }
         valid_buffer_size += dma_size;

         pvr_csb_pack (&control_qword, PDSINST_DDMAD_FIELDS_SRC3, src3) {
            src3.test = true;
            src3.msize = valid_buffer_size;
         }
         control_dword = (uint32_t)(control_qword >> 32);

         PVR_WRITE(dword_buffer,
                   control_dword,
                   ddmadt_src3->const_offset,
                   pds_info->data_size_in_dwords);

         entries += sizeof(*ddmadt_src3);
         break;
      }
      case PVR_PDS_CONST_MAP_ENTRY_TYPE_VERTEX_ATTRIBUTE_MAX_INDEX: {
         const struct pvr_const_map_entry_vertex_attribute_max_index *attribute =
            (struct pvr_const_map_entry_vertex_attribute_max_index *)entries;
         const struct pvr_vertex_binding *const binding =
            &state->vertex_bindings[attribute->binding_index];
         const uint64_t bound_size = binding->buffer ? binding->buffer->vk.size - binding->offset : 0;
         const uint32_t attribute_end =
            attribute->offset + attribute->attrib_size_in_bytes;
         const struct vk_dynamic_graphics_state *dynamic_state =
            &cmd_buffer->vk.dynamic_graphics_state;
         const uint32_t stride =
            dynamic_state->vi_binding_strides[attribute->binding_index];
         uint32_t max_index;

         /* If the stride is 0 then all attributes use the same single
          * element from the binding so the index can only be up to 0.
          */
         if (bound_size < attribute_end) {
            max_index = 0;
         } else if (stride == 0) {
            /* every index reads the one attribute, in range: past no index (index 0 is the robustness buffer's when
             * it does not fit, ROBUST_VERTEX_ATTRIBUTE_ADDRESS) */
            max_index = UINT32_MAX;
         } else {
            max_index = (uint32_t)(bound_size / stride) - 1;

            /* There's one last attribute that can fit in. */
            if (bound_size % stride >= attribute_end)
               max_index++;
         }

         PVR_WRITE(dword_buffer,
                   max_index,
                   attribute->const_offset,
                   pds_info->data_size_in_dwords);

         entries += sizeof(*attribute);
         break;
      }

      case PVR_PDS_CONST_MAP_ENTRY_TYPE_VERTEX_ATTRIBUTE_STRIDE: {
         const struct pvr_const_map_entry_vertex_attribute_stride *attribute =
            (const struct pvr_const_map_entry_vertex_attribute_stride *)entries;
         const struct vk_dynamic_graphics_state *dynamic_state =
            &cmd_buffer->vk.dynamic_graphics_state;
         const uint32_t stride =
            dynamic_state->vi_binding_strides[attribute->binding_index];

         PVR_WRITE(dword_buffer,
                   stride,
                   attribute->const_offset,
                   pds_info->data_size_in_dwords);

         entries += sizeof(*attribute);
         break;
      }

      default:
         UNREACHABLE("Unsupported data section map");
         break;
      }
   }

   state->pds_vertex_attrib_offset =
      pvr_bo->dev_addr.addr -
      cmd_buffer->device->heaps.pds_heap->base_addr.addr;

   return VK_SUCCESS;
}

static VkResult pvr_cmd_upload_push_consts(struct pvr_cmd_buffer *cmd_buffer,
                                           enum pvr_stage_allocation stage);

static VkResult pvr_flush_push_descriptors(
   struct pvr_cmd_buffer *cmd_buffer,
   struct pvr_descriptor_state *desc_state)
{
   if (desc_state->push_set_dirty) {
      struct pvr_push_descriptor_set *push_set = desc_state->push_set;
      struct pvr_suballoc_bo *bo;

      VkResult result = pvr_arch_cmd_buffer_upload_general(
         cmd_buffer, push_set->data, push_set->layout->size, &bo);
      if (result != VK_SUCCESS)
         return result;

      /* instantiate the definite set */
      push_set->instantiate_set.layout = push_set->layout;
      push_set->instantiate_set.pool = NULL;
      push_set->instantiate_set.size = push_set->layout->size;
      push_set->instantiate_set.dev_addr = bo->dev_addr;
      push_set->instantiate_set.mapping = pvr_bo_suballoc_get_map_addr(bo);

      desc_state->push_set_dirty = false;
   }
   return VK_SUCCESS;
}

static VkResult pvr_setup_descriptor_mappings(
   struct pvr_cmd_buffer *const cmd_buffer,
   enum pvr_stage_allocation stage,
   const struct pvr_stage_allocation_descriptor_state *descriptor_state,
   const pvr_dev_addr_t *const num_worgroups_buff_addr,
   uint32_t *const descriptor_data_offset_out)
{
   const struct pvr_pds_info *const pds_info = &descriptor_state->pds_info;
   const struct pvr_device *device = cmd_buffer->device;
   const struct pvr_physical_device *pdevice = device->pdevice;
   const struct pvr_device_info *dev_info = &pdevice->dev_info;
   const struct pvr_descriptor_state *desc_state;
   const pco_data *data;
   struct pvr_suballoc_bo *pvr_bo;
   const uint8_t *entries;
   uint32_t *dword_buffer;
   uint64_t *qword_buffer;
   VkResult result;

   if (!pds_info->data_size_in_dwords)
      return VK_SUCCESS;

   result = pvr_arch_cmd_buffer_alloc_mem(
      cmd_buffer,
      device->heaps.pds_heap,
      PVR_DW_TO_BYTES(pds_info->data_size_in_dwords),
      &pvr_bo);
   if (result != VK_SUCCESS)
      return result;

   dword_buffer = (uint32_t *)pvr_bo_suballoc_get_map_addr(pvr_bo);
   qword_buffer = (uint64_t *)pvr_bo_suballoc_get_map_addr(pvr_bo);

   entries = (uint8_t *)pds_info->entries;

   switch (stage) {
   case PVR_STAGE_ALLOCATION_VERTEX_GEOMETRY:
      desc_state = &cmd_buffer->state.gfx_desc_state;
      data = &cmd_buffer->state.gfx_pipeline->vs_data;
      break;

   case PVR_STAGE_ALLOCATION_FRAGMENT:
      desc_state = &cmd_buffer->state.gfx_desc_state;
      data = pvr_gfx_fs_data(&cmd_buffer->state);
      break;

   case PVR_STAGE_ALLOCATION_COMPUTE:
      desc_state = &cmd_buffer->state.compute_desc_state;
      data = &cmd_buffer->state.compute_pipeline->cs_data;
      break;

   default:
      UNREACHABLE("Unsupported stage.");
      break;
   }

   for (uint32_t i = 0; i < pds_info->entry_count; i++) {
      const struct pvr_const_map_entry *const entry_header =
         (struct pvr_const_map_entry *)entries;

      switch (entry_header->type) {
      case PVR_PDS_CONST_MAP_ENTRY_TYPE_LITERAL32: {
         const struct pvr_const_map_entry_literal32 *const literal =
            (struct pvr_const_map_entry_literal32 *)entries;

         PVR_WRITE(dword_buffer,
                   literal->literal_value,
                   literal->const_offset,
                   pds_info->data_size_in_dwords);

         entries += sizeof(*literal);
         break;
      }

      case PVR_PDS_CONST_MAP_ENTRY_TYPE_DESCRIPTOR_SET: {
         const struct pvr_const_map_entry_descriptor_set *desc_set_entry =
            (struct pvr_const_map_entry_descriptor_set *)entries;
         const uint32_t desc_set = desc_set_entry->descriptor_set;
         const struct pvr_descriptor_set *descriptor_set;
         pvr_dev_addr_t desc_set_addr;

         assert(desc_set < PVR_MAX_DESCRIPTOR_SETS);

         descriptor_set = desc_state->sets[desc_set];
         assert(descriptor_set);

         desc_set_addr = descriptor_set->dev_addr;
         PVR_WRITE(qword_buffer,
                   desc_set_addr.addr,
                   desc_set_entry->const_offset,
                   pds_info->data_size_in_dwords);

         entries += sizeof(*desc_set_entry);
         break;
      }

      case PVR_PDS_CONST_MAP_ENTRY_TYPE_SPECIAL_BUFFER: {
         const struct pvr_const_map_entry_special_buffer *special_buff_entry =
            (struct pvr_const_map_entry_special_buffer *)entries;

         switch (special_buff_entry->buffer_type) {
         case PVR_BUFFER_TYPE_DYNAMIC: {
            unsigned desc_set = special_buff_entry->data;
            const struct pvr_descriptor_set *descriptor_set;
            struct pvr_suballoc_bo *dynamic_desc_bo;

            assert(desc_set < PVR_MAX_DESCRIPTOR_SETS);

            descriptor_set = desc_state->sets[desc_set];
            assert(descriptor_set);

            result = pvr_arch_cmd_buffer_upload_general(
               cmd_buffer,
               descriptor_set->dynamic_buffers,
               special_buff_entry->size_in_dwords * sizeof(uint32_t),
               &dynamic_desc_bo);

            if (result != VK_SUCCESS)
               return result;

            PVR_WRITE(qword_buffer,
                      dynamic_desc_bo->dev_addr.addr,
                      special_buff_entry->const_offset,
                      pds_info->data_size_in_dwords);
            break;
         }

         case PVR_BUFFER_TYPE_APPLE_SETADDR: {
            /* apple-g4p: a descriptor set kept in memory: its address, DMA'd from a small upload */
            const unsigned ds = special_buff_entry->data;
            const struct pvr_descriptor_set *set = ds < PVR_MAX_DESCRIPTOR_SETS ? desc_state->sets[ds] : NULL;
            const uint64_t none = cmd_buffer->device->heaps.general_heap->base_addr.addr;
            /* [0] the set, [1] (4 dwords) an upload of its dynamic descriptors, as PVR_BUFFER_TYPE_DYNAMIC DMAs them */
            uint64_t addrs[2] = { set ? set->dev_addr.addr : none, none };
            if (special_buff_entry->size_in_dwords >= 4 && set && set->layout->dynamic_buffer_count) {
               struct pvr_suballoc_bo *dyn_bo;
               result = pvr_arch_cmd_buffer_upload_general(
                  cmd_buffer, set->dynamic_buffers,
                  set->layout->dynamic_buffer_count * sizeof(struct pvr_buffer_descriptor), &dyn_bo);
               if (result != VK_SUCCESS)
                  return result;
               addrs[1] = dyn_bo->dev_addr.addr;
            }
            struct pvr_suballoc_bo *addr_bo;
            result = pvr_arch_cmd_buffer_upload_general(cmd_buffer, addrs, special_buff_entry->size_in_dwords * 4,
                                                        &addr_bo);
            if (result != VK_SUCCESS)
               return result;
            PVR_WRITE(qword_buffer, addr_bo->dev_addr.addr, special_buff_entry->const_offset,
                      pds_info->data_size_in_dwords);
            break;
         }

         case PVR_BUFFER_TYPE_APPLE_SMP: {
            /* apple-g4p (9.60): sampler words in the bound descriptor set */
            const unsigned ds = special_buff_entry->data & 0xff, dw = special_buff_entry->data >> 8;
            const struct pvr_descriptor_set *set = desc_state->sets[ds];
            const uint64_t addr = set ? set->dev_addr.addr + 4ull * dw
                                      : cmd_buffer->device->heaps.general_heap->base_addr.addr;
            PVR_WRITE(qword_buffer, addr, special_buff_entry->const_offset, pds_info->data_size_in_dwords);
            break;
         }

         case PVR_BUFFER_TYPE_APPLE_UBO: {
            /* apple-g4p (9.60): the bound uniform buffer's address (+ its dynamic offset); its contents are DMA'd */
            const unsigned ds = special_buff_entry->data & 0xff, el = (special_buff_entry->data >> 8) & 0xff,
                           bn = special_buff_entry->data >> 16;
            const struct pvr_descriptor_set *set = desc_state->sets[ds];
            uint64_t addr = 0;
            if (set && bn < set->layout->binding_count && el < MAX2(set->layout->bindings[bn].descriptor_count, 1)) {
               const struct pvr_descriptor_set_layout_binding *lb = &set->layout->bindings[bn];
               if (lb->dynamic_buffer_idx != ~0) {
                  const struct pvr_buffer_descriptor *bd = &set->dynamic_buffers[lb->dynamic_buffer_idx + el];
                  addr = bd->addr ? bd->addr + bd->offset : 0;
               } else if (lb->offset != ~0 && set->mapping) {
                  struct pvr_buffer_descriptor bd;
                  memcpy(&bd, (const uint8_t *)set->mapping + lb->offset + el * lb->stride, sizeof(bd));
                  addr = bd.addr;
               }
            }
            /* a null buffer: read zeros-or-whatever from the set itself, never address 0 */
            if (!addr)
               addr = set ? set->dev_addr.addr : cmd_buffer->device->heaps.general_heap->base_addr.addr;
            PVR_WRITE(qword_buffer, addr, special_buff_entry->const_offset, pds_info->data_size_in_dwords);
            break;
         }

         case PVR_BUFFER_TYPE_PUSH_CONSTS: {
            struct pvr_cmd_buffer_state *state = &cmd_buffer->state;

            /* Handle running with undefined push constants. */
            if (!state->push_consts[stage].dev_addr.addr) {
               state->push_consts[stage].dirty = true;
               assert(!state->push_consts[stage].bytes_updated);
               /* apple-g4p (2026-12-02): the block before the emulation's (PVR_APPLE_POLY_PC_OFFSET), as before */
               state->push_consts[stage].bytes_updated = PVR_APPLE_POLY_PC_OFFSET;

               result = pvr_cmd_upload_push_consts(cmd_buffer, stage);

               /* Reset. */
               state->push_consts[stage].bytes_updated = 0;

               if (result != VK_SUCCESS)
                  return result;
            }

            if (g4p_opt(XFBDBG))
               mesa_loge("g4p: stage %d descriptor program: push constants from %#" PRIx64, stage,
                         state->push_consts[stage].dev_addr.addr);
            /* apple-g4p: past the dwords the pipeline skips (pvr_arch_pipeline.c apple_pc_skip) */
            PVR_WRITE(qword_buffer,
                      (uint64_t)(state->push_consts[stage].dev_addr.addr + 4ull * special_buff_entry->data),
                      special_buff_entry->const_offset,
                      pds_info->data_size_in_dwords);
            break;
         }

         case PVR_BUFFER_TYPE_BLEND_CONSTS: {
            const struct vk_color_blend_state *cb =
               &cmd_buffer->vk.dynamic_graphics_state.cb;

            float packed_blend_consts[ARRAY_SIZE(cb->blend_constants)];
            unsigned packed_idx = 0;
            for (unsigned i = 0; i < ARRAY_SIZE(cb->blend_constants); ++i)
               if (data->fs.blend_consts_needed & BITFIELD_BIT(i))
                  packed_blend_consts[packed_idx++] = cb->blend_constants[i];

            struct pvr_suballoc_bo *blend_consts_bo;
            result = pvr_arch_cmd_buffer_upload_general(
               cmd_buffer,
               packed_blend_consts,
               sizeof(*packed_blend_consts) * data->fs.blend_consts.count,
               &blend_consts_bo);

            if (result != VK_SUCCESS)
               return result;

            PVR_WRITE(qword_buffer,
                      blend_consts_bo->dev_addr.addr,
                      special_buff_entry->const_offset,
                      pds_info->data_size_in_dwords);
            break;
         }

         case PVR_BUFFER_TYPE_POINT_SAMPLER: {
            uint64_t point_sampler_words[ROGUE_NUM_TEXSTATE_SAMPLER_WORDS];
            pvr_csb_pack (&point_sampler_words[0],
                          TEXSTATE_SAMPLER_WORD0,
                          sampler) {
               /*
                * apple-g4p: clamp to edge. Clamp to border reads the border-colour table, whose address (host
                * config +0x188) is never set: every txf through this sampler (uniform texel buffers in compute)
                * faulted at 0x180 and lost the job (Vulkan robustness.oob_access rba_texel_buffer_uniform_*); the
                * shader bounds texel buffer indices itself (pco_nir.c apple_bound_texel_buffer).
                */
               const enum ROGUE_TEXSTATE_ADDRMODE am =
                  cmd_buffer->device->ws->features.apple_usc
                     ? ROGUE_TEXSTATE_ADDRMODE_CLAMP_TO_EDGE
                     : ROGUE_TEXSTATE_ADDRMODE_CLAMP_TO_BORDER;
               sampler.addrmode_u = am;
               sampler.addrmode_v = am;
               sampler.addrmode_w = am;
               sampler.dadjust = ROGUE_TEXSTATE_DADJUST_ZERO_UINT;
               sampler.minfilter = ROGUE_TEXSTATE_FILTER_POINT;
               sampler.magfilter = ROGUE_TEXSTATE_FILTER_POINT;
               sampler.maxlod = ROGUE_TEXSTATE_CLAMP_MAX;
               sampler.anisoctl = ROGUE_TEXSTATE_ANISOCTL_DISABLED;
            }

            pvr_csb_pack (&point_sampler_words[1],
                          TEXSTATE_SAMPLER_WORD1,
                          sampler) {}

            struct pvr_suballoc_bo *point_sampler_bo;
            result =
               pvr_arch_cmd_buffer_upload_general(cmd_buffer,
                                                  point_sampler_words,
                                                  sizeof(point_sampler_words),
                                                  &point_sampler_bo);

            if (result != VK_SUCCESS)
               return result;

            PVR_WRITE(qword_buffer,
                      point_sampler_bo->dev_addr.addr,
                      special_buff_entry->const_offset,
                      pds_info->data_size_in_dwords);
            break;
         }

         case PVR_BUFFER_TYPE_IA_SAMPLER: {
            uint64_t ia_sampler_words[ROGUE_NUM_TEXSTATE_SAMPLER_WORDS];
            pvr_csb_pack (&ia_sampler_words[0],
                          TEXSTATE_SAMPLER_WORD0,
                          sampler) {
               sampler.addrmode_u = ROGUE_TEXSTATE_ADDRMODE_CLAMP_TO_EDGE;
               sampler.addrmode_v = ROGUE_TEXSTATE_ADDRMODE_CLAMP_TO_EDGE;
               sampler.addrmode_w = ROGUE_TEXSTATE_ADDRMODE_CLAMP_TO_EDGE;
               sampler.dadjust = ROGUE_TEXSTATE_DADJUST_ZERO_UINT;
               sampler.magfilter = ROGUE_TEXSTATE_FILTER_POINT;
               sampler.minfilter = ROGUE_TEXSTATE_FILTER_POINT;
               sampler.anisoctl = ROGUE_TEXSTATE_ANISOCTL_DISABLED;
               sampler.non_normalized_coords = true;
            }

            pvr_csb_pack (&ia_sampler_words[1],
                          TEXSTATE_SAMPLER_WORD1,
                          sampler) {}

            struct pvr_suballoc_bo *ia_sampler_bo;
            result =
               pvr_arch_cmd_buffer_upload_general(cmd_buffer,
                                                  ia_sampler_words,
                                                  sizeof(ia_sampler_words),
                                                  &ia_sampler_bo);

            if (result != VK_SUCCESS)
               return result;

            PVR_WRITE(qword_buffer,
                      ia_sampler_bo->dev_addr.addr,
                      special_buff_entry->const_offset,
                      pds_info->data_size_in_dwords);
            break;
         }

         case PVR_BUFFER_TYPE_FRONT_FACE_OP: {
            VkFrontFace front_face =
               cmd_buffer->vk.dynamic_graphics_state.rs.front_face;
            VkPrimitiveTopology primitive_topology =
               cmd_buffer->vk.dynamic_graphics_state.ia.primitive_topology;

            uint32_t ff_op;
            switch (primitive_topology) {
            case VK_PRIMITIVE_TOPOLOGY_POINT_LIST:
            case VK_PRIMITIVE_TOPOLOGY_LINE_LIST:
            case VK_PRIMITIVE_TOPOLOGY_LINE_STRIP:
               ff_op = PCO_FRONT_FACE_OP_TRUE;
               break;

            default:
               ff_op = front_face == VK_FRONT_FACE_COUNTER_CLOCKWISE
                          ? PCO_FRONT_FACE_OP_SWAP
                          : PCO_FRONT_FACE_OP_NOP;
               break;
            }

            struct pvr_suballoc_bo *ff_op_bo;
            result = pvr_arch_cmd_buffer_upload_general(cmd_buffer,
                                                        &ff_op,
                                                        sizeof(ff_op),
                                                        &ff_op_bo);

            if (result != VK_SUCCESS)
               return result;

            PVR_WRITE(qword_buffer,
                      ff_op_bo->dev_addr.addr,
                      special_buff_entry->const_offset,
                      pds_info->data_size_in_dwords);
            break;
         }

         case PVR_BUFFER_TYPE_FS_META: {
            uint32_t fs_meta = 0;

            if (cmd_buffer->vk.dynamic_graphics_state.ms.alpha_to_one_enable)
               fs_meta |= BITFIELD_BIT(PVR_FS_META_ALPHA_TO_ONE_OFFSET);

            fs_meta |= cmd_buffer->vk.dynamic_graphics_state.ms.sample_mask
                       << PVR_FS_META_SAMPLE_MASK_OFFSET;
            fs_meta |=
               cmd_buffer->vk.dynamic_graphics_state.cb.color_write_enables
               << PVR_FS_META_COLOR_WRITE_ENABLE_OFFSET;

            if (cmd_buffer->vk.dynamic_graphics_state.ms
                   .alpha_to_coverage_enable)
               fs_meta |= BITFIELD_BIT(PVR_FS_META_ALPHA_TO_COVERAGE_OFFSET);

            if (data->fs.uses.sample_shading &&
                cmd_buffer->vk.dynamic_graphics_state.ms.rasterization_samples >
                   VK_SAMPLE_COUNT_1_BIT) {
               fs_meta |= BITFIELD_BIT(PVR_FS_META_SAMPLE_SHADING);
            }

            struct pvr_suballoc_bo *fs_meta_bo;
            result = pvr_arch_cmd_buffer_upload_general(cmd_buffer,
                                                        &fs_meta,
                                                        sizeof(fs_meta),
                                                        &fs_meta_bo);

            if (result != VK_SUCCESS)
               return result;

            PVR_WRITE(qword_buffer,
                      fs_meta_bo->dev_addr.addr,
                      special_buff_entry->const_offset,
                      pds_info->data_size_in_dwords);
            break;
         }

         case PVR_BUFFER_TYPE_TILE_BUFFERS: {
            const pco_data *const fs_data = pvr_gfx_fs_data(&cmd_buffer->state);

            unsigned num_tile_buffers =
               fs_data->fs.tile_buffers.count / fs_data->fs.tile_buffers.stride;

            struct pvr_suballoc_bo *tile_buffer_bo;
            result = pvr_arch_cmd_buffer_alloc_mem(cmd_buffer,
                                                   device->heaps.general_heap,
                                                   num_tile_buffers *
                                                      sizeof(uint64_t),
                                                   &tile_buffer_bo);
            if (result != VK_SUCCESS)
               return result;

            uint32_t *const words = pvr_bo_suballoc_get_map_addr(tile_buffer_bo);
            for (unsigned u = 0; u < num_tile_buffers; ++u)
               pvr_tile_buffer_write_addr(cmd_buffer, &words[2 * u], u);

            PVR_WRITE(qword_buffer,
                      tile_buffer_bo->dev_addr.addr,
                      special_buff_entry->const_offset,
                      pds_info->data_size_in_dwords);
            break;
         }

         case PVR_BUFFER_TYPE_SPILL_INFO: {
            unsigned spill_block_size =
               data->common.spilled_temps * sizeof(uint32_t);
            spill_block_size = spill_block_size ? spill_block_size
                                                : sizeof(uint32_t);

            size_t total_spill_mem_size =
               spill_block_size * rogue_get_total_instance_count(dev_info);
            /*
             * apple-g4p (2026-12-01): a compute shader with homes in memory (pco_apple.c apple_map_homes) addresses
             * its words by workgroup index and local index: group bytes per workgroup of this dispatch
             * (pvr_cmd_dispatch sets the count and remaps the descriptors for each dispatch of such a pipeline)
             */
            if (stage == PVR_STAGE_ALLOCATION_COMPUTE && data->common.apple_spill_group_bytes) {
               /* G4P_SPILLGROUPS=n (experiment): the buffer sized for at least n workgroups */
               const uint64_t groups = MAX3(cmd_buffer->state.apple_cs_groups, 1,
                                            g4p_opt(SPILLGROUPS) ? (uint64_t)atoi(g4p_opt(SPILLGROUPS)) : 0);
               const uint64_t bytes = groups * data->common.apple_spill_group_bytes;
               if (bytes > PVR_APPLE_SPILL_MAX_BYTES) {
                  mesa_loge("apple-g4p: compute spill buffer of %" PRIu64 " groups x %u bytes is over the %u MiB cap",
                            groups, data->common.apple_spill_group_bytes, PVR_APPLE_SPILL_MAX_BYTES >> 20);
                  return vk_error(cmd_buffer, VK_ERROR_OUT_OF_DEVICE_MEMORY);
               }
               total_spill_mem_size = bytes;
               if (g4p_opt(WSIDBG))
                  mesa_loge("apple-g4p: compute spill buffer %" PRIu64 " groups x %u bytes (%u registers a thread)", groups,
                            data->common.apple_spill_group_bytes, data->common.temps);
            }
            struct pvr_cmd_buffer_state *const cb_state = &cmd_buffer->state;
            const bool poly_spill = stage == PVR_STAGE_ALLOCATION_COMPUTE && cb_state->apple_poly_dispatch;
            /*
             * apple-g4p (2026-12-31, fragment memory homes): a fragment program with homes in memory has a frame of
             * apple_spill_group_bytes per pixel (pco_apple.c), at base + y row + x frame: rows of the render's width
             * + 2 (a helper lane of a quad past an odd edge), height + 2 of them; word 2 is the row over 16 (the
             * prologue scales the pixel position's 16 x)
             */
            const bool fs_spill = stage == PVR_STAGE_ALLOCATION_FRAGMENT && data->common.apple_spill_group_bytes;
            if (fs_spill) {
               const struct pvr_render_state *rstate = cb_state->render_pass_info.rstate;
               const uint32_t w = rstate ? rstate->width : 4096, h = rstate ? rstate->height : 4096;
               const uint64_t row = (uint64_t)(w + 2) * data->common.apple_spill_group_bytes;
               total_spill_mem_size = row * (h + 2);
               spill_block_size = row / 16;
               if (total_spill_mem_size > PVR_APPLE_SPILL_MAX_BYTES) {
                  mesa_loge("apple-g4p: fragment spill buffer %ux%u x %u bytes is over the %u MiB cap", w, h,
                            data->common.apple_spill_group_bytes, PVR_APPLE_SPILL_MAX_BYTES >> 20);
                  return vk_error(cmd_buffer, VK_ERROR_OUT_OF_DEVICE_MEMORY);
               }
               if (g4p_opt(WSIDBG))
                  mesa_loge("apple-g4p: fragment spill buffer %ux%u x %u bytes", w, h,
                            data->common.apple_spill_group_bytes);
            }
            uint64_t spill_addr;
            if (poly_spill && cb_state->apple_poly_spill_B >= total_spill_mem_size) {
               spill_addr = cb_state->apple_poly_spill;
            } else if (fs_spill && cb_state->apple_fs_spill_B >= total_spill_mem_size) {
               spill_addr = cb_state->apple_fs_spill;
            } else {
               struct pvr_suballoc_bo *spill_buffer_bo;
               result = pvr_arch_cmd_buffer_upload_general(cmd_buffer,
                                                           NULL,
                                                           total_spill_mem_size,
                                                           &spill_buffer_bo);

               if (result != VK_SUCCESS)
                  return result;

               spill_addr = spill_buffer_bo->dev_addr.addr;
               if (poly_spill) {
                  cb_state->apple_poly_spill = spill_addr;
                  cb_state->apple_poly_spill_B = total_spill_mem_size;
               }
               if (fs_spill) {
                  cb_state->apple_fs_spill = spill_addr;
                  cb_state->apple_fs_spill_B = total_spill_mem_size;
               }
            }

            uint32_t spill_info[3] = {
               [0] = spill_addr & 0xffffffff,
               [1] = spill_addr >> 32,
               [2] = spill_block_size,
            };

            struct pvr_suballoc_bo *spill_info_bo;
            result = pvr_arch_cmd_buffer_upload_general(cmd_buffer,
                                                        spill_info,
                                                        sizeof(spill_info),
                                                        &spill_info_bo);

            if (result != VK_SUCCESS)
               return result;

            PVR_WRITE(qword_buffer,
                      spill_info_bo->dev_addr.addr,
                      special_buff_entry->const_offset,
                      pds_info->data_size_in_dwords);
            break;
         }

         case PVR_BUFFER_TYPE_SCRATCH_INFO: {
            assert(data->common.scratch);
            unsigned scratch_block_size = data->common.scratch;

            size_t total_scratch_mem_size =
               scratch_block_size * rogue_get_total_instance_count(dev_info);
            struct pvr_suballoc_bo *scratch_buffer_bo;
            result = pvr_arch_cmd_buffer_upload_general(cmd_buffer,
                                                        NULL,
                                                        total_scratch_mem_size,
                                                        &scratch_buffer_bo);

            if (result != VK_SUCCESS)
               return result;

            uint32_t scratch_info[3] = {
               [0] = scratch_buffer_bo->dev_addr.addr & 0xffffffff,
               [1] = scratch_buffer_bo->dev_addr.addr >> 32,
               [2] = scratch_block_size,
            };

            struct pvr_suballoc_bo *scratch_info_bo;
            result = pvr_arch_cmd_buffer_upload_general(cmd_buffer,
                                                        scratch_info,
                                                        sizeof(scratch_info),
                                                        &scratch_info_bo);

            if (result != VK_SUCCESS)
               return result;

            PVR_WRITE(qword_buffer,
                      scratch_info_bo->dev_addr.addr,
                      special_buff_entry->const_offset,
                      pds_info->data_size_in_dwords);
            break;
         }

         case PVR_BUFFER_TYPE_SAMPLE_LOCATIONS: {
            /* Standard sample locations. */
            uint32_t packed_sample_locations[] = {
               0x000044cc,
               0xeaa26e26,
               0x359db759,
               0x1ffb71d3,
            };

            struct pvr_suballoc_bo *sample_locations_bo;
            result = pvr_arch_cmd_buffer_upload_general(
               cmd_buffer,
               &packed_sample_locations,
               sizeof(packed_sample_locations),
               &sample_locations_bo);

            if (result != VK_SUCCESS)
               return result;

            PVR_WRITE(qword_buffer,
                      sample_locations_bo->dev_addr.addr,
                      special_buff_entry->const_offset,
                      pds_info->data_size_in_dwords);
            break;
         }

         case PVR_BUFFER_TYPE_GLOBAL_SHMEM: {
            assert(stage == PVR_STAGE_ALLOCATION_COMPUTE);
            assert(data->cs.global_shmem);

            unsigned usc_slots = PVR_GET_FEATURE_VALUE(dev_info, usc_slots, 0U);
            assert(usc_slots);

            unsigned num_clusters =
               PVR_GET_FEATURE_VALUE(dev_info, num_clusters, 0U);
            assert(num_clusters);

            /* If each workgroup doesn't fit in a slot, then we run one wg per
             * cluster, so allocate memory for each cluster.
             */
            unsigned global_shmem_size = data->cs.shmem.count * num_clusters;

            /* If each workgroup _does_ fit in a slot, then we can run one wg
             * per slot, so ensure the buffer has enough space for each slot
             * running simultaneously.
             */
            unsigned local_size = data->cs.workgroup_size[0] *
                                  data->cs.workgroup_size[1] *
                                  data->cs.workgroup_size[2];

            if (local_size <= ROGUE_MAX_INSTANCES_PER_TASK)
               global_shmem_size *= usc_slots;

            /* Allocate the shmem buffer. */
            struct pvr_suballoc_bo *global_shmem_bo;
            result = pvr_arch_cmd_buffer_upload_general(cmd_buffer,
                                                        NULL,
                                                        global_shmem_size,
                                                        &global_shmem_bo);

            if (result != VK_SUCCESS)
               return result;

            if (data->cs.zero_shmem) {
               void *shmem_buf = pvr_bo_suballoc_get_map_addr(global_shmem_bo);
               memset(shmem_buf, 0u, global_shmem_size);
            }

            /* Allocate a buffer to store the address of the shmem buffer. */
            struct pvr_suballoc_bo *global_shmem_addr_bo;
            result = pvr_arch_cmd_buffer_upload_general(
               cmd_buffer,
               &global_shmem_bo->dev_addr.addr,
               sizeof(global_shmem_bo->dev_addr.addr),
               &global_shmem_addr_bo);

            if (result != VK_SUCCESS)
               return result;

            PVR_WRITE(qword_buffer,
                      global_shmem_addr_bo->dev_addr.addr,
                      special_buff_entry->const_offset,
                      pds_info->data_size_in_dwords);
            break;
         }

         default:
            UNREACHABLE("Unsupported special buffer type.");
         }

         entries += sizeof(*special_buff_entry);
         break;
      }

      case PVR_PDS_CONST_MAP_ENTRY_TYPE_DOUTU_ADDRESS: {
         const struct pvr_const_map_entry_doutu_address *const doutu_addr =
            (struct pvr_const_map_entry_doutu_address *)entries;

         PVR_WRITE(qword_buffer,
                   doutu_addr->doutu_control,
                   doutu_addr->const_offset,
                   pds_info->data_size_in_dwords);

         entries += sizeof(*doutu_addr);
         break;
      }

      default:
         UNREACHABLE("Unsupported map entry type.");
      }
   }

   *descriptor_data_offset_out =
      pvr_bo->dev_addr.addr -
      device->heaps.pds_heap->base_addr.addr;

   return VK_SUCCESS;
}

static void pvr_compute_update_shared(struct pvr_cmd_buffer *cmd_buffer,
                                      struct pvr_sub_cmd_compute *const sub_cmd)
{
   const struct pvr_device *device = cmd_buffer->device;
   const struct pvr_physical_device *pdevice = device->pdevice;
   struct pvr_cmd_buffer_state *state = &cmd_buffer->state;
   struct pvr_csb *csb = &sub_cmd->control_stream;
   const struct pvr_compute_pipeline *pipeline = state->compute_pipeline;
   const uint32_t const_shared_regs = pipeline->cs_data.common.shareds;
   struct pvr_compute_kernel_info info;

   /* No shared regs, no need to use an allocation kernel. */
   if (!const_shared_regs)
      return;

   /* Accumulate the MAX number of shared registers across the kernels in this
    * dispatch. This is used by the FW for context switching, so must be large
    * enough to contain all the shared registers that might be in use for this
    * compute job. Coefficients don't need to be included as the context switch
    * will not happen within the execution of a single workgroup, thus nothing
    * needs to be preserved.
    */
   state->max_shared_regs = MAX2(state->max_shared_regs, const_shared_regs);

   info = (struct pvr_compute_kernel_info){
      .indirect_buffer_addr = PVR_DEV_ADDR_INVALID,
      .sd_type = ROGUE_CDMCTRL_SD_TYPE_NONE,

      .usc_target = ROGUE_CDMCTRL_USC_TARGET_ALL,
      .usc_common_shared = true,
      .usc_common_size =
         DIV_ROUND_UP(PVR_DW_TO_BYTES(const_shared_regs),
                      ROGUE_CDMCTRL_KERNEL0_USC_COMMON_SIZE_UNIT_SIZE),

      .global_size = { 1, 1, 1 },
      .local_size = { 1, 1, 1 },
   };

   /* Sometimes we don't have a secondary program if there were no constants to
    * write, but we still need to run a PDS program to accomplish the
    * allocation of the local/common store shared registers. Use the
    * pre-uploaded empty PDS program in this instance.
    */
   if (pipeline->descriptor_state.pds_info.code_size_in_dwords) {
      uint32_t pds_data_size_in_dwords =
         pipeline->descriptor_state.pds_info.data_size_in_dwords;

      info.pds_data_offset = state->pds_compute_descriptor_data_offset;
      info.pds_data_size =
         DIV_ROUND_UP(PVR_DW_TO_BYTES(pds_data_size_in_dwords),
                      ROGUE_CDMCTRL_KERNEL0_PDS_DATA_SIZE_UNIT_SIZE);

      /* Check that we have upload the code section. */
      assert(pipeline->descriptor_state.pds_code.code_size);
      info.pds_code_offset = pipeline->descriptor_state.pds_code.code_offset;
   } else {
      const struct pvr_pds_upload *program = &device->pds_compute_empty_program;

      info.pds_data_offset = program->data_offset;
      info.pds_data_size =
         DIV_ROUND_UP(PVR_DW_TO_BYTES(program->data_size),
                      ROGUE_CDMCTRL_KERNEL0_PDS_DATA_SIZE_UNIT_SIZE);
      info.pds_code_offset = program->code_offset;
   }

   /* We don't need to pad the workgroup size. */

   info.max_instances =
      pvr_compute_flat_slot_size(pdevice, const_shared_regs, false, 1U);

   pvr_compute_generate_control_stream(csb, sub_cmd, &info);
}

void pvr_arch_compute_update_shared_private(
   struct pvr_cmd_buffer *cmd_buffer,
   struct pvr_sub_cmd_compute *const sub_cmd,
   struct pvr_private_compute_pipeline *pipeline)
{
   const struct pvr_physical_device *pdevice = cmd_buffer->device->pdevice;
   struct pvr_cmd_buffer_state *state = &cmd_buffer->state;
   const uint32_t const_shared_regs = pipeline->const_shared_regs_count;
   struct pvr_csb *csb = &sub_cmd->control_stream;
   struct pvr_compute_kernel_info info;

   /* No shared regs, no need to use an allocation kernel. */
   if (!const_shared_regs)
      return;

   /* See comment in pvr_compute_update_shared() for details on this. */
   state->max_shared_regs = MAX2(state->max_shared_regs, const_shared_regs);

   info = (struct pvr_compute_kernel_info){
      .indirect_buffer_addr = PVR_DEV_ADDR_INVALID,
      .usc_common_size =
         DIV_ROUND_UP(PVR_DW_TO_BYTES(const_shared_regs),
                      ROGUE_CDMCTRL_KERNEL0_USC_COMMON_SIZE_UNIT_SIZE),
      .pds_data_size =
         DIV_ROUND_UP(PVR_DW_TO_BYTES(pipeline->pds_shared_update_data_size_dw),
                      ROGUE_CDMCTRL_KERNEL0_PDS_DATA_SIZE_UNIT_SIZE),
      .usc_target = ROGUE_CDMCTRL_USC_TARGET_ALL,
      .pds_data_offset = pipeline->pds_shared_update_data_offset,
      .pds_code_offset = pipeline->pds_shared_update_code_offset,
      .sd_type = ROGUE_CDMCTRL_SD_TYPE_NONE,
      .usc_common_shared = true,
      .global_size = { 1, 1, 1 },
      .local_size = { 1, 1, 1 },
   };

   /* We don't need to pad the workgroup size. */

   info.max_instances =
      pvr_compute_flat_slot_size(pdevice, const_shared_regs, false, 1U);

   pvr_compute_generate_control_stream(csb, sub_cmd, &info);
}

static uint32_t
pvr_compute_flat_pad_workgroup_size(const struct pvr_physical_device *pdevice,
                                    uint32_t workgroup_size,
                                    uint32_t coeff_regs_count)
{
   const struct pvr_device_runtime_info *dev_runtime_info =
      &pdevice->dev_runtime_info;
   const struct pvr_device_info *dev_info = &pdevice->dev_info;
   uint32_t max_avail_coeff_regs =
      dev_runtime_info->cdm_max_local_mem_size_regs;
   uint32_t coeff_regs_count_aligned =
      ALIGN_POT(coeff_regs_count,
                ROGUE_CDMCTRL_KERNEL0_USC_COMMON_SIZE_UNIT_SIZE >> 2U);

   /* If the work group size is > ROGUE_MAX_INSTANCES_PER_TASK. We now *always*
    * pad the work group size to the next multiple of
    * ROGUE_MAX_INSTANCES_PER_TASK.
    *
    * If we use more than 1/8th of the max coefficient registers then we round
    * work group size up to the next multiple of ROGUE_MAX_INSTANCES_PER_TASK
    */
   /* TODO: See if this can be optimized. */
   if (workgroup_size > ROGUE_MAX_INSTANCES_PER_TASK ||
       coeff_regs_count_aligned > (max_avail_coeff_regs / 8)) {
      assert(workgroup_size < rogue_get_compute_max_work_group_size(dev_info));

      return ALIGN_POT(workgroup_size, ROGUE_MAX_INSTANCES_PER_TASK);
   }

   return workgroup_size;
}

void pvr_arch_compute_update_kernel_private(
   struct pvr_cmd_buffer *cmd_buffer,
   struct pvr_sub_cmd_compute *const sub_cmd,
   struct pvr_private_compute_pipeline *pipeline,
   const uint32_t global_workgroup_size[static const PVR_WORKGROUP_DIMENSIONS])
{
   const struct pvr_physical_device *pdevice = cmd_buffer->device->pdevice;
   struct pvr_csb *csb = &sub_cmd->control_stream;

   struct pvr_compute_kernel_info info = {
      .indirect_buffer_addr = PVR_DEV_ADDR_INVALID,
      .usc_target = ROGUE_CDMCTRL_USC_TARGET_ANY,
      .pds_temp_size =
         DIV_ROUND_UP(pipeline->pds_temps_used << 2U,
                      ROGUE_CDMCTRL_KERNEL0_PDS_TEMP_SIZE_UNIT_SIZE),

      .pds_data_size =
         DIV_ROUND_UP(PVR_DW_TO_BYTES(pipeline->pds_data_size_dw),
                      ROGUE_CDMCTRL_KERNEL0_PDS_DATA_SIZE_UNIT_SIZE),
      .pds_data_offset = pipeline->pds_data_offset,
      .pds_code_offset = pipeline->pds_code_offset,

      .sd_type = ROGUE_CDMCTRL_SD_TYPE_NONE,

      .usc_unified_size =
         DIV_ROUND_UP(pipeline->unified_store_regs_count << 2U,
                      ROGUE_CDMCTRL_KERNEL0_USC_UNIFIED_SIZE_UNIT_SIZE),

      /* clang-format off */
      .global_size = {
         global_workgroup_size[0],
         global_workgroup_size[1],
         global_workgroup_size[2]
      },
      /* clang-format on */
   };

   uint32_t work_size = pipeline->workgroup_size.width *
                        pipeline->workgroup_size.height *
                        pipeline->workgroup_size.depth;
   uint32_t coeff_regs =
      pipeline->coeff_regs_count + pipeline->const_shared_regs_count;

   info.usc_common_size =
      DIV_ROUND_UP(PVR_DW_TO_BYTES(coeff_regs),
                   ROGUE_CDMCTRL_KERNEL0_USC_COMMON_SIZE_UNIT_SIZE);

   /* Use a whole slot per workgroup. */
   work_size = MAX2(work_size, ROGUE_MAX_INSTANCES_PER_TASK);

   if (pipeline->const_shared_regs_count > 0)
      info.sd_type = ROGUE_CDMCTRL_SD_TYPE_USC;

   work_size =
      pvr_compute_flat_pad_workgroup_size(pdevice, work_size, coeff_regs);

   info.local_size[0] = work_size;
   info.local_size[1] = 1U;
   info.local_size[2] = 1U;

   info.max_instances =
      pvr_compute_flat_slot_size(pdevice, coeff_regs, false, work_size);

   pvr_compute_generate_control_stream(csb, sub_cmd, &info);
}

/*
 * apple-g4p: the dispatch kernel of iOS (linux-on-iphone6 re/GPU-BRINGUP.md 8.53, 8.74): its kick program (the
 * coefficient task DOUTWs the workgroup ID into the coefficients, the instance task gets its local index in r0, the
 * USC program loads the ID itself), uploaded with its data per dispatch: code at +0, data {DOUTU src0, the two
 * DOUTW control words} at +32. The workgroup size is not padded (KERNEL8 max_instances = size mod 32), so the
 * shader needs no instance check (pco_preprocess_nir).
 */
static void pvr_compute_update_kernel_apple(
   struct pvr_cmd_buffer *cmd_buffer,
   struct pvr_sub_cmd_compute *const sub_cmd,
   const uint32_t global_workgroup_size[static const PVR_WORKGROUP_DIMENSIONS])
{
   struct pvr_cmd_buffer_state *state = &cmd_buffer->state;
   const struct pvr_compute_pipeline *pipeline = state->compute_pipeline;
   const pco_data *const cs_data = &pipeline->cs_data;
   struct pvr_suballoc_bo *shader_bo = pipeline->shader_state.shader_bo;
   const pvr_dev_addr_t shader_addr =
      PVR_DEV_ADDR_OFFSET(shader_bo->dev_addr, cs_data->common.entry_offset);
   /*
    * 2026-12-02 (cs-v5, probes for the barrier): G4P_CSTEMPSMIN=n allocates at least n temporaries per instance (a
    * residency test: the iOS barrier kernels use 8, ours 20+; if a workgroup's second task only starts once the first
    * has finished, the cross-task probe shows it, and more temporaries should make it more likely)
    */
   const unsigned temps = MAX2(cs_data->common.temps, 8);
   /*
    * 2026-12-21: a program with its temporaries in bank 1 (G4P_CSBANK1, pco apple_b1_regs) reads bank 3 only for its
    * inputs (the local index the kick DOUTWs into the unified store r0, the group ID load into r2..r4). Which kick
    * field sizes which bank: the DOUTU temporaries size bank 1, the unified store bank 3 (the DOUTW writes it), so
    * DOUTU covers the program's registers and the unified store is 8 (both sized for the program: 4 chains 70.9
    * GFLOPS vs 78.5, 8 chains 49 vs 86.5; DOUTU 8 and the unified store for the program hangs).
    */
   const bool b1split = cs_data->common.apple_b1_regs;
   const unsigned doutu_temps = temps;
   /* G4P_CSB3HOMES: bank 3 holds the program's homes from r8 too */
   const unsigned unified_regs = b1split ? MAX2(8u, cs_data->common.apple_b3_regs) : temps;
   struct pvr_pds_usc_task_control doutu;
   struct pvr_pds_upload upload;
   uint32_t prog[12] = { 0xc2c00003, 0xf0024001, 0xd3000000, 0xf0034001, 0xfc000002, 0xd3000000, 0, 0 };

   pvr_pds_setup_doutu(&doutu, shader_addr.addr, doutu_temps, 0, false);
   prog[8] = (uint32_t)doutu.src0;
   prog[9] = (uint32_t)(doutu.src0 >> 32);
   prog[10] = 0x90000000;
   prog[11] = 0x80000000;
   /*
    * 2026-12-02: Apple's workgroup barrier (pco_apple.c enc_tgbarrier) keeps its word in the common store, zeroed per
    * workgroup by the kick. Form 1 is iOS's barrier kick word for word (every captured kernel with a barrier or a
    * threadgroup atomic, gfx-20261130-105349: c2c00003 f0040101 d3000000 f0054001 fc000002 d3000000, data {DOUTU,
    * 0, 0, 0x90000002, 0x80000000}): the coefficient task DOUTWs the 64-bit zero const64[1] into common dwords 0..1
    * (BSIZE ALL64) instead of the workgroup ID. Form 2 (the shader reads the workgroup ID): the ID into dword 0 as
    * usual (not last), then the zero into dwords 2..3 (last): c2c00004 f0024001 f0060201 d3000000 f0034001 fc000002
    * d3000000, data {DOUTU, 0x10000000, 0x80000000, 0, 0, 0x90004002}.
    */
   uint32_t prog_bar[16] = { 0 };
   const uint32_t *kick = prog;
   unsigned kick_words = ARRAY_SIZE(prog), kick_data_size = 1;
   if (cs_data->cs.apple_tgbar_kick == 1) {
      const uint32_t code[6] = { 0xc2c00003, 0xf0040101, 0xd3000000, 0xf0054001, 0xfc000002, 0xd3000000 };
      memcpy(prog_bar, code, sizeof(code));
      prog_bar[8] = prog[8];
      prog_bar[9] = prog[9];
      prog_bar[10] = 0;
      prog_bar[11] = 0;
      prog_bar[12] = 0x90000002;
      prog_bar[13] = 0x80000000;
      kick = prog_bar;
      kick_words = 14;
      kick_data_size = 2;
   } else if (cs_data->cs.apple_tgbar_kick == 2) {
      const uint32_t code[7] = { 0xc2c00004, 0xf0024001, 0xf0060201, 0xd3000000, 0xf0034001, 0xfc000002, 0xd3000000 };
      memcpy(prog_bar, code, sizeof(code));
      prog_bar[8] = prog[8];
      prog_bar[9] = prog[9];
      prog_bar[10] = 0x10000000;
      prog_bar[11] = 0x80000000;
      prog_bar[12] = 0;
      prog_bar[13] = 0;
      prog_bar[14] = 0x90004002;
      kick = prog_bar;
      kick_words = 15;
      kick_data_size = 2;
   }

   /*
    * 2026-12-22: iOS's grid kick (every compute kick in B-compute-store1234; gid3's code heap +0x6188): DOUTW
    * temp[0].64 (the group's x, y) into common dwords 0..1 (0x10000002), temp[2] (z) into dword 2 (0x90004001, last),
    * then the DOUTU; the CDM walks the 3-D grid (KERNEL3..5) and the program loads all three (pco apple_wg3d)
    */
   const bool wg3d = cs_data->cs.apple_wg3d && !cs_data->cs.apple_tgbar_kick;
   if (wg3d) {
      const uint32_t code[7] = { 0xc2c00004, 0xf0024001, 0xf0034101, 0xd3000000, 0xf0044001, 0xfc000002, 0xd3000000 };
      memcpy(prog_bar, code, sizeof(code));
      prog_bar[8] = prog[8];
      prog_bar[9] = prog[9];
      prog_bar[10] = 0x10000002;
      prog_bar[11] = 0x90004001;
      prog_bar[12] = 0x80000000;
      kick = prog_bar;
      kick_words = 13;
      kick_data_size = 2;
   }

   VkResult result =
      pvr_cmd_buffer_upload_pds_data(cmd_buffer, kick, kick_words, 16, &upload);
   if (result != VK_SUCCESS) {
      vk_command_buffer_set_error(&cmd_buffer->vk, result);
      return;
   }

   const uint32_t work_size = cs_data->cs.workgroup_size[0] *
                              cs_data->cs.workgroup_size[1] *
                              cs_data->cs.workgroup_size[2];
   const uint32_t coeff_regs = cs_data->common.coeffs + cs_data->common.shareds;
   struct pvr_compute_kernel_info info = {
      .indirect_buffer_addr = PVR_DEV_ADDR_INVALID,
      .usc_target = ROGUE_CDMCTRL_USC_TARGET_ANY,
      .pds_temp_size = 1,
      .pds_data_size = kick_data_size,
      .pds_code_offset = upload.data_offset,
      .pds_data_offset = upload.data_offset + 32,
      /*
       * 2026-12-02: barrier kernels with iOS's sequential-dependency type, NONE (pipeline +0x6a4's low bits, 0 in
       * every captured kernel, with shareds or not): a USC sequential dependency is the prime suspect for the
       * barrier hang (if it serializes the tasks of a workgroup, a waiting task never lets the next start).
       */
      .sd_type = cs_data->common.shareds && !cs_data->cs.apple_tgbar_kick
                    ? ROGUE_CDMCTRL_SD_TYPE_USC
                    : ROGUE_CDMCTRL_SD_TYPE_NONE,
      .usc_unified_size = DIV_ROUND_UP(unified_regs << 2U, ROGUE_CDMCTRL_KERNEL0_USC_UNIFIED_SIZE_UNIT_SIZE),
      .usc_common_size =
         MAX2(1, DIV_ROUND_UP(PVR_DW_TO_BYTES(coeff_regs), ROGUE_CDMCTRL_KERNEL0_USC_COMMON_SIZE_UNIT_SIZE)),
      /*
       * the grid kick: X, Y, Z; else linear (9.69: one DOUTW of x; the program rebuilds y / z from the group count,
       * pco_nir.c apple_build_wg_ids)
       */
      .global_size = { wg3d ? global_workgroup_size[0]
                            : global_workgroup_size[0] * global_workgroup_size[1] * global_workgroup_size[2],
                       wg3d ? global_workgroup_size[1] : 1, wg3d ? global_workgroup_size[2] : 1 },
      /*
       * up to one task: the exact size; more: whole tasks, padded (a partial last task hangs the CDM, 9.30), the
       * shader's frame masks the extra instances (pco_encode_ir_apple)
       */
      .local_size = { work_size <= ROGUE_MAX_INSTANCES_PER_TASK ? work_size
                                                                : ALIGN_POT(work_size, ROGUE_MAX_INSTANCES_PER_TASK),
                      1, 1 },
      /*
       * iOS's barrier kernels: 8 (the pipeline's +1692 word 0x40000000); ours: size mod 32, 0 = 32. Groups of 32 with
       * 1..16 hung (8.56).
       */
      .max_instances = MIN2(work_size, ROGUE_MAX_INSTANCES_PER_TASK),
   };

   pvr_compute_generate_control_stream(&sub_cmd->control_stream, sub_cmd, &info);
}

/*
 * apple-g4p buffer copies and fills (pvr_cmd_copy_buffer_region): hand-encoded Apple USC programs from the encodings
 * of linux-on-iphone6 tools/libg4p/g4pasm.c (8.52 moves / store, 8.55 add, 8.74 workgroup ID, 8.75 load), run as
 * compute jobs with iOS's loader (8.51) and kick (8.53). Shared registers: 0/1 source, 2/3 destination, 4 the first
 * word of the dispatch, 5 the fill value. One word per instance, workgroups of 32 (and one exact remainder group).
 */
/* program words: rect ops bake both pitches in as add chains (~20 instructions each), 9.62 */
#define APPLE_PROG_WORDS 1024

struct apple_prog {
   uint16_t w[APPLE_PROG_WORDS];
   unsigned n;
   bool overflow;
};

#define APPLE_EMIT(p, ...)                                              \
   do {                                                                 \
      const uint16_t _w[] = { __VA_ARGS__ };                            \
      for (unsigned _i = 0; _i < ARRAY_SIZE(_w); _i++) {                \
         if ((p)->n < APPLE_PROG_WORDS)                                 \
            (p)->w[(p)->n++] = _w[_i];                                  \
         else                                                           \
            (p)->overflow = true;                                       \
      }                                                                 \
   } while (0)

static void apple_alu_add(struct apple_prog *p, unsigned rd, unsigned ra, unsigned rb, bool last_a, bool last_b)
{
   const uint16_t a = (last_a ? 0x80 : 0) | ra << 2, b = (last_b ? 0x81 : 0x01) | rb << 2;
   APPLE_EMIT(p, 0x3199, 0x0300 | 2 * rd, a | b << 8, 0x00a1);
}

static void apple_mov_shared(struct apple_prog *p, unsigned rd, unsigned dw)
{
   APPLE_EMIT(p, 0x0198, 0x0300 | 2 * rd, 0x0181 | dw << 2, 0x4100, 0x0154, 0x0038);
}

static unsigned apple_buffer_prog(bool fill, uint16_t *out)
{
   struct apple_prog p = { .n = 0 };

   APPLE_EMIT(&p, 0x1199, 0x0300 | 12, 0x01 | 0x81 << 8, 0x0120, 0x01a1, 0x0070); /* r6 = r0 + 0: local index */
   APPLE_EMIT(&p, 0x1516, 0x0004, 0x004d);                                       /* r2 = workgroup ID */
   for (unsigned i = 0; i < 5; i++)
      apple_alu_add(&p, 2, 2, 2, true, true);                                    /* r2 *= 32 */
   apple_alu_add(&p, 2, 2, 6, true, true);                                       /* + local index */
   apple_mov_shared(&p, 7, 4);
   apple_alu_add(&p, 2, 2, 7, true, true);                                       /* + the first word */
   apple_alu_add(&p, 5, 2, 2, !fill, !fill);
   apple_alu_add(&p, 5, 5, 5, true, true);                                       /* r5 = 4 * word */
   if (!fill) {
      apple_mov_shared(&p, 0, 0);
      apple_alu_add(&p, 0, 0, 5, true, false);
      apple_mov_shared(&p, 1, 1);
      APPLE_EMIT(&p, 0x2510, 0x0504, 0x0100, 0x0020, 0x004d);                   /* r2 = [r0:r1], wait */
   } else {
      apple_mov_shared(&p, 2, 5);
   }
   apple_mov_shared(&p, 0, 2);
   apple_alu_add(&p, 0, 0, 5, true, true);
   apple_mov_shared(&p, 1, 3);
   APPLE_EMIT(&p, 0x2510, 0x0504, 0x8100, 0x4020);                              /* [r0:r1] = r2 */
   const unsigned at = 2 * p.n, end = (at + 6 + 63) & ~63U;
   APPLE_EMIT(&p, 0x0100, 0x0100 | (end - at), 0x0000);
   while (2 * p.n < end)
      APPLE_EMIT(&p, 0xc000);
   APPLE_EMIT(&p, 0x8000);
   while ((2 * p.n) % 64)
      APPLE_EMIT(&p, 0x0000);
   memcpy(out, p.w, 2 * p.n);
   return 2 * p.n;
}

static VkResult apple_buffer_dispatch(struct pvr_cmd_buffer *cmd_buffer,
                                      struct pvr_sub_cmd_compute *sub_cmd,
                                      pvr_dev_addr_t usc,
                                      pvr_dev_addr_t src,
                                      pvr_dev_addr_t dst,
                                      uint32_t first,
                                      uint32_t fill,
                                      uint32_t groups,
                                      uint32_t size,
                                      unsigned temps)
{
   struct pvr_pds_usc_task_control doutu;
   struct pvr_pds_upload ld, kick;
   VkResult result;

   /* loader: code +0, data +0x20, entry +0x40 (2 x DOUTD: 2 words -> shared 0, 4 words -> shared 2) */
   uint32_t l[22] = { 0xf0040000, 0xf4060100, 0xd3000000 };
   result = pvr_cmd_buffer_upload_pds_data(cmd_buffer, l, ARRAY_SIZE(l), 16, &ld);
   if (result != VK_SUCCESS)
      return result;
   const uint64_t e = ld.pvr_bo->dev_addr.addr;
   uint32_t *m = pvr_bo_suballoc_get_map_addr(ld.pvr_bo);
   const uint32_t ent[6] = { src.addr, src.addr >> 32, dst.addr, dst.addr >> 32, first, fill };
   memcpy(&m[16], ent, sizeof(ent));
   const uint32_t data[7] = { e + 0x40, (e + 0x40) >> 32, e + 0x48, (e + 0x48) >> 32,
                              0x10000002, 0x90004004, 0x90004004 };
   memcpy(&m[8], data, sizeof(data));

   struct pvr_compute_kernel_info info = {
      .indirect_buffer_addr = PVR_DEV_ADDR_INVALID,
      .usc_target = ROGUE_CDMCTRL_USC_TARGET_ANY,
      .usc_common_shared = true,
      .usc_common_size = 1,
      .pds_data_size = 2,
      .pds_code_offset = ld.data_offset,
      .pds_data_offset = ld.data_offset + 0x20,
      .sd_type = ROGUE_CDMCTRL_SD_TYPE_NONE,
      .global_size = { 1, 1, 1 },
      .local_size = { 1, 1, 1 },
      .max_instances = 8,
   };
   pvr_compute_generate_control_stream(&sub_cmd->control_stream, sub_cmd, &info);

   /* kick (as pvr_compute_update_kernel_apple) */
   uint32_t k[12] = { 0xc2c00003, 0xf0024001, 0xd3000000, 0xf0034001, 0xfc000002, 0xd3000000, 0, 0 };
   pvr_pds_setup_doutu(&doutu, usc.addr, temps, 0, false);
   k[8] = (uint32_t)doutu.src0;
   k[9] = (uint32_t)(doutu.src0 >> 32);
   k[10] = 0x90000000;
   k[11] = 0x80000000;
   result = pvr_cmd_buffer_upload_pds_data(cmd_buffer, k, ARRAY_SIZE(k), 16, &kick);
   if (result != VK_SUCCESS)
      return result;
   info = (struct pvr_compute_kernel_info){
      .indirect_buffer_addr = PVR_DEV_ADDR_INVALID,
      .usc_target = ROGUE_CDMCTRL_USC_TARGET_ANY,
      .pds_temp_size = 1,
      .pds_data_size = 1,
      .pds_code_offset = kick.data_offset,
      .pds_data_offset = kick.data_offset + 32,
      .sd_type = ROGUE_CDMCTRL_SD_TYPE_NONE,
      .usc_unified_size = DIV_ROUND_UP(temps << 2U, ROGUE_CDMCTRL_KERNEL0_USC_UNIFIED_SIZE_UNIT_SIZE),
      .usc_common_size = 1,
      .global_size = { groups, 1, 1 },
      .local_size = { size, 1, 1 },
      .max_instances = MIN2(size, ROGUE_MAX_INSTANCES_PER_TASK),
   };
   pvr_compute_generate_control_stream(&sub_cmd->control_stream, sub_cmd, &info);
   return VK_SUCCESS;
}

VkResult pvr_arch_apple_buffer_op(struct pvr_cmd_buffer *cmd_buffer,
                                  pvr_dev_addr_t src_addr,
                                  pvr_dev_addr_t dst_addr,
                                  uint64_t size,
                                  uint32_t fill_data)
{
   const bool fill = src_addr.addr == PVR_DEV_ADDR_INVALID.addr;
   const uint64_t words = size / 4;
   uint16_t code[128];
   struct pvr_suballoc_bo *usc;
   VkResult result;

   if (!words)
      return VK_SUCCESS;
   if (words > UINT32_MAX)
      return vk_command_buffer_set_error(&cmd_buffer->vk, VK_ERROR_OUT_OF_DEVICE_MEMORY);

   const unsigned len = apple_buffer_prog(fill, code);
   result = pvr_cmd_buffer_upload_usc(cmd_buffer, code, len, 64, &usc);
   if (result != VK_SUCCESS)
      return vk_command_buffer_set_error(&cmd_buffer->vk, result);

   result = pvr_arch_cmd_buffer_start_sub_cmd(cmd_buffer, PVR_SUB_CMD_TYPE_QUERY);
   if (result != VK_SUCCESS)
      return result;
   struct pvr_sub_cmd_compute *sub_cmd = &cmd_buffer->state.current_sub_cmd->compute;
   cmd_buffer->state.max_shared_regs = MAX2(cmd_buffer->state.max_shared_regs, 6);

   const uint32_t full = words / 32, rest = words % 32;
   if (full)
      result = apple_buffer_dispatch(cmd_buffer, sub_cmd, usc->dev_addr, src_addr, dst_addr, 0, fill_data, full, 32, 8);
   if (result == VK_SUCCESS && rest)
      result = apple_buffer_dispatch(cmd_buffer, sub_cmd, usc->dev_addr, src_addr, dst_addr, full * 32, fill_data, 1,
                                     rest, 8);
   if (result != VK_SUCCESS)
      return vk_command_buffer_set_error(&cmd_buffer->vk, result);

   return pvr_arch_cmd_buffer_end_sub_cmd(cmd_buffer);
}

static void apple_alu(struct apple_prog *p, uint16_t op, unsigned rd, unsigned ra, unsigned rb)
{
   APPLE_EMIT(p, 0x3199, 0x0300 | 2 * rd, ra << 2 | (0x01 | rb << 2) << 8, op);
}

static void apple_mov_imm(struct apple_prog *p, unsigned rd, uint32_t imm)
{
   const uint16_t w0 = 0x0198 | ((imm >> 9) & 1) << 13, w2 = 0x0101 | (imm & 0x3f) << 1;
   uint16_t w3 = 0x0120 | ((imm >> 6) & 7) << 1 | ((imm >> 10) & 1) << 4 | ((imm >> 14) & 3) << 6 |
                 ((imm >> 11) & 7) << 12;
   if (imm >= 0x10000) {
      w3 |= 1 | ((imm >> 24) & 1) << 15;
      APPLE_EMIT(p, w0, 0x0300 | 2 * rd, w2, w3, 0x0100 | ((imm >> 16) & 0xff) | ((imm >> 25) & 0x7f) << 9, 0x0154,
                 0x0038);
   } else {
      APPLE_EMIT(p, w0, 0x0300 | 2 * rd, w2, w3, 0x0154, 0x0038);
   }
}

/* rd = rs * m (an add chain; @tmp is clobbered) */
static void apple_mul_const(struct apple_prog *p, unsigned rd, unsigned rs, uint32_t m, unsigned tmp)
{
   bool have = false;

   if (!m) {
      apple_mov_imm(p, rd, 0);
      return;
   }
   apple_alu(p, 0x00ce, tmp, rs, rs);
   for (unsigned bit = 0; bit < 32 && (m >> bit); bit++) {
      if ((m >> bit) & 1) {
         apple_alu(p, have ? 0x00a1 : 0x00ce, rd, have ? rd : tmp, tmp);
         have = true;
      }
      if (m >> (bit + 1))
         apple_alu(p, 0x00a1, tmp, tmp, tmp);
   }
}

/*
 * A rectangle of @rows rows x @cols words, starting @c0 words into each row: workgroup = row (r2 = workgroup ID),
 * instance = column; a workgroup of more than 32 instances that is not whole tasks is padded and masked by iOS's
 * frame (9.30). Source / destination bases in shared 0/1, 2/3; the pitches are baked in.
 */
static unsigned apple_rect_prog(uint32_t src_pitch, uint32_t dst_pitch, uint32_t cols, uint32_t c0, bool fill,
                                uint16_t *out)
{
   struct apple_prog p = { .n = 0 };
   const bool padded = cols > 32 && cols % 32;

   if (padded)
      APPLE_EMIT(&p, 0x1181, 0x0101 | (cols & 0x3f) << 1, 0x0120 | ((cols >> 6) & 7) << 1 | ((cols >> 10) & 1) << 4,
                 0xacb7, 0x01c8, 0x0300 | 2 * 15, 0x0101, 0x0120, 0x46d1);
   apple_alu(&p, 0x00ce, 6, 0, 0);                  /* r6 = local index (column) */
   APPLE_EMIT(&p, 0x1516, 0x0004, 0x004d);           /* r2 = workgroup ID (row) */
   apple_alu(&p, 0x00ce, 7, 2, 2);
   apple_alu(&p, 0x00a1, 8, 6, 6);
   apple_alu(&p, 0x00a1, 8, 8, 8);                   /* r8 = 4 * column */
   if (c0) {
      apple_mov_imm(&p, 9, 4 * c0);
      apple_alu(&p, 0x00a1, 8, 8, 9);
   }
   apple_mul_const(&p, 12, 7, dst_pitch, 11);        /* r12 = row * destination pitch */
   if (fill) {
      apple_mov_shared(&p, 2, 5);                    /* r2 = the fill value */
   } else {
      apple_mul_const(&p, 10, 7, src_pitch, 11);     /* r10 = row * source pitch */
      apple_mov_shared(&p, 0, 0);
      apple_alu(&p, 0x00a1, 0, 0, 10);
      apple_alu(&p, 0x00a1, 0, 0, 8);
      apple_mov_shared(&p, 1, 1);
      APPLE_EMIT(&p, 0x2510, 0x0504, 0x0100, 0x0020, 0x004d); /* r2 = [r0:r1], wait */
   }
   apple_mov_shared(&p, 0, 2);
   apple_alu(&p, 0x00a1, 0, 0, 12);
   apple_alu(&p, 0x00a1, 0, 0, 8);
   apple_mov_shared(&p, 1, 3);
   APPLE_EMIT(&p, 0x2510, 0x0504, 0x8100, 0x4020);   /* [r0:r1] = r2 */
   if (padded)
      APPLE_EMIT(&p, 0x21c8, 0x0300 | 2 * 15, 0x0180 | 4 * 15, 0x46d2);
   const unsigned at = 2 * p.n, end = (at + 6 + 63) & ~63U;
   APPLE_EMIT(&p, 0x0100, 0x0100 | (end - at), 0x0000);
   while (2 * p.n < end)
      APPLE_EMIT(&p, 0xc000);
   APPLE_EMIT(&p, 0x8000);
   while ((2 * p.n) % 64)
      APPLE_EMIT(&p, 0x0000);
   if (p.overflow) {
      mesa_loge("apple: rect op program longer than %u words", APPLE_PROG_WORDS);
      return 0;
   }
   memcpy(out, p.w, 2 * p.n);
   return 2 * p.n;
}

VkResult pvr_arch_apple_rect_op(struct pvr_cmd_buffer *cmd_buffer,
                                pvr_dev_addr_t src_addr,
                                uint32_t src_pitch,
                                pvr_dev_addr_t dst_addr,
                                uint32_t dst_pitch,
                                uint32_t row_bytes,
                                uint32_t rows,
                                uint32_t fill_data)
{
   VkResult result = VK_SUCCESS;
   const bool fill = src_addr.addr == PVR_DEV_ADDR_INVALID.addr;

   if (!rows || !row_bytes)
      return VK_SUCCESS;
   if (((fill || src_pitch == row_bytes) && dst_pitch == row_bytes) || rows == 1)
      return pvr_arch_apple_buffer_op(cmd_buffer, src_addr, dst_addr, (uint64_t)row_bytes * rows, fill_data);

   result = pvr_arch_cmd_buffer_start_sub_cmd(cmd_buffer, PVR_SUB_CMD_TYPE_QUERY);
   if (result != VK_SUCCESS)
      return result;
   struct pvr_sub_cmd_compute *sub_cmd = &cmd_buffer->state.current_sub_cmd->compute;
   cmd_buffer->state.max_shared_regs = MAX2(cmd_buffer->state.max_shared_regs, 6);

   /* bands of up to 512 words (the workgroup limit) */
   const uint32_t words = row_bytes / 4;
   for (uint32_t c0 = 0; c0 < words && result == VK_SUCCESS; c0 += 512) {
      const uint32_t cols = MIN2(512, words - c0);
      uint16_t code[APPLE_PROG_WORDS];
      struct pvr_suballoc_bo *usc;
      const unsigned len = apple_rect_prog(src_pitch, dst_pitch, cols, c0, fill, code);
      result = len ? pvr_cmd_buffer_upload_usc(cmd_buffer, code, len, 64, &usc) : VK_ERROR_UNKNOWN;
      if (result == VK_SUCCESS)
         result = apple_buffer_dispatch(cmd_buffer, sub_cmd, usc->dev_addr, src_addr, dst_addr, 0, fill_data, rows,
                                        cols > 32 ? ALIGN_POT(cols, 32) : cols, 16);
   }
   if (result != VK_SUCCESS)
      return vk_command_buffer_set_error(&cmd_buffer->vk, result);
   return pvr_arch_cmd_buffer_end_sub_cmd(cmd_buffer);
}

static void pvr_compute_update_kernel(
   struct pvr_cmd_buffer *cmd_buffer,
   struct pvr_sub_cmd_compute *const sub_cmd,
   pvr_dev_addr_t indirect_addr,
   const uint32_t global_base_group[static const PVR_WORKGROUP_DIMENSIONS],
   const uint32_t global_workgroup_size[static const PVR_WORKGROUP_DIMENSIONS])
{
   const struct pvr_device *device = cmd_buffer->device;
   const struct pvr_physical_device *pdevice = device->pdevice;
   struct pvr_cmd_buffer_state *state = &cmd_buffer->state;
   const struct pvr_device_runtime_info *dev_runtime_info =
      &pdevice->dev_runtime_info;
   struct pvr_csb *csb = &sub_cmd->control_stream;
   const struct pvr_compute_pipeline *pipeline = state->compute_pipeline;
   const pco_data *const cs_data = &pipeline->cs_data;
   const unsigned max_coeffs = dev_runtime_info->cdm_max_local_mem_size_regs;

   pdsc_program *compute_shader = device->pdsc_precomp_programs.compute_shader;
   const struct pvr_pds_upload *compute_shader_code =
      &device->pdsc_precomp_programs.compute_shader_code;

   if (device->ws->features.apple_usc) {
      pvr_compute_update_kernel_apple(cmd_buffer, sub_cmd, global_workgroup_size);
      return;
   }

   /* Upload and patch PDS data segment. */
   struct pvr_pds_upload pds_data_upload;
   VkResult result =
      pvr_cmd_buffer_upload_pds_data(cmd_buffer,
                                     pdsc_program_data(compute_shader),
                                     pdsc_program_data_size(compute_shader) /
                                        sizeof(uint32_t),
                                     16,
                                     &pds_data_upload);
   if (result != VK_SUCCESS) {
      vk_command_buffer_set_error(&cmd_buffer->vk, result);
      return;
   }

   uint32_t *pds_data = pvr_bo_suballoc_get_map_addr(pds_data_upload.pvr_bo);
   struct pvr_suballoc_bo *shader_bo = pipeline->shader_state.shader_bo;
   const pco_range *sys_vals = cs_data->common.sys_vals;

   pvr_dev_addr_t shader_addr =
      PVR_DEV_ADDR_OFFSET(shader_bo->dev_addr, cs_data->common.entry_offset);

   unsigned coeff_update_temps = 0u;
   pvr_dev_addr_t coeff_update_addr = { 0 };
   if (cs_data->common.uses.preamble) {
      coeff_update_temps = cs_data->common.preamble_temps;

      coeff_update_addr =
         PVR_DEV_ADDR_OFFSET(shader_bo->dev_addr,
                             cs_data->common.preamble_offset);
   }

   struct pdsc_compute_arguments args = {
      .global_base_group[0] = global_base_group[0],
      .global_base_group[1] = global_base_group[1],
      .global_base_group[2] = global_base_group[2],
      .zero_addr = device->null_state.zero_bo->vma->dev_addr.addr,
      .zero_start = cs_data->cs.shmem.start,
      .zero_count = (cs_data->cs.zero_shmem && !cs_data->cs.global_shmem)
                       ? cs_data->cs.shmem.count
                       : 0,
      .num_wgs_start = sys_vals[SYSTEM_VALUE_NUM_WORKGROUPS].start,
      .num_wgs_count = sys_vals[SYSTEM_VALUE_NUM_WORKGROUPS].count,
      .wgid_start = sys_vals[SYSTEM_VALUE_WORKGROUP_ID].start,
      .wgid_count = sys_vals[SYSTEM_VALUE_WORKGROUP_ID].count,
      .cs_lid_start = sys_vals[SYSTEM_VALUE_LOCAL_INVOCATION_INDEX].start,
      .cs_lid_count = sys_vals[SYSTEM_VALUE_LOCAL_INVOCATION_INDEX].count,
      .cond_render_addr = state->cond_render_buffer_addr,
      .cond_render_invert = state->cond_render_invert,
      .shader_temps = cs_data->common.temps,
      .shader_addr = shader_addr.addr,
      .coeff_update_shader_temps = coeff_update_temps,
      .coeff_update_shader_addr = coeff_update_addr.addr,
   };

   if (indirect_addr.addr) {
      args.num_wgs_addr = indirect_addr.addr;
   } else {
      /* TODO: only upload if requested. */
      struct pvr_suballoc_bo *num_wgs_bo;

      result =
         pvr_arch_cmd_buffer_upload_general(cmd_buffer,
                                            global_workgroup_size,
                                            sizeof(*global_workgroup_size) *
                                               PVR_WORKGROUP_DIMENSIONS,
                                            &num_wgs_bo);

      if (result != VK_SUCCESS) {
         vk_command_buffer_set_error(&cmd_buffer->vk, result);
         return;
      }

      args.num_wgs_addr = num_wgs_bo->dev_addr.addr;
   }

   pdsc_patch_compute_shader(compute_shader, &args, pds_data);

   struct pvr_compute_kernel_info info = {
      .indirect_buffer_addr = indirect_addr,
      .usc_target = ROGUE_CDMCTRL_USC_TARGET_ANY,
      .pds_temp_size =
         DIV_ROUND_UP(pdsc_program_temps_used(compute_shader) << 2U,
                      ROGUE_CDMCTRL_KERNEL0_PDS_TEMP_SIZE_UNIT_SIZE),

      .pds_data_size =
         DIV_ROUND_UP(pdsc_program_data_size(compute_shader),
                      ROGUE_CDMCTRL_KERNEL0_PDS_DATA_SIZE_UNIT_SIZE),
      .pds_data_offset = pds_data_upload.data_offset,
      .pds_code_offset = compute_shader_code->code_offset,

      .sd_type = ROGUE_CDMCTRL_SD_TYPE_NONE,

      .usc_unified_size =
         DIV_ROUND_UP(cs_data->common.vtxins << 2U,
                      ROGUE_CDMCTRL_KERNEL0_USC_UNIFIED_SIZE_UNIT_SIZE),

      /* clang-format off */
      .global_size = {
         global_workgroup_size[0],
         global_workgroup_size[1],
         global_workgroup_size[2]
      },
      /* clang-format on */
   };

   uint32_t work_size = cs_data->cs.workgroup_size[0] *
                        cs_data->cs.workgroup_size[1] *
                        cs_data->cs.workgroup_size[2];
   uint32_t coeff_regs = cs_data->common.coeffs + cs_data->common.shareds;
   assert(coeff_regs <= max_coeffs);

   /* Allocation starvation - force one workgroup per cluster. */
   if (cs_data->cs.global_shmem && work_size > ROGUE_MAX_INSTANCES_PER_TASK)
      coeff_regs = MAX2(coeff_regs, max_coeffs);

   info.usc_common_size =
      DIV_ROUND_UP(PVR_DW_TO_BYTES(coeff_regs),
                   ROGUE_CDMCTRL_KERNEL0_USC_COMMON_SIZE_UNIT_SIZE);

   /* Use a whole slot per workgroup. */
   work_size = MAX2(work_size, ROGUE_MAX_INSTANCES_PER_TASK);

   if (cs_data->common.shareds > 0)
      info.sd_type = ROGUE_CDMCTRL_SD_TYPE_USC;

   work_size =
      pvr_compute_flat_pad_workgroup_size(pdevice, work_size, coeff_regs);

   info.local_size[0] = work_size;
   info.local_size[1] = 1U;
   info.local_size[2] = 1U;

   info.max_instances =
      pvr_compute_flat_slot_size(pdevice,
                                 coeff_regs,
                                 cs_data->common.uses.barriers,
                                 work_size);

   pvr_compute_generate_control_stream(csb, sub_cmd, &info);
}

static VkResult pvr_cmd_upload_push_consts(struct pvr_cmd_buffer *cmd_buffer,
                                           enum pvr_stage_allocation stage)
{
   struct pvr_cmd_buffer_state *state = &cmd_buffer->state;
   struct pvr_push_constants *push_consts = &state->push_consts[stage];
   struct pvr_suballoc_bo *suballoc_bo;
   VkResult result;

   if (!push_consts->dirty)
      return VK_SUCCESS;

   result = pvr_arch_cmd_buffer_upload_general(cmd_buffer,
                                               push_consts->data,
                                               push_consts->bytes_updated,
                                               &suballoc_bo);
   if (result != VK_SUCCESS)
      return result;

   push_consts->dev_addr = suballoc_bo->dev_addr;
   push_consts->apple_map = pvr_bo_suballoc_get_map_addr(suballoc_bo);
   push_consts->dirty = false;
   if (g4p_opt(XFBDBG) && stage == PVR_STAGE_ALLOCATION_VERTEX_GEOMETRY)
      mesa_loge("g4p: vs push constants uploaded: %u bytes at %#" PRIx64 ", record base 0 %08x %08x",
                push_consts->bytes_updated, suballoc_bo->dev_addr.addr, ((uint32_t *)push_consts->data)[PVR_APPLE_XFB_OFFSET / 4],
                ((uint32_t *)push_consts->data)[PVR_APPLE_XFB_OFFSET / 4 + 1]);

   return VK_SUCCESS;
}

/*
 * apple-g4p (2026-12-02): a dispatch of the bound compute pipeline (state->compute_pipeline, its descriptor and push
 * constant state) into @sub_cmd, which need not be the current sub-command (pvr_apple_poly_dispatch records into the
 * compute sub-command before a render); pvr_cmd_dispatch's body
 */
static void pvr_cmd_dispatch_into(
   struct pvr_cmd_buffer *const cmd_buffer,
   struct pvr_sub_cmd_compute *const sub_cmd,
   const pvr_dev_addr_t indirect_addr,
   const uint32_t base_group[static const PVR_WORKGROUP_DIMENSIONS],
   const uint32_t workgroup_size[static const PVR_WORKGROUP_DIMENSIONS])
{
   struct pvr_cmd_buffer_state *state = &cmd_buffer->state;
   const struct pvr_compute_pipeline *compute_pipeline =
      state->compute_pipeline;
   const pco_data *const cs_data = &compute_pipeline->cs_data;
   VkResult result;

   sub_cmd->uses_atomic_ops |= cs_data->common.uses.atomics;
   sub_cmd->uses_barrier |= cs_data->common.uses.barriers;

   if (cmd_buffer->device->ws->features.apple_usc && !indirect_addr.addr) {
      /* apple-g4p (9.69): gl_NumWorkGroups from the push constants (pco_nir.c apple_lower_num_wgs) */
      struct pvr_push_constants *pc = &state->push_consts[PVR_STAGE_ALLOCATION_COMPUTE];
      if (memcmp(&pc->data[PVR_APPLE_NUM_WGS_OFFSET], workgroup_size, 12) ||
          pc->bytes_updated < PVR_APPLE_NUM_WGS_OFFSET + 12) {
         /*
          * apple-g4p (2026-12-02): bytes_updated only grows (update_push_constants): the geometry shader emulation's
          * dispatches push its block past gl_NumWorkGroups (PVR_APPLE_POLY_PC_OFFSET); cutting the upload to 140
          * bytes left the block's addresses unuploaded and the VS as compute read address 0
          */
         update_push_constants(pc, PVR_APPLE_NUM_WGS_OFFSET, 12, workgroup_size);
      }
      if (cs_data->cs.apple_dispatch_base && (memcmp(&pc->data[PVR_APPLE_BASE_WG_OFFSET], base_group, 12) ||
                                              pc->bytes_updated < PVR_APPLE_BASE_WG_OFFSET + 12))
         update_push_constants(pc, PVR_APPLE_BASE_WG_OFFSET, 12, base_group);
   }

   if (state->push_consts[PVR_STAGE_ALLOCATION_COMPUTE].dirty) {
      result =
         pvr_cmd_upload_push_consts(cmd_buffer, PVR_STAGE_ALLOCATION_COMPUTE);
      if (result != VK_SUCCESS)
         goto end_cmd_dispatch;

      /* Regenerate the PDS program to use the new push consts buffer. */
      state->dirty.compute_desc_dirty = true;
   }

   result = pvr_flush_push_descriptors(cmd_buffer, &state->compute_desc_state);
   if (result != VK_SUCCESS)
      return;
   /*
    * apple-g4p (2026-12-01): a pipeline with homes in memory gets a spill buffer sized for this dispatch's workgroups
    * (the spill info shared registers, pvr_setup_descriptor_mappings): mapped again for each dispatch
    */
   if (cs_data->common.apple_spill_group_bytes && indirect_addr.addr) {
      pvr_g4p_not_done("a GPU-side indirect dispatch of a compute shader with homes in memory is skipped");
      goto end_cmd_dispatch;
   }
   /*
    * apple-g4p (2026-12-30): a loop may run long too (Vulkan image_robustness r32ui sampled_image samples_4 .comp, a
    * 2101-iteration loop over 66 workgroups, no memory spills, ran past 1 s)
    */
   if (cs_data->common.apple_has_loop && !g4p_opt(NOLOOPLONGJOB))
      sub_cmd->apple_long_job = true;
   if (cs_data->common.apple_spill_group_bytes) {
      sub_cmd->apple_long_job = true;
      state->apple_cs_groups = MAX2((uint64_t)workgroup_size[0] * workgroup_size[1] * workgroup_size[2],
                                    state->apple_cs_min_groups);
      state->dirty.compute_desc_dirty = true;
   }
   if (state->dirty.compute_desc_dirty ||
       state->dirty.compute_pipeline_binding) {
      result = pvr_setup_descriptor_mappings(
         cmd_buffer,
         PVR_STAGE_ALLOCATION_COMPUTE,
         &compute_pipeline->descriptor_state,
         NULL,
         &state->pds_compute_descriptor_data_offset);
      if (result != VK_SUCCESS)
         goto end_cmd_dispatch;
   }

   pvr_compute_update_shared(cmd_buffer, sub_cmd);
   pvr_compute_update_kernel(cmd_buffer,
                             sub_cmd,
                             indirect_addr,
                             base_group,
                             workgroup_size);
end_cmd_dispatch:
   return;
}

static void pvr_cmd_dispatch(
   struct pvr_cmd_buffer *const cmd_buffer,
   const pvr_dev_addr_t indirect_addr,
   const uint32_t base_group[static const PVR_WORKGROUP_DIMENSIONS],
   const uint32_t workgroup_size[static const PVR_WORKGROUP_DIMENSIONS])
{
   struct pvr_cmd_buffer_state *state = &cmd_buffer->state;
   const pco_data *const cs_data = &state->compute_pipeline->cs_data;

   /*
    * apple-g4p (9.69): a compute shader the A8 cannot encode runs as a stand-in, which hung compute jobs (GLES3.1
    * builtin precision compute cases): its dispatches are skipped, as stand-in draws are. G4P_STUBDRAW=1 runs them.
    */
   if (cmd_buffer->device->ws->features.apple_usc && cs_data->common.apple_stub && !g4p_opt(STUBDRAW)) {
      pvr_g4p_not_done("dispatches with a compute shader the A8 cannot encode yet are skipped");
      pvr_g4p_stub_skips++; /* apple-g4p (2026-12-03): seen by the vk_meta variant probe (rogue/pvr_g4p_meta.c) */
      return;
   }

   PVR_TRACE_BEGIN_COMPUTE(cmd_buffer);

   pvr_arch_cmd_buffer_start_sub_cmd(cmd_buffer, PVR_SUB_CMD_TYPE_COMPUTE);

   pvr_cmd_dispatch_into(cmd_buffer, &state->current_sub_cmd->compute, indirect_addr, base_group, workgroup_size);

   PVR_TRACE_END_COMPUTE(cmd_buffer);
}

/*
 * apple-g4p (2026-12-24): the bound compute pipeline is a shader cut at its barriers (apple_next): binds its next part
 * for the following dispatch, each after the one before it has finished. Starts with @part NULL; NULL: the last one
 * was dispatched, the pipeline is bound as before.
 */
static const struct pvr_compute_pipeline *
pvr_apple_next_part(struct pvr_cmd_buffer *cmd_buffer, const struct pvr_compute_pipeline *whole,
                    const struct pvr_compute_pipeline *part)
{
   struct pvr_cmd_buffer_state *state = &cmd_buffer->state;
   const struct pvr_compute_pipeline *next = part ? part->apple_next : whole;

   state->compute_pipeline = next ? next : whole;
   state->dirty.compute_pipeline_binding = true;
   state->dirty.compute_desc_dirty = true;
   state->apple_cs_part = next != NULL;
   if (part && next && state->current_sub_cmd && state->current_sub_cmd->type == PVR_SUB_CMD_TYPE_COMPUTE)
      pvr_arch_compute_generate_fence(cmd_buffer, &state->current_sub_cmd->compute, false);
   return next;
}

/*
 * apple-g4p (2026-12-30): VK_EXT_conditional_rendering. The A8 has no predicated draws: a draw or indirect dispatch
 * inside a block is patched at submission (struct pvr_apple_draw_patch / pvr_apple_indirect_patch, ->cond: linked over
 * when the predicate fails, read after the jobs before it ran); clears, based dispatches and draws that cannot be
 * patched (geometry / transform feedback pipelines, secondaries copied into the primary) take the predicate at record
 * time (wrong only when the GPU writes it later in the same command buffer).
 */
static bool apple_cond_skip_now(const struct pvr_cmd_buffer *cmd_buffer)
{
   const uint32_t *c = cmd_buffer->state.apple_cond;
   /* an inheriting secondary does not know the primary's predicate yet: what cannot be patched runs */
   if (!c && cmd_buffer->state.apple_cond_inherit)
      pvr_g4p_not_done("a draw / dispatch / clear in a secondary that inherits conditional rendering, not patched: "
                       "runs whatever the primary's predicate");
   return c && (*(const volatile uint32_t *)c != 0) == cmd_buffer->state.cond_render_invert;
}

/* @words copied where the patch can read them at submission (the command buffer's upload memory), or NULL */
static const uint32_t *apple_cond_params(struct pvr_cmd_buffer *cmd_buffer, const uint32_t *words, size_t size)
{
   struct pvr_suballoc_bo *bo = NULL;
   if (pvr_arch_cmd_buffer_upload_general(cmd_buffer, words, size, &bo) != VK_SUCCESS || !bo)
      return NULL;
   return (const uint32_t *)pvr_bo_suballoc_get_map_addr(bo);
}

static bool apple_draw_patchable(struct pvr_cmd_buffer *cmd_buffer);
static bool state_cs_no_spill(const struct pvr_cmd_buffer *cmd_buffer);
static void pvr_apple_dispatch_indirect_patched(struct pvr_cmd_buffer *cmd_buffer, const uint32_t *src);
static void apple_draw_patched(struct pvr_cmd_buffer *cmd_buffer, const uint32_t *d, bool indexed);

void PVR_PER_ARCH(CmdDispatchBase)(VkCommandBuffer commandBuffer,
                                   uint32_t baseGroupX,
                                   uint32_t baseGroupY,
                                   uint32_t baseGroupZ,
                                   uint32_t groupCountX,
                                   uint32_t groupCountY,
                                   uint32_t groupCountZ)
{
   VK_FROM_HANDLE(pvr_cmd_buffer, cmd_buffer, commandBuffer);

   PVR_CHECK_COMMAND_BUFFER_BUILDING_STATE(cmd_buffer);
   const struct pvr_compute_pipeline *whole = cmd_buffer->state.compute_pipeline;
   if (whole && whole->apple_next && !cmd_buffer->state.apple_cs_part) {
      for (const struct pvr_compute_pipeline *part = NULL; (part = pvr_apple_next_part(cmd_buffer, whole, part));)
         PVR_PER_ARCH(CmdDispatchBase)(commandBuffer, baseGroupX, baseGroupY, baseGroupZ, groupCountX, groupCountY,
                                       groupCountZ);
      return;
   }

   if (!groupCountX || !groupCountY || !groupCountZ)
      return;
   if (cmd_buffer->state.apple_cond || cmd_buffer->state.apple_cond_inherit) {
      /* without a base group: as an indirect dispatch, the predicate read at submission */
      const uint32_t g[3] = { groupCountX, groupCountY, groupCountZ };
      const uint32_t *p = !baseGroupX && !baseGroupY && !baseGroupZ && !g4p_opt(INDIRECTREC) &&
                                state_cs_no_spill(cmd_buffer)
                             ? apple_cond_params(cmd_buffer, g, sizeof(g))
                             : NULL;
      if (p) {
         pvr_apple_dispatch_indirect_patched(cmd_buffer, p);
         return;
      }
      if (apple_cond_skip_now(cmd_buffer))
         return;
   }

   pvr_cmd_dispatch(cmd_buffer,
                    PVR_DEV_ADDR_INVALID,
                    (uint32_t[]){ baseGroupX, baseGroupY, baseGroupZ },
                    (uint32_t[]){ groupCountX, groupCountY, groupCountZ });
}

static bool state_cs_no_spill(const struct pvr_cmd_buffer *cmd_buffer)
{
   const struct pvr_compute_pipeline *cp = cmd_buffer->state.compute_pipeline;
   return cp && !cp->cs_data.common.apple_spill_group_bytes;
}

/*
 * apple-g4p (2026-12-19): an indirect dispatch whose group counts are read at submission (struct
 * pvr_apple_indirect_patch): a compute job of its own, so a compute shader that wrote them earlier in the command
 * buffer has run (the A8's jobs are synchronous). The counts read at record time were the buffer before any of the
 * command buffer ran (GLES3.1 indirect_dispatch.gen_in_compute.*). G4P_INDIRECTREC=1: at record time, as before.
 */
static void pvr_apple_dispatch_indirect_patched(struct pvr_cmd_buffer *cmd_buffer, const uint32_t *src)
{
   struct pvr_cmd_buffer_state *state = &cmd_buffer->state;
   struct pvr_winsys *ws = cmd_buffer->device->ws;
   /* a placeholder grid (6 groups) */
   static const uint32_t grid[PVR_WORKGROUP_DIMENSIONS] = { 1, 2, 3 };

   if (state->current_sub_cmd && state->current_sub_cmd->type == PVR_SUB_CMD_TYPE_COMPUTE &&
       pvr_arch_cmd_buffer_end_sub_cmd(cmd_buffer) != VK_SUCCESS)
      return;
   if (pvr_arch_cmd_buffer_start_sub_cmd(cmd_buffer, PVR_SUB_CMD_TYPE_COMPUTE) != VK_SUCCESS)
      return;
   struct pvr_sub_cmd_compute *sub = &state->current_sub_cmd->compute;
   sub->apple_last_kernel3 = NULL;
   pvr_cmd_dispatch(cmd_buffer, PVR_DEV_ADDR_INVALID, (uint32_t[]){ 0, 0, 0 }, grid);
   if (state->current_sub_cmd->type != PVR_SUB_CMD_TYPE_COMPUTE || &state->current_sub_cmd->compute != sub)
      return;

   uint32_t *k3 = sub->apple_last_kernel3;
   struct pvr_csb *csb = &sub->control_stream;
   /*
    * the placeholder grid's words: linear KERNEL3 = groups - 1 = 5 (the program forms its group ID from the count),
    * or with the grid kick (apple_wg3d) KERNEL3..5 = 0, 1, 2
    */
   const bool wg3d = state->compute_pipeline->cs_data.cs.apple_wg3d && !state->compute_pipeline->cs_data.cs.apple_tgbar_kick;
   if (!k3 || (wg3d ? k3[0] != 0 || k3[1] != 1 || k3[2] != 2 : k3[0] != 5 || k3[1] != 0 || k3[2] != 0) ||
       (k3[-3] >> 30) != 0 || !csb->pvr_bo ||
       (uint8_t *)(k3 - 3) < (uint8_t *)csb->start || (uint8_t *)(k3 + 4) > (uint8_t *)csb->next) {
      pvr_g4p_not_done("an indirect dispatch's kernel words were not found: dispatched once");
      return;
   }
   const struct pvr_push_constants *up = &state->push_consts[PVR_STAGE_ALLOCATION_COMPUTE];
   uint64_t avail = 0;
   uint32_t *m = state->compute_pipeline->cs_data.common.apple_num_wgs && ws->ops->apple_cpu_ptr && up->dev_addr.addr
                    ? (uint32_t *)ws->ops->apple_cpu_ptr(ws, up->dev_addr.addr, &avail)
                    : NULL;
   const uint64_t k0_va = csb->pvr_bo->vma->dev_addr.addr + ((uint8_t *)(k3 - 3) - (uint8_t *)csb->start);
   const struct pvr_apple_indirect_patch ip = {
      .kernel = k3 - 3,
      .k01 = { k3[-3], k3[-2] },
      .next_va = k0_va + 7 * 4,
      .num_wgs = m && avail >= PVR_APPLE_NUM_WGS_OFFSET + 12 ? m + PVR_APPLE_NUM_WGS_OFFSET / 4 : NULL,
      .src = src,
      .wg3d = wg3d,
      .cond = state->apple_cond,
      .cond_inv = state->cond_render_invert,
      .cond_inherit = !state->apple_cond && state->apple_cond_inherit,
   };
   if (state->compute_pipeline->cs_data.common.apple_num_wgs && !ip.num_wgs)
      pvr_g4p_not_done("an indirect dispatch's workgroup count push constants were not found");
   util_dynarray_append(&sub->apple_indirect_patches, ip);
   /* the next dispatch uploads its own push constants (these are patched at submission) */
   struct pvr_push_constants *pc = &state->push_consts[PVR_STAGE_ALLOCATION_COMPUTE];
   memset(&pc->data[PVR_APPLE_NUM_WGS_OFFSET], 0xff, 12);
   pc->dirty = true;
   /* and runs in a job after this one */
   pvr_arch_cmd_buffer_end_sub_cmd(cmd_buffer);
}

void PVR_PER_ARCH(CmdDispatchIndirect)(VkCommandBuffer commandBuffer,
                                       VkBuffer _buffer,
                                       VkDeviceSize offset)
{
   VK_FROM_HANDLE(pvr_cmd_buffer, cmd_buffer, commandBuffer);
   VK_FROM_HANDLE(pvr_buffer, buffer, _buffer);

   PVR_CHECK_COMMAND_BUFFER_BUILDING_STATE(cmd_buffer);
   const struct pvr_compute_pipeline *whole = cmd_buffer->state.compute_pipeline;
   if (whole && whole->apple_next && !cmd_buffer->state.apple_cs_part) {
      for (const struct pvr_compute_pipeline *part = NULL; (part = pvr_apple_next_part(cmd_buffer, whole, part));)
         PVR_PER_ARCH(CmdDispatchIndirect)(commandBuffer, _buffer, offset);
      return;
   }

   struct pvr_winsys *ws = cmd_buffer->device->ws;
   if (ws->features.apple_usc && ws->ops->apple_cpu_ptr) {
      /* apple-g4p (9.69): the group count at record time (CmdDrawIndirect's note) */
      uint64_t avail = 0;
      const uint32_t *g = ws->ops->apple_cpu_ptr(ws, buffer->dev_addr.addr + offset, &avail);
      if (g && avail >= 12 && !g4p_opt(INDIRECTREC) && state_cs_no_spill(cmd_buffer)) {
         pvr_apple_dispatch_indirect_patched(cmd_buffer, g);
         return;
      }
      if (g && avail >= 12 && apple_cond_skip_now(cmd_buffer))
         return;
      if (g && avail >= 12) {
         mesa_logw_once("apple-g4p: indirect dispatches emulated with the group count at record time");
         if (g[0] && g[1] && g[2] && (uint64_t)g[0] * g[1] * g[2] <= 65535)
            pvr_cmd_dispatch(cmd_buffer, PVR_DEV_ADDR_INVALID, (uint32_t[]){ 0, 0, 0 }, (uint32_t[]){ g[0], g[1], g[2] });
         else if (g[0] && g[1] && g[2])
            pvr_g4p_not_done("an indirect dispatch of %u x %u x %u groups at record time: dropped", g[0], g[1], g[2]);
         return;
      }
   }

   pvr_cmd_dispatch(cmd_buffer,
                    PVR_DEV_ADDR_OFFSET(buffer->dev_addr, offset),
                    (uint32_t[]){ 0, 0, 0 },
                    (uint32_t[]){ 1, 1, 1 });
}

static void
pvr_update_draw_state(struct pvr_cmd_buffer_state *const state,
                      const struct pvr_cmd_buffer_draw_state *const draw_state)
{
   /* We don't have a state to tell us that base_instance is being used so it
    * gets used as a boolean - 0 means we'll use a pds program that skips the
    * base instance addition. If the base_instance gets used (and the last
    * draw's base_instance was 0) then we switch to the BASE_INSTANCE attrib
    * program.
    *
    * If base_instance changes then we only need to update the data section.
    *
    * The only draw call state that doesn't really matter is the start vertex
    * as that is handled properly in the VDM state in all cases.
    */
   if ((state->draw_state.draw_indexed != draw_state->draw_indexed) ||
       (state->draw_state.draw_indirect != draw_state->draw_indirect) ||
       (state->draw_state.base_instance == 0 &&
        draw_state->base_instance != 0)) {
      state->dirty.draw_variant = true;
   } else if (state->draw_state.base_instance != draw_state->base_instance) {
      state->dirty.draw_base_instance = true;
   }
   /* gl_DrawID and gl_BaseVertex live in the same data section */
   if (state->gfx_pipeline) {
      const pco_range *sys_vals =
         state->gfx_pipeline->vs_data.common.sys_vals;
      if ((sys_vals[SYSTEM_VALUE_DRAW_ID].count > 0 &&
           state->draw_state.draw_index != state->draw_index) ||
          (sys_vals[SYSTEM_VALUE_BASE_VERTEX].count > 0 &&
           state->draw_state.base_vertex != draw_state->base_vertex))
         state->dirty.draw_base_instance = true;
   }
   /* apple-g4p (2026-12-19): a draw patched at submission has its own base instance program and data section */
   if (state->apple_patch_draw)
      state->dirty.draw_variant = true;

   state->draw_state = *draw_state;
   state->draw_state.draw_index = state->draw_index;
}

static uint32_t pvr_calc_shared_regs_count(
   const struct pvr_cmd_buffer_state *const state)
{
   const struct pvr_graphics_pipeline *const gfx_pipeline = state->gfx_pipeline;
   uint32_t shared_regs = gfx_pipeline->vs_data.common.shareds;

   if (pvr_gfx_fs_state(state)->shader_bo) {
      uint32_t fragment_regs = pvr_gfx_fs_data(state)->common.shareds;
      shared_regs = MAX2(shared_regs, fragment_regs);
   }

   return shared_regs;
}

static void
pvr_emit_dirty_pds_state(const struct pvr_cmd_buffer *const cmd_buffer,
                         struct pvr_sub_cmd_gfx *const sub_cmd,
                         const uint32_t pds_vertex_descriptor_data_offset)
{
   const struct pvr_cmd_buffer_state *const state = &cmd_buffer->state;
   const struct pvr_stage_allocation_descriptor_state
      *const vertex_descriptor_state =
         &state->gfx_pipeline->shader_state.vertex.descriptor_state;
   const pco_data *const vs_data = &state->gfx_pipeline->vs_data;
   struct pvr_csb *const csb = &sub_cmd->control_stream;

   if (!vertex_descriptor_state->pds_info.code_size_in_dwords)
      return;

   pvr_csb_set_relocation_mark(csb);

   pvr_csb_emit (csb, VDMCTRL_PDS_STATE0, state0) {
      state0.usc_target = ROGUE_VDMCTRL_USC_TARGET_ALL;

      state0.usc_common_size =
         DIV_ROUND_UP(PVR_DW_TO_BYTES(vs_data->common.shareds),
                      ROGUE_VDMCTRL_PDS_STATE0_USC_COMMON_SIZE_UNIT_SIZE);

      state0.pds_data_size = DIV_ROUND_UP(
         PVR_DW_TO_BYTES(vertex_descriptor_state->pds_info.data_size_in_dwords),
         ROGUE_VDMCTRL_PDS_STATE0_PDS_DATA_SIZE_UNIT_SIZE);
   }

   pvr_csb_emit (csb, VDMCTRL_PDS_STATE1, state1) {
      state1.pds_data_addr = PVR_DEV_ADDR(pds_vertex_descriptor_data_offset);
      if (state->xfb_state.is_active) {
         state1.sd_type = ROGUE_VDMCTRL_SD_TYPE_PDS;
         state1.sd_next_type = ROGUE_VDMCTRL_SD_TYPE_PDS;
      } else {
         state1.sd_type = ROGUE_VDMCTRL_SD_TYPE_NONE;
      }
   }

   pvr_csb_emit (csb, VDMCTRL_PDS_STATE2, state2) {
      state2.pds_code_addr =
         PVR_DEV_ADDR(vertex_descriptor_state->pds_code.code_offset);
   }

   pvr_csb_clear_relocation_mark(csb);
}

static void pvr_setup_output_select(struct pvr_cmd_buffer *const cmd_buffer)
{
   const struct pvr_graphics_pipeline *const gfx_pipeline =
      cmd_buffer->state.gfx_pipeline;
   struct ROGUE_TA_STATE_HEADER *const header = &cmd_buffer->state.emit_header;
   struct pvr_ppp_state *const ppp_state = &cmd_buffer->state.ppp_state;
   const pco_data *const vs_data = &gfx_pipeline->vs_data;
   const pco_data *const fs_data = pvr_gfx_fs_data(&cmd_buffer->state);
   uint32_t output_selects;
   uint32_t varying[2];

   const pco_range *varyings = vs_data->vs.varyings;

   const bool has_point_size = varyings[VARYING_SLOT_PSIZ].count > 0;

   const bool has_viewport = varyings[VARYING_SLOT_VIEWPORT].count > 0;

   const bool has_layer = varyings[VARYING_SLOT_LAYER].count > 0;

   const unsigned clip_count = vs_data->vs.clip_count;
   const unsigned cull_count = vs_data->vs.cull_count;
   const unsigned clip_cull = clip_count + cull_count;

   pvr_csb_pack (&output_selects, TA_OUTPUT_SEL, state) {
      state.rhw_pres = fs_data->fs.uses.w;
      state.tsp_unclamped_z_pres = fs_data->fs.uses.z;

      state.vtxsize = vs_data->vs.vtxouts;
      state.psprite_size_pres = has_point_size;
      state.vpt_tgt_pres = has_viewport;
      state.render_tgt_pres = has_layer;

      state.plane0 = clip_cull > 0;
      state.plane1 = clip_cull > 1;
      state.plane2 = clip_cull > 2;
      state.plane3 = clip_cull > 3;
      state.plane4 = clip_cull > 4;
      state.plane5 = clip_cull > 5;
      state.plane6 = clip_cull > 6;
      state.plane7 = clip_cull > 7;

      state.cullplane0 = (clip_cull > 0) && (clip_count < 1);
      state.cullplane1 = (clip_cull > 1) && (clip_count < 2);
      state.cullplane2 = (clip_cull > 2) && (clip_count < 3);
      state.cullplane3 = (clip_cull > 3) && (clip_count < 4);
      state.cullplane4 = (clip_cull > 4) && (clip_count < 5);
      state.cullplane5 = (clip_cull > 5) && (clip_count < 6);
      state.cullplane6 = (clip_cull > 6) && (clip_count < 7);
      state.cullplane7 = (clip_cull > 7) && (clip_count < 8);
   }

   if (ppp_state->output_selects != output_selects) {
      ppp_state->output_selects = output_selects;
      header->pres_outselects = true;
   }

   pvr_csb_pack (&varying[0], TA_STATE_VARYING0, varying0) {
      varying0.f32_linear = vs_data->vs.f32_smooth;
      varying0.f32_flat = vs_data->vs.f32_flat;
      varying0.f32_npc = vs_data->vs.f32_npc;
   }

   if (ppp_state->varying_word[0] != varying[0]) {
      ppp_state->varying_word[0] = varying[0];
      header->pres_varying_word0 = true;
   }

   pvr_csb_pack (&varying[1], TA_STATE_VARYING1, varying1) {
      varying1.f16_linear = vs_data->vs.f16_smooth;
      varying1.f16_flat = vs_data->vs.f16_flat;
      varying1.f16_npc = vs_data->vs.f16_npc;
   }

   if (ppp_state->varying_word[1] != varying[1]) {
      ppp_state->varying_word[1] = varying[1];
      header->pres_varying_word1 = true;
   }
}

static bool
pvr_needs_fs_passthrough(const struct vk_dynamic_graphics_state *dynamic_state)
{
   if (dynamic_state->rs.rasterizer_discard_enable)
      return false;

   uint32_t full_sample_mask =
      BITFIELD_MASK(dynamic_state->ms.rasterization_samples);

   bool partial_sample_mask =
      (dynamic_state->ms.sample_mask & full_sample_mask) != full_sample_mask;

   return partial_sample_mask;
}

static void
pvr_setup_isp_faces_and_control(struct pvr_cmd_buffer *const cmd_buffer,
                                struct ROGUE_TA_STATE_ISPA *const ispa_out)
{
   struct ROGUE_TA_STATE_HEADER *const header = &cmd_buffer->state.emit_header;
   const struct pvr_fragment_shader_state *const fragment_shader_state =
      pvr_gfx_fs_state(&cmd_buffer->state);
   const struct pvr_render_pass_info *const pass_info =
      &cmd_buffer->state.render_pass_info;
   struct vk_dynamic_graphics_state *dynamic_state =
      &cmd_buffer->vk.dynamic_graphics_state;
   struct pvr_ppp_state *const ppp_state = &cmd_buffer->state.ppp_state;
   bool skip_fs = fragment_shader_state->is_passthrough &&
                  !pvr_needs_fs_passthrough(dynamic_state);

   const bool rasterizer_discard = dynamic_state->rs.rasterizer_discard_enable;
   const uint32_t subpass_idx = pass_info->subpass_idx;
   const uint32_t depth_stencil_attachment_idx =
      pass_info->pass
         ? pass_info->pass->subpasses[subpass_idx].depth_stencil_attachment
         : pass_info->dr_info->hw_render.ds_attach_idx;
   struct pvr_render_pass_attachment *attachment;

   if (pass_info->pass) {
      attachment =
         depth_stencil_attachment_idx != VK_ATTACHMENT_UNUSED
            ? &pass_info->pass->attachments[depth_stencil_attachment_idx]
            : NULL;
   } else {
      attachment =
         depth_stencil_attachment_idx != VK_ATTACHMENT_UNUSED
            ? &pass_info->dr_info->attachments[depth_stencil_attachment_idx]
            : NULL;
   }

   const enum ROGUE_TA_OBJTYPE obj_type =
      pvr_ta_objtype(dynamic_state->ia.primitive_topology);

   VkImageAspectFlags ds_aspects =
      (!rasterizer_discard && attachment)
         ? vk_format_aspects(attachment->vk_format) &
              (VK_IMAGE_ASPECT_DEPTH_BIT | VK_IMAGE_ASPECT_STENCIL_BIT)
         : VK_IMAGE_ASPECT_NONE;

   /* Dynamic rendering attachments could be bound with a D+S format but only
    * D or S active.
    */
   if (!pass_info->pass && attachment && !attachment->is_depth)
      ds_aspects &= ~VK_IMAGE_ASPECT_DEPTH_BIT;
   if (!pass_info->pass && attachment && !attachment->is_stencil)
      ds_aspects &= ~VK_IMAGE_ASPECT_STENCIL_BIT;

   /* This is deliberately a full copy rather than a pointer because
    * vk_optimize_depth_stencil_state() can only be run once against any given
    * instance of vk_depth_stencil_state.
    */
   struct vk_depth_stencil_state ds_state = dynamic_state->ds;

   uint32_t ispb_stencil_off;
   bool is_two_sided = false;
   uint32_t isp_control;

   uint32_t line_width;
   uint32_t common_a;
   uint32_t front_a;
   uint32_t front_b;
   uint32_t back_a;
   uint32_t back_b;

   vk_optimize_depth_stencil_state(&ds_state, ds_aspects, true);

   /* Convert to 4.4 fixed point format. */
   line_width = util_unsigned_fixed(dynamic_state->rs.line.width, 4);

   /* Subtract 1 to shift values from range [0=0,256=16] to [0=1/16,255=16].
    * If 0 it stays at 0, otherwise we subtract 1.
    */
   line_width = (!!line_width) * (line_width - 1);

   line_width = MIN2(line_width, ROGUE_TA_STATE_ISPA_POINTLINEWIDTH_SIZE_MAX);

   /* TODO: Part of the logic in this function is duplicated in another part
    * of the code. E.g. the dcmpmode, and sop1/2/3. Could we do this earlier?
    */

   pvr_csb_pack (&common_a, TA_STATE_ISPA, ispa) {
      ispa.pointlinewidth = line_width;

      ispa.dcmpmode = pvr_ta_cmpmode(ds_state.depth.compare_op);
      ispa.dwritedisable = !ds_state.depth.write_enable;

      ispa.passtype = fragment_shader_state->pass_type;

      if (dynamic_state->cb.logic_op_enable &&
          fragment_shader_state->pass_type == ROGUE_TA_PASSTYPE_OPAQUE)
         ispa.passtype = ROGUE_TA_PASSTYPE_TRANSLUCENT;

      if (skip_fs)
         ispa.passtype = ROGUE_TA_PASSTYPE_OPAQUE;

      /* apple-g4p: iOS draws a discarding fragment shader as fast punch-through (re/GPU-BRINGUP.md 9.48) */
      if (cmd_buffer->device->ws->features.apple_usc &&
          ispa.passtype == ROGUE_TA_PASSTYPE_PUNCH_THROUGH)
         ispa.passtype = ROGUE_TA_PASSTYPE_FAST_PUNCH_THROUGH;

      ispa.objtype = obj_type;

      /* Return unpacked ispa structure. dcmpmode, dwritedisable, passtype and
       * objtype are needed by pvr_setup_triangle_merging_flag.
       */
      if (ispa_out)
         *ispa_out = ispa;
   }

   /* TODO: Does this actually represent the ispb control word on stencil off?
    * If not, rename the variable.
    */
   pvr_csb_pack (&ispb_stencil_off, TA_STATE_ISPB, ispb) {
      ispb.sop3 = ROGUE_TA_ISPB_STENCILOP_KEEP;
      ispb.sop2 = ROGUE_TA_ISPB_STENCILOP_KEEP;
      ispb.sop1 = ROGUE_TA_ISPB_STENCILOP_KEEP;
      ispb.scmpmode = ROGUE_TA_CMPMODE_ALWAYS;
   }

   /* FIXME: This logic should be redone and improved. Can we also get rid of
    * the front and back variants?
    */

   front_a = common_a;
   back_a = common_a;

   if (ds_state.stencil.test_enable) {
      uint32_t front_a_sref;
      uint32_t back_a_sref;

      pvr_csb_pack (&front_a_sref, TA_STATE_ISPA, ispa) {
         ispa.sref = ds_state.stencil.front.reference;
      }
      front_a |= front_a_sref;

      pvr_csb_pack (&back_a_sref, TA_STATE_ISPA, ispa) {
         ispa.sref = ds_state.stencil.back.reference;
      }
      back_a |= back_a_sref;

      pvr_csb_pack (&front_b, TA_STATE_ISPB, ispb) {
         const struct vk_stencil_test_face_state *const front =
            &ds_state.stencil.front;

         if (ds_state.stencil.write_enable)
            ispb.swmask = front->write_mask;

         ispb.scmpmask = front->compare_mask;

         ispb.sop3 = pvr_ta_stencilop(front->op.pass);
         ispb.sop2 = pvr_ta_stencilop(front->op.depth_fail);
         ispb.sop1 = pvr_ta_stencilop(front->op.fail);
         ispb.scmpmode = pvr_ta_cmpmode(front->op.compare);
      }

      pvr_csb_pack (&back_b, TA_STATE_ISPB, ispb) {
         const struct vk_stencil_test_face_state *const back =
            &ds_state.stencil.back;

         if (ds_state.stencil.write_enable)
            ispb.swmask = back->write_mask;

         ispb.scmpmask = back->compare_mask;

         ispb.sop3 = pvr_ta_stencilop(back->op.pass);
         ispb.sop2 = pvr_ta_stencilop(back->op.depth_fail);
         ispb.sop1 = pvr_ta_stencilop(back->op.fail);
         ispb.scmpmode = pvr_ta_cmpmode(back->op.compare);
      }
   } else {
      front_b = ispb_stencil_off;
      back_b = ispb_stencil_off;
   }

   if (front_a != back_a || front_b != back_b) {
      if (dynamic_state->rs.cull_mode & VK_CULL_MODE_BACK_BIT) {
         /* Single face, using front state. */
      } else if (dynamic_state->rs.cull_mode & VK_CULL_MODE_FRONT_BIT) {
         /* Single face, using back state. */

         front_a = back_a;
         front_b = back_b;
      } else {
         /* Both faces. */

         header->pres_ispctl_ba = is_two_sided = true;

         if (dynamic_state->rs.front_face == VK_FRONT_FACE_COUNTER_CLOCKWISE) {
            uint32_t tmp = front_a;

            front_a = back_a;
            back_a = tmp;

            tmp = front_b;
            front_b = back_b;
            back_b = tmp;
         }

         /* HW defaults to stencil off. */
         if (back_b != ispb_stencil_off) {
            header->pres_ispctl_fb = true;
            header->pres_ispctl_bb = true;
         }
      }
   }

   if (ds_state.stencil.test_enable && front_b != ispb_stencil_off)
      header->pres_ispctl_fb = true;

   pvr_csb_pack (&isp_control, TA_STATE_ISPCTL, ispctl) {
      ispctl.upass = pass_info->isp_userpass;

      /* TODO: is shader_bo ever NULL? Figure out what to do. */
      ispctl.tagwritedisable = rasterizer_discard ||
                               !fragment_shader_state->shader_bo || skip_fs;

      ispctl.two_sided = is_two_sided;
      ispctl.bpres = header->pres_ispctl_fb || header->pres_ispctl_bb;

      ispctl.dbenable = !rasterizer_discard &&
                        dynamic_state->rs.depth_bias.enable &&
                        obj_type == ROGUE_TA_OBJTYPE_TRIANGLE;
      if (!rasterizer_discard && cmd_buffer->state.vis_test_enabled) {
         ispctl.vistest = true;
         ispctl.visreg = cmd_buffer->state.vis_reg;
      }

      ispctl.scenable = !rasterizer_discard;

      ppp_state->isp.control_struct = ispctl;
   }

   header->pres_ispctl = true;

   ppp_state->isp.control = isp_control;
   ppp_state->isp.front_a = front_a;
   ppp_state->isp.front_b = front_b;
   ppp_state->isp.back_a = back_a;
   ppp_state->isp.back_b = back_b;
}

static float
pvr_calculate_final_depth_bias_contant_factor(struct pvr_device_info *dev_info,
                                              /* apple-g4p: the A8 used the float equation for D16 too */
                                              bool apple_usc,
                                              VkFormat format,
                                              float depth_bias)
{
   /* Information for future modifiers of these depth bias calculations.
    * ==================================================================
    * Specified depth bias equations scale the specified constant factor by a
    * value 'r' that is guaranteed to cause a resolvable difference in depth
    * across the entire range of depth values.
    * For floating point depth formats 'r' is calculated by taking the maximum
    * exponent across the triangle.
    * For UNORM formats 'r' is constant.
    * Here 'n' is the number of mantissa bits stored in the floating point
    * representation (23 for F32).
    *
    *    UNORM Format -> z += dbcf * r + slope
    *    FLOAT Format -> z += dbcf * 2^(e-n) + slope
    *
    * HW Variations.
    * ==============
    * The HW either always performs the F32 depth bias equation (exponent based
    * r), or in the case of HW that correctly supports the integer depth bias
    * equation for UNORM depth formats, we can select between both equations
    * using the ROGUE_CR_ISP_CTL.dbias_is_int flag - this is required to
    * correctly perform Vulkan UNORM depth bias (constant r).
    *
    *    if ern42307:
    *       if DBIAS_IS_INT_EN:
    *          z += dbcf + slope
    *       else:
    *          z += dbcf * 2^(e-n) + slope
    *    else:
    *       z += dbcf * 2^(e-n) + slope
    *
    */

   float nudge_factor;

   /* apple-g4p (2026-12-29, G4P_DBIASINT=1): D16 with ISP_CTL's integer bias bit (winsys), Rogue's ern42307 factor */
   if (apple_usc && format == VK_FORMAT_D16_UNORM && g4p_opt(DBIASINT)) {
      const int sh = atoi(g4p_opt(DBIASINT)); /* the bias / 2^N (Rogue ern42307: 15; being measured) */
      return depth_bias / (float)(1u << (sh >= 0 && sh <= 24 ? sh : 15));
   }

   if (PVR_HAS_ENHANCEMENT(dev_info, 42307) && !apple_usc) {
      switch (format) {
      case VK_FORMAT_D16_UNORM:
         return depth_bias / (1 << 15);

      case VK_FORMAT_D24_UNORM_S8_UINT:
      case VK_FORMAT_X8_D24_UNORM_PACK32:
         return depth_bias / (1 << 23);

      default:
         return depth_bias;
      }
   }

   /* The reasoning behind clamping/nudging the value here is because UNORM
    * depth formats can have higher precision over our underlying D32F
    * representation for some depth ranges.
    *
    * When the HW scales the depth bias value by 2^(e-n) [The 'r' term'] a depth
    * bias of 1 can result in a value smaller than one F32 ULP, which will get
    * quantized to 0 - resulting in no bias.
    *
    * Biasing small values away from zero will ensure that small depth biases of
    * 1 still yield a result and overcome Z-fighting.
    */
   switch (format) {
   case VK_FORMAT_D16_UNORM:
      depth_bias *= 512.0f;
      nudge_factor = 1.0f;
      break;

   case VK_FORMAT_D24_UNORM_S8_UINT:
   case VK_FORMAT_X8_D24_UNORM_PACK32:
      depth_bias *= 2.0f;
      nudge_factor = 2.0f;
      break;

   default:
      nudge_factor = 0.0f;
      break;
   }

   if (nudge_factor != 0.0f) {
      if (depth_bias < 0.0f && depth_bias > -nudge_factor)
         depth_bias -= nudge_factor;
      else if (depth_bias > 0.0f && depth_bias < nudge_factor)
         depth_bias += nudge_factor;
   }

   return depth_bias;
}

static void pvr_get_viewport_scissor_overlap(const VkViewport *const viewport,
                                             const VkRect2D *const scissor,
                                             VkRect2D *const rect_out)
{
   /* TODO: See if we can remove this struct. */
   struct pvr_rect {
      int32_t x0, y0;
      int32_t x1, y1;
   };

   /* TODO: Worry about overflow? */
   const struct pvr_rect scissor_rect = {
      .x0 = scissor->offset.x,
      .y0 = scissor->offset.y,
      .x1 = scissor->offset.x + scissor->extent.width,
      .y1 = scissor->offset.y + scissor->extent.height
   };
   struct pvr_rect viewport_rect = { 0 };

   assert(viewport->width >= 0.0f);
   assert(scissor_rect.x0 >= 0);
   assert(scissor_rect.y0 >= 0);

   if (scissor->extent.width == 0 || scissor->extent.height == 0) {
      *rect_out = (VkRect2D){ 0 };
      return;
   }

   viewport_rect.x0 = (int32_t)viewport->x;
   viewport_rect.x1 = (int32_t)viewport->x + (int32_t)viewport->width;

   /* TODO: Is there a mathematical way of doing all this and then clamp at
    * the end?
    */
   /* We flip the y0 and y1 when height is negative. */
   viewport_rect.y0 = (int32_t)viewport->y + MIN2(0, (int32_t)viewport->height);
   viewport_rect.y1 = (int32_t)viewport->y + MAX2(0, (int32_t)viewport->height);

   if (scissor_rect.x1 <= viewport_rect.x0 ||
       scissor_rect.y1 <= viewport_rect.y0 ||
       scissor_rect.x0 >= viewport_rect.x1 ||
       scissor_rect.y0 >= viewport_rect.y1) {
      *rect_out = (VkRect2D){ 0 };
      return;
   }

   /* Determine the overlapping rectangle. */
   viewport_rect.x0 = MAX2(viewport_rect.x0, scissor_rect.x0);
   viewport_rect.y0 = MAX2(viewport_rect.y0, scissor_rect.y0);
   viewport_rect.x1 = MIN2(viewport_rect.x1, scissor_rect.x1);
   viewport_rect.y1 = MIN2(viewport_rect.y1, scissor_rect.y1);

   /* TODO: Is this conversion safe? Is this logic right? */
   rect_out->offset.x = (uint32_t)viewport_rect.x0;
   rect_out->offset.y = (uint32_t)viewport_rect.y0;
   rect_out->extent.height = (uint32_t)(viewport_rect.y1 - viewport_rect.y0);
   rect_out->extent.width = (uint32_t)(viewport_rect.x1 - viewport_rect.x0);
}

/*
 * apple-g4p (2026-12-26): the render's bounds: fragments of the tiles' pixels past them ran with a larger scissor, and
 * their image / buffer stores landed elsewhere in the image (image_2d_view_3d_image.fragment.*.mip2: x 16..31 of a
 * 16 x 16 framebuffer wrote the next row). A secondary command buffer knows them only from an inherited framebuffer.
 */
static void pvr_clip_rect_to_render(const struct pvr_cmd_buffer *const cmd_buffer, VkRect2D *const rect)
{
   const struct pvr_render_pass_info *const info = &cmd_buffer->state.render_pass_info;
   VkRect2D bounds = { 0 };

   if (cmd_buffer->vk.level == VK_COMMAND_BUFFER_LEVEL_PRIMARY)
      bounds = info->render_area;
   else if (info->framebuffer && info->framebuffer->rstate)
      bounds.extent = (VkExtent2D){ info->framebuffer->rstate->width, info->framebuffer->rstate->height };
   if (!bounds.extent.width || !bounds.extent.height)
      return;

   const int64_t x0 = MAX2(rect->offset.x, bounds.offset.x), y0 = MAX2(rect->offset.y, bounds.offset.y);
   const int64_t x1 = MIN2((int64_t)rect->offset.x + rect->extent.width, (int64_t)bounds.offset.x + bounds.extent.width);
   const int64_t y1 = MIN2((int64_t)rect->offset.y + rect->extent.height,
                           (int64_t)bounds.offset.y + bounds.extent.height);
   if (x1 <= x0 || y1 <= y0)
      *rect = (VkRect2D){ 0 };
   else
      *rect = (VkRect2D){ { (int32_t)x0, (int32_t)y0 }, { (uint32_t)(x1 - x0), (uint32_t)(y1 - y0) } };
}

static inline uint32_t
pvr_get_geom_region_clip_align_size(struct pvr_device_info *const dev_info)
{
   /* TODO: This should come from rogue_ppp.xml. */
   return 16U + 16U * (!PVR_HAS_FEATURE(dev_info, tile_size_16x16));
}

static void
pvr_setup_isp_depth_bias_scissor_state(struct pvr_cmd_buffer *const cmd_buffer)
{
   struct ROGUE_TA_STATE_HEADER *const header = &cmd_buffer->state.emit_header;
   struct pvr_ppp_state *const ppp_state = &cmd_buffer->state.ppp_state;
   struct vk_dynamic_graphics_state *const dynamic_state =
      &cmd_buffer->vk.dynamic_graphics_state;
   const struct ROGUE_TA_STATE_ISPCTL *const ispctl =
      &ppp_state->isp.control_struct;
   struct pvr_device_info *const dev_info =
      &cmd_buffer->device->pdevice->dev_info;

   if (ispctl->dbenable &&
       (BITSET_TEST(dynamic_state->dirty,
                    MESA_VK_DYNAMIC_RS_DEPTH_BIAS_FACTORS) ||
        cmd_buffer->depth_bias_array.size == 0)) {
      struct pvr_depth_bias_state depth_bias = {
         .constant_factor = pvr_calculate_final_depth_bias_contant_factor(
            dev_info,
            cmd_buffer->device->pdevice->ws->features.apple_usc,
            cmd_buffer->state.depth_format,
            dynamic_state->rs.depth_bias.constant_factor),
         .slope_factor = dynamic_state->rs.depth_bias.slope_factor,
         .clamp = dynamic_state->rs.depth_bias.clamp,
      };

      ppp_state->depthbias_scissor_indices.depthbias_index =
         util_dynarray_num_elements(&cmd_buffer->depth_bias_array,
                                    __typeof__(depth_bias));

      util_dynarray_append(&cmd_buffer->depth_bias_array, depth_bias);

      header->pres_ispctl_dbsc = true;
   }

   if (ispctl->scenable) {
      const uint32_t region_clip_align_size =
         pvr_get_geom_region_clip_align_size(dev_info);
      const VkViewport *const viewport = &dynamic_state->vp.viewports[0];
      const VkRect2D *const scissor = &dynamic_state->vp.scissors[0];
      struct pvr_scissor_words scissor_words;
      VkRect2D overlap_rect;
      uint32_t height;
      uint32_t width;
      uint32_t x;
      uint32_t y;

      /* For region clip. */
      uint32_t bottom;
      uint32_t right;
      uint32_t left;
      uint32_t top;

      /*
       * apple-g4p (2026-12-05, G4P_MULTIVP experiment): with several viewports, the scissor of each (overlapped with
       * its viewport) in consecutive scissor words from the scissor index, the region clip their union (whether the
       * ISP offsets the scissor index by the vertex's viewport target is what the experiment tests)
       */
      const uint32_t nvp = MAX2(MIN2(dynamic_state->vp.viewport_count, dynamic_state->vp.scissor_count), 1u);
      struct pvr_scissor_words extra[16];
      uint32_t ux0 = UINT32_MAX, uy0 = UINT32_MAX, ux1 = 0, uy1 = 0;

      for (uint32_t v = 0; v < MIN2(nvp, 16u); v++) {
         pvr_get_viewport_scissor_overlap(&dynamic_state->vp.viewports[v], &dynamic_state->vp.scissors[v],
                                          &overlap_rect);
         pvr_clip_rect_to_render(cmd_buffer, &overlap_rect);
         const uint32_t vx = overlap_rect.offset.x, vy = overlap_rect.offset.y;
         const uint32_t vw = overlap_rect.extent.width, vh = overlap_rect.extent.height;
         pvr_csb_pack (&extra[v].w0, IPF_SCISSOR_WORD_0, word0) {
            word0.scw0_xmax = vx + vw;
            word0.scw0_xmin = vx;
         }
         pvr_csb_pack (&extra[v].w1, IPF_SCISSOR_WORD_1, word1) {
            word1.scw1_ymax = vy + vh;
            word1.scw1_ymin = vy;
         }
         if (vw && vh) {
            ux0 = MIN2(ux0, vx);
            uy0 = MIN2(uy0, vy);
            ux1 = MAX2(ux1, vx + vw);
            uy1 = MAX2(uy1, vy + vh);
         }
      }
      if (ux0 == UINT32_MAX)
         ux0 = uy0 = ux1 = uy1 = 0;
      x = ux0;
      y = uy0;
      width = ux1 - ux0;
      height = uy1 - uy0;
      scissor_words = extra[0];
      (void)viewport;
      (void)scissor;

      if (nvp == 1 && cmd_buffer->scissor_array.size &&
          cmd_buffer->scissor_words.w0 == scissor_words.w0 &&
          cmd_buffer->scissor_words.w1 == scissor_words.w1) {
         return;
      }

      cmd_buffer->scissor_words = scissor_words;

      /* Calculate region clip. */

      left = x / region_clip_align_size;
      top = y / region_clip_align_size;

      /* We prevent right=-1 with the multiplication. */
      /* TODO: Is there a better way of doing this? */
      if ((x + width) != 0U)
         right = DIV_ROUND_UP(x + width, region_clip_align_size) - 1;
      else
         right = 0;

      if ((y + height) != 0U)
         bottom = DIV_ROUND_UP(y + height, region_clip_align_size) - 1;
      else
         bottom = 0U;

      /* Setup region clip to clip everything outside what was calculated. */

      /* FIXME: Should we mask to prevent writing over other words? */
      pvr_csb_pack (&ppp_state->region_clipping.word0, TA_REGION_CLIP0, word0) {
         word0.right = right;
         word0.left = left;
         word0.mode = ROGUE_TA_REGION_CLIP_MODE_OUTSIDE;
      }

      pvr_csb_pack (&ppp_state->region_clipping.word1, TA_REGION_CLIP1, word1) {
         word1.bottom = bottom;
         word1.top = top;
      }

      ppp_state->depthbias_scissor_indices.scissor_index =
         util_dynarray_num_elements(&cmd_buffer->scissor_array,
                                    struct pvr_scissor_words);

      for (uint32_t v = 0; v < MIN2(nvp, 16u); v++)
         util_dynarray_append(&cmd_buffer->scissor_array, extra[v]);

      header->pres_ispctl_dbsc = true;
      header->pres_region_clip = true;
   }
}

static void
pvr_setup_triangle_merging_flag(struct pvr_cmd_buffer *const cmd_buffer,
                                struct ROGUE_TA_STATE_ISPA *ispa)
{
   struct ROGUE_TA_STATE_HEADER *const header = &cmd_buffer->state.emit_header;
   struct pvr_ppp_state *const ppp_state = &cmd_buffer->state.ppp_state;
   uint32_t merge_word;
   uint32_t mask;

   pvr_csb_pack (&merge_word, TA_STATE_PDS_SIZEINFO2, size_info) {
      /* Disable for lines or punch-through or for DWD and depth compare
       * always.
       */
      if (ispa->objtype == ROGUE_TA_OBJTYPE_LINE ||
          ispa->passtype == ROGUE_TA_PASSTYPE_PUNCH_THROUGH ||
          ispa->passtype == ROGUE_TA_PASSTYPE_FAST_PUNCH_THROUGH ||
          (ispa->dwritedisable && ispa->dcmpmode == ROGUE_TA_CMPMODE_ALWAYS)) {
         size_info.pds_tri_merge_disable = true;
      }
   }

   pvr_csb_pack (&mask, TA_STATE_PDS_SIZEINFO2, size_info) {
      size_info.pds_tri_merge_disable = true;
   }

   merge_word |= ppp_state->pds.size_info2 & ~mask;

   if (merge_word != ppp_state->pds.size_info2) {
      ppp_state->pds.size_info2 = merge_word;
      header->pres_pds_state_ptr0 = true;
   }
}

static bool
pvr_has_active_fragment_stage(const struct pvr_cmd_buffer *const cmd_buffer)
{
   /* TODO: Return false when rasterizer discard enabled; regresses CTS
    * tests. Callers assume "has fragment shader" not "will rasterise".
    */

   return pvr_gfx_fs_state(&cmd_buffer->state)->shader_bo != NULL;
}

static void pvr_setup_stream_out(struct pvr_cmd_buffer *const cmd_buffer,
                                 uint32_t temp_size,
                                 const struct pvr_pds_upload *pds_program)
{
   struct pvr_cmd_buffer_state *const state = &cmd_buffer->state;
   struct ROGUE_TA_STATE_HEADER *const header = &state->emit_header;
   struct pvr_ppp_state *const ppp_state = &state->ppp_state;
   const struct pvr_xfb_shader_state *xfb_shader_state =
      &cmd_buffer->state.gfx_pipeline->shader_state.xfb_shader_state;
   uint32_t stream0, stream1, stream2;

   pvr_csb_pack (&stream0, TA_STATE_STREAM_OUT0, stream_out) {
      if (xfb_shader_state->varying_count > 0)
         stream_out.stream0_mem_output = true;
      if (pvr_has_active_fragment_stage(cmd_buffer))
         stream_out.stream0_ta_output = true;
   }

   pvr_csb_pack (&stream1, TA_STATE_STREAM_OUT1, stream_out) {
      const uint32_t pds_data_size = PVR_DW_TO_BYTES(pds_program->data_size);
      stream_out.pds_data_size =
         DIV_ROUND_UP(pds_data_size,
                      ROGUE_TA_STATE_STREAM_OUT1_PDS_DATA_SIZE_UNIT_SIZE);

      stream_out.pds_temp_size =
         DIV_ROUND_UP(PVR_DW_TO_BYTES(temp_size),
                      ROGUE_TA_STATE_STREAM_OUT1_PDS_TEMP_SIZE_UNIT_SIZE);
   }

   pvr_csb_pack (&stream2, TA_STATE_STREAM_OUT2, stream_out) {
      stream_out.pds_data_addr = PVR_DEV_ADDR(pds_program->data_offset);
   }

   if (stream0 != ppp_state->stream_out.so0 ||
       stream1 != ppp_state->stream_out.so1 ||
       stream2 != ppp_state->stream_out.so2) {
      ppp_state->stream_out.so0 = stream0;
      ppp_state->stream_out.so1 = stream1;
      ppp_state->stream_out.so2 = stream2;
      header->pres_stream_out_program = true;
      header->pres_stream_out_size = true;
   }
}

void PVR_PER_ARCH(set_xfb_main_program_ppp_state)(
   struct pvr_cmd_buffer *cmd_buffer)
{
   struct pvr_program_info *streamout_program =
      &cmd_buffer->state.xfb_state.pds_streamout_program;
   struct pvr_pds_upload *pds_program = &streamout_program->pds_program;
   const uint32_t temp_size = streamout_program->temp_size;

   if (!cmd_buffer->state.xfb_state.is_active)
      return;

   pvr_setup_stream_out(cmd_buffer, temp_size, pds_program);
}

static VkResult
setup_pds_fragment_program(struct pvr_cmd_buffer *const cmd_buffer,
                           struct pvr_pds_upload *pds_fragment_program)
{
   struct pvr_cmd_buffer_state *const state = &cmd_buffer->state;
   const struct pvr_fragment_shader_state *const fragment_shader_state =
      pvr_gfx_fs_state(state);
   const struct vk_dynamic_graphics_state *const dynamic_state =
      &cmd_buffer->vk.dynamic_graphics_state;
   const struct pvr_pds_kickusc_program *program =
      &fragment_shader_state->pds_fragment_program;
   uint32_t *pds_fragment_program_buffer =
      fragment_shader_state->pds_fragment_program_buffer;

   memset(pds_fragment_program, 0, sizeof(*pds_fragment_program));

   if (!pds_fragment_program_buffer)
      return VK_SUCCESS;

   struct ROGUE_PDSINST_DOUTU_SRC0 doutu_src;
   ROGUE_PDSINST_DOUTU_SRC0_unpack(
      &pds_fragment_program_buffer[program->doutu_offset],
      &doutu_src);

   /* apple-g4p (re/MSAA-A8.md): the A8 runs MSAA fragment tasks at INSTANCE rate (Apple's B-msaa4) */
   doutu_src.sample_rate = dynamic_state->ms.rasterization_samples > VK_SAMPLE_COUNT_1_BIT &&
                                 !cmd_buffer->device->ws->features.apple_usc
                              ? ROGUE_PDSINST_DOUTU_SAMPLE_RATE_FULL
                              : ROGUE_PDSINST_DOUTU_SAMPLE_RATE_INSTANCE;
   /*
    * apple-g4p (2026-12-01, experiment, G4P_PERSAMPLE=1): per-sample shading, Rogue's model: a fragment program that
    * needs it (gl_SampleID / gl_SamplePosition / sample-qualified inputs / min sample shading / a written
    * gl_SampleMask: fs.uses.sample_shading, pco_nir.c) runs at the FULL rate, as Apple's 4x end of tile does (task
    * word 1 0x14, re/MSAA-A8.md section 3), and reads its sample from the end of tile's source (pco_apple.c)
    */
   if (cmd_buffer->device->ws->features.apple_usc &&
       dynamic_state->ms.rasterization_samples > VK_SAMPLE_COUNT_1_BIT &&
       pvr_gfx_fs_data(state)->fs.uses.apple_persample)
      doutu_src.sample_rate = ROGUE_PDSINST_DOUTU_SAMPLE_RATE_FULL;

   ROGUE_PDSINST_DOUTU_SRC0_pack(
      &pds_fragment_program_buffer[program->doutu_offset],
      &doutu_src);

   if (cmd_buffer->device->ws->features.apple_usc) {
      /*
       * Apple A8 (apple-g4p): the fragment kick of iOS carries 0xc0 in the word 0x40 bytes after the start of the
       * data segment, and without it the fragment shader never runs (re/GPU-BRINGUP.md 9.27). The code segment is
       * padded to put it there.
       */
      uint32_t code[16] = { 0 };
      const uint32_t code_off = ALIGN_POT(ALIGN_POT(PVR_DW_TO_BYTES(program->data_size), 16), 16);
      const uint32_t idx = (0x40 - code_off) / 4;
      assert(code_off < 0x40 && idx >= program->code_size && idx < ARRAY_SIZE(code));
      memcpy(code, &pds_fragment_program_buffer[program->data_size], PVR_DW_TO_BYTES(program->code_size));
      code[idx] = 0xc0;
      return pvr_arch_cmd_buffer_upload_pds(cmd_buffer,
                                            &pds_fragment_program_buffer[0],
                                            program->data_size,
                                            16,
                                            code,
                                            idx + 1,
                                            16,
                                            16,
                                            pds_fragment_program);
   }

   /* FIXME: Figure out the define for alignment of 16. */
   return pvr_arch_cmd_buffer_upload_pds(
      cmd_buffer,
      &pds_fragment_program_buffer[0],
      program->data_size,
      16,
      &pds_fragment_program_buffer[program->data_size],
      program->code_size,
      16,
      16,
      pds_fragment_program);
}

static VkResult
setup_pds_coeff_program(struct pvr_cmd_buffer *const cmd_buffer,
                        struct pvr_pds_upload *pds_coeff_program)
{
   struct pvr_cmd_buffer_state *const state = &cmd_buffer->state;
   const struct pvr_fragment_shader_state *const fragment_shader_state =
      pvr_gfx_fs_state(state);
   const struct vk_dynamic_graphics_state *const dynamic_state =
      &cmd_buffer->vk.dynamic_graphics_state;
   const VkProvokingVertexModeEXT provoking_vertex =
      dynamic_state->rs.provoking_vertex;
   const VkPrimitiveTopology topology = dynamic_state->ia.primitive_topology;
   const struct pvr_pds_coeff_loading_program *program =
      &fragment_shader_state->pds_coeff_program;
   uint32_t *pds_coeff_program_buffer =
      fragment_shader_state->pds_coeff_program_buffer;
   unsigned i;

   memset(pds_coeff_program, 0, sizeof(*pds_coeff_program));

   if (!pds_coeff_program_buffer)
      return VK_SUCCESS;

   BITSET_FOREACH_SET (i, program->flat_iter_mask, PVR_MAXIMUM_ITERATIONS) {
      uint32_t off = program->dout_src_offsets[i];
      assert(off != ~0u);

      struct ROGUE_PDSINST_DOUT_FIELDS_DOUTI_SRC douti_src;
      ROGUE_PDSINST_DOUT_FIELDS_DOUTI_SRC_unpack(&pds_coeff_program_buffer[off],
                                                 &douti_src);

      if (provoking_vertex == VK_PROVOKING_VERTEX_MODE_LAST_VERTEX_EXT)
         douti_src.shademodel = ROGUE_PDSINST_DOUTI_SHADEMODEL_FLAT_VERTEX2;
      else if (topology == VK_PRIMITIVE_TOPOLOGY_TRIANGLE_FAN)
         douti_src.shademodel = ROGUE_PDSINST_DOUTI_SHADEMODEL_FLAT_VERTEX1;
      else
         douti_src.shademodel = ROGUE_PDSINST_DOUTI_SHADEMODEL_FLAT_VERTEX0;
      /*
       * apple-g4p: every A8 iterate divides by the W slot (1 / w from pos.w); a flat one with the perspective bit
       * arrives exact for any w (g4pvk probes with per-vertex w 1 / 2 / 3, flat-only and mixed shaders; without the
       * bit flat 5.0 read 10.52).
       */
      if (cmd_buffer->device->ws->features.apple_usc &&
          !pvr_gfx_fs_data(state)->fs.apple_ones_loc) /* the 1.0 W source: exact without the bit */
         douti_src.perspective = true;

      ROGUE_PDSINST_DOUT_FIELDS_DOUTI_SRC_pack(&pds_coeff_program_buffer[off],
                                               &douti_src);
   }

   if (program->dout_z_iterator_offset != ~0u) {
      struct ROGUE_PDSINST_DOUT_FIELDS_DOUTI_SRC douti_src;
      ROGUE_PDSINST_DOUT_FIELDS_DOUTI_SRC_unpack(
         &pds_coeff_program_buffer[program->dout_z_iterator_offset],
         &douti_src);

      douti_src.depthbias = dynamic_state->rs.depth_bias.enable;

      ROGUE_PDSINST_DOUT_FIELDS_DOUTI_SRC_pack(
         &pds_coeff_program_buffer[program->dout_z_iterator_offset],
         &douti_src);
   }

   /* FIXME: Figure out the define for alignment of 16. */
   return pvr_arch_cmd_buffer_upload_pds(
      cmd_buffer,
      &pds_coeff_program_buffer[0],
      program->data_size,
      16,
      &pds_coeff_program_buffer[program->data_size],
      program->code_size,
      16,
      16,
      pds_coeff_program);
}

static VkResult
pvr_setup_fragment_state_pointers(struct pvr_cmd_buffer *const cmd_buffer,
                                  struct pvr_sub_cmd_gfx *const sub_cmd)
{
   struct pvr_cmd_buffer_state *const state = &cmd_buffer->state;
   const pco_data *const fs_data = pvr_gfx_fs_data(state);

   const struct pvr_fragment_shader_state *const fragment_shader_state =
      pvr_gfx_fs_state(state);
   const struct pvr_stage_allocation_descriptor_state *descriptor_shader_state =
      &fragment_shader_state->descriptor_state;
   const struct pvr_pipeline_stage_state *fragment_state =
      &fragment_shader_state->stage_state;
   struct pvr_pds_upload pds_fragment_program;
   struct pvr_pds_upload pds_coeff_program;
   VkResult result;

   result = setup_pds_fragment_program(cmd_buffer, &pds_fragment_program);
   if (result != VK_SUCCESS)
      return result;

   result = setup_pds_coeff_program(cmd_buffer, &pds_coeff_program);
   if (result != VK_SUCCESS)
      return result;

   const struct pvr_physical_device *pdevice = cmd_buffer->device->pdevice;
   struct ROGUE_TA_STATE_HEADER *const header = &state->emit_header;
   struct pvr_ppp_state *const ppp_state = &state->ppp_state;

   const uint32_t pds_uniform_size =
      DIV_ROUND_UP(descriptor_shader_state->pds_info.data_size_in_dwords,
                   ROGUE_TA_STATE_PDS_SIZEINFO1_PDS_UNIFORMSIZE_UNIT_SIZE);

   const uint32_t pds_varying_state_size =
      DIV_ROUND_UP(pds_coeff_program.data_size,
                   ROGUE_TA_STATE_PDS_SIZEINFO1_PDS_VARYINGSIZE_UNIT_SIZE);

   const uint32_t usc_varying_size =
      DIV_ROUND_UP(fs_data->common.coeffs,
                   ROGUE_TA_STATE_PDS_SIZEINFO1_USC_VARYINGSIZE_UNIT_SIZE);

   const uint32_t pds_temp_size =
      DIV_ROUND_UP(fragment_state->pds_temps_count,
                   ROGUE_TA_STATE_PDS_SIZEINFO1_PDS_TEMPSIZE_UNIT_SIZE);

   const uint32_t usc_shared_size =
      DIV_ROUND_UP(fs_data->common.shareds,
                   ROGUE_TA_STATE_PDS_SIZEINFO2_USC_SHAREDSIZE_UNIT_SIZE);

   const uint32_t max_tiles_in_flight =
      pvr_arch_calc_fscommon_size_and_tiles_in_flight(
         &pdevice->dev_info,
         &pdevice->dev_runtime_info,
         usc_shared_size *
            ROGUE_TA_STATE_PDS_SIZEINFO2_USC_SHAREDSIZE_UNIT_SIZE,
         1);
   uint32_t size_info_mask;
   uint32_t size_info2;

   if (max_tiles_in_flight < sub_cmd->max_tiles_in_flight)
      sub_cmd->max_tiles_in_flight = max_tiles_in_flight;

   pvr_csb_pack (&ppp_state->pds.pixel_shader_base,
                 TA_STATE_PDS_SHADERBASE,
                 shader_base) {
      shader_base.addr = PVR_DEV_ADDR(pds_fragment_program.data_offset);
   }

   if (descriptor_shader_state->pds_code.pvr_bo) {
      pvr_csb_pack (&ppp_state->pds.texture_uniform_code_base,
                    TA_STATE_PDS_TEXUNICODEBASE,
                    tex_base) {
         tex_base.addr =
            PVR_DEV_ADDR(descriptor_shader_state->pds_code.code_offset);
      }
   } else {
      ppp_state->pds.texture_uniform_code_base = 0U;
   }

   pvr_csb_pack (&ppp_state->pds.size_info1, TA_STATE_PDS_SIZEINFO1, info1) {
      info1.pds_uniformsize = pds_uniform_size;
      info1.pds_texturestatesize = 0U;
      info1.pds_varyingsize = pds_varying_state_size;
      info1.usc_varyingsize = usc_varying_size;
      info1.pds_tempsize = pds_temp_size;
   }

   pvr_csb_pack (&size_info_mask, TA_STATE_PDS_SIZEINFO2, mask) {
      mask.pds_tri_merge_disable = true;
   }

   ppp_state->pds.size_info2 &= size_info_mask;

   pvr_csb_pack (&size_info2, TA_STATE_PDS_SIZEINFO2, info2) {
      info2.usc_sharedsize = usc_shared_size;
   }

   ppp_state->pds.size_info2 |= size_info2;

   if (pds_coeff_program.pvr_bo) {
      header->pres_pds_state_ptr1 = true;

      pvr_csb_pack (&ppp_state->pds.varying_base,
                    TA_STATE_PDS_VARYINGBASE,
                    base) {
         base.addr = PVR_DEV_ADDR(pds_coeff_program.data_offset);
      }
   } else {
      ppp_state->pds.varying_base = 0U;
   }

   pvr_csb_pack (&ppp_state->pds.uniform_state_data_base,
                 TA_STATE_PDS_UNIFORMDATABASE,
                 base) {
      base.addr = PVR_DEV_ADDR(state->pds_fragment_descriptor_data_offset);
   }

   header->pres_pds_state_ptr0 = true;
   header->pres_pds_state_ptr3 = true;

   return result;
}

static void pvr_setup_viewport(struct pvr_cmd_buffer *const cmd_buffer)
{
   struct pvr_cmd_buffer_state *const state = &cmd_buffer->state;
   struct ROGUE_TA_STATE_HEADER *const header = &state->emit_header;
   struct vk_dynamic_graphics_state *const dynamic_state =
      &cmd_buffer->vk.dynamic_graphics_state;
   struct pvr_ppp_state *const ppp_state = &state->ppp_state;

   if (ppp_state->viewport_count != dynamic_state->vp.viewport_count) {
      ppp_state->viewport_count = dynamic_state->vp.viewport_count;
      header->pres_viewport = true;
   }

   if (dynamic_state->rs.rasterizer_discard_enable) {
      /* We don't want to emit any viewport data as it'll just get thrown
       * away. It's after the previous condition because we still want to
       * stash the viewport_count as it's our trigger for when
       * rasterizer discard gets disabled.
       */
      header->pres_viewport = false;
      return;
   }

   for (uint32_t i = 0; i < ppp_state->viewport_count; i++) {
      VkViewport *viewport = &dynamic_state->vp.viewports[i];
      uint32_t x_scale = fui(viewport->width * 0.5f);
      uint32_t y_scale = fui(viewport->height * 0.5f);
      uint32_t z_scale = fui(viewport->maxDepth - viewport->minDepth);
      uint32_t x_center = fui(viewport->x + viewport->width * 0.5f);
      uint32_t y_center = fui(viewport->y + viewport->height * 0.5f);
      uint32_t z_center = fui(viewport->minDepth);

      if (ppp_state->viewports[i].a0 != x_center ||
          ppp_state->viewports[i].m0 != x_scale ||
          ppp_state->viewports[i].a1 != y_center ||
          ppp_state->viewports[i].m1 != y_scale ||
          ppp_state->viewports[i].a2 != z_center ||
          ppp_state->viewports[i].m2 != z_scale) {
         ppp_state->viewports[i].a0 = x_center;
         ppp_state->viewports[i].m0 = x_scale;
         ppp_state->viewports[i].a1 = y_center;
         ppp_state->viewports[i].m1 = y_scale;
         ppp_state->viewports[i].a2 = z_center;
         ppp_state->viewports[i].m2 = z_scale;

         header->pres_viewport = true;
      }
   }
}

static void pvr_setup_ppp_control(struct pvr_cmd_buffer *const cmd_buffer)
{
   struct vk_dynamic_graphics_state *const dynamic_state =
      &cmd_buffer->vk.dynamic_graphics_state;
   const VkProvokingVertexModeEXT provoking_vertex =
      dynamic_state->rs.provoking_vertex;
   const VkPrimitiveTopology topology = dynamic_state->ia.primitive_topology;
   struct pvr_cmd_buffer_state *const state = &cmd_buffer->state;
   struct ROGUE_TA_STATE_HEADER *const header = &state->emit_header;
   struct pvr_ppp_state *const ppp_state = &state->ppp_state;
   uint32_t ppp_control;

   pvr_csb_pack (&ppp_control, TA_STATE_PPP_CTRL, control) {
      control.drawclippededges = true;
      control.wclampen = true;

      if (provoking_vertex == VK_PROVOKING_VERTEX_MODE_LAST_VERTEX_EXT)
         control.flatshade_vtx = ROGUE_TA_FLATSHADE_VTX_VERTEX_2;
      else if (topology == VK_PRIMITIVE_TOPOLOGY_TRIANGLE_FAN)
         control.flatshade_vtx = ROGUE_TA_FLATSHADE_VTX_VERTEX_1;
      else
         control.flatshade_vtx = ROGUE_TA_FLATSHADE_VTX_VERTEX_0;

      switch (dynamic_state->rs.depth_clip_enable) {
      case VK_MESA_DEPTH_CLIP_ENABLE_FALSE:
         control.clip_mode = ROGUE_TA_CLIP_MODE_NO_FRONT_OR_REAR;
         break;

      case VK_MESA_DEPTH_CLIP_ENABLE_TRUE:
         control.clip_mode = ROGUE_TA_CLIP_MODE_FRONT_REAR;
         break;

      case VK_MESA_DEPTH_CLIP_ENABLE_NOT_CLAMP:
         if (dynamic_state->rs.depth_clamp_enable)
            control.clip_mode = ROGUE_TA_CLIP_MODE_NO_FRONT_OR_REAR;
         else
            control.clip_mode = ROGUE_TA_CLIP_MODE_FRONT_REAR;
         break;
      }

      /* +--- FrontIsCCW?
       * | +--- Cull Front?
       * v v
       * 0|0 CULLMODE_CULL_CCW,
       * 0|1 CULLMODE_CULL_CW,
       * 1|0 CULLMODE_CULL_CW,
       * 1|1 CULLMODE_CULL_CCW,
       */
      switch (dynamic_state->rs.cull_mode) {
      case VK_CULL_MODE_BACK_BIT:
      case VK_CULL_MODE_FRONT_BIT:
         if ((dynamic_state->rs.front_face == VK_FRONT_FACE_COUNTER_CLOCKWISE) ^
             (dynamic_state->rs.cull_mode == VK_CULL_MODE_FRONT_BIT)) {
            control.cullmode = ROGUE_TA_CULLMODE_CULL_CW;
         } else {
            control.cullmode = ROGUE_TA_CULLMODE_CULL_CCW;
         }

         break;

      case VK_CULL_MODE_FRONT_AND_BACK:
      case VK_CULL_MODE_NONE:
         control.cullmode = ROGUE_TA_CULLMODE_NO_CULLING;
         break;

      default:
         UNREACHABLE("Unsupported cull mode!");
      }

      if (dynamic_state->rs.line.mode ==
          VK_LINE_RASTERIZATION_MODE_BRESENHAM_KHR) {
         switch (topology) {
         case VK_PRIMITIVE_TOPOLOGY_LINE_LIST:
         case VK_PRIMITIVE_TOPOLOGY_LINE_STRIP:
         case VK_PRIMITIVE_TOPOLOGY_LINE_LIST_WITH_ADJACENCY:
         case VK_PRIMITIVE_TOPOLOGY_LINE_STRIP_WITH_ADJACENCY:
            control.prim_msaa = true;
            break;

         default:
            break;
         }
      }
   }

   if (ppp_control != ppp_state->ppp_control) {
      ppp_state->ppp_control = ppp_control;
      header->pres_ppp_ctrl = true;
   }
}

/* Largest valid PPP State update in words = 31
 * 1 - Header
 * 3 - Stream Out Config words 0, 1 and 2
 * 1 - PPP Control word
 * 3 - Varying Config words 0, 1 and 2
 * 1 - Output Select
 * 1 - WClamp
 * 6 - Viewport Transform words
 * 2 - Region Clip words
 * 3 - PDS State for fragment phase (PDSSTATEPTR 1-3)
 * 4 - PDS State for fragment phase (PDSSTATEPTR0)
 * 6 - ISP Control Words
 */
#define PVR_MAX_PPP_STATE_DWORDS (31 + 6 * (PVR_MAX_VIEWPORTS - 1)) /* six words a viewport */

static VkResult pvr_emit_ppp_state(struct pvr_cmd_buffer *const cmd_buffer,
                                   struct pvr_sub_cmd_gfx *const sub_cmd)
{
   const bool deferred_secondary = pvr_cmd_uses_deferred_cs_cmds(cmd_buffer);
   struct pvr_cmd_buffer_state *const state = &cmd_buffer->state;
   struct ROGUE_TA_STATE_HEADER *const header = &state->emit_header;
   struct pvr_csb *const control_stream = &sub_cmd->control_stream;
   struct pvr_ppp_state *const ppp_state = &state->ppp_state;
   uint32_t ppp_state_words[PVR_MAX_PPP_STATE_DWORDS];
   const bool emit_dbsc = header->pres_ispctl_dbsc;
   uint32_t *buffer_ptr = ppp_state_words;
   uint32_t dbsc_patching_offset = 0;
   uint32_t ppp_state_words_count;
   struct pvr_suballoc_bo *pvr_bo;
   VkResult result;

#if !defined(NDEBUG)
   struct ROGUE_TA_STATE_HEADER emit_mask = *header;
   uint32_t packed_emit_mask;

   static_assert(pvr_cmd_length(TA_STATE_HEADER) == 1,
                 "EMIT_MASK_IS_CLEAR assumes 1 dword sized header.");

#   define EMIT_MASK_GET(field) (emit_mask.field)
#   define EMIT_MASK_SET(field, value) (emit_mask.field = (value))
#   define EMIT_MASK_IS_CLEAR                                        \
      (pvr_cmd_pack(TA_STATE_HEADER)(&packed_emit_mask, &emit_mask), \
       packed_emit_mask == 0)
#else
#   define EMIT_MASK_GET(field)
#   define EMIT_MASK_SET(field, value)
#endif

   header->view_port_count =
      (ppp_state->viewport_count == 0) ? 0U : (ppp_state->viewport_count - 1);
   header->pres_ispctl_fa = header->pres_ispctl;

   /* If deferred_secondary is true then we do a separate state update
    * which gets patched in vkCmdExecuteCommands().
    */
   header->pres_ispctl_dbsc &= !deferred_secondary;

   pvr_csb_write_struct(buffer_ptr, TA_STATE_HEADER, header);

   static_assert(pvr_cmd_length(TA_STATE_HEADER) == 1,
                 "Following header check assumes 1 dword sized header.");
   /* If the header is empty we exit early and prevent a bo alloc of 0 size. */
   if (ppp_state_words[0] == 0)
      return VK_SUCCESS;

   if (header->pres_ispctl) {
      pvr_csb_write_value(buffer_ptr, TA_STATE_ISPCTL, ppp_state->isp.control);

      assert(header->pres_ispctl_fa);
      /* This is not a mistake. FA, BA have the ISPA format, and FB, BB have the
       * ISPB format.
       */
      pvr_csb_write_value(buffer_ptr, TA_STATE_ISPA, ppp_state->isp.front_a);
      EMIT_MASK_SET(pres_ispctl_fa, false);

      if (header->pres_ispctl_fb) {
         pvr_csb_write_value(buffer_ptr, TA_STATE_ISPB, ppp_state->isp.front_b);
         EMIT_MASK_SET(pres_ispctl_fb, false);
      }

      if (header->pres_ispctl_ba) {
         pvr_csb_write_value(buffer_ptr, TA_STATE_ISPA, ppp_state->isp.back_a);
         EMIT_MASK_SET(pres_ispctl_ba, false);
      }

      if (header->pres_ispctl_bb) {
         pvr_csb_write_value(buffer_ptr, TA_STATE_ISPB, ppp_state->isp.back_b);
         EMIT_MASK_SET(pres_ispctl_bb, false);
      }

      EMIT_MASK_SET(pres_ispctl, false);
   }

   if (header->pres_ispctl_dbsc) {
      assert(!deferred_secondary);

      dbsc_patching_offset = buffer_ptr - ppp_state_words;

      pvr_csb_pack (buffer_ptr, TA_STATE_ISPDBSC, ispdbsc) {
         ispdbsc.dbindex = ppp_state->depthbias_scissor_indices.depthbias_index;
         ispdbsc.scindex = ppp_state->depthbias_scissor_indices.scissor_index;
      }
      buffer_ptr += pvr_cmd_length(TA_STATE_ISPDBSC);

      EMIT_MASK_SET(pres_ispctl_dbsc, false);
   }

   if (header->pres_pds_state_ptr0) {
      pvr_csb_write_value(buffer_ptr,
                          TA_STATE_PDS_SHADERBASE,
                          ppp_state->pds.pixel_shader_base);

      pvr_csb_write_value(buffer_ptr,
                          TA_STATE_PDS_TEXUNICODEBASE,
                          ppp_state->pds.texture_uniform_code_base);

      pvr_csb_write_value(buffer_ptr,
                          TA_STATE_PDS_SIZEINFO1,
                          ppp_state->pds.size_info1);
      pvr_csb_write_value(buffer_ptr,
                          TA_STATE_PDS_SIZEINFO2,
                          ppp_state->pds.size_info2);

      EMIT_MASK_SET(pres_pds_state_ptr0, false);
   }

   if (header->pres_pds_state_ptr1) {
      pvr_csb_write_value(buffer_ptr,
                          TA_STATE_PDS_VARYINGBASE,
                          ppp_state->pds.varying_base);
      EMIT_MASK_SET(pres_pds_state_ptr1, false);
   }

   /* We don't use pds_state_ptr2 (texture state programs) control word, but
    * this doesn't mean we need to set it to 0. This is because the hardware
    * runs the texture state program only when
    * ROGUE_TA_STATE_PDS_SIZEINFO1.pds_texturestatesize is non-zero.
    */
   assert(pvr_csb_unpack(&ppp_state->pds.size_info1, TA_STATE_PDS_SIZEINFO1)
             .pds_texturestatesize == 0);

   if (header->pres_pds_state_ptr3) {
      pvr_csb_write_value(buffer_ptr,
                          TA_STATE_PDS_UNIFORMDATABASE,
                          ppp_state->pds.uniform_state_data_base);
      EMIT_MASK_SET(pres_pds_state_ptr3, false);
   }

   if (header->pres_region_clip) {
      pvr_csb_write_value(buffer_ptr,
                          TA_REGION_CLIP0,
                          ppp_state->region_clipping.word0);
      pvr_csb_write_value(buffer_ptr,
                          TA_REGION_CLIP1,
                          ppp_state->region_clipping.word1);

      EMIT_MASK_SET(pres_region_clip, false);
   }

   if (header->pres_viewport) {
      const uint32_t viewports = MAX2(1, ppp_state->viewport_count);
      EMIT_MASK_SET(view_port_count, viewports);

      for (uint32_t i = 0; i < viewports; i++) {
         /* These don't have any definitions in the csbgen xml files and none
          * will be added.
          */
         *buffer_ptr++ = ppp_state->viewports[i].a0;
         *buffer_ptr++ = ppp_state->viewports[i].m0;
         *buffer_ptr++ = ppp_state->viewports[i].a1;
         *buffer_ptr++ = ppp_state->viewports[i].m1;
         *buffer_ptr++ = ppp_state->viewports[i].a2;
         *buffer_ptr++ = ppp_state->viewports[i].m2;

         EMIT_MASK_SET(view_port_count, EMIT_MASK_GET(view_port_count) - 1);
      }

      EMIT_MASK_SET(pres_viewport, false);
   }

   if (header->pres_wclamp) {
      pvr_csb_pack (buffer_ptr, TA_WCLAMP, wclamp) {
         wclamp.val = fui(1.0e-13f);
      }
      buffer_ptr += pvr_cmd_length(TA_WCLAMP);
      EMIT_MASK_SET(pres_wclamp, false);
   }

   if (header->pres_outselects) {
      pvr_csb_write_value(buffer_ptr, TA_OUTPUT_SEL, ppp_state->output_selects);
      EMIT_MASK_SET(pres_outselects, false);
   }

   if (header->pres_varying_word0) {
      pvr_csb_write_value(buffer_ptr,
                          TA_STATE_VARYING0,
                          ppp_state->varying_word[0]);
      EMIT_MASK_SET(pres_varying_word0, false);
   }

   if (header->pres_varying_word1) {
      pvr_csb_write_value(buffer_ptr,
                          TA_STATE_VARYING1,
                          ppp_state->varying_word[1]);
      EMIT_MASK_SET(pres_varying_word1, false);
   }

   /* We only emit this on the first draw of a render job to prevent us from
    * inheriting a non-zero value set elsewhere.
    */
   if (header->pres_varying_word2) {
      pvr_csb_write_value(buffer_ptr, TA_STATE_VARYING2, 0);
      EMIT_MASK_SET(pres_varying_word2, false);
   }

   if (header->pres_ppp_ctrl) {
      pvr_csb_write_value(buffer_ptr,
                          TA_STATE_PPP_CTRL,
                          ppp_state->ppp_control);
      EMIT_MASK_SET(pres_ppp_ctrl, false);
   }

   /* We only emit this on the first draw of a render job to prevent us from
    * inheriting a non-zero value set elsewhere.
    */
   if (header->pres_stream_out_size) {
      pvr_csb_write_value(buffer_ptr,
                          TA_STATE_STREAM_OUT0,
                          ppp_state->stream_out.so0);
      EMIT_MASK_SET(pres_stream_out_size, false);
   }

   if (header->pres_stream_out_program) {
      pvr_csb_write_value(buffer_ptr,
                          TA_STATE_STREAM_OUT1,
                          ppp_state->stream_out.so1);
      pvr_csb_write_value(buffer_ptr,
                          TA_STATE_STREAM_OUT2,
                          ppp_state->stream_out.so2);
      EMIT_MASK_SET(pres_stream_out_program, false);
   }

   assert(EMIT_MASK_IS_CLEAR);

#undef EMIT_MASK_GET
#undef EMIT_MASK_SET
#if !defined(NDEBUG)
#   undef EMIT_MASK_IS_CLEAR
#endif

   ppp_state_words_count = buffer_ptr - ppp_state_words;
   assert(ppp_state_words_count <= PVR_MAX_PPP_STATE_DWORDS);

   result =
      pvr_arch_cmd_buffer_alloc_mem(cmd_buffer,
                                    cmd_buffer->device->heaps.general_heap,
                                    PVR_DW_TO_BYTES(ppp_state_words_count),
                                    &pvr_bo);
   if (result != VK_SUCCESS)
      return result;

   memcpy(pvr_bo_suballoc_get_map_addr(pvr_bo),
          ppp_state_words,
          PVR_DW_TO_BYTES(ppp_state_words_count));

   pvr_csb_set_relocation_mark(control_stream);

   /* Write the VDM state update into the VDM control stream. */
   pvr_csb_emit (control_stream, VDMCTRL_PPP_STATE0, state0) {
      state0.word_count = ppp_state_words_count;
      state0.addrmsb = pvr_bo->dev_addr;
   }

   pvr_csb_emit (control_stream, VDMCTRL_PPP_STATE1, state1) {
      state1.addrlsb = pvr_bo->dev_addr;
   }

   pvr_csb_clear_relocation_mark(control_stream);

   if (emit_dbsc && cmd_buffer->vk.level == VK_COMMAND_BUFFER_LEVEL_SECONDARY) {
      struct pvr_deferred_cs_command cmd;

      if (deferred_secondary) {
         const uint32_t num_dwords = pvr_cmd_length(VDMCTRL_PPP_STATE0) +
                                     pvr_cmd_length(VDMCTRL_PPP_STATE1);
         uint32_t *vdm_state;

         pvr_csb_set_relocation_mark(control_stream);

         vdm_state = pvr_arch_csb_alloc_dwords(control_stream, num_dwords);
         if (!vdm_state) {
            result = pvr_csb_get_status(control_stream);
            return pvr_cmd_buffer_set_error_unwarned(cmd_buffer, result);
         }

         pvr_csb_clear_relocation_mark(control_stream);

         cmd = (struct pvr_deferred_cs_command){
            .type = PVR_DEFERRED_CS_COMMAND_TYPE_DBSC,
            .dbsc = {
               .state = ppp_state->depthbias_scissor_indices,
               .vdm_state = vdm_state,
            },
         };
      } else {
         cmd = (struct pvr_deferred_cs_command){
            .type = PVR_DEFERRED_CS_COMMAND_TYPE_DBSC2,
            .dbsc2 = {
               .state = ppp_state->depthbias_scissor_indices,
               .ppp_cs_bo = pvr_bo,
               .patch_offset = dbsc_patching_offset,
            },
         };
      }

      util_dynarray_append(&cmd_buffer->deferred_csb_commands, cmd);
   }

   state->emit_header = (struct ROGUE_TA_STATE_HEADER){ 0 };

   return VK_SUCCESS;
}

VkResult PVR_PER_ARCH(emit_xfb_sync_state)(
   struct pvr_cmd_buffer *const cmd_buffer,
   const struct pvr_program_info *pds_program_info)
{
   struct pvr_cmd_buffer_state *const state = &cmd_buffer->state;
   struct ROGUE_TA_STATE_HEADER header = state->emit_header;
   struct pvr_ppp_state *const ppp_state = &state->ppp_state;
   struct pvr_sub_cmd_gfx *sub_cmd;
   bool do_end_dummy_sub_cmd = false;
   uint32_t temp_size = pds_program_info->temp_size;
   VkResult result;

   if (!state->current_sub_cmd ||
       state->current_sub_cmd->type != PVR_SUB_CMD_TYPE_GRAPHICS) {
      result = pvr_arch_cmd_buffer_start_sub_cmd(cmd_buffer,
                                                 PVR_SUB_CMD_TYPE_GRAPHICS);
      if (result != VK_SUCCESS)
         return result;
      do_end_dummy_sub_cmd = true;
   }

   sub_cmd = &state->current_sub_cmd->gfx;

   memset(&state->emit_header, 0, sizeof(state->emit_header));
   state->emit_header.pres_stream_out_program = true;
   state->emit_header.pres_stream_out_size = true;

   pvr_csb_pack (&ppp_state->stream_out.so0, TA_STATE_STREAM_OUT0, stream_out) {
      stream_out.stream0_mem_output = false;
      stream_out.stream0_ta_output = false;
   }
   pvr_csb_pack (&ppp_state->stream_out.so1, TA_STATE_STREAM_OUT1, stream_out) {
      stream_out.sync = true;
      const uint32_t pds_data_size =
         PVR_DW_TO_BYTES(pds_program_info->pds_program.data_size);
      stream_out.pds_data_size =
         DIV_ROUND_UP(pds_data_size,
                      ROGUE_TA_STATE_STREAM_OUT1_PDS_DATA_SIZE_UNIT_SIZE);

      stream_out.pds_temp_size =
         DIV_ROUND_UP(PVR_DW_TO_BYTES(temp_size),
                      ROGUE_TA_STATE_STREAM_OUT1_PDS_TEMP_SIZE_UNIT_SIZE);
   }
   pvr_csb_pack (&ppp_state->stream_out.so2, TA_STATE_STREAM_OUT2, stream_out) {
      stream_out.pds_data_addr =
         PVR_DEV_ADDR(pds_program_info->pds_program.data_offset);
   }

   result = pvr_emit_ppp_state(cmd_buffer, sub_cmd);
   if (result != VK_SUCCESS)
      return result;

   state->emit_header = header;
   state->emit_header.pres_stream_out_program = false;
   state->emit_header.pres_stream_out_size = false;

   ppp_state->stream_out.so0 = 0;
   ppp_state->stream_out.so1 = 0;
   ppp_state->stream_out.so2 = 0;

   if (do_end_dummy_sub_cmd) {
      sub_cmd->empty_cmd = false;
      result = pvr_arch_cmd_buffer_end_sub_cmd(cmd_buffer);
      if (result != VK_SUCCESS)
         return result;
   }

   return VK_SUCCESS;
}

static inline bool pvr_ppp_dynamic_state_isp_faces_and_control_dirty(
   const BITSET_WORD *const dynamic_dirty)
{
   return BITSET_TEST(dynamic_dirty, MESA_VK_DYNAMIC_DS_DEPTH_COMPARE_OP) ||
          BITSET_TEST(dynamic_dirty, MESA_VK_DYNAMIC_DS_DEPTH_TEST_ENABLE) ||
          BITSET_TEST(dynamic_dirty, MESA_VK_DYNAMIC_DS_DEPTH_WRITE_ENABLE) ||
          BITSET_TEST(dynamic_dirty, MESA_VK_DYNAMIC_DS_STENCIL_COMPARE_MASK) ||
          BITSET_TEST(dynamic_dirty, MESA_VK_DYNAMIC_DS_STENCIL_REFERENCE) ||
          BITSET_TEST(dynamic_dirty, MESA_VK_DYNAMIC_DS_STENCIL_WRITE_MASK) ||
          BITSET_TEST(dynamic_dirty, MESA_VK_DYNAMIC_DS_STENCIL_OP) ||
          BITSET_TEST(dynamic_dirty, MESA_VK_DYNAMIC_RS_DEPTH_BIAS_ENABLE) ||
          BITSET_TEST(dynamic_dirty, MESA_VK_DYNAMIC_RS_LINE_WIDTH) ||
          BITSET_TEST(dynamic_dirty,
                      MESA_VK_DYNAMIC_RS_RASTERIZER_DISCARD_ENABLE) ||
          BITSET_TEST(dynamic_dirty,
                      MESA_VK_DYNAMIC_MS_RASTERIZATION_SAMPLES) ||
          BITSET_TEST(dynamic_dirty, MESA_VK_DYNAMIC_MS_SAMPLE_MASK);
}

static inline bool
pvr_ppp_state_update_required(const struct pvr_cmd_buffer *cmd_buffer)
{
   const BITSET_WORD *const dynamic_dirty =
      cmd_buffer->vk.dynamic_graphics_state.dirty;
   const struct pvr_cmd_buffer_state *const state = &cmd_buffer->state;
   const struct ROGUE_TA_STATE_HEADER *const header = &state->emit_header;

   /* For push constants we only need to worry if they are updated for the
    * fragment stage since we're only updating the pds programs used in the
    * fragment stage.
    */

   return header->pres_ppp_ctrl || header->pres_ispctl ||
          header->pres_ispctl_fb || header->pres_ispctl_ba ||
          header->pres_ispctl_bb || header->pres_ispctl_dbsc ||
          header->pres_pds_state_ptr0 || header->pres_pds_state_ptr1 ||
          header->pres_pds_state_ptr2 || header->pres_pds_state_ptr3 ||
          header->pres_region_clip || header->pres_viewport ||
          header->pres_wclamp || header->pres_outselects ||
          header->pres_varying_word0 || header->pres_varying_word1 ||
          header->pres_varying_word2 || header->pres_stream_out_program ||
          header->pres_stream_out_size || state->dirty.fragment_descriptors ||
          state->dirty.vis_test || state->dirty.gfx_pipeline_binding ||
          state->dirty.isp_userpass ||
          state->push_consts[PVR_STAGE_ALLOCATION_FRAGMENT].dirty ||
          pvr_ppp_dynamic_state_isp_faces_and_control_dirty(dynamic_dirty) ||
          BITSET_TEST(dynamic_dirty, MESA_VK_DYNAMIC_RS_DEPTH_BIAS_FACTORS) ||
          BITSET_TEST(dynamic_dirty, MESA_VK_DYNAMIC_RS_DEPTH_CLAMP_ENABLE) ||
          BITSET_TEST(dynamic_dirty, MESA_VK_DYNAMIC_VP_SCISSORS) ||
          BITSET_TEST(dynamic_dirty, MESA_VK_DYNAMIC_VP_SCISSOR_COUNT) ||
          BITSET_TEST(dynamic_dirty, MESA_VK_DYNAMIC_VP_VIEWPORTS) ||
          BITSET_TEST(dynamic_dirty, MESA_VK_DYNAMIC_VP_VIEWPORT_COUNT);
}

static VkResult
pvr_emit_dirty_ppp_state(struct pvr_cmd_buffer *const cmd_buffer,
                         struct pvr_sub_cmd_gfx *const sub_cmd)
{
   struct pvr_cmd_buffer_state *const state = &cmd_buffer->state;
   struct vk_dynamic_graphics_state *const dynamic_state =
      &cmd_buffer->vk.dynamic_graphics_state;
   const struct pvr_fragment_shader_state *fragment_state =
      pvr_gfx_fs_state(state);
   VkResult result;

   /* TODO: The emit_header will be dirty only if
    * pvr_arch_reset_graphics_dirty_state() was called before this (so when
    * command buffer begins recording or when it's reset). Otherwise it will
    * have been zeroed out by the previous pvr_emit_ppp_state(). We can probably
    * set a flag in there and check it here instead of checking the header.
    * Check if this is true and implement the flag.
    */
   if (!pvr_ppp_state_update_required(cmd_buffer))
      return VK_SUCCESS;

   if (state->dirty.gfx_pipeline_binding) {
      struct ROGUE_TA_STATE_ISPA ispa;

      pvr_setup_output_select(cmd_buffer);
      pvr_setup_isp_faces_and_control(cmd_buffer, &ispa);
      pvr_setup_triangle_merging_flag(cmd_buffer, &ispa);
   } else if (pvr_ppp_dynamic_state_isp_faces_and_control_dirty(
                 dynamic_state->dirty) ||
              state->dirty.isp_userpass || state->dirty.vis_test) {
      pvr_setup_isp_faces_and_control(cmd_buffer, NULL);
   }

   bool skip_fs = fragment_state->is_passthrough &&
                  !pvr_needs_fs_passthrough(dynamic_state);
   if (!dynamic_state->rs.rasterizer_discard_enable &&
       state->dirty.fragment_descriptors &&
       pvr_gfx_fs_state(state)->shader_bo &&
       !pvr_gfx_fs_data(state)->common.uses.empty && !skip_fs) {
      result = pvr_setup_fragment_state_pointers(cmd_buffer, sub_cmd);
      if (result != VK_SUCCESS)
         return result;
   }

   pvr_setup_isp_depth_bias_scissor_state(cmd_buffer);

   /* Viewports are also abused to implement FRONT_AND_BACK culling */
   if (BITSET_TEST(dynamic_state->dirty, MESA_VK_DYNAMIC_VP_VIEWPORTS) ||
       BITSET_TEST(dynamic_state->dirty, MESA_VK_DYNAMIC_VP_VIEWPORT_COUNT) ||
       BITSET_TEST(dynamic_state->dirty,
                   MESA_VK_DYNAMIC_IA_PRIMITIVE_TOPOLOGY) ||
       BITSET_TEST(dynamic_state->dirty, MESA_VK_DYNAMIC_RS_CULL_MODE)) {
      pvr_setup_viewport(cmd_buffer);
   }

   pvr_setup_ppp_control(cmd_buffer);

   /* The hardware doesn't have an explicit mode for this so we use a
    * negative viewport to make sure all triangles are culled out early.
    */
   switch (dynamic_state->ia.primitive_topology) {
   case VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST:
   case VK_PRIMITIVE_TOPOLOGY_TRIANGLE_STRIP:
   case VK_PRIMITIVE_TOPOLOGY_TRIANGLE_FAN:
   case VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST_WITH_ADJACENCY:
   case VK_PRIMITIVE_TOPOLOGY_TRIANGLE_STRIP_WITH_ADJACENCY:
      if (dynamic_state->rs.cull_mode == VK_CULL_MODE_FRONT_AND_BACK) {
         /* Shift the viewport out of the guard-band culling everything. */
         const uint32_t negative_vp_val = fui(-2.0f);

         state->ppp_state.viewports[0].a0 = negative_vp_val;
         state->ppp_state.viewports[0].m0 = 0;
         state->ppp_state.viewports[0].a1 = negative_vp_val;
         state->ppp_state.viewports[0].m1 = 0;
         state->ppp_state.viewports[0].a2 = negative_vp_val;
         state->ppp_state.viewports[0].m2 = 0;

         state->ppp_state.viewport_count = 1;

         state->emit_header.pres_viewport = true;
      }
      break;
   default:
      /* Points or lines shouldn't be culled out even in such case. */
      break;
   }

   pvr_arch_set_xfb_main_program_ppp_state(cmd_buffer);

   result = pvr_emit_ppp_state(cmd_buffer, sub_cmd);
   if (result != VK_SUCCESS)
      return result;

   if (state->gfx_pipeline &&
       fragment_state->pass_type == ROGUE_TA_PASSTYPE_DEPTH_FEEDBACK &&
       !skip_fs) {
      assert(state->current_sub_cmd->type == PVR_SUB_CMD_TYPE_GRAPHICS);
      state->current_sub_cmd->gfx.has_depth_feedback = true;
   }

   return VK_SUCCESS;
}

void pvr_arch_calculate_vertex_cam_size(const struct pvr_device_info *dev_info,
                                        const uint32_t vs_output_size,
                                        const bool raster_enable,
                                        uint32_t *const cam_size_out,
                                        uint32_t *const vs_max_instances_out)
{
   /* First work out the size of a vertex in the UVS and multiply by 4 for
    * column ordering.
    */
   const uint32_t uvs_vertex_vector_size_in_dwords =
      (vs_output_size + 1U + raster_enable * 4U) * 4U;
   const uint32_t vdm_cam_size =
      PVR_GET_FEATURE_VALUE(dev_info, vdm_cam_size, 32U);

   /* This is a proxy for 8XE. */
   if (PVR_HAS_FEATURE(dev_info, simple_internal_parameter_format) &&
       vdm_cam_size < 96U) {
      /* Comparisons are based on size including scratch per vertex vector. */
      if (uvs_vertex_vector_size_in_dwords < (14U * 4U)) {
         *cam_size_out = MIN2(31U, vdm_cam_size - 1U);
         *vs_max_instances_out = 16U;
      } else if (uvs_vertex_vector_size_in_dwords < (20U * 4U)) {
         *cam_size_out = 15U;
         *vs_max_instances_out = 16U;
      } else if (uvs_vertex_vector_size_in_dwords < (28U * 4U)) {
         *cam_size_out = 11U;
         *vs_max_instances_out = 12U;
      } else if (uvs_vertex_vector_size_in_dwords < (44U * 4U)) {
         *cam_size_out = 7U;
         *vs_max_instances_out = 8U;
      } else if (PVR_HAS_FEATURE(dev_info,
                                 simple_internal_parameter_format_v2) ||
                 uvs_vertex_vector_size_in_dwords < (64U * 4U)) {
         *cam_size_out = 7U;
         *vs_max_instances_out = 4U;
      } else {
         *cam_size_out = 3U;
         *vs_max_instances_out = 2U;
      }
   } else {
      /* Comparisons are based on size including scratch per vertex vector. */
      if (uvs_vertex_vector_size_in_dwords <= (32U * 4U)) {
         /* output size <= 27 + 5 scratch. */
         *cam_size_out = MIN2(95U, vdm_cam_size - 1U);
         *vs_max_instances_out = 0U;
      } else if (uvs_vertex_vector_size_in_dwords <= 48U * 4U) {
         /* output size <= 43 + 5 scratch */
         *cam_size_out = 63U;
         if (PVR_GET_FEATURE_VALUE(dev_info, uvs_vtx_entries, 144U) < 288U)
            *vs_max_instances_out = 16U;
         else
            *vs_max_instances_out = 0U;
      } else if (uvs_vertex_vector_size_in_dwords <= 64U * 4U) {
         /* output size <= 59 + 5 scratch. */
         *cam_size_out = 31U;
         if (PVR_GET_FEATURE_VALUE(dev_info, uvs_vtx_entries, 144U) < 288U)
            *vs_max_instances_out = 16U;
         else
            *vs_max_instances_out = 0U;
      } else {
         *cam_size_out = 15U;
         *vs_max_instances_out = 16U;
      }
   }
}

static void pvr_emit_dirty_vdm_state(struct pvr_cmd_buffer *const cmd_buffer,
                                     struct pvr_sub_cmd_gfx *const sub_cmd)
{
   /* FIXME: Assume all state is dirty for the moment. */
   struct pvr_device_info *const dev_info =
      &cmd_buffer->device->pdevice->dev_info;
   ASSERTED const uint32_t max_user_vertex_output_components =
      pvr_get_max_user_vertex_output_components(dev_info);
   struct ROGUE_VDMCTRL_VDM_STATE0 header = { pvr_cmd_header(
      VDMCTRL_VDM_STATE0) };
   struct vk_dynamic_graphics_state *const dynamic_state =
      &cmd_buffer->vk.dynamic_graphics_state;
   const VkProvokingVertexModeEXT provoking_vertex =
      dynamic_state->rs.provoking_vertex;
   const VkPrimitiveTopology topology = dynamic_state->ia.primitive_topology;
   const struct pvr_cmd_buffer_state *const state = &cmd_buffer->state;
   const pco_data *const vs_data = &state->gfx_pipeline->vs_data;
   struct pvr_csb *const csb = &sub_cmd->control_stream;
   uint32_t max_instances;
   uint32_t cam_size;

   /* CAM Calculations and HW state take vertex size aligned to DWORDS. */
   assert(vs_data->vs.vtxouts <= max_user_vertex_output_components);

   pvr_arch_calculate_vertex_cam_size(dev_info,
                                      vs_data->vs.vtxouts,
                                      true,
                                      &cam_size,
                                      &max_instances);

   pvr_csb_set_relocation_mark(csb);

   pvr_csb_emit (csb, VDMCTRL_VDM_STATE0, state0) {
      state0.cam_size = cam_size;

      if (state->draw_state.draw_indexed &&
          dynamic_state->ia.primitive_restart_enable) {
         state0.cut_index_enable = true;
         state0.cut_index_present = true;
      }

      if (provoking_vertex == VK_PROVOKING_VERTEX_MODE_LAST_VERTEX_EXT)
         state0.flatshade_control = ROGUE_VDMCTRL_FLATSHADE_CONTROL_VERTEX_2;
      else if (topology == VK_PRIMITIVE_TOPOLOGY_TRIANGLE_FAN)
         state0.flatshade_control = ROGUE_VDMCTRL_FLATSHADE_CONTROL_VERTEX_1;
      else
         state0.flatshade_control = ROGUE_VDMCTRL_FLATSHADE_CONTROL_VERTEX_0;

      /* If we've bound a different vertex buffer, or this draw-call requires
       * a different PDS attrib data-section from the last draw call (changed
       * base_instance) then we need to specify a new data section. This is
       * also the case if we've switched pipeline or attrib program as the
       * data-section layout will be different.
       */
      state0.vs_data_addr_present =
         state->dirty.gfx_pipeline_binding || state->dirty.vertex_bindings ||
         state->dirty.draw_base_instance || state->dirty.draw_variant;

      /* Need to specify new PDS Attrib program if we've bound a different
       * pipeline or we needed a different PDS Attrib variant for this
       * draw-call.
       */
      state0.vs_other_present = state->dirty.gfx_pipeline_binding ||
                                state->dirty.draw_variant;

      /* UVB_SCRATCH_SELECT_ONE with no rasterization is only valid when
       * stream output is enabled. We use UVB_SCRATCH_SELECT_FIVE because
       * Vulkan doesn't support stream output and the vertex position is
       * always emitted to the UVB.
       */
      if (state->xfb_state.is_active &&
          !pvr_gfx_fs_state(state)->shader_bo) {
         state0.uvs_scratch_size_select =
            ROGUE_VDMCTRL_UVS_SCRATCH_SIZE_SELECT_ONE;
      } else {
         state0.uvs_scratch_size_select =
            ROGUE_VDMCTRL_UVS_SCRATCH_SIZE_SELECT_FIVE;
      }

      header = state0;
   }

   if (header.cut_index_present) {
      pvr_csb_emit (csb, VDMCTRL_VDM_STATE1, state1) {
         state1.cut_index =
            vk_index_to_restart(state->index_buffer_binding.type);
      }
   }

   if (header.vs_data_addr_present) {
      pvr_csb_emit (csb, VDMCTRL_VDM_STATE2, state2) {
         state2.vs_pds_data_base_addr =
            PVR_DEV_ADDR(state->pds_vertex_attrib_offset);
      }
   }

   if (header.vs_other_present) {
      /*
       * Apple A8: vertex inputs and temporaries share one register window, sized by this field; registers past it
       * read and write nothing (r8 with a 2-unit window, 9.28)
       */
      const uint32_t usc_unified_store_size_in_bytes =
         (cmd_buffer->device->ws->features.apple_usc
             ? MAX2(vs_data->common.vtxins, vs_data->common.temps)
             : vs_data->common.vtxins)
         << 2;

      pvr_csb_emit (csb, VDMCTRL_VDM_STATE3, state3) {
         state3.vs_pds_code_base_addr =
            PVR_DEV_ADDR(state->pds_shader.code_offset);
      }

      pvr_csb_emit (csb, VDMCTRL_VDM_STATE4, state4) {
         state4.vs_output_size = vs_data->vs.vtxouts;
      }

      pvr_csb_emit (csb, VDMCTRL_VDM_STATE5, state5) {
         state5.vs_max_instances = max_instances;
         state5.vs_usc_common_size = 0U;
         state5.vs_usc_unified_size = DIV_ROUND_UP(
            usc_unified_store_size_in_bytes,
            ROGUE_VDMCTRL_VDM_STATE5_VS_USC_UNIFIED_SIZE_UNIT_SIZE);
         state5.vs_pds_temp_size =
            DIV_ROUND_UP(state->pds_shader.info->temps_required << 2,
                         ROGUE_VDMCTRL_VDM_STATE5_VS_PDS_TEMP_SIZE_UNIT_SIZE);
         state5.vs_pds_data_size = DIV_ROUND_UP(
            PVR_DW_TO_BYTES(state->pds_shader.info->data_size_in_dwords),
            ROGUE_VDMCTRL_VDM_STATE5_VS_PDS_DATA_SIZE_UNIT_SIZE);
      }
   }

   pvr_csb_clear_relocation_mark(csb);
}

static VkResult pvr_validate_draw_state(struct pvr_cmd_buffer *cmd_buffer)
{
   struct pvr_cmd_buffer_state *const state = &cmd_buffer->state;
   struct vk_dynamic_graphics_state *const dynamic_state =
      &cmd_buffer->vk.dynamic_graphics_state;
   const struct pvr_graphics_pipeline *const gfx_pipeline = state->gfx_pipeline;
   const pco_data *const vs_data = &gfx_pipeline->vs_data;
   const pco_data *const fs_data = pvr_gfx_fs_data(state);
   struct pvr_sub_cmd_gfx *sub_cmd;
   bool fstencil_writemask_zero;
   bool bstencil_writemask_zero;
   bool fstencil_keep;
   bool bstencil_keep;
   VkResult result;

   pvr_arch_cmd_buffer_start_sub_cmd(cmd_buffer, PVR_SUB_CMD_TYPE_GRAPHICS);

   result = pvr_arch_validate_xfb_state(cmd_buffer);
   if (result != VK_SUCCESS)
      return result;

   sub_cmd = &state->current_sub_cmd->gfx;
   sub_cmd->empty_cmd = false;
   sub_cmd->apple_draws++; /* apple-g4p: G4P_LAYERREPLAY's count of draws in the render */

   /* Determine pipeline depth/stencil usage. If a pipeline uses depth or
    * stencil testing, those attachments are using their loaded values, and
    * the loadOps cannot be optimized out.
    */
   /* Pipeline uses depth testing. */
   if (sub_cmd->depth_usage == PVR_DEPTH_STENCIL_USAGE_UNDEFINED &&
       dynamic_state->ds.depth.compare_op != VK_COMPARE_OP_ALWAYS) {
      sub_cmd->depth_usage = PVR_DEPTH_STENCIL_USAGE_NEEDED;
   }

   /* Pipeline uses stencil testing. */
   if (sub_cmd->stencil_usage == PVR_DEPTH_STENCIL_USAGE_UNDEFINED &&
       (dynamic_state->ds.stencil.front.op.compare != VK_COMPARE_OP_ALWAYS ||
        dynamic_state->ds.stencil.back.op.compare != VK_COMPARE_OP_ALWAYS)) {
      sub_cmd->stencil_usage = PVR_DEPTH_STENCIL_USAGE_NEEDED;
   }

   if (PVR_HAS_FEATURE(&cmd_buffer->device->pdevice->dev_info,
                       compute_overlap)) {
      uint32_t coefficient_size =
         DIV_ROUND_UP(fs_data->common.coeffs,
                      ROGUE_TA_STATE_PDS_SIZEINFO1_USC_VARYINGSIZE_UNIT_SIZE);

      if (coefficient_size >
          ROGUE_TA_STATE_PDS_SIZEINFO1_USC_VARYINGSIZE_MAX_SIZE)
         sub_cmd->disable_compute_overlap = true;
   }

   sub_cmd->frag_uses_atomic_ops |= fs_data->common.uses.atomics;
   sub_cmd->frag_has_side_effects |= fs_data->common.uses.side_effects;
   /*
    * apple-g4p (2026-12-31): a vertex program with a 2101-iteration loop and homes past r31 ran 2.46 s (robustness2
    * rgba32f.dontunroll.vertex_attribute_fetch.len_256 .vert: "TA did not finish" at the 2 s default), as compute
    * loops do (G4P_NOLOOPLONGJOB=1: not)
    */
   if ((vs_data->common.apple_has_loop || fs_data->common.apple_has_loop) && !g4p_opt(NOLOOPLONGJOB))
      sub_cmd->apple_has_loop = true;
   sub_cmd->frag_uses_texture_rw |= false;
   sub_cmd->vertex_uses_texture_rw |= false;

   sub_cmd->view_index_wanted |= vs_data->common.multiview;
   sub_cmd->view_index_wanted |= fs_data->common.multiview;

   sub_cmd->job.get_vis_results = state->vis_test_enabled;

   fstencil_keep =
      (dynamic_state->ds.stencil.front.op.fail == VK_STENCIL_OP_KEEP) &&
      (dynamic_state->ds.stencil.front.op.pass == VK_STENCIL_OP_KEEP);
   bstencil_keep =
      (dynamic_state->ds.stencil.back.op.fail == VK_STENCIL_OP_KEEP) &&
      (dynamic_state->ds.stencil.back.op.pass == VK_STENCIL_OP_KEEP);
   fstencil_writemask_zero = (dynamic_state->ds.stencil.front.write_mask == 0);
   bstencil_writemask_zero = (dynamic_state->ds.stencil.back.write_mask == 0);

   /* Set stencil modified flag if:
    * - Neither front nor back-facing stencil has a fail_op/pass_op of KEEP.
    * - Neither front nor back-facing stencil has a write_mask of zero.
    */
   if (!(fstencil_keep && bstencil_keep) &&
       !(fstencil_writemask_zero && bstencil_writemask_zero)) {
      sub_cmd->modifies_stencil = true;
   }

   /* Set depth modified flag if depth write is enabled. */
   if (dynamic_state->ds.depth.write_enable)
      sub_cmd->modifies_depth = true;

   /* If either the data or code changes for pds vertex attribs, regenerate the
    * data segment.
    */
   if (state->dirty.vertex_bindings || state->dirty.gfx_pipeline_binding ||
       state->dirty.draw_variant || state->dirty.draw_base_instance) {
      enum pvr_pds_vertex_attrib_program_type prog_type;
      const struct pvr_pds_attrib_program *program;

      if (state->draw_state.draw_indirect)
         prog_type = PVR_PDS_VERTEX_ATTRIB_PROGRAM_DRAW_INDIRECT;
      else if (state->draw_state.base_instance || state->apple_patch_draw)
         prog_type = PVR_PDS_VERTEX_ATTRIB_PROGRAM_BASE_INSTANCE;
      else
         prog_type = PVR_PDS_VERTEX_ATTRIB_PROGRAM_BASIC;

      program =
         &gfx_pipeline->shader_state.vertex.pds_attrib_programs[prog_type];
      state->pds_shader.info = &program->info;
      state->pds_shader.code_offset = program->program.code_offset;

      state->max_shared_regs =
         MAX2(state->max_shared_regs, pvr_calc_shared_regs_count(state));

      pvr_setup_vertex_buffers(cmd_buffer, gfx_pipeline);
   }

   state->dirty.vertex_descriptors = state->dirty.gfx_pipeline_binding;
   state->dirty.fragment_descriptors = state->dirty.vertex_descriptors;

   if (state->push_consts[PVR_STAGE_ALLOCATION_VERTEX_GEOMETRY].dirty) {
      result = pvr_cmd_upload_push_consts(cmd_buffer,
                                          PVR_STAGE_ALLOCATION_VERTEX_GEOMETRY);

      state->dirty.vertex_descriptors = true;
   }

   if (state->push_consts[PVR_STAGE_ALLOCATION_FRAGMENT].dirty) {
      result =
         pvr_cmd_upload_push_consts(cmd_buffer, PVR_STAGE_ALLOCATION_FRAGMENT);

      state->dirty.fragment_descriptors = true;
   }

   /* Account for dirty descriptor set. */
   /* TODO: It could be the case that there are no descriptors for a specific
    * stage, or that the update descriptors aren't active for a particular
    * stage. In such cases we could avoid regenerating the descriptor PDS
    * program.
    */
   state->dirty.vertex_descriptors |= state->dirty.gfx_desc_dirty;
   state->dirty.fragment_descriptors |= state->dirty.gfx_desc_dirty;

   if (BITSET_TEST(dynamic_state->dirty, MESA_VK_DYNAMIC_CB_BLEND_CONSTANTS) ||
       BITSET_TEST(dynamic_state->dirty, MESA_VK_DYNAMIC_RS_FRONT_FACE) ||
       /* the fs meta word's other states (2026-12-26: a change between two draws was not uploaded) */
       BITSET_TEST(dynamic_state->dirty, MESA_VK_DYNAMIC_MS_SAMPLE_MASK) ||
       BITSET_TEST(dynamic_state->dirty, MESA_VK_DYNAMIC_MS_ALPHA_TO_COVERAGE_ENABLE) ||
       BITSET_TEST(dynamic_state->dirty, MESA_VK_DYNAMIC_MS_ALPHA_TO_ONE_ENABLE) ||
       BITSET_TEST(dynamic_state->dirty, MESA_VK_DYNAMIC_MS_RASTERIZATION_SAMPLES) ||
       BITSET_TEST(dynamic_state->dirty,
                   MESA_VK_DYNAMIC_CB_COLOR_WRITE_ENABLES)) {
      state->dirty.fragment_descriptors = true;
   }

   const struct pvr_fragment_shader_state *const fragment_shader_state = pvr_gfx_fs_state(state);
   bool skip_fs = fragment_shader_state->is_passthrough &&
                  !pvr_needs_fs_passthrough(dynamic_state);

   result = pvr_flush_push_descriptors(cmd_buffer, &state->gfx_desc_state);
   if (result != VK_SUCCESS)
      return result;

   if (state->dirty.fragment_descriptors && !skip_fs) {
      result = pvr_setup_descriptor_mappings(
         cmd_buffer,
         PVR_STAGE_ALLOCATION_FRAGMENT,
         &pvr_gfx_fs_state(state)->descriptor_state,
         NULL,
         &state->pds_fragment_descriptor_data_offset);
      if (result != VK_SUCCESS) {
         mesa_loge("Could not setup fragment descriptor mappings.");
         return result;
      }
   }

   if (state->dirty.vertex_descriptors) {
      uint32_t pds_vertex_descriptor_data_offset;

      result = pvr_setup_descriptor_mappings(
         cmd_buffer,
         PVR_STAGE_ALLOCATION_VERTEX_GEOMETRY,
         &state->gfx_pipeline->shader_state.vertex.descriptor_state,
         NULL,
         &pds_vertex_descriptor_data_offset);
      if (result != VK_SUCCESS) {
         mesa_loge("Could not setup vertex descriptor mappings.");
         return result;
      }

      pvr_emit_dirty_pds_state(cmd_buffer,
                               sub_cmd,
                               pds_vertex_descriptor_data_offset);
   }

   pvr_emit_dirty_ppp_state(cmd_buffer, sub_cmd);
   pvr_emit_dirty_vdm_state(cmd_buffer, sub_cmd);

   vk_dynamic_graphics_state_clear_dirty(dynamic_state);
   state->dirty.gfx_desc_dirty = false;
   state->dirty.draw_base_instance = false;
   state->dirty.draw_variant = false;
   state->dirty.fragment_descriptors = false;
   state->dirty.gfx_pipeline_binding = false;
   state->dirty.isp_userpass = false;
   state->dirty.vertex_bindings = false;
   state->dirty.vis_test = false;

   return VK_SUCCESS;
}

static uint32_t pvr_get_hw_primitive_topology(VkPrimitiveTopology topology)
{
   switch (topology) {
   case VK_PRIMITIVE_TOPOLOGY_POINT_LIST:
      return ROGUE_VDMCTRL_PRIMITIVE_TOPOLOGY_POINT_LIST;
   case VK_PRIMITIVE_TOPOLOGY_LINE_LIST:
      return ROGUE_VDMCTRL_PRIMITIVE_TOPOLOGY_LINE_LIST;
   case VK_PRIMITIVE_TOPOLOGY_LINE_STRIP:
      return ROGUE_VDMCTRL_PRIMITIVE_TOPOLOGY_LINE_STRIP;
   case VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST:
      return ROGUE_VDMCTRL_PRIMITIVE_TOPOLOGY_TRI_LIST;
   case VK_PRIMITIVE_TOPOLOGY_TRIANGLE_STRIP:
      return ROGUE_VDMCTRL_PRIMITIVE_TOPOLOGY_TRI_STRIP;
   case VK_PRIMITIVE_TOPOLOGY_TRIANGLE_FAN:
      return ROGUE_VDMCTRL_PRIMITIVE_TOPOLOGY_TRI_FAN;
   case VK_PRIMITIVE_TOPOLOGY_LINE_LIST_WITH_ADJACENCY:
      return ROGUE_VDMCTRL_PRIMITIVE_TOPOLOGY_LINE_LIST_ADJ;
   case VK_PRIMITIVE_TOPOLOGY_LINE_STRIP_WITH_ADJACENCY:
      return ROGUE_VDMCTRL_PRIMITIVE_TOPOLOGY_LINE_STRIP_ADJ;
   case VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST_WITH_ADJACENCY:
      return ROGUE_VDMCTRL_PRIMITIVE_TOPOLOGY_TRI_LIST_ADJ;
   case VK_PRIMITIVE_TOPOLOGY_TRIANGLE_STRIP_WITH_ADJACENCY:
      return ROGUE_VDMCTRL_PRIMITIVE_TOPOLOGY_TRI_STRIP_ADJ;
   case VK_PRIMITIVE_TOPOLOGY_PATCH_LIST:
      return ROGUE_VDMCTRL_PRIMITIVE_TOPOLOGY_PATCH_LIST;
   default:
      UNREACHABLE("Undefined primitive topology");
   }
}

/* TODO: Rewrite this in terms of ALIGN_POT() and pvr_cmd_length(). */
/* Aligned to 128 bit for PDS loads / stores */
#define DUMMY_VDM_CONTROL_STREAM_BLOCK_SIZE 8

static VkResult
pvr_write_draw_indirect_vdm_stream(struct pvr_cmd_buffer *cmd_buffer,
                                   struct pvr_csb *const csb,
                                   pvr_dev_addr_t idx_buffer_addr,
                                   uint32_t idx_stride,
                                   struct ROGUE_VDMCTRL_INDEX_LIST0 *list_hdr,
                                   struct pvr_buffer *buffer,
                                   VkDeviceSize offset,
                                   uint32_t count,
                                   uint32_t stride)
{
   struct pvr_pds_drawindirect_program pds_prog = { 0 };
   uint32_t word0;

   /* Draw indirect always has index offset and instance count. */
   list_hdr->index_offset_present = true;
   list_hdr->index_instance_count_present = true;

   pvr_cmd_pack(VDMCTRL_INDEX_LIST0)(&word0, list_hdr);

   pds_prog.support_base_instance = true;
   pds_prog.arg_buffer = buffer->dev_addr.addr + offset;
   pds_prog.index_buffer = idx_buffer_addr.addr;
   pds_prog.index_block_header = word0;
   pds_prog.index_stride = idx_stride;
   pds_prog.num_views = 1U;

   /* TODO: See if we can pre-upload the code section of all the pds programs
    * and reuse them here.
    */
   /* Generate and upload the PDS programs (code + data). */
   for (uint32_t i = 0U; i < count; i++) {
      const struct pvr_device_info *dev_info =
         &cmd_buffer->device->pdevice->dev_info;
      struct pvr_cmd_buffer_state *state = &cmd_buffer->state;
      struct pvr_suballoc_bo *dummy_bo;
      struct pvr_suballoc_bo *pds_bo;
      uint32_t *dummy_stream;
      uint32_t *pds_base;
      uint32_t pds_size;
      VkResult result;

      /* TODO: Move this outside the loop and allocate all of them in one go? */
      result =
         pvr_arch_cmd_buffer_alloc_mem(cmd_buffer,
                                       cmd_buffer->device->heaps.general_heap,
                                       DUMMY_VDM_CONTROL_STREAM_BLOCK_SIZE,
                                       &dummy_bo);
      if (result != VK_SUCCESS)
         return result;

      pds_prog.increment_draw_id = (i != 0);
      pds_prog.index_list_addr_buffer = dummy_bo->dev_addr.addr;

      if (state->draw_state.draw_indexed) {
         pvr_pds_generate_draw_elements_indirect(&pds_prog,
                                                 0,
                                                 PDS_GENERATE_SIZES,
                                                 dev_info);
      } else {
         pvr_pds_generate_draw_arrays_indirect(&pds_prog,
                                               0,
                                               PDS_GENERATE_SIZES,
                                               dev_info);
      }

      pds_size = PVR_DW_TO_BYTES(pds_prog.program.data_size_aligned +
                                 pds_prog.program.code_size_aligned);

      result = pvr_arch_cmd_buffer_alloc_mem(cmd_buffer,
                                             cmd_buffer->device->heaps.pds_heap,
                                             pds_size,
                                             &pds_bo);
      if (result != VK_SUCCESS)
         return result;

      pds_base = pvr_bo_suballoc_get_map_addr(pds_bo);
      memcpy(pds_base,
             pds_prog.program.code,
             PVR_DW_TO_BYTES(pds_prog.program.code_size_aligned));

      if (state->draw_state.draw_indexed) {
         pvr_pds_generate_draw_elements_indirect(
            &pds_prog,
            pds_base + pds_prog.program.code_size_aligned,
            PDS_GENERATE_DATA_SEGMENT,
            dev_info);
      } else {
         pvr_pds_generate_draw_arrays_indirect(
            &pds_prog,
            pds_base + pds_prog.program.code_size_aligned,
            PDS_GENERATE_DATA_SEGMENT,
            dev_info);
      }

      pvr_csb_set_relocation_mark(csb);

      pvr_csb_emit (csb, VDMCTRL_PDS_STATE0, state0) {
         state0.usc_target = ROGUE_VDMCTRL_USC_TARGET_ANY;

         state0.pds_temp_size =
            DIV_ROUND_UP(PVR_DW_TO_BYTES(pds_prog.program.temp_size_aligned),
                         ROGUE_VDMCTRL_PDS_STATE0_PDS_TEMP_SIZE_UNIT_SIZE);

         state0.pds_data_size =
            DIV_ROUND_UP(PVR_DW_TO_BYTES(pds_prog.program.data_size_aligned),
                         ROGUE_VDMCTRL_PDS_STATE0_PDS_DATA_SIZE_UNIT_SIZE);
      }

      pvr_csb_emit (csb, VDMCTRL_PDS_STATE1, state1) {
         const uint32_t data_offset =
            pds_bo->dev_addr.addr +
            PVR_DW_TO_BYTES(pds_prog.program.code_size_aligned) -
            cmd_buffer->device->heaps.pds_heap->base_addr.addr;

         state1.pds_data_addr = PVR_DEV_ADDR(data_offset);
         state1.sd_type = ROGUE_VDMCTRL_SD_TYPE_PDS;
         state1.sd_next_type = ROGUE_VDMCTRL_SD_TYPE_NONE;
      }

      pvr_csb_emit (csb, VDMCTRL_PDS_STATE2, state2) {
         const uint32_t code_offset =
            pds_bo->dev_addr.addr -
            cmd_buffer->device->heaps.pds_heap->base_addr.addr;

         state2.pds_code_addr = PVR_DEV_ADDR(code_offset);
      }

      pvr_csb_clear_relocation_mark(csb);

      /* We don't really need to set the relocation mark since the following
       * state update is just one emit but let's be nice and use it.
       */
      pvr_csb_set_relocation_mark(csb);

      /* Sync task to ensure the VDM doesn't start reading the dummy blocks
       * before they are ready.
       */
      pvr_csb_emit (csb, VDMCTRL_INDEX_LIST0, list0) {
         list0.primitive_topology = ROGUE_VDMCTRL_PRIMITIVE_TOPOLOGY_TRI_LIST;
      }

      pvr_csb_clear_relocation_mark(csb);

      dummy_stream = pvr_bo_suballoc_get_map_addr(dummy_bo);

      /* For indexed draw cmds fill in the dummy's header (as it won't change
       * based on the indirect args) and increment by the in-use size of each
       * dummy block.
       */
      if (!state->draw_state.draw_indexed) {
         dummy_stream[0] = word0;
         dummy_stream += 4;
      } else {
         dummy_stream += 5;
      }

      /* clang-format off */
      pvr_csb_pack (dummy_stream, VDMCTRL_STREAM_RETURN, word);
      /* clang-format on */

      pvr_csb_set_relocation_mark(csb);

      /* Stream link to the first dummy which forces the VDM to discard any
       * prefetched (dummy) control stream.
       */
      pvr_csb_emit (csb, VDMCTRL_STREAM_LINK0, link) {
         link.with_return = true;
         link.link_addrmsb = dummy_bo->dev_addr;
      }

      pvr_csb_emit (csb, VDMCTRL_STREAM_LINK1, link) {
         link.link_addrlsb = dummy_bo->dev_addr;
      }

      pvr_csb_clear_relocation_mark(csb);

      /* Point the pds program to the next argument buffer and the next VDM
       * dummy buffer.
       */
      pds_prog.arg_buffer += stride;
   }

   return VK_SUCCESS;
}

#undef DUMMY_VDM_CONTROL_STREAM_BLOCK_SIZE

static void pvr_emit_vdm_index_list(struct pvr_cmd_buffer *cmd_buffer,
                                    struct pvr_sub_cmd_gfx *const sub_cmd,
                                    VkPrimitiveTopology topology,
                                    uint32_t index_offset,
                                    uint32_t first_index,
                                    uint32_t index_count,
                                    uint32_t instance_count,
                                    struct pvr_buffer *buffer,
                                    VkDeviceSize offset,
                                    uint32_t count,
                                    uint32_t stride)
{
   struct pvr_cmd_buffer_state *state = &cmd_buffer->state;

   const pco_data *const vs_data = &state->gfx_pipeline->vs_data;
   struct ROGUE_VDMCTRL_INDEX_LIST0 list_hdr = { pvr_cmd_header(
      VDMCTRL_INDEX_LIST0) };
   pvr_dev_addr_t index_buffer_addr = PVR_DEV_ADDR_INVALID;
   struct pvr_csb *const csb = &sub_cmd->control_stream;
   unsigned int index_stride = 0;

   list_hdr.primitive_topology = pvr_get_hw_primitive_topology(topology);

   /* firstInstance is not handled here in the VDM state, it's implemented as
    * an addition in the PDS vertex fetch using
    * PVR_PDS_CONST_MAP_ENTRY_TYPE_BASE_INSTANCE entry type.
    */

   list_hdr.index_count_present = true;

   if (instance_count > 1 || state->apple_patch_draw)
      list_hdr.index_instance_count_present = true;

   if (index_offset || state->apple_patch_draw)
      list_hdr.index_offset_present = true;

   if (state->draw_state.draw_indexed) {
      list_hdr.index_size =
         pvr_vdmctrl_index_size_from_type(state->index_buffer_binding.type);
      index_stride = vk_index_type_to_bytes(state->index_buffer_binding.type);

      index_buffer_addr = PVR_DEV_ADDR_OFFSET(
         state->index_buffer_binding.buffer->dev_addr,
         state->index_buffer_binding.offset + first_index * index_stride);

      list_hdr.index_addr_present = true;
      list_hdr.index_base_addrmsb = index_buffer_addr;
   }

   list_hdr.degen_cull_enable =
      PVR_HAS_FEATURE(&cmd_buffer->device->pdevice->dev_info,
                      vdm_degenerate_culling) &&
      !vs_data->common.uses.side_effects;

   if (state->draw_state.draw_indirect) {
      assert(buffer);
      pvr_write_draw_indirect_vdm_stream(cmd_buffer,
                                         csb,
                                         index_buffer_addr,
                                         index_stride,
                                         &list_hdr,
                                         buffer,
                                         offset,
                                         count,
                                         stride);
      return;
   }

   pvr_csb_set_relocation_mark(csb);

   pvr_csb_emit (csb, VDMCTRL_INDEX_LIST0, list0) {
      list0 = list_hdr;
   }

   if (list_hdr.index_addr_present) {
      pvr_csb_emit (csb, VDMCTRL_INDEX_LIST1, list1) {
         list1.index_base_addrlsb = index_buffer_addr;
      }
   }

   if (list_hdr.index_count_present) {
      pvr_csb_emit (csb, VDMCTRL_INDEX_LIST2, list2) {
         list2.index_count = index_count;
      }
   }

   if (list_hdr.index_instance_count_present) {
      pvr_csb_emit (csb, VDMCTRL_INDEX_LIST3, list3) {
         list3.instance_count = instance_count - 1;
      }
   }

   if (list_hdr.index_offset_present) {
      pvr_csb_emit (csb, VDMCTRL_INDEX_LIST4, list4) {
         list4.index_offset = index_offset;
      }
   }

   pvr_csb_clear_relocation_mark(csb);
   if (state->apple_patch_draw && !csb->status)
      state->apple_patch_list = (uint32_t *)csb->next - (list_hdr.index_addr_present ? 5 : 4);
}

/*
 * apple-g4p (9.69): draws with a pipeline whose shader is the A8 stand-in are skipped: the stand-in hung renders with
 * many varyings / transform feedback, and under Zink a lost device ends the process. G4P_STUBDRAW=1 draws them.
 */
static bool apple_skip_stub_draw(struct pvr_cmd_buffer *cmd_buffer)
{
   const struct pvr_graphics_pipeline *p = cmd_buffer->state.gfx_pipeline;
   if (!cmd_buffer->device->ws->features.apple_usc || g4p_opt(STUBDRAW))
      return false;
   if (!p || !p->apple_stub)
      return false;
   pvr_g4p_not_done("draws with a pipeline the A8 cannot encode yet are skipped");
   pvr_g4p_stub_skips++; /* apple-g4p (2026-12-03): seen by the vk_meta variant probe (rogue/pvr_g4p_meta.c) */
   return true;
}

/*
 * VK_EXT_primitives_generated_query (apple-g4p, 9.69): the primitives a draw of @count vertices generates, from the
 * topology (no primitive restart accounting: deqp's queries draw without it)
 */
static uint64_t apple_topo_prims(VkPrimitiveTopology topo, uint32_t count)
{
   uint64_t n;

   switch (topo) {
   case VK_PRIMITIVE_TOPOLOGY_POINT_LIST: n = count; break;
   case VK_PRIMITIVE_TOPOLOGY_LINE_LIST: n = count / 2; break;
   case VK_PRIMITIVE_TOPOLOGY_LINE_STRIP: n = count >= 2 ? count - 1 : 0; break;
   case VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST: n = count / 3; break;
   case VK_PRIMITIVE_TOPOLOGY_TRIANGLE_STRIP:
   case VK_PRIMITIVE_TOPOLOGY_TRIANGLE_FAN: n = count >= 3 ? count - 2 : 0; break;
   case VK_PRIMITIVE_TOPOLOGY_LINE_LIST_WITH_ADJACENCY: n = count / 4; break;
   case VK_PRIMITIVE_TOPOLOGY_LINE_STRIP_WITH_ADJACENCY: n = count >= 4 ? count - 3 : 0; break;
   case VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST_WITH_ADJACENCY: n = count / 6; break;
   case VK_PRIMITIVE_TOPOLOGY_TRIANGLE_STRIP_WITH_ADJACENCY: n = count >= 6 ? (count - 4) / 2 : 0; break;
   default: n = 0; break;
   }
   return n;
}

static void apple_count_prims(struct pvr_cmd_buffer *cmd_buffer, uint32_t count, uint32_t instances)
{
   if (!cmd_buffer->device->ws->features.apple_usc)
      return;
   cmd_buffer->state.xfb_state.apple_gen +=
      apple_topo_prims(cmd_buffer->vk.dynamic_graphics_state.ia.primitive_topology, count) * instances;
}

/*
 * apple-g4p (9.69): an active transform feedback draw of a list topology that does not fit its buffers: the primitives
 * that fit, how many vertices (Vulkan captures those and drops the rest; the whole draw went to scratch). 0 when the
 * draw fits, is instanced or no list.
 */
static uint32_t apple_xfb_fit(struct pvr_cmd_buffer *cmd_buffer, uint32_t count, uint32_t instances)
{
   struct pvr_cmd_buffer_state *state = &cmd_buffer->state;
   struct pvr_cmd_buffer_xfb_state *xs = &state->xfb_state;

   /* (a session with records: the bytes before the draw are known at submission only) */
   if (!cmd_buffer->device->ws->features.apple_usc || !state->gfx_pipeline || !xs->apple_active || instances > 1 ||
       xs->apple_rec_xfb)
      return 0;
   const nir_xfb_info *xi = state->gfx_pipeline->vs_data.vs.xfb_info;
   if (!xi)
      return 0;
   const VkPrimitiveTopology topo = cmd_buffer->vk.dynamic_graphics_state.ia.primitive_topology;
   const uint32_t vpp = topo == VK_PRIMITIVE_TOPOLOGY_POINT_LIST  ? 1
                        : topo == VK_PRIMITIVE_TOPOLOGY_LINE_LIST ? 2
                        : topo == VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST ? 3 : 0;
   if (!vpp)
      return 0;
   uint64_t fit = count / vpp;
   for (unsigned b = 0; b < MIN2(PVR_XFB_MAX_BUFFERS, 4); b++) {
      const struct pvr_xfb_binding *bd = &xs->bindings[b];
      const uint64_t stride = xi->buffers[b].stride;
      if (!(xi->buffers_written & (1u << b)) || !stride || !bd->buffer_addr.addr)
         continue;
      const uint64_t cap = bd->buffer_limit.addr > bd->buffer_addr.addr ? bd->buffer_limit.addr - bd->buffer_addr.addr : 0;
      const uint64_t room = cap > xs->apple_written[b] ? cap - xs->apple_written[b] : 0;
      fit = MIN2(fit, room / (vpp * stride));
   }
   return fit < count / vpp ? (uint32_t)fit * vpp : 0;
}

/*
 * apple-g4p (9.69): a draw with a capturing pipeline whose vertex indices the driver cannot bound (indexed draws: the
 * index values): every record to one scratch record (vertex count 0, index limit 0). Not captured.
 */
static void apple_xfb_sink(struct pvr_cmd_buffer *cmd_buffer)
{
   struct pvr_cmd_buffer_state *state = &cmd_buffer->state;
   struct pvr_cmd_buffer_xfb_state *xs = &state->xfb_state;

   if (!cmd_buffer->device->ws->features.apple_usc || !state->gfx_pipeline)
      return;
   const nir_xfb_info *xi = state->gfx_pipeline->vs_data.vs.xfb_info;
   if (!xi)
      return;
   uint64_t size = 64;
   for (unsigned b = 0; b < MIN2(PVR_XFB_MAX_BUFFERS, 4); b++)
      size = MAX2(size, xi->buffers[b].stride + 16);
   struct pvr_suballoc_bo *scratch;
   if (pvr_arch_cmd_buffer_alloc_mem(cmd_buffer, cmd_buffer->device->heaps.general_heap, size, &scratch) != VK_SUCCESS)
      return;
   uint32_t blk[12] = { 0 };
   for (unsigned b = 0; b < 4; b++) {
      blk[2 * b] = (uint32_t)scratch->dev_addr.addr;
      blk[2 * b + 1] = (uint32_t)(scratch->dev_addr.addr >> 32);
   }
   if (xs->apple_active)
      pvr_g4p_not_done("transform feedback of an indexed draw is not captured");
   update_push_constants(&state->push_consts[PVR_STAGE_ALLOCATION_VERTEX_GEOMETRY], PVR_APPLE_XFB_OFFSET,
                         PVR_APPLE_XFB_SIZE, blk);
}

/*
 * apple-g4p: where the records of a vertex shader's captured draw go, once the bytes captured before it are known (its
 * session has records): what apple_xfb_draw does at record time. A list that does not fit is not captured at all.
 */
static void pvr_apple_vsxfb_fixup_fn(const struct pvr_apple_gsxfb_fixup *f)
{
   struct pvr_apple_xfb_rec *r = f->rec;
   const uint32_t inst = MAX2(f->instances, 1), vpp = f->xfb_vpp;
   const uint64_t prims = f->static_prims;
   uint64_t fit = prims, could = prims * inst;

   for (unsigned b = 0; b < 4; b++) {
      if (!f->xfb_stride[b])
         continue;
      const uint64_t before = pvr_apple_xfb_rec_bytes(r->prev_xfb, b);
      const uint64_t room = f->xfb_room[b] > before ? f->xfb_room[b] - before : 0;
      could = MIN2(could, room / ((uint64_t)vpp * f->xfb_stride[b]));
      /* the shader stores a list's incomplete last primitive too */
      const uint64_t recs = f->strip_mode ? prims * vpp : f->vertices;
      if (recs * inst * f->xfb_stride[b] > room)
         fit = f->strip_mode && inst == 1 ? MIN2(fit, room / ((uint64_t)vpp * f->xfb_stride[b])) : 0;
   }
   for (unsigned b = 0; b < 4; b++) {
      const uint64_t before = pvr_apple_xfb_rec_bytes(r->prev_xfb, b);
      uint64_t base = fit ? f->xfb_addr[b] + before : f->scratch;

      r->written[b] = before + fit * inst * vpp * f->xfb_stride[b];
      if (!f->xfb_stride[b])
         continue;
      if (!f->strip_mode)
         base -= (uint64_t)f->first * f->xfb_stride[b];
      f->blk[2 * b] = (uint32_t)base;
      f->blk[2 * b + 1] = (uint32_t)(base >> 32);
   }
   f->blk[10] = f->strip_mode | (uint32_t)MIN2(fit, 0x3fffffffu) << 2;
   r->prims = fit * inst;
   r->needed = prims * inst;
   if (fit * inst < could) /* (past the buffer's end nothing is captured: as it should be) */
      pvr_g4p_not_done("transform feedback overflow in a resumed capture: %" PRIu64 " of %" PRIu64
                       " primitives that fit are lost", could - fit * inst, could);
}

static struct pvr_apple_xfb_rec *pvr_apple_xfb_rec_add(struct pvr_cmd_buffer *cmd_buffer, bool xfb);

/* after the draw's push constants were uploaded: its fixup, when apple_xfb_draw left it to the submission */
static void apple_xfb_draw_late(struct pvr_cmd_buffer *cmd_buffer, struct pvr_apple_gsxfb_fixup *fx)
{
   const struct pvr_push_constants *pc = &cmd_buffer->state.push_consts[PVR_STAGE_ALLOCATION_VERTEX_GEOMETRY];

   if (!fx->fn || !pc->apple_map)
      return;
   fx->rec = pvr_apple_xfb_rec_add(cmd_buffer, true);
   fx->blk = (uint32_t *)((uint8_t *)pc->apple_map + PVR_APPLE_XFB_OFFSET);
   if (fx->rec)
      util_dynarray_append(&cmd_buffer->state.current_sub_cmd->gfx.apple_gsxfb_fixups, *fx);
}

/*
 * apple-g4p (9.69): a draw while capturing (software transform feedback, pco_nir.c apple_lower_xfb_sysvals): the
 * vertex stage's push-constant block (PVR_APPLE_XFB_OFFSET) gets each buffer's record base for this draw, the first
 * vertex folded in (the shader adds hardware vertex index x stride), and the vertex count; then the bytes written
 * advance. A draw whose records do not fit is split before (apple_xfb_fit()) or, a strip, capped; an instanced one
 * stores into scratch memory instead (nothing captured). ES 3.0 allows only non-indexed draws while capturing.
 */
static void apple_xfb_draw(struct pvr_cmd_buffer *cmd_buffer, uint32_t first, uint32_t count, uint32_t instances,
                           struct pvr_apple_gsxfb_fixup *late)
{
   struct pvr_cmd_buffer_state *state = &cmd_buffer->state;
   struct pvr_cmd_buffer_xfb_state *xs = &state->xfb_state;
   if (g4p_opt(XFBDBG))
      mesa_loge("g4p: xfb hook active %d pipeline %p", xs->apple_active, (void *)state->gfx_pipeline);
   if (!cmd_buffer->device->ws->features.apple_usc || !state->gfx_pipeline)
      return;
   const nir_xfb_info *xi = state->gfx_pipeline->vs_data.vs.xfb_info;
   if (!xi)
      return;
   /*
    * a capturing pipeline drawn while transform feedback is inactive (deqp's comparison render): its vertex shader
    * stores anyway, so the records go to scratch memory (with a zero block they faulted at address 0)
    */
   const bool active = xs->apple_active;
   uint32_t blk[12] = { 0 };
   bool captured = false;
   /* whole primitives only (GL): a draw of 64 triangle-list vertices writes 63 records */
   const VkPrimitiveTopology topo = cmd_buffer->vk.dynamic_graphics_state.ia.primitive_topology;
   /* 9.69: strips and fans captured as separate primitives (pco_nir.c apple_lower_xfb_sysvals) */
   const uint32_t strip_mode = topo == VK_PRIMITIVE_TOPOLOGY_LINE_STRIP     ? 1
                               : topo == VK_PRIMITIVE_TOPOLOGY_TRIANGLE_STRIP ? 2
                               : topo == VK_PRIMITIVE_TOPOLOGY_TRIANGLE_FAN   ? 3
                                                                              : 0;
   const uint32_t vpp = topo == VK_PRIMITIVE_TOPOLOGY_POINT_LIST ? 1
                        : topo == VK_PRIMITIVE_TOPOLOGY_LINE_LIST || strip_mode == 1 ? 2 : 3;
   /* records a draw writes per instance: list vertices (whole primitives counted), or strip primitives x vertices */
   const uint64_t strip_prims = strip_mode ? apple_topo_prims(topo, count) : 0;
   const uint32_t whole = strip_mode ? (uint32_t)(strip_prims * vpp) : count - count % vpp;
   const uint32_t written_recs = strip_mode ? whole : count;
   /*
    * strips: the primitives that fit every buffer (one instance; Vulkan captures those and drops the rest, the
    * shader stores primitives below this cap only)
    */
   uint64_t strip_cap = strip_prims;
   if (strip_mode && active && instances <= 1) {
      for (unsigned b = 0; b < MIN2(PVR_XFB_MAX_BUFFERS, 4); b++) {
         const struct pvr_xfb_binding *bd = &xs->bindings[b];
         const uint64_t stride = xi->buffers[b].stride;
         if (!(xi->buffers_written & (1u << b)) || !stride || !bd->buffer_addr.addr)
            continue;
         const uint64_t cap = bd->buffer_limit.addr > bd->buffer_addr.addr ? bd->buffer_limit.addr - bd->buffer_addr.addr : 0;
         const uint64_t room = cap > xs->apple_written[b] ? cap - xs->apple_written[b] : 0;
         strip_cap = MIN2(strip_cap, room / (vpp * stride));
      }
   }
   const uint64_t n_inst = MAX2(instances, 1);
   if (active && xs->apple_rec_xfb) {
      uint64_t need = 0;
      for (unsigned b = 0; b < MIN2(PVR_XFB_MAX_BUFFERS, 4); b++) {
         const struct pvr_xfb_binding *bd = &xs->bindings[b];
         const uint64_t cap = bd->buffer_limit.addr > bd->buffer_addr.addr ? bd->buffer_limit.addr - bd->buffer_addr.addr : 0;
         if (!(xi->buffers_written & (1u << b)) || !xi->buffers[b].stride || !bd->buffer_addr.addr)
            continue;
         late->xfb_stride[b] = xi->buffers[b].stride;
         late->xfb_addr[b] = bd->buffer_addr.addr + xs->apple_written[b];
         late->xfb_room[b] = cap > xs->apple_written[b] ? cap - xs->apple_written[b] : 0;
         need = MAX2(need, (uint64_t)MAX2(written_recs, 1) * n_inst * late->xfb_stride[b]);
      }
      struct pvr_suballoc_bo *scratch;
      if (pvr_arch_cmd_buffer_alloc_mem(cmd_buffer, cmd_buffer->device->heaps.general_heap, MAX2(need, 64), &scratch) !=
          VK_SUCCESS)
         return;
      late->fn = pvr_apple_vsxfb_fixup_fn;
      late->scratch = scratch->dev_addr.addr;
      late->first = first;
      late->vertices = written_recs;
      late->instances = instances;
      late->strip_mode = strip_mode;
      late->static_prims = strip_mode ? strip_prims : count / vpp;
      late->xfb_vpp = vpp;
      blk[8] = count;
      blk[9] = count ? first + count - 1 : 0;
      blk[11] = first;
      update_push_constants(&state->push_consts[PVR_STAGE_ALLOCATION_VERTEX_GEOMETRY], PVR_APPLE_XFB_OFFSET,
                            PVR_APPLE_XFB_SIZE, blk);
      return;
   }
   for (unsigned b = 0; b < MIN2(PVR_XFB_MAX_BUFFERS, 4); b++) {
      const struct pvr_xfb_binding *bd = &xs->bindings[b];
      const uint64_t stride = xi->buffers[b].stride;
      if (!(xi->buffers_written & (1u << b)) || !stride || (active && !bd->buffer_addr.addr))
         continue;
      /*
       * the shader writes a record for every vertex (the tail of an incomplete primitive too): room for all of them,
       * the counter advances by the whole primitives (the tail is overwritten by the next draw)
       */
      const bool partial = strip_mode && active && instances <= 1 && strip_cap < strip_prims;
      const uint64_t need = partial ? strip_cap * vpp * stride : (uint64_t)MAX2(written_recs, 1) * n_inst * stride;
      const uint64_t used = partial ? need : (uint64_t)whole * n_inst * stride;
      const uint64_t cap = bd->buffer_limit.addr > bd->buffer_addr.addr ? bd->buffer_limit.addr - bd->buffer_addr.addr : 0;
      const uint64_t room = cap > xs->apple_written[b] ? cap - xs->apple_written[b] : 0;
      uint64_t base = bd->buffer_addr.addr + xs->apple_written[b];
      if (!active || need > room) {
         struct pvr_suballoc_bo *scratch;
         if (pvr_arch_cmd_buffer_alloc_mem(cmd_buffer, cmd_buffer->device->heaps.general_heap, need, &scratch) != VK_SUCCESS)
            continue;
         base = scratch->dev_addr.addr;
         /* nothing more fits: as it should be; room for a primitive: an instanced draw, whose first ones are lost */
         if (active && room >= vpp * stride)
            pvr_g4p_not_done("transform feedback overflow of a draw of %u instances: the primitives that fit are lost",
                             instances);
      } else {
         xs->apple_written[b] += used;
         captured = true;
      }
      if (!strip_mode)
         base -= (uint64_t)first * stride;
      blk[2 * b] = (uint32_t)base;
      blk[2 * b + 1] = (uint32_t)(base >> 32);
   }
   blk[8] = count;
   blk[9] = count ? first + count - 1 : 0; /* the shader's vertex index limit (pco_nir.c apple_lower_xfb_sysvals) */
   blk[10] = strip_mode | (uint32_t)MIN2(strip_cap, 0x3fffffffu) << 2;
   blk[11] = first;
   if (g4p_opt(XFBDBG))
      mesa_loge("g4p: xfb draw first %u count %u inst %u: b0 %08x%08x b1 %08x%08x written %llu %llu", first, count,
                instances, blk[1], blk[0], blk[3], blk[2], (unsigned long long)xs->apple_written[0],
                (unsigned long long)xs->apple_written[1]);
   update_push_constants(&state->push_consts[PVR_STAGE_ALLOCATION_VERTEX_GEOMETRY], PVR_APPLE_XFB_OFFSET,
                         PVR_APPLE_XFB_SIZE, blk);
   if (captured) /* whole primitives of the topology (lists: ES 3.0 captures with the draw's own mode) */
      xs->apple_prims += (strip_mode ? strip_cap : (uint64_t)(count / vpp)) * MAX2(instances, 1);
   if (active)
      xs->apple_needed += apple_topo_prims(topo, count) * MAX2(instances, 1);
}


/*
 * apple-g4p (2026-12-02, M3 of re/GPU-GS-TESS-PLAN.md): draws of a geometry pipeline (G4P_POLYGS=1) through poly's
 * compute emulation, as panvk prepare_poly / launch_gs do (direct draws, CPU-filled parameters): the VS as compute
 * writes the vertex outputs to memory, the GS main program (when it does anything) the index buffer of a dynamic
 * topology, then the rast VS re-runs the GS per output vertex in an ordinary draw of the shape poly chose. The
 * dispatches go into a compute sub-command placed before the render's graphics sub-command (and a barrier event):
 * jobs run one at a time on the A8, the render is not split. Per-draw buffers come from the general heap.
 * G4P_POLYDBG=1 logs each draw. Not yet: indirect draws on the GPU, primitive restart, transform feedback,
 * queries, secondary command buffers (M4-M7).
 */
static VkResult pvr_apple_poly_pre(struct pvr_cmd_buffer *cmd_buffer, struct pvr_sub_cmd **pre_out)
{
   struct pvr_sub_cmd *gfx = cmd_buffer->state.current_sub_cmd;

   assert(gfx && gfx->type == PVR_SUB_CMD_TYPE_GRAPHICS);
   if (!gfx->gfx.apple_poly_pre) {
      struct pvr_sub_cmd *pre = vk_zalloc(&cmd_buffer->vk.pool->alloc, sizeof(*pre), 8,
                                          VK_SYSTEM_ALLOCATION_SCOPE_COMMAND);
      struct pvr_sub_cmd *ev = vk_zalloc(&cmd_buffer->vk.pool->alloc, sizeof(*ev), 8,
                                         VK_SYSTEM_ALLOCATION_SCOPE_COMMAND);
      if (!pre || !ev) {
         vk_free(&cmd_buffer->vk.pool->alloc, pre);
         vk_free(&cmd_buffer->vk.pool->alloc, ev);
         return vk_command_buffer_set_error(&cmd_buffer->vk, VK_ERROR_OUT_OF_HOST_MEMORY);
      }
      pre->type = PVR_SUB_CMD_TYPE_COMPUTE;
      pre->owned = true;
      pvr_csb_init(cmd_buffer->device, PVR_CMD_STREAM_TYPE_COMPUTE, &pre->compute.control_stream);
      ev->type = PVR_SUB_CMD_TYPE_EVENT;
      ev->owned = true;
      ev->event = (struct pvr_sub_cmd_event){
         .type = PVR_EVENT_TYPE_BARRIER,
         .barrier = {
            .wait_for_stage_mask = PVR_PIPELINE_STAGE_COMPUTE_BIT,
            .wait_at_stage_mask = PVR_PIPELINE_STAGE_GEOM_BIT,
         },
      };
      /* before the graphics sub-command: compute, barrier, graphics */
      list_addtail(&pre->link, &gfx->link);
      list_addtail(&ev->link, &gfx->link);
      gfx->gfx.apple_poly_pre = pre;
   }
   *pre_out = gfx->gfx.apple_poly_pre;
   return VK_SUCCESS;
}

/*
 * M6 (2026-12-04): the second pre-pass of the render, right after the first (compute, compute 2, barrier, graphics):
 * the TES and the GS of tessellation + GS draws, on grids the first one wrote (struct pvr_apple_grid_patch)
 */
static VkResult pvr_apple_poly_pre2(struct pvr_cmd_buffer *cmd_buffer, struct pvr_sub_cmd **pre2_out)
{
   struct pvr_sub_cmd *gfx = cmd_buffer->state.current_sub_cmd;
   struct pvr_sub_cmd *pre;
   VkResult result = pvr_apple_poly_pre(cmd_buffer, &pre);

   if (result != VK_SUCCESS)
      return result;
   if (!gfx->gfx.apple_poly_pre2) {
      struct pvr_sub_cmd *pre2 = vk_zalloc(&cmd_buffer->vk.pool->alloc, sizeof(*pre2), 8,
                                           VK_SYSTEM_ALLOCATION_SCOPE_COMMAND);
      if (!pre2)
         return vk_command_buffer_set_error(&cmd_buffer->vk, VK_ERROR_OUT_OF_HOST_MEMORY);
      pre2->type = PVR_SUB_CMD_TYPE_COMPUTE;
      pre2->owned = true;
      pvr_csb_init(cmd_buffer->device, PVR_CMD_STREAM_TYPE_COMPUTE, &pre2->compute.control_stream);
      list_add(&pre2->link, &pre->link); /* right after the first pre-pass */
      gfx->gfx.apple_poly_pre2 = pre2;
   }
   *pre2_out = gfx->gfx.apple_poly_pre2;
   return VK_SUCCESS;
}

/*
 * a dispatch of @cp into the compute sub-command @pre with explicit state: the graphics descriptor sets and @pc as the
 * compute push constants; the bound compute pipeline's state is put back afterwards (vkCmdDispatch is unaffected)
 */
static void pvr_apple_poly_dispatch_patched(struct pvr_cmd_buffer *cmd_buffer,
                                            struct pvr_sub_cmd *pre,
                                            const struct pvr_compute_pipeline *cp,
                                            const struct pvr_push_constants *pc,
                                            const uint32_t grid[static const PVR_WORKGROUP_DIMENSIONS],
                                            const uint32_t *grid_src);

static void pvr_apple_poly_dispatch(struct pvr_cmd_buffer *cmd_buffer,
                                    struct pvr_sub_cmd *pre,
                                    const struct pvr_compute_pipeline *cp,
                                    const struct pvr_push_constants *pc,
                                    const uint32_t grid[static const PVR_WORKGROUP_DIMENSIONS])
{
   pvr_apple_poly_dispatch_patched(cmd_buffer, pre, cp, pc, grid, NULL);
}

#define PVR_APPLE_POLY_PATCHED_SPILL_BYTES (16u << 20)
/* @grid_src (CPU view, NULL: none): the grid the GPU writes, patched in at submission (struct pvr_apple_grid_patch) */
static void pvr_apple_poly_dispatch_patched(struct pvr_cmd_buffer *cmd_buffer,
                                            struct pvr_sub_cmd *pre,
                                            const struct pvr_compute_pipeline *cp,
                                            const struct pvr_push_constants *pc,
                                            const uint32_t grid[static const PVR_WORKGROUP_DIMENSIONS],
                                            const uint32_t *grid_src)
{
   struct pvr_cmd_buffer_state *state = &cmd_buffer->state;
   const struct pvr_compute_pipeline *saved_pipeline = state->compute_pipeline;
   const struct pvr_descriptor_state saved_desc = state->compute_desc_state;
   const struct pvr_push_constants saved_pc = state->push_consts[PVR_STAGE_ALLOCATION_COMPUTE];
   const uint32_t saved_offset = state->pds_compute_descriptor_data_offset;
   const bool saved_desc_dirty = state->dirty.compute_desc_dirty;
   const bool saved_binding = state->dirty.compute_pipeline_binding;
   const uint32_t saved_shared = state->max_shared_regs;
   const uint64_t saved_groups = state->apple_cs_groups;

   state->compute_pipeline = cp;
   state->compute_desc_state = state->gfx_desc_state;
   state->push_consts[PVR_STAGE_ALLOCATION_COMPUTE] = *pc;
   state->push_consts[PVR_STAGE_ALLOCATION_COMPUTE].dirty = true;
   state->dirty.compute_desc_dirty = true;
   state->dirty.compute_pipeline_binding = true;
   state->max_shared_regs = pre->compute.num_shared_regs;

   /*
    * 2026-12-05: each dispatch of the emulation reads what the previous ones wrote (VS -> TCS -> counting -> prefix
    * sum -> writing pass): a compute fence before it, as a compute -> compute pipeline barrier does. Without it the
    * CDM overlaps them: the quad writing pass read the index buffer address before the prefix sum stored it and wrote
    * its indices at 0 + offset (shader_input_output.barrier; tessellation.common_edge with 8+ workgroups).
    */
   pvr_arch_compute_generate_fence(cmd_buffer, &pre->compute, false);
   pre->compute.apple_last_kernel3 = NULL;
   /*
    * 2026-12-23: a program that spills addresses its spill buffer by workgroup, and @grid is a placeholder here: the
    * buffer is sized for a fixed capacity, and the patched grid is held to it (it was sized for the placeholder's one
    * workgroup: the others wrote past it)
    */
   const uint32_t spill_bytes = cp->cs_data.common.apple_spill_group_bytes;
   const uint32_t max_groups =
      grid_src && spill_bytes ? MAX2(PVR_APPLE_POLY_PATCHED_SPILL_BYTES / spill_bytes, 1u) : UINT32_MAX;
   state->apple_cs_min_groups = grid_src && spill_bytes ? max_groups : 0;
   state->apple_poly_dispatch = true;
   pvr_cmd_dispatch_into(cmd_buffer, &pre->compute, PVR_DEV_ADDR_INVALID, (uint32_t[]){ 0, 0, 0 }, grid);
   state->apple_poly_dispatch = false;
   state->apple_cs_min_groups = 0;
   if (grid_src && pre->compute.apple_last_kernel3) {
      const struct pvr_push_constants *up = &state->push_consts[PVR_STAGE_ALLOCATION_COMPUTE];
      struct pvr_winsys *ws = cmd_buffer->device->ws;
      uint64_t avail = 0;
      uint32_t *m = cp->cs_data.common.apple_num_wgs && ws->ops->apple_cpu_ptr && up->dev_addr.addr
                       ? (uint32_t *)ws->ops->apple_cpu_ptr(ws, up->dev_addr.addr, &avail)
                       : NULL;
      struct pvr_apple_grid_patch gp = {
         .kernel3 = pre->compute.apple_last_kernel3,
         .num_wgs = m && avail >= PVR_APPLE_NUM_WGS_OFFSET + 12 ? m + PVR_APPLE_NUM_WGS_OFFSET / 4 : NULL,
         .src = grid_src,
         .max_groups = max_groups,
      };
      /* the record's KERNEL0..5, 8 in the stream's current buffer: skipped when the grid is empty */
      const struct pvr_csb *csb = &pre->compute.control_stream;
      const uint32_t *k3 = gp.kernel3;
      if (csb->pvr_bo && (const uint8_t *)(k3 - 3) >= (const uint8_t *)csb->start &&
          (const uint8_t *)(k3 + 4) <= (const uint8_t *)csb->next && (k3[-3] >> 30) == 0) {
         gp.k01[0] = k3[-3];
         gp.k01[1] = k3[-2];
         gp.next_va = csb->pvr_bo->vma->dev_addr.addr + ((const uint8_t *)(k3 + 4) - (const uint8_t *)csb->start);
      }
      if (cp->cs_data.common.apple_num_wgs && !gp.num_wgs)
         pvr_g4p_not_done("a patched dispatch's workgroup count push constants were not found");
      util_dynarray_append(&pre->compute.apple_grid_patches, gp);
   } else if (grid_src) {
      pvr_g4p_not_done("a patched dispatch's KERNEL3 word was not found");
   }

   /* G4P_POLYDBG=1: the push constants as uploaded for the dispatch (the block's addresses read back) */
   if (g4p_opt(POLYDBG)) {
      const struct pvr_push_constants *up = &state->push_consts[PVR_STAGE_ALLOCATION_COMPUTE];
      struct pvr_winsys *ws = cmd_buffer->device->ws;
      uint64_t avail = 0;
      const uint32_t *m = ws->ops->apple_cpu_ptr ? ws->ops->apple_cpu_ptr(ws, up->dev_addr.addr, &avail) : NULL;
      char line[256];
      int len = snprintf(line, sizeof(line), "g4p poly dispatch: push constants %u bytes at %#" PRIx64 " (program reads %u)",
                         up->bytes_updated, up->dev_addr.addr, cp->cs_data.common.push_consts.used * 4);
      /* the vertex / geometry params, ro sink and first vertex buffer addresses */
      static const unsigned offs[] = { PVR_POLY_PC_VERTEX_PARAMS, PVR_POLY_PC_GEOMETRY_PARAMS, PVR_POLY_PC_RO_SINK,
                                       PVR_POLY_PC_VBO };
      for (unsigned i = 0; i < ARRAY_SIZE(offs) && len < (int)sizeof(line); i++) {
         const unsigned off = offs[i];
         const bool in = m && off + 8 <= MIN2(avail, up->bytes_updated);
         len += snprintf(line + len, sizeof(line) - len, " [%u]=%s%#" PRIx64, off, in ? "" : "(not uploaded) ",
                         in ? ((uint64_t)m[off / 4 + 1] << 32 | m[off / 4]) : 0);
      }
      mesa_loge("%s", line);
   }

   pre->compute.apple_last_pc = state->push_consts[PVR_STAGE_ALLOCATION_COMPUTE].dev_addr.addr;
   pre->compute.num_shared_regs = state->max_shared_regs;
   state->compute_pipeline = saved_pipeline;
   state->compute_desc_state = saved_desc;
   state->push_consts[PVR_STAGE_ALLOCATION_COMPUTE] = saved_pc;
   state->pds_compute_descriptor_data_offset = saved_offset;
   state->dirty.compute_desc_dirty = saved_desc_dirty;
   state->dirty.compute_pipeline_binding = saved_binding;
   state->max_shared_regs = saved_shared;
   state->apple_cs_groups = saved_groups;
}

static enum mesa_prim pvr_apple_mesa_prim(VkPrimitiveTopology t)
{
   switch (t) {
   case VK_PRIMITIVE_TOPOLOGY_POINT_LIST: return MESA_PRIM_POINTS;
   case VK_PRIMITIVE_TOPOLOGY_LINE_LIST: return MESA_PRIM_LINES;
   case VK_PRIMITIVE_TOPOLOGY_LINE_STRIP: return MESA_PRIM_LINE_STRIP;
   case VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST: return MESA_PRIM_TRIANGLES;
   case VK_PRIMITIVE_TOPOLOGY_TRIANGLE_STRIP: return MESA_PRIM_TRIANGLE_STRIP;
   case VK_PRIMITIVE_TOPOLOGY_TRIANGLE_FAN: return MESA_PRIM_TRIANGLE_FAN;
   case VK_PRIMITIVE_TOPOLOGY_LINE_LIST_WITH_ADJACENCY: return MESA_PRIM_LINES_ADJACENCY;
   case VK_PRIMITIVE_TOPOLOGY_LINE_STRIP_WITH_ADJACENCY: return MESA_PRIM_LINE_STRIP_ADJACENCY;
   case VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST_WITH_ADJACENCY: return MESA_PRIM_TRIANGLES_ADJACENCY;
   case VK_PRIMITIVE_TOPOLOGY_TRIANGLE_STRIP_WITH_ADJACENCY: return MESA_PRIM_TRIANGLE_STRIP_ADJACENCY;
   default: return MESA_PRIM_POINTS;
   }
}

static VkPrimitiveTopology pvr_apple_rast_topology(enum mesa_prim m)
{
   switch (m) {
   case MESA_PRIM_POINTS: return VK_PRIMITIVE_TOPOLOGY_POINT_LIST;
   case MESA_PRIM_LINES: return VK_PRIMITIVE_TOPOLOGY_LINE_LIST;
   case MESA_PRIM_LINE_STRIP: return VK_PRIMITIVE_TOPOLOGY_LINE_STRIP;
   case MESA_PRIM_TRIANGLE_STRIP: return VK_PRIMITIVE_TOPOLOGY_TRIANGLE_STRIP;
   default: return VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
   }
}

/* the rast draw's index list (pvr_emit_vdm_index_list with the emulation's own 32-bit index buffer) */
static void pvr_apple_poly_emit_index_list(struct pvr_cmd_buffer *cmd_buffer,
                                           struct pvr_sub_cmd_gfx *const sub_cmd,
                                           VkPrimitiveTopology topology,
                                           pvr_dev_addr_t index_addr,
                                           uint32_t index_count,
                                           uint32_t instance_count)
{
   const pco_data *const vs_data = &cmd_buffer->state.gfx_pipeline->vs_data;
   struct ROGUE_VDMCTRL_INDEX_LIST0 list_hdr = { pvr_cmd_header(VDMCTRL_INDEX_LIST0) };
   struct pvr_csb *const csb = &sub_cmd->control_stream;

   list_hdr.primitive_topology = pvr_get_hw_primitive_topology(topology);
   list_hdr.index_count_present = true;
   list_hdr.index_instance_count_present = instance_count > 1;
   if (index_addr.addr) {
      list_hdr.index_size = pvr_vdmctrl_index_size_from_type(VK_INDEX_TYPE_UINT32);
      list_hdr.index_addr_present = true;
      list_hdr.index_base_addrmsb = index_addr;
   }
   list_hdr.degen_cull_enable = PVR_HAS_FEATURE(&cmd_buffer->device->pdevice->dev_info, vdm_degenerate_culling) &&
                                !vs_data->common.uses.side_effects;

   pvr_csb_set_relocation_mark(csb);
   pvr_csb_emit (csb, VDMCTRL_INDEX_LIST0, list0) {
      list0 = list_hdr;
   }
   if (list_hdr.index_addr_present) {
      pvr_csb_emit (csb, VDMCTRL_INDEX_LIST1, list1) {
         list1.index_base_addrlsb = index_addr;
      }
   }
   pvr_csb_emit (csb, VDMCTRL_INDEX_LIST2, list2) {
      list2.index_count = index_count;
   }
   if (list_hdr.index_instance_count_present) {
      pvr_csb_emit (csb, VDMCTRL_INDEX_LIST3, list3) {
         list3.instance_count = instance_count - 1;
      }
   }
   pvr_csb_clear_relocation_mark(csb);
}

static uint64_t pvr_apple_poly_upload(struct pvr_cmd_buffer *cmd_buffer, const void *data, uint64_t size)
{
   struct pvr_suballoc_bo *bo;

   if (pvr_arch_cmd_buffer_upload_general(cmd_buffer, data, size, &bo) != VK_SUCCESS)
      return 0;
   return bo->dev_addr.addr;
}

static uint64_t pvr_apple_poly_alloc(struct pvr_cmd_buffer *cmd_buffer, uint64_t size)
{
   struct pvr_suballoc_bo *bo;

   if (pvr_arch_cmd_buffer_alloc_mem(cmd_buffer, cmd_buffer->device->heaps.general_heap, size, &bo) != VK_SUCCESS)
      return 0;
   return bo->dev_addr.addr;
}

/*
 * apple-g4p (2026-12-19): poly_geometry_params followed by the GS's atomic results block (struct
 * pvr_poly_atomic_results, pvr_poly_pass_atomic_results): @invocations GS invocations' slots (input primitives x
 * instances; with GPU-side counts a cap, the slots are clamped to it)
 */
#define PVR_APPLE_POLY_ATOMIC_TESS_INVOCATIONS 65536u
#define PVR_APPLE_POLY_ATOMIC_MAX_SLOTS (4u << 20)
static VkResult pvr_apple_poly_upload_gp_bo(struct pvr_cmd_buffer *cmd_buffer, const struct poly_geometry_params *gp,
                                            const struct pvr_apple_poly_pipeline *p, uint64_t invocations,
                                            struct pvr_suballoc_bo **bo_out)
{
   uint8_t buf[PVR_POLY_ATOMIC_RESULTS_OFFSET + sizeof(struct pvr_poly_atomic_results)];
   struct pvr_poly_atomic_results ar = { 0 };

   memset(buf, 0, sizeof(buf));
   memcpy(buf, gp, sizeof(*gp));
   if (p->gs_atomic_results) {
      const uint64_t n = MIN2(MAX2(invocations, 1) * p->gs_atomic_results, PVR_APPLE_POLY_ATOMIC_MAX_SLOTS);
      ar.slots = pvr_apple_poly_alloc(cmd_buffer, n * 4);
      if (!ar.slots)
         return VK_ERROR_OUT_OF_DEVICE_MEMORY;
      ar.count = (uint32_t)n;
      ar.per_invocation = p->gs_atomic_results;
   }
   memcpy(buf + PVR_POLY_ATOMIC_RESULTS_OFFSET, &ar, sizeof(ar));
   return pvr_arch_cmd_buffer_upload_general(cmd_buffer, buf, sizeof(buf), bo_out);
}

/*
 * apple-g4p debug (G4P_POLYDUMP=1): the VS-as-compute output buffers of the draws recorded since the last graphics
 * submit, printed by the queue after it (the A8's jobs are synchronous: the buffers are final then)
 */
static struct {
   const uint32_t *map;
   uint64_t addr;
   uint32_t bytes;
} pvr_apple_poly_dumps[8];
static unsigned pvr_apple_poly_ndumps;

/* G4P_TESSDUMP=dir: a tessellation draw's heap and its blob (TCS output, coord allocs, counts) as files */
static struct {
   const void *map;
   uint32_t bytes;
   uint64_t addr; /* GPU address (the dump's <seq>-addrs.txt: replay on the laptop emulator) */
   char name[16];
} pvr_apple_tess_dumps[8];
static uint8_t pvr_apple_tess_tp_copy[512]; /* the draw's poly_tess_params as uploaded */
static unsigned pvr_apple_tess_ndumps, pvr_apple_tess_seq;

void pvr_apple_poly_dump_after_submit(void)
{
   for (unsigned i = 0; i < pvr_apple_tess_ndumps; i++) {
      char path[512];
      snprintf(path, sizeof(path), "%s/%u-%s.bin", g4p_opt(TESSDUMP), pvr_apple_tess_seq,
               pvr_apple_tess_dumps[i].name);
      FILE *fp = fopen(path, "wb");
      if (fp) {
         fwrite(pvr_apple_tess_dumps[i].map, 1, pvr_apple_tess_dumps[i].bytes, fp);
         fclose(fp);
      }
   }
   if (pvr_apple_tess_ndumps) {
      char path[512];
      snprintf(path, sizeof(path), "%s/%u-addrs.txt", g4p_opt(TESSDUMP), pvr_apple_tess_seq);
      FILE *fp = fopen(path, "w");
      if (fp) {
         for (unsigned i = 0; i < pvr_apple_tess_ndumps; i++)
            fprintf(fp, "%s %#" PRIx64 " %u\n", pvr_apple_tess_dumps[i].name, pvr_apple_tess_dumps[i].addr,
                    pvr_apple_tess_dumps[i].bytes);
         fclose(fp);
      }
      pvr_apple_tess_seq++;
   }
   pvr_apple_tess_ndumps = 0;
   for (unsigned i = 0; i < pvr_apple_poly_ndumps; i++) {
      const uint32_t *m = pvr_apple_poly_dumps[i].map;
      /* G4P_POLYDUMP=N (N > 1): the first N words (default 32) */
      const unsigned maxw = atoi(g4p_opt(POLYDUMP) ? g4p_opt(POLYDUMP) : "0") > 1
                               ? (unsigned)atoi(g4p_opt(POLYDUMP)) : 32u;
      const unsigned words = MIN2(pvr_apple_poly_dumps[i].bytes / 4, MIN2(maxw, 256u));
      char line[256 * 12 + 64];
      int len = 0;

      for (unsigned w = 0; w < words && len < (int)sizeof(line) - 12; w++)
         len += snprintf(line + len, sizeof(line) - len, "%s%08x", w % 8 ? " " : " | ", m[w]);
      mesa_loge("g4p polydump: buffer at %#" PRIx64 " (%u B):%s", pvr_apple_poly_dumps[i].addr,
                pvr_apple_poly_dumps[i].bytes, line);
   }
   if (!g4p_opt(POLYDUMP) || atoi(g4p_opt(POLYDUMP)) <= 1) /* a size: again after each render */
      pvr_apple_poly_ndumps = 0;
}

/* G4P_POLYDUMP=1: the buffer's CPU view, printed after the next graphics submit */
static uint64_t pvr_apple_poly_alloc_dumped(struct pvr_cmd_buffer *cmd_buffer, uint64_t size)
{
   struct pvr_suballoc_bo *bo;

   if (pvr_arch_cmd_buffer_alloc_mem(cmd_buffer, cmd_buffer->device->heaps.general_heap, size, &bo) != VK_SUCCESS)
      return 0;
   if (g4p_opt(POLYDUMP) && pvr_apple_poly_ndumps < ARRAY_SIZE(pvr_apple_poly_dumps)) {
      pvr_apple_poly_dumps[pvr_apple_poly_ndumps].map = pvr_bo_suballoc_get_map_addr(bo);
      pvr_apple_poly_dumps[pvr_apple_poly_ndumps].addr = bo->dev_addr.addr;
      pvr_apple_poly_dumps[pvr_apple_poly_ndumps++].bytes = size;
   }
   return bo->dev_addr.addr;
}

/* per-draw buffers above this are not allocated: the draw is dropped (logged) */
#define PVR_APPLE_POLY_MAX_BUFFER (64ull << 20)

/*
 * 2026-12-05: the tessellation heap, shared by tessellated draws (as honeykrisp's device heap): the GPU allocates each
 * draw's indices and domain points from it, so a draw takes what its tessellation levels need instead of a worst case
 * per patch (160 KiB at level 64: primitive_discard's 729 patches were dropped). The prefix sum culls a draw that would
 * not fit (pvr_poly.cl). G4P_TESSHEAPMB=n: its size.
 * 2026-12-25: one per device, emptied before each render's pre-pass (pvr_arch_queue.c). One per command buffer ran out
 * of memory with a dozen recorded (synchronization *.signal_order, timeline_semaphore.device_host with tessellation
 * stages) and was never emptied when a command buffer was submitted again.
 */
#define PVR_APPLE_TESS_HEAP_DEFAULT_MB 32u

/* the heap's memory (@mem) and its poly_heap (@heap), made on first use; NULL: no memory */
static struct pvr_suballoc_bo *pvr_apple_tess_heap(struct pvr_device *device, uint64_t *mem, uint64_t *heap)
{
   *mem = *heap = 0;
   simple_mtx_lock(&device->apple_tess_mtx);
   if (!device->apple_tess_heap_bo) {
      const uint64_t mb =
         g4p_opt(TESSHEAPMB) ? strtoull(g4p_opt(TESSHEAPMB), NULL, 0) : PVR_APPLE_TESS_HEAP_DEFAULT_MB;
      const uint64_t want = CLAMP(mb, 1, 1024) << 20;
      uint64_t bytes = want;
      struct pvr_suballoc_bo *bo = NULL;
      /*
       * 2026-12-23: after an application's large buffers there may be less (GLES3.1 tessellation.invariance after
       * draw_indirect.compute_interop.large): halved down to 1 MB; the prefix sum culls a draw it does not hold.
       */
      while (pvr_bo_suballoc(&device->suballoc_general, bytes,
                             pvr_get_slc_cache_line_size(&device->pdevice->dev_info), false, &bo) != VK_SUCCESS) {
         bo = NULL;
         if (bytes <= (1ull << 20))
            break;
         bytes >>= 1;
      }
      if (bo && bytes != want)
         mesa_logw("apple-g4p: tessellation heap of %u MB instead of %u (memory): draws needing more are dropped",
                   (unsigned)(bytes >> 20), (unsigned)(want >> 20));
      /* the index list's address word is patched as a low word plus the first index: within one 4 GiB block */
      if (bo && (bo->dev_addr.addr >> 32) != ((bo->dev_addr.addr + bytes - 1) >> 32)) {
         mesa_loge("apple-g4p: the tessellation heap crosses a 4 GiB boundary: tessellated draws dropped");
         pvr_bo_suballoc_free(bo);
         bo = NULL;
      }
      if (bo) {
         const uint32_t size = (uint32_t)bytes - 64;
         const struct poly_heap h = { .base = bo->dev_addr.addr, .bottom = 0, .size = size };
         memset((uint8_t *)pvr_bo_suballoc_get_map_addr(bo) + size, 0, 64);
         memcpy((uint8_t *)pvr_bo_suballoc_get_map_addr(bo) + size, &h, sizeof(h));
         device->apple_tess_heap_B = size;
         device->apple_tess_heap_bo = bo;
      }
   }
   struct pvr_suballoc_bo *bo = device->apple_tess_heap_bo;
   if (bo) {
      *mem = bo->dev_addr.addr;
      *heap = *mem + device->apple_tess_heap_B;
   }
   simple_mtx_unlock(&device->apple_tess_mtx);
   return bo;
}

/* after a pre-pass: draws the heap could not hold were dropped (pvr_poly_prefix_sum_tess()) */
void PVR_PER_ARCH(apple_tess_heap_check)(struct pvr_device *device)
{
   if (!device->apple_tess_heap_bo)
      return;
   uint8_t *h = (uint8_t *)pvr_bo_suballoc_get_map_addr(device->apple_tess_heap_bo) + device->apple_tess_heap_B;
   volatile uint32_t *need_KiB = (volatile uint32_t *)(h + sizeof(struct poly_heap));
   if (!*need_KiB)
      return;
   pvr_g4p_not_done("tessellated draw dropped: the tessellation heap is %u KiB, up to %u needed (G4P_TESSHEAPMB)",
             (device->apple_tess_heap_B + 64) >> 10, *need_KiB);
   *need_KiB = 0;
}

/* the heap emptied: no job that reads what is in it may be left (pvr_arch_queue.c) */
void PVR_PER_ARCH(apple_tess_heap_reset)(struct pvr_device *device)
{
   if (!device->apple_tess_heap_bo)
      return;
   uint8_t *h = (uint8_t *)pvr_bo_suballoc_get_map_addr(device->apple_tess_heap_bo) + device->apple_tess_heap_B;
   *(volatile uint32_t *)(h + offsetof(struct poly_heap, bottom)) = 0;
}

/* a poly driver kernel (pvr_poly.cl) into the pre-pass: its arguments as push constants from 0, scratch if it has */
static bool pvr_apple_poly_kernel_dispatch(struct pvr_cmd_buffer *cmd_buffer, struct pvr_sub_cmd *pre, const char *name,
                                           const struct pvr_poly_kernel_spec *spec, const void *args, unsigned args_B,
                                           uint32_t groups)
{
   struct pvr_poly_kernel_info ki;
   const struct pvr_compute_pipeline *cp = pvr_arch_apple_poly_kernel(cmd_buffer->device, name, spec, &ki);
   if (!cp)
      return false;
   struct pvr_push_constants pc = { 0 };
   update_push_constants(&pc, 0, args_B, args);
   if (ki.scratch_B) {
      /*
       * 2026-12-23: one per command buffer, not per dispatch: tess_quad takes 160 + 400 bytes a patch, so 33 draws of
       * 16383 patches ran out of GPU memory (tessellation.misc_draw.tess_factor_barrier_bug).
       */
      struct pvr_cmd_buffer_state *state = &cmd_buffer->state;
      const uint64_t need = (uint64_t)ki.scratch_B * groups;
      uint64_t scratch = state->apple_poly_scratch;
      if (!scratch || state->apple_poly_scratch_B < need) {
         scratch = pvr_apple_poly_alloc(cmd_buffer, need);
         if (!scratch)
            return false;
         state->apple_poly_scratch = scratch;
         state->apple_poly_scratch_B = need;
      }
      update_push_constants(&pc, ki.scratch_pc, 8, &scratch);
   }
   /*
    * 2026-12-05: a driver kernel's workgroups can be dispatched in batches, the base in its group-base push constant.
    * Batches of 4 were the workaround for the quad tessellator storing near address 0 with 8+ workgroups; the cause
    * was the missing fence between the emulation's dispatches (pvr_apple_poly_dispatch_patched), so one dispatch
    * again. G4P_TESSBATCH=k: batches of k (test).
    * 2026-12-23: a kernel that spills in batches its spill buffer holds (tess_quad: 17 KB a workgroup, past the spill
    * cap from 3943 patches: the draw was lost).
    */
   const uint32_t spill_bytes = cp->cs_data.common.apple_spill_group_bytes;
   const uint32_t batch = g4p_opt(TESSBATCH) ? (uint32_t)atoi(g4p_opt(TESSBATCH))
                          : spill_bytes      ? MAX2(PVR_APPLE_POLY_PATCHED_SPILL_BYTES / spill_bytes, 1u)
                                             : 0u;
   if (ki.group_base_pc && batch && groups > batch) {
      const uint32_t k = batch;
      for (uint32_t g = 0; g < groups; g += k) {
         update_push_constants(&pc, ki.group_base_pc, 4, &g);
         pvr_apple_poly_dispatch(cmd_buffer, pre, cp, &pc, (uint32_t[]){ MIN2(k, groups - g), 1, 1 });
      }
      return true;
   }
   const uint32_t zero = 0;
   if (ki.group_base_pc)
      update_push_constants(&pc, ki.group_base_pc, 4, &zero);
   pvr_apple_poly_dispatch(cmd_buffer, pre, cp, &pc, (uint32_t[]){ groups, 1, 1 });
   return true;
}

/*
 * apple-g4p (2026-12-04, M6 of re/GPU-GS-TESS-PLAN.md): a tessellation draw (VS + TCS + TES) through poly, as
 * honeykrisp's hk_launch_tess (direct draws): the VS as compute, the TCS (one workgroup per patch), the tessellator
 * counting, the prefix sum (index buffer and draw), the tessellator writing; then the TES as the vertex shader in an
 * indexed draw from a per-draw heap (the index buffer is its first allocation: first index 0). The index count is
 * the GPU's: patched into the draw before the render is submitted (pvr_arch_queue.c).
 */
/*
 * M6 (2026-12-04): tessellation + GS. The TES runs as compute (tes-compute) once per index of the tessellator's draw,
 * the GS main program once per tessellated primitive, both in the render's second pre-pass on grids the CPU sets
 * from the tessellator's index count before that pre-pass is submitted (pvr_apple_tessgs_fixup_fn), then the GS's
 * rast VS draws as for a geometry pipeline. The TES's outputs and the GS's indices go to buffers allocated here
 * (capped: a draw whose tessellation needs more is dropped at submission).
 */
#define PVR_APPLE_TESSGS_VB_CAP (8ull << 20)
#define PVR_APPLE_TESSGS_IB_CAP (4ull << 20)
#define PVR_APPLE_TESSGS_PATCH_INDICES 24576u /* a quad patch at level 64: 64 x 64 x 2 triangles */
/*
 * 2026-12-27: a command buffer's draws have such buffers of their own up to this many bytes; the ones after take what
 * they need from the tessellation heap before the second pre-pass (a multi-draw of 1024 ran out of memory at the 43rd,
 * 30 vertices each: draw.*.multi_draw.*.max_draws.*.tess_geom). G4P_TESSGSOWNMB=n: the limit, 0: always the heap.
 */
#define PVR_APPLE_TESSGS_OWN_MAX (64ull << 20)

/*
 * apple-g4p (2026-12-25): the running totals of a GS whose captured primitives are known (@prims per input primitive)
 * though poly reads them from the count buffer (its analysis runs before ours unrolls the loops)
 */
static void pvr_apple_poly_fill_counts(uint32_t *counts, uint32_t words, uint64_t inputs, uint32_t prims)
{
   for (uint64_t i = 0; counts && i < inputs; i++)
      counts[i * words] = (uint32_t)(i + 1) * prims;
}

/* @bytes from the tessellation heap, on the CPU between pre-passes (no job running); 0: it does not hold them */
static uint64_t pvr_apple_tess_heap_take(void *heap, uint64_t bytes)
{
   struct poly_heap h;

   memcpy(&h, heap, sizeof(h));
   const uint64_t at = align64((uint64_t)h.bottom, 64);
   if (at + bytes > h.size)
      return 0;
   h.bottom = (uint32_t)(at + bytes);
   memcpy(heap, &h, sizeof(h));
   return h.base + at;
}

static void pvr_apple_tessgs_fixup_fn(const struct pvr_apple_tessgs_fixup *f)
{
   struct poly_vertex_params *vp = f->tvp;
   struct poly_geometry_params *gp = f->gp;
   const unsigned vpp = f->gs_in == MESA_PRIM_POINTS ? 1 : f->gs_in == MESA_PRIM_LINES ? 2 : 3;
   uint32_t n = ((const volatile uint32_t *)f->out_draws)[0];

   n -= n % vpp;
   if ((uint64_t)poly_tcs_in_size(n, f->tes_outputs) > f->vb_cap) {
      pvr_g4p_not_done("tessellation + GS draw dropped: the TES outputs are past the draw's buffer");
      n = 0;
   }
   poly_geometry_params_set_draw(gp, (enum mesa_prim)f->gs_in, (enum poly_gs_shape)f->shape, f->max_indices, n, 1);
   if (f->shape == POLY_GS_SHAPE_DYNAMIC_INDEXED && (uint64_t)gp->draw.index_count * 4 > f->ib_cap) {
      pvr_g4p_not_done("tessellation + GS draw dropped: the GS indices are past the draw's buffer");
      n = 0;
      poly_geometry_params_set_draw(gp, (enum mesa_prim)f->gs_in, (enum poly_gs_shape)f->shape, f->max_indices, 0, 1);
   }
   if (f->heap) {
      const bool dyn_idx = f->shape == POLY_GS_SHAPE_DYNAMIC_INDEXED;
      const uint64_t vb_B = n ? poly_tcs_in_size(n, f->tes_outputs) : 0;
      const uint64_t ib_B = n && dyn_idx ? (uint64_t)gp->draw.index_count * 4 : 0;
      const uint64_t mem = vb_B + ib_B ? pvr_apple_tess_heap_take(f->heap, align64(vb_B, 64) + ib_B) : 0;
      if (vb_B + ib_B && !mem) {
         pvr_g4p_not_done("tessellation + GS draw dropped: the tessellation heap is full");
         n = 0;
         poly_geometry_params_set_draw(gp, (enum mesa_prim)f->gs_in, (enum poly_gs_shape)f->shape, f->max_indices, 0,
                                       1);
      }
      vp->output_buffer = mem ? mem : f->sink;
      if (dyn_idx)
         gp->output_index_buffer = mem ? mem + align64(vb_B, 64) : f->sink;
   }
   poly_vertex_params_set_draw(vp, n, 1);
   gp->draw.first_index = 0;
   if (f->rec) {
      struct pvr_apple_xfb_rec *r = f->rec;
      const uint64_t total = (uint64_t)gp->input_primitives * f->xfb_prims;
      uint64_t fit = f->xfb ? total : 0;
      for (unsigned b = 0; f->xfb && b < 4; b++) {
         if (!f->xfb_stride[b])
            continue;
         const uint64_t before = pvr_apple_xfb_rec_bytes(r->prev_xfb, b);
         const uint64_t room = f->xfb_room[b] > before ? f->xfb_room[b] - before : 0;
         fit = MIN2(fit, room / ((uint64_t)f->xfb_vpp * f->xfb_stride[b]));
      }
      for (unsigned b = 0; f->xfb && b < 4; b++) {
         const uint64_t before = pvr_apple_xfb_rec_bytes(r->prev_xfb, b);
         gp->xfb_base[b] = f->xfb_stride[b] ? f->xfb_addr[b] + before : 0;
         r->written[b] = before + fit * f->xfb_vpp * f->xfb_stride[b];
      }
      gp->xfb_verts[0] = (uint32_t)MIN2(fit * f->xfb_vpp, UINT32_MAX);
      if (f->xfb)
         pvr_apple_poly_fill_counts(f->counts, f->count_words, MIN2(gp->input_primitives, f->max_counts), f->xfb_prims);
      r->prims = fit;
      r->needed = f->xfb ? total : 0;
      r->gen = total;
      /* past the buffer's end nothing is captured: as it should be (the query counts them) */
   }
   /* no instances: no vertices either (the instance word's count - 1 clamps at one instance) */
   if (!gp->draw.instance_count)
      gp->draw.index_count = 0;
   if (g4p_opt(POLYDBG))
      mesa_loge("g4p poly tess+gs: %u indices -> %u input primitives, %u rast indices x %u", n, gp->input_primitives,
                gp->draw.index_count, gp->draw.instance_count);
}

/*
 * apple-g4p (2026-12-05): a GS writing gl_ViewportIndex with several viewports: the A8's TA takes no viewport target
 * from the vertex (declaring one breaks its vertex layout), so the rast draw runs once per viewport, that viewport
 * and its scissor as the only ones, and the rast VS culls the primitives of the others (PVR_POLY_PC_VIEWPORT)
 */
struct pvr_apple_poly_viewports {
   uint32_t count; /* draws to make; 1: the application's viewports are left alone */
   uint32_t vp_count, sc_count;
   VkViewport vp[16];
   VkRect2D sc[16];
};

static void pvr_apple_poly_viewports_save(const struct vk_dynamic_graphics_state *dyn,
                                          const struct pvr_apple_poly_pipeline *p, struct pvr_apple_poly_viewports *s)
{
   s->count = p->rast_viewport ? CLAMP(MIN2(dyn->vp.viewport_count, dyn->vp.scissor_count), 1u, 16u) : 1u;
   s->vp_count = dyn->vp.viewport_count;
   s->sc_count = dyn->vp.scissor_count;
   for (uint32_t v = 0; v < s->count; v++) {
      s->vp[v] = dyn->vp.viewports[v];
      s->sc[v] = dyn->vp.scissors[v];
   }
}

static void pvr_apple_poly_viewports_dirty(struct vk_dynamic_graphics_state *dyn)
{
   BITSET_SET(dyn->dirty, MESA_VK_DYNAMIC_VP_VIEWPORTS);
   BITSET_SET(dyn->dirty, MESA_VK_DYNAMIC_VP_SCISSORS);
   BITSET_SET(dyn->dirty, MESA_VK_DYNAMIC_VP_VIEWPORT_COUNT);
   BITSET_SET(dyn->dirty, MESA_VK_DYNAMIC_VP_SCISSOR_COUNT);
}

/* viewport @v as the only one */
static void pvr_apple_poly_viewports_select(struct vk_dynamic_graphics_state *dyn,
                                            const struct pvr_apple_poly_viewports *s, uint32_t v)
{
   if (s->count <= 1)
      return;
   dyn->vp.viewports[0] = s->vp[v];
   dyn->vp.scissors[0] = s->sc[v];
   dyn->vp.viewport_count = 1;
   dyn->vp.scissor_count = 1;
   pvr_apple_poly_viewports_dirty(dyn);
}

static void pvr_apple_poly_viewports_restore(struct vk_dynamic_graphics_state *dyn,
                                             const struct pvr_apple_poly_viewports *s)
{
   if (s->count <= 1)
      return;
   for (uint32_t v = 0; v < s->count; v++) {
      dyn->vp.viewports[v] = s->vp[v];
      dyn->vp.scissors[v] = s->sc[v];
   }
   dyn->vp.viewport_count = s->vp_count;
   dyn->vp.scissor_count = s->sc_count;
   pvr_apple_poly_viewports_dirty(dyn);
}

/*
 * Whether a draw of @p may be replayed for every layer. A secondary command buffer need not know the framebuffer
 * (2026-12-26, geometry.layered secondary_cmd_buffer*): its layer words are noted then too, and used if the primary's
 * has layers (pvr_apple_layer_jobs_init); with one layer they stay 0.
 */
static bool pvr_apple_poly_layered(const struct pvr_cmd_buffer *cmd_buffer, const struct pvr_apple_poly_pipeline *p)
{
   const struct pvr_render_state *rstate = cmd_buffer->state.render_pass_info.rstate;
   if (!p->rast_layered)
      return false;
   return rstate ? rstate->layers > 1 : cmd_buffer->vk.level == VK_COMMAND_BUFFER_LEVEL_SECONDARY;
}

/*
 * A validated rasterisation draw of a pipeline whose geometry shader writes gl_Layer: its push constants' layer words
 * are set to each layer before that layer's render is submitted (pvr_apple_layer_jobs_init)
 */
static void pvr_apple_poly_mark_layered(struct pvr_cmd_buffer *cmd_buffer)
{
   const struct pvr_push_constants *vpc = &cmd_buffer->state.push_consts[PVR_STAGE_ALLOCATION_VERTEX_GEOMETRY];
   struct pvr_sub_cmd_gfx *gsub = &cmd_buffer->state.current_sub_cmd->gfx;
   if (vpc->apple_map && vpc->bytes_updated >= PVR_POLY_PC_LAYER + 4) {
      uint32_t *w = (uint32_t *)((uint8_t *)vpc->apple_map + PVR_POLY_PC_LAYER);
      util_dynarray_append(&gsub->apple_layer_words, w);
      gsub->apple_layered_draws++;
   }
   const struct pvr_push_constants *fpc = &cmd_buffer->state.push_consts[PVR_STAGE_ALLOCATION_FRAGMENT];
   if (fpc->apple_map && fpc->bytes_updated >= PVR_POLY_PC_LAYER + 4) {
      uint32_t *w = (uint32_t *)((uint8_t *)fpc->apple_map + PVR_POLY_PC_LAYER);
      util_dynarray_append(&gsub->apple_layer_words, w);
   }
}

/*
 * apple-g4p (2026-12-23): a tessellated draw's record (struct pvr_apple_xfb_rec), when it captures (@xfb) or a
 * primitives generated query is active; else NULL
 */
static struct pvr_apple_xfb_rec *pvr_apple_xfb_rec_add(struct pvr_cmd_buffer *cmd_buffer, bool xfb)
{
   struct pvr_cmd_buffer_xfb_state *xs = &cmd_buffer->state.xfb_state;
   struct pvr_apple_xfb_rec init = { .prev = xs->apple_rec, .prev_xfb = xfb ? xs->apple_rec_xfb : NULL };
   struct pvr_suballoc_bo *bo;

   if ((!xfb && !xs->apple_gen_pool) ||
       pvr_arch_cmd_buffer_upload_general(cmd_buffer, &init, sizeof(init), &bo) != VK_SUCCESS)
      return NULL;
   xs->apple_rec = pvr_bo_suballoc_get_map_addr(bo);
   if (xfb)
      xs->apple_rec_xfb = xs->apple_rec;
   return xs->apple_rec;
}

static void pvr_apple_gsxfb_fixup_fn(const struct pvr_apple_gsxfb_fixup *f)
{
   struct poly_geometry_params *gp = f->gp;
   struct pvr_apple_xfb_rec *r = f->rec;
   const uint32_t inputs = f->counts ? MIN2(gp->input_primitives, f->max_inputs) : gp->input_primitives;
   uint64_t total = (uint64_t)inputs * f->static_prims;

   if (f->counts) {
      volatile uint32_t *c = f->counts;
      total = 0;
      for (uint32_t i = 0; i < inputs; i++) {
         total += c[(size_t)i * f->words];
         c[(size_t)i * f->words] = (uint32_t)total;
      }
   }
   uint64_t fit = total;
   for (unsigned b = 0; b < 4; b++) {
      if (!f->xfb_stride[b])
         continue;
      const uint64_t before = pvr_apple_xfb_rec_bytes(r->prev_xfb, b);
      const uint64_t room = f->xfb_room[b] > before ? f->xfb_room[b] - before : 0;
      fit = MIN2(fit, room / ((uint64_t)f->xfb_vpp * f->xfb_stride[b]));
   }
   for (unsigned b = 0; b < 4; b++) {
      const uint64_t before = pvr_apple_xfb_rec_bytes(r->prev_xfb, b);
      gp->xfb_base[b] = f->xfb_stride[b] ? f->xfb_addr[b] + before : 0;
      r->written[b] = before + fit * f->xfb_vpp * f->xfb_stride[b];
   }
   gp->xfb_verts[0] = (uint32_t)MIN2(fit * f->xfb_vpp, UINT32_MAX);
   r->prims = fit;
   r->needed = total;
   /* past the buffer's end nothing is captured: as it should be (the query counts them) */
   if (g4p_opt(POLYDBG))
      mesa_loge("g4p poly xfb: %u input primitives, %" PRIu64 " primitives, %" PRIu64 " captured", inputs, total, fit);
}

/* the count buffer the rast VS of a capturing GS reads, capturing or not: @inputs input primitives */
static bool pvr_apple_poly_count_buffer(struct pvr_cmd_buffer *cmd_buffer, const struct pvr_apple_poly_pipeline *p,
                                        struct poly_geometry_params *gp, uint64_t inputs, uint32_t **map_out)
{
   struct pvr_suballoc_bo *bo;

   *map_out = NULL;
   if (!p->gs_count_words)
      return true;
   if (pvr_arch_cmd_buffer_alloc_mem(cmd_buffer, cmd_buffer->device->heaps.general_heap,
                                     MAX2(inputs, 1) * p->gs_count_words * 4, &bo) != VK_SUCCESS)
      return false;
   gp->count_buffer = bo->dev_addr.addr;
   gp->count_buffer_stride = p->gs_count_words * 4;
   *map_out = pvr_bo_suballoc_get_map_addr(bo);
   return true;
}

/* the current draw captures: resolved before the render (struct pvr_apple_gsxfb_fixup) */
static void pvr_apple_poly_gsxfb(struct pvr_cmd_buffer *cmd_buffer, const struct pvr_apple_poly_pipeline *p, void *gp_map,
                                 uint32_t *counts, uint64_t max_inputs)
{
   struct pvr_cmd_buffer_xfb_state *xs = &cmd_buffer->state.xfb_state;
   struct pvr_apple_gsxfb_fixup fx = {
      .fn = pvr_apple_gsxfb_fixup_fn,
      .gp = gp_map,
      .counts = p->xfb_static_prims < 0 ? counts : NULL,
      .words = p->gs_count_words,
      .max_inputs = (uint32_t)MIN2(max_inputs, UINT32_MAX),
      .static_prims = MAX2(p->xfb_static_prims, 0),
      .rec = pvr_apple_xfb_rec_add(cmd_buffer, true),
      .xfb_vpp = p->xfb_vpp,
   };

   if (!fx.rec)
      return;
   for (unsigned b = 0; b < 4; b++) {
      const struct pvr_xfb_binding *bd = &xs->bindings[b];
      if (!(p->xfb_buffers & (1u << b)))
         continue;
      const uint64_t cap = bd->buffer_addr.addr && bd->buffer_limit.addr > bd->buffer_addr.addr
                              ? bd->buffer_limit.addr - bd->buffer_addr.addr
                              : 0;
      const uint64_t used = xs->apple_written[b];
      fx.xfb_stride[b] = p->xfb_stride[b];
      fx.xfb_addr[b] = bd->buffer_addr.addr + used;
      fx.xfb_room[b] = cap > used ? cap - used : 0;
   }
   util_dynarray_append(&cmd_buffer->state.current_sub_cmd->gfx.apple_gsxfb_fixups, fx);
}

static void pvr_apple_poly_tess_gs(struct pvr_cmd_buffer *cmd_buffer, const struct pvr_apple_poly_pipeline *p,
                                   const struct poly_tess_params *tp, const uint32_t *out_draws, uint64_t unrolled,
                                   uint64_t ro_sink, const uint32_t *blk_in, size_t blk_size)
{
   struct pvr_cmd_buffer_state *state = &cmd_buffer->state;
   struct vk_dynamic_graphics_state *const dyn = &cmd_buffer->vk.dynamic_graphics_state;
   const uint32_t wg[3] = { 1, 1, 1 };
   struct pvr_sub_cmd *pre2 = NULL;
   VkResult result;

   const bool xfb = state->xfb_state.apple_active && p->xfb && p->xfb_static_prims >= 0;
   const bool count_xfb = state->xfb_state.apple_active && p->xfb && !xfb && p->gs_count;
   if (state->xfb_state.apple_active && p->xfb && !xfb && !count_xfb)
      pvr_g4p_not_done("transform feedback of a geometry shader whose output count is not known at compile "
                     "time is not captured");
   if (pvr_apple_poly_pre2(cmd_buffer, &pre2) != VK_SUCCESS || !pre2)
      return;

   const enum mesa_prim gs_in = tp->points_mode ? MESA_PRIM_POINTS : tp->isolines ? MESA_PRIM_LINES : MESA_PRIM_TRIANGLES;
   const enum poly_gs_shape shape = (enum poly_gs_shape)p->gs_shape;
   const unsigned vpp = mesa_vertices_per_prim(gs_in);

   /* the buffers, for the most indices the patches can make (capped) */
   const uint64_t out_B = MAX2(poly_tcs_in_size(1, p->tes_outputs), 16u);
   const uint64_t vb_cap = MIN2(MAX2(unrolled * PVR_APPLE_TESSGS_PATCH_INDICES * out_B, 64ull << 10),
                                PVR_APPLE_TESSGS_VB_CAP);
   struct poly_vertex_params tvp;
   poly_vertex_params_init(&tvp, p->tes_outputs, wg);
   /* past the limit the draw's buffers come from the tessellation heap, at the fixup */
   const uint64_t own_max =
      g4p_opt(TESSGSOWNMB) ? strtoull(g4p_opt(TESSGSOWNMB), NULL, 0) << 20 : PVR_APPLE_TESSGS_OWN_MAX;
   const bool pooled = state->apple_tessgs_own_B + vb_cap > own_max;
   uint64_t heap_mem = 0, heap_addr = 0, sink = 0;
   struct pvr_suballoc_bo *heap_bo = NULL;
   if (pooled) {
      heap_bo = pvr_apple_tess_heap(cmd_buffer->device, &heap_mem, &heap_addr);
      sink = pvr_apple_poly_alloc(cmd_buffer, MAX2(out_B, (uint64_t)p->gs_max_indices * 4));
      if (!heap_bo || !sink)
         return;
      tvp.output_buffer = sink;
   } else {
      tvp.output_buffer = pvr_apple_poly_alloc_dumped(cmd_buffer, vb_cap);
      state->apple_tessgs_own_B += vb_cap;
   }

   struct poly_geometry_params gp;
   poly_geometry_params_init(&gp, gs_in, wg);
   /*
    * the rast draw's instances: one per input primitive for the static indexed / per-primitive shapes (GPU-side:
    * patched before the render with the count, the placeholder 2 makes VDMCTRL_INDEX_LIST3 present), else one
    */
   const bool inst_per_prim = shape == POLY_GS_SHAPE_STATIC_INDEXED || shape == POLY_GS_SHAPE_STATIC_PER_PRIM;
   const uint32_t rast_instances = inst_per_prim ? 2 : 1;
   uint64_t ib_cap = 0;
   if (shape == POLY_GS_SHAPE_DYNAMIC_INDEXED) {
      ib_cap = MIN2(MAX2(vb_cap / out_B / vpp * MAX2(p->gs_max_indices, 1u) * 4, 64ull << 10), PVR_APPLE_TESSGS_IB_CAP);
      if (pooled) {
         gp.output_index_buffer = heap_mem; /* (the list's address: its low word is patched before the render) */
      } else {
         gp.output_index_buffer = pvr_apple_poly_alloc_dumped(cmd_buffer, ib_cap);
         state->apple_tessgs_own_B += ib_cap;
      }
   } else if (shape == POLY_GS_SHAPE_STATIC_INDEXED) {
      uint32_t idx[ARRAY_SIZE(p->gs_topology)];
      for (unsigned i = 0; i < p->gs_max_indices && i < ARRAY_SIZE(idx); i++)
         idx[i] = p->gs_topology[i] == 0xff ? ~0u : p->gs_topology[i];
      gp.output_index_buffer = pvr_apple_poly_upload(cmd_buffer, idx, (uint64_t)p->gs_max_indices * 4);
   }
   gp.draw.first_index = 0;
   uint32_t *counts;
   const uint64_t max_inputs = vb_cap / out_B / vpp + 1;
   if (!pvr_apple_poly_count_buffer(cmd_buffer, p, &gp, max_inputs, &counts))
      return;
   if (!tvp.output_buffer || (poly_gs_indexed(shape) && !gp.output_index_buffer))
      return;

   struct pvr_suballoc_bo *tvp_bo, *gp_bo;
   if (pvr_arch_cmd_buffer_upload_general(cmd_buffer, &tvp, sizeof(tvp), &tvp_bo) != VK_SUCCESS ||
       pvr_apple_poly_upload_gp_bo(cmd_buffer, &gp, p, PVR_APPLE_POLY_ATOMIC_TESS_INVOCATIONS, &gp_bo) != VK_SUCCESS)
      return;
   struct poly_vertex_params *tvp_map = pvr_bo_suballoc_get_map_addr(tvp_bo);
   struct poly_geometry_params *gp_map = pvr_bo_suballoc_get_map_addr(gp_bo);
   struct pvr_apple_tessgs_fixup fx = {
      .fn = pvr_apple_tessgs_fixup_fn,
      .out_draws = out_draws,
      .tvp = tvp_map,
      .gp = gp_map,
      .tes_outputs = p->tes_outputs,
      .vb_cap = vb_cap,
      .ib_cap = ib_cap,
      .gs_in = gs_in,
      .shape = shape,
      .max_indices = p->gs_max_indices,
      .rec = pvr_apple_xfb_rec_add(cmd_buffer, xfb),
      .xfb_vpp = p->xfb_vpp,
      .xfb_prims = p->xfb && p->xfb_static_prims >= 0 ? p->xfb_static_prims : 1,
      .xfb = xfb,
      .counts = counts,
      .count_words = p->gs_count_words,
      .max_counts = max_inputs,
      .heap = pooled ? (uint8_t *)pvr_bo_suballoc_get_map_addr(heap_bo) + cmd_buffer->device->apple_tess_heap_B : NULL,
      .sink = sink,
   };
   for (unsigned b = 0; xfb && b < 4; b++) {
      const struct pvr_xfb_binding *bd = &state->xfb_state.bindings[b];
      if (!(p->xfb_buffers & (1u << b)))
         continue;
      const uint64_t cap = bd->buffer_addr.addr && bd->buffer_limit.addr > bd->buffer_addr.addr
                              ? bd->buffer_limit.addr - bd->buffer_addr.addr
                              : 0;
      const uint64_t used = state->xfb_state.apple_written[b];
      fx.xfb_stride[b] = p->xfb_stride[b];
      fx.xfb_addr[b] = bd->buffer_addr.addr + used;
      fx.xfb_room[b] = cap > used ? cap - used : 0;
   }
   util_dynarray_append(&pre2->compute.apple_tessgs_fixups, fx);

   /* the block for the TES, the GS and the rast VS: their parameters, the tessellator's output topology */
   uint32_t blk[PVR_APPLE_POLY_PC_SIZE / 4];
   memcpy(blk, blk_in, MIN2(sizeof(blk), blk_size));
#define POLY_PC64(off, v)                                                                                             \
   do {                                                                                                               \
      blk[((off) - PVR_POLY_PC_OFFSET) / 4] = (uint32_t)(v);                                                          \
      blk[((off) - PVR_POLY_PC_OFFSET) / 4 + 1] = (uint32_t)((uint64_t)(v) >> 32);                                    \
   } while (0)
#define POLY_PC32(off, v) blk[((off) - PVR_POLY_PC_OFFSET) / 4] = (uint32_t)(v)
   POLY_PC64(PVR_POLY_PC_VERTEX_PARAMS, tvp_bo->dev_addr.addr);
   POLY_PC64(PVR_POLY_PC_GEOMETRY_PARAMS, gp_bo->dev_addr.addr);
   POLY_PC32(PVR_POLY_PC_TOPOLOGY, gs_in);
   POLY_PC32(PVR_POLY_PC_FIRST_VERTEX, 0);
   POLY_PC32(PVR_POLY_PC_BASE_INSTANCE, 0);
#undef POLY_PC64
#undef POLY_PC32
   struct pvr_push_constants pc = state->push_consts[PVR_STAGE_ALLOCATION_VERTEX_GEOMETRY];
   pc.dev_addr = PVR_DEV_ADDR_INVALID;
   update_push_constants(&pc, PVR_POLY_PC_OFFSET, sizeof(blk), blk);

   /* (CPU views of packed structs: by offset) */
   const uint32_t *tvp_grid = (const uint32_t *)((const uint8_t *)tvp_map + offsetof(struct poly_vertex_params, grid));
   const uint32_t *gp_grid = (const uint32_t *)((const uint8_t *)gp_map + offsetof(struct poly_geometry_params, grid));
   const uint32_t *gp_count =
      (const uint32_t *)((const uint8_t *)gp_map + offsetof(struct poly_geometry_params, draw.index_count));
   pvr_apple_poly_dispatch_patched(cmd_buffer, pre2, p->tes, &pc, wg, tvp_grid);
   if (p->gs)
      pvr_apple_poly_dispatch_patched(cmd_buffer, pre2, p->gs, &pc, wg, gp_grid);
   if (count_xfb) {
      pvr_apple_poly_dispatch_patched(cmd_buffer, pre2, p->gs_count, &pc, wg, gp_grid);
      pvr_apple_poly_gsxfb(cmd_buffer, p, gp_map, counts, max_inputs);
   }

   /* the rast draw: poly's shape, the GS's rast VS; its index count patched in from gp.draw before the render */
   const bool hw_indexed = poly_gs_indexed(shape);
   const VkPrimitiveTopology rast_topo = pvr_apple_rast_topology((enum mesa_prim)p->gs_mode);
   const VkPrimitiveTopology saved_topo = dyn->ia.primitive_topology;
   const bool saved_restart = dyn->ia.primitive_restart_enable;
   const VkIndexType saved_itype = state->index_buffer_binding.type;
   const struct pvr_cmd_buffer_draw_state draw_state = { .draw_indexed = hw_indexed };

   /* gl_Layer and gl_ViewportIndex as for a geometry pipeline (pvr_apple_poly_draw) */
   const bool layered = pvr_apple_poly_layered(cmd_buffer, p);
   struct pvr_apple_poly_viewports vps;
   pvr_apple_poly_viewports_save(dyn, p, &vps);

   dyn->ia.primitive_topology = rast_topo;
   dyn->ia.primitive_restart_enable = hw_indexed;
   state->index_buffer_binding.type = VK_INDEX_TYPE_UINT32;
   BITSET_SET(dyn->dirty, MESA_VK_DYNAMIC_IA_PRIMITIVE_TOPOLOGY);
   BITSET_SET(dyn->dirty, MESA_VK_DYNAMIC_IA_PRIMITIVE_RESTART_ENABLE);
   BITSET_SET(dyn->dirty, MESA_VK_DYNAMIC_RS_FRONT_FACE);
   for (uint32_t v = 0; v < vps.count; v++) {
      blk[(PVR_POLY_PC_VIEWPORT - PVR_POLY_PC_OFFSET) / 4] = v;
      update_push_constants(&state->push_consts[PVR_STAGE_ALLOCATION_VERTEX_GEOMETRY], PVR_POLY_PC_OFFSET, sizeof(blk),
                            blk);
      pvr_apple_poly_viewports_select(dyn, &vps, v);
      state->dirty.isp_userpass = true;
      if (layered) {
         const uint32_t zero = 0;
         update_push_constants(&state->push_consts[PVR_STAGE_ALLOCATION_FRAGMENT], PVR_POLY_PC_LAYER, 4, &zero);
      }
      pvr_update_draw_state(state, &draw_state);
      result = pvr_validate_draw_state(cmd_buffer);
      if (result == VK_SUCCESS) {
         struct pvr_sub_cmd_gfx *gsub = &state->current_sub_cmd->gfx;
         if (layered)
            pvr_apple_poly_mark_layered(cmd_buffer);
         gsub->apple_poly_draws++;
         pvr_apple_poly_emit_index_list(cmd_buffer, gsub, rast_topo,
                                        hw_indexed ? PVR_DEV_ADDR(gp.output_index_buffer) : PVR_DEV_ADDR_INVALID, 1,
                                        rast_instances);
         /* INDEX_LIST2 (the count) is the last word, or the one before INDEX_LIST3 (instances - 1) */
         const struct pvr_apple_count_patch cp = {
            .word = (uint32_t *)gsub->control_stream.next - (inst_per_prim ? 2 : 1),
            .src = gp_count,
         };
         util_dynarray_append(&gsub->apple_count_patches, cp);
         if (pooled && shape == POLY_GS_SHAPE_DYNAMIC_INDEXED) {
            /* the heap lies in one 4 GiB block: the high part recorded is right (a dropped draw has no indices) */
            const struct pvr_apple_count_patch ap = {
               .word = (uint32_t *)gsub->control_stream.next - 2,
               .src = (const uint32_t *)((const uint8_t *)gp_map +
                                         offsetof(struct poly_geometry_params, output_index_buffer)),
               .mul = 1,
            };
            util_dynarray_append(&gsub->apple_count_patches, ap);
         }
         if (inst_per_prim) {
            const struct pvr_apple_count_patch ip = {
               .word = (uint32_t *)gsub->control_stream.next - 1,
               .src = (const uint32_t *)((const uint8_t *)gp_map + offsetof(struct poly_geometry_params, draw.instance_count)),
               .bias = -1,
            };
            util_dynarray_append(&gsub->apple_count_patches, ip);
         }
      }
   }
   pvr_apple_poly_viewports_restore(dyn, &vps);

   dyn->ia.primitive_topology = saved_topo;
   dyn->ia.primitive_restart_enable = saved_restart;
   state->index_buffer_binding.type = saved_itype;
   BITSET_SET(dyn->dirty, MESA_VK_DYNAMIC_IA_PRIMITIVE_TOPOLOGY);
   BITSET_SET(dyn->dirty, MESA_VK_DYNAMIC_IA_PRIMITIVE_RESTART_ENABLE);
   BITSET_SET(dyn->dirty, MESA_VK_DYNAMIC_RS_FRONT_FACE);
   state->dirty.isp_userpass = true;

   if (g4p_opt(POLYDBG))
      mesa_loge("g4p poly tess+gs draw: %" PRIu64 " patches, GS in %u, shape %u, mode %u, max_indices %u, TES outputs "
                "%#" PRIx64 " (%" PRIu64 " B cap), GS indices %" PRIu64 " B cap, rast instances %u%s",
                unrolled, gs_in, shape, p->gs_mode, p->gs_max_indices, p->tes_outputs, vb_cap, ib_cap, rast_instances,
                result == VK_SUCCESS ? "" : " (not drawn)");
}

/*
 * apple-g4p: whether the emulation can run a draw of @vertices vertices and @prims input primitives (all instances), of
 * up to @max_indices indices each: one workgroup per vertex and per primitive (the linear grid's count has 32 bits), and
 * poly's sizes and offsets are 32-bit
 */
static bool pvr_apple_poly_fits(uint64_t vertices, uint64_t prims, uint32_t max_indices)
{
   return vertices <= 1u << 24 && prims <= 1u << 24 && prims * MAX2(max_indices, 1) <= UINT32_MAX;
}

static bool pvr_apple_poly_tess_draw(struct pvr_cmd_buffer *cmd_buffer, const struct pvr_apple_poly_pipeline *p,
                                     bool indexed, uint32_t count, uint32_t instances, uint32_t first,
                                     int32_t vertex_offset, uint32_t first_instance)
{
   struct pvr_cmd_buffer_state *state = &cmd_buffer->state;
   struct vk_dynamic_graphics_state *const dyn = &cmd_buffer->vk.dynamic_graphics_state;
   const bool dbg = g4p_opt(POLYDBG);
   const uint32_t ips = dyn->ts.patch_control_points;
   VkResult result;

   if (!ips)
      return true;
   const uint32_t patches = count / ips;
   const uint64_t unrolled = (uint64_t)patches * instances;
   if (!unrolled)
      return true;
   /*
    * 2026-12-05: a draw of more instances than one dispatch grid takes runs as several draws of fewer instances, the
    * base instance advanced (tessellation.misc_draw.tess_factor_barrier_bug: 524288 instances of one patch)
    */
   if (instances > 1 && patches && ((uint64_t)count * instances > 65535 || unrolled > 65535) &&
       (uint64_t)count <= 65535 && patches <= 65535) {
      const uint32_t chunk = MIN2(65535 / count, 65535 / patches);
      const uint64_t chunk_vb = (uint64_t)poly_tcs_in_size(count * chunk, p->vs_outputs);
      bool ok = true;
      /* only a chunk's TCS reads its vertex outputs, and it has run when the next chunk's vertex shader starts */
      state->apple_tess_chunk_vb = chunk_vb ? pvr_apple_poly_alloc(cmd_buffer, chunk_vb) : 0;
      /*
       * 2026-12-23: a compute job has 10 s at most (the kernel's cap): a new pre-pass every four chunks (one job for
       * all 33 of tess_factor_barrier_bug, 170 million atomics, ran past it: device lost).
       */
      for (uint32_t i = 0, k = 0; ok && i < instances; i += chunk, k++) {
         struct pvr_sub_cmd *cur = state->current_sub_cmd;
         if (k && k % 4 == 0 && cur && cur->type == PVR_SUB_CMD_TYPE_GRAPHICS &&
             cur->gfx.apple_poly_pre) {
            result = pvr_apple_poly_pre_finish(cmd_buffer, &cur->gfx);
            if (result != VK_SUCCESS) {
               pvr_cmd_buffer_set_error_unwarned(cmd_buffer, result);
               break;
            }
         }
         ok = pvr_apple_poly_tess_draw(cmd_buffer, p, indexed, count, MIN2(chunk, instances - i), first, vertex_offset,
                                       first_instance + i);
      }
      state->apple_tess_chunk_vb = 0;
      return ok;
   }
   if (!pvr_apple_poly_fits((uint64_t)count * instances, unrolled, 1)) {
      pvr_g4p_not_done("tessellation draw dropped: %u vertices x %u instances (%" PRIu64 " patches)", count,
                instances, unrolled);
      return true;
   }

   result = pvr_arch_cmd_buffer_start_sub_cmd(cmd_buffer, PVR_SUB_CMD_TYPE_GRAPHICS);
   if (result != VK_SUCCESS)
      return true;
   struct pvr_sub_cmd *pre = NULL;
   if (pvr_apple_poly_pre(cmd_buffer, &pre) != VK_SUCCESS)
      return true;

   static const uint8_t zeros[64];
   const uint64_t ro_sink = pvr_apple_poly_upload(cmd_buffer, zeros, sizeof(zeros));
   const uint32_t wg[3] = { 1, 1, 1 };

   /* the VS as compute: as for a geometry pipeline */
   struct poly_vertex_params vp;
   poly_vertex_params_init(&vp, p->vs_outputs, wg);
   if (indexed) {
      const struct pvr_buffer *ib = state->index_buffer_binding.buffer;
      const uint32_t isz = vk_index_type_to_bytes(state->index_buffer_binding.type);
      const uint64_t off = state->index_buffer_binding.offset;
      const uint64_t avail = ib && ib->vk.size > off ? ib->vk.size - off : 0;
      const uint32_t range_el = (uint32_t)MIN2(avail / isz, UINT32_MAX);

      vp.index_size_B = isz;
      vp.index_buffer = poly_index_buffer(ib ? ib->dev_addr.addr + off : ro_sink, range_el, first, isz, ro_sink);
      vp.index_buffer_range_el = poly_index_buffer_range_el(range_el, first);
   }
   poly_vertex_params_set_draw(&vp, count, instances);
   const uint64_t vb_size = (uint64_t)poly_tcs_in_size(count * instances, p->vs_outputs);
   vp.output_buffer = !vb_size                      ? ro_sink
                      : state->apple_tess_chunk_vb ? state->apple_tess_chunk_vb
                                                   : pvr_apple_poly_alloc_dumped(cmd_buffer, vb_size);

   /* the tessellation parameters (hk_upload_tess_params) */
   struct poly_tess_params tp = { 0 };
   uint64_t heap_mem, heap_addr;
   struct pvr_suballoc_bo *heap_bo = pvr_apple_tess_heap(cmd_buffer->device, &heap_mem, &heap_addr);
   const uint64_t heap_B = cmd_buffer->device->apple_tess_heap_B;
   if (!heap_bo)
      pvr_cmd_buffer_set_error_unwarned(cmd_buffer, VK_ERROR_OUT_OF_DEVICE_MEMORY);
   pre->compute.apple_tess = true;
   struct pvr_suballoc_bo *blob_bo;
   const uint64_t blob_B = unrolled * (p->tcs_stride_B + 8) + 5 * 4;
   if (!heap_bo) {
      pvr_cmd_buffer_set_error_unwarned(cmd_buffer, VK_ERROR_OUT_OF_DEVICE_MEMORY);
      return true;
   }
   if (!ro_sink || !vp.output_buffer ||
       pvr_arch_cmd_buffer_alloc_mem(cmd_buffer, cmd_buffer->device->heaps.general_heap, blob_B, &blob_bo) != VK_SUCCESS)
      return true;
   const uint64_t blob = blob_bo->dev_addr.addr;
   if (g4p_opt(TESSDUMP) && pvr_apple_tess_ndumps + 2 <= ARRAY_SIZE(pvr_apple_tess_dumps)) {
      const struct {
         struct pvr_suballoc_bo *bo;
         uint64_t bytes;
         const char *name;
      } d[] = { { heap_bo, heap_B, "heap" }, { blob_bo, blob_B, "blob" } };
      for (unsigned i = 0; i < ARRAY_SIZE(d); i++) {
         pvr_apple_tess_dumps[pvr_apple_tess_ndumps].map = pvr_bo_suballoc_get_map_addr(d[i].bo);
         pvr_apple_tess_dumps[pvr_apple_tess_ndumps].addr = d[i].bo->dev_addr.addr;
         pvr_apple_tess_dumps[pvr_apple_tess_ndumps].bytes = (uint32_t)d[i].bytes;
         snprintf(pvr_apple_tess_dumps[pvr_apple_tess_ndumps].name, 16, "%s", d[i].name);
         pvr_apple_tess_ndumps++;
      }
   }
   tp.heap = heap_addr;
   tp.patch_coord_buffer = heap_mem;
   tp.tcs_buffer = blob;
   tp.coord_allocs = blob + unrolled * p->tcs_stride_B;
   tp.counts = tp.coord_allocs + unrolled * 4;
   tp.out_draws = tp.counts + unrolled * 4;
   tp.tcs_stride_el = p->tcs_stride_B / 4;
   tp.input_patch_size = ips;
   tp.output_patch_size = p->tcs_out_patch_size;
   tp.tcs_patch_constants = p->tcs_patch_constants;
   tp.tcs_per_vertex_outputs = p->tcs_per_vertex_outputs;
   tp.patches_per_instance = patches;
   tp.nr_patches = (uint32_t)unrolled;
   tp.partitioning = p->tess_spacing == TESS_SPACING_EQUAL            ? POLY_TESS_PARTITIONING_INTEGER
                     : p->tess_spacing == TESS_SPACING_FRACTIONAL_ODD ? POLY_TESS_PARTITIONING_FRACTIONAL_ODD
                                                                      : POLY_TESS_PARTITIONING_FRACTIONAL_EVEN;
   tp.points_mode = p->tess_points;
   tp.isolines = p->tess_primitive == TESS_PRIMITIVE_ISOLINES;
   if (!tp.points_mode && !tp.isolines)
      tp.ccw = p->tess_ccw ^ (dyn->ts.domain_origin == VK_TESSELLATION_DOMAIN_ORIGIN_LOWER_LEFT);
   const uint64_t vp_addr = pvr_apple_poly_upload(cmd_buffer, &vp, sizeof(vp));
   const uint64_t tp_addr = pvr_apple_poly_upload(cmd_buffer, &tp, sizeof(tp));
   if (!vp_addr || !tp_addr)
      return true;
   if (g4p_opt(TESSDUMP) && pvr_apple_tess_ndumps < ARRAY_SIZE(pvr_apple_tess_dumps)) {
      static_assert(sizeof(tp) <= sizeof(pvr_apple_tess_tp_copy), "tess params dump");
      memcpy(pvr_apple_tess_tp_copy, &tp, sizeof(tp));
      pvr_apple_tess_dumps[pvr_apple_tess_ndumps].map = pvr_apple_tess_tp_copy;
      pvr_apple_tess_dumps[pvr_apple_tess_ndumps].addr = tp_addr;
      pvr_apple_tess_dumps[pvr_apple_tess_ndumps].bytes = sizeof(tp);
      snprintf(pvr_apple_tess_dumps[pvr_apple_tess_ndumps].name, 16, "tp");
      pvr_apple_tess_ndumps++;
   }

   uint32_t blk[PVR_APPLE_POLY_PC_SIZE / 4] = { 0 };
#define POLY_PC64(off, v)                                                                                             \
   do {                                                                                                               \
      blk[((off) - PVR_POLY_PC_OFFSET) / 4] = (uint32_t)(v);                                                          \
      blk[((off) - PVR_POLY_PC_OFFSET) / 4 + 1] = (uint32_t)((uint64_t)(v) >> 32);                                    \
   } while (0)
#define POLY_PC32(off, v) blk[((off) - PVR_POLY_PC_OFFSET) / 4] = (uint32_t)(v)
   POLY_PC64(PVR_POLY_PC_VERTEX_PARAMS, vp_addr);
   POLY_PC64(PVR_POLY_PC_TESS_PARAMS, tp_addr);
   POLY_PC64(PVR_POLY_PC_RO_SINK, ro_sink);
   POLY_PC32(PVR_POLY_PC_TOPOLOGY, MESA_PRIM_PATCHES);
   POLY_PC32(PVR_POLY_PC_PROVOKING_LAST, dyn->rs.provoking_vertex == VK_PROVOKING_VERTEX_MODE_LAST_VERTEX_EXT);
   POLY_PC32(PVR_POLY_PC_FIRST_VERTEX, indexed ? (uint32_t)vertex_offset : first);
   POLY_PC32(PVR_POLY_PC_BASE_INSTANCE, first_instance);
   POLY_PC32(PVR_POLY_PC_DRAW_ID, state->draw_index);
   for (unsigned b = 0; b < ARRAY_SIZE(p->vbo_slot); b++) {
      if (!p->vbo_slot[b])
         continue;
      const struct pvr_vertex_binding *vb = &state->vertex_bindings[b];
      POLY_PC64(PVR_POLY_PC_VBO + 8 * (p->vbo_slot[b] - 1),
                (vb->buffer ? vb->buffer->dev_addr.addr + vb->offset : ro_sink) | (uint64_t)dyn->vi_binding_strides[b] << 40);
      POLY_PC32(PVR_POLY_PC_VBO_SIZE + 4 * (p->vbo_slot[b] - 1), vb->buffer ? MIN2(vb->size, UINT32_MAX) : 0);
   }
#undef POLY_PC64
#undef POLY_PC32
   struct pvr_push_constants pc = state->push_consts[PVR_STAGE_ALLOCATION_VERTEX_GEOMETRY];
   pc.dev_addr = PVR_DEV_ADDR_INVALID;
   update_push_constants(&pc, PVR_POLY_PC_OFFSET, sizeof(blk), blk);
   if (pvr_flush_push_descriptors(cmd_buffer, &state->gfx_desc_state) != VK_SUCCESS)
      return true;

   /* VS, TCS (a workgroup of the output patch size per patch), tessellate (count), prefix sum, tessellate */
   /* G4P_TESSSKIP=mask (bisection): 1 VS, 2 TCS, 4 count, 8 prefix sum, 16 writing pass not dispatched */
   const unsigned tskip = g4p_opt(TESSSKIP) ? strtoul(g4p_opt(TESSSKIP), NULL, 0) : 0;
   if (!(tskip & 1))
      pvr_apple_poly_dispatch(cmd_buffer, pre, p->vs, &pc, (uint32_t[]){ count, instances, 1 });
   if (!(tskip & 2))
      pvr_apple_poly_dispatch(cmd_buffer, pre, p->tcs, &pc, (uint32_t[]){ patches, instances, 1 });
   const char *tess_kernel = tp.isolines ? "tess_isoline"
                             : p->tess_primitive == TESS_PRIMITIVE_QUADS ? "tess_quad"
                                                                          : "tess_tri";
   struct {
      uint64_t p;
      uint32_t mode;
   } targs = { tp_addr, POLY_TESS_MODE_COUNT };
   struct {
      uint64_t p, c_prims, c_invs;
      uint32_t increment;
   } sargs = { tp_addr, ro_sink, ro_sink, 0 };
   struct pvr_poly_kernel_spec tspec = {
      .on = true,
      .mode = POLY_TESS_MODE_COUNT,
      .partitioning = tp.partitioning,
      .points = !!tp.points_mode,
   };
   if ((!(tskip & 4) && !pvr_apple_poly_kernel_dispatch(cmd_buffer, pre, tess_kernel, &tspec, &targs, 12, (uint32_t)unrolled)) ||
       (!(tskip & 8) && !pvr_apple_poly_kernel_dispatch(cmd_buffer, pre, "prefix_sum_tess", NULL, &sargs, 28, 1))) {
      pvr_g4p_not_done("tessellation draws dropped: the tessellator kernels are not usable on the A8");
      return true;
   }
   targs.mode = POLY_TESS_MODE_WITH_COUNTS;
   tspec.mode = POLY_TESS_MODE_WITH_COUNTS;
   if (!(tskip & 16))
      pvr_apple_poly_kernel_dispatch(cmd_buffer, pre, tess_kernel, &tspec, &targs, 12, (uint32_t)unrolled);

   /* M6: with a GS, the TES and the GS run in a second pre-pass and the GS's rast VS draws */
   if (p->tess_gs) {
      pvr_apple_poly_tess_gs(cmd_buffer, p, &tp, (const uint32_t *)((const uint8_t *)pvr_bo_suballoc_get_map_addr(blob_bo) +
                                                                    (tp.out_draws - blob)),
                             unrolled, ro_sink, blk, sizeof(blk));
      return true;
   }

   struct pvr_apple_xfb_rec *rec = pvr_apple_xfb_rec_add(cmd_buffer, false);
   if (rec) {
      rec->gen_src = (const uint32_t *)((const uint8_t *)pvr_bo_suballoc_get_map_addr(blob_bo) + (tp.out_draws - blob));
      rec->gen_vpp = tp.points_mode ? 1 : tp.isolines ? 2 : 3;
   }

   /* the draw: the TES as the vertex shader, U32 indices at the heap base, the count patched before submit */
   const VkPrimitiveTopology rast_topo = tp.points_mode ? VK_PRIMITIVE_TOPOLOGY_POINT_LIST
                                         : tp.isolines  ? VK_PRIMITIVE_TOPOLOGY_LINE_LIST
                                                        : VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
   const VkPrimitiveTopology saved_topo = dyn->ia.primitive_topology;
   const bool saved_restart = dyn->ia.primitive_restart_enable;
   const VkIndexType saved_itype = state->index_buffer_binding.type;
   const VkFrontFace saved_ff = dyn->rs.front_face;
   const struct pvr_cmd_buffer_draw_state draw_state = { .draw_indexed = true };

   update_push_constants(&state->push_consts[PVR_STAGE_ALLOCATION_VERTEX_GEOMETRY], PVR_POLY_PC_OFFSET, sizeof(blk),
                         blk);
   /*
    * 2026-12-05: the front face flipped by the domain's winding (as honeykrisp's cull state for tessellation
    * without a GS): poly's tessellator emits its triangles in one orientation (tessellation.winding: every ccw case
    * failed, every cw one passed).
    */
   if (p->tess_ccw ^ (dyn->ts.domain_origin == VK_TESSELLATION_DOMAIN_ORIGIN_LOWER_LEFT))
      dyn->rs.front_face = saved_ff == VK_FRONT_FACE_CLOCKWISE ? VK_FRONT_FACE_COUNTER_CLOCKWISE
                                                               : VK_FRONT_FACE_CLOCKWISE;
   dyn->ia.primitive_topology = rast_topo;
   dyn->ia.primitive_restart_enable = false;
   state->index_buffer_binding.type = VK_INDEX_TYPE_UINT32;
   BITSET_SET(dyn->dirty, MESA_VK_DYNAMIC_IA_PRIMITIVE_TOPOLOGY);
   BITSET_SET(dyn->dirty, MESA_VK_DYNAMIC_IA_PRIMITIVE_RESTART_ENABLE);
   BITSET_SET(dyn->dirty, MESA_VK_DYNAMIC_RS_FRONT_FACE);
   state->dirty.isp_userpass = true;
   pvr_update_draw_state(state, &draw_state);

   result = pvr_validate_draw_state(cmd_buffer);
   if (result == VK_SUCCESS) {
      struct pvr_sub_cmd_gfx *gsub = &state->current_sub_cmd->gfx;
      gsub->apple_poly_draws++;
      pvr_apple_poly_emit_index_list(cmd_buffer, gsub, rast_topo, PVR_DEV_ADDR(heap_mem), 0, 1);
      /* the draw's first index in the shared heap (out_draws[2], the prefix sum's): into the address's low word */
      const struct pvr_apple_count_patch ap = {
         .word = (uint32_t *)gsub->control_stream.next - 2,
         .src = (const uint32_t *)((const uint8_t *)pvr_bo_suballoc_get_map_addr(blob_bo) + (tp.out_draws - blob)) + 2,
         .mul = 4,
         .base = (uint32_t)heap_mem,
      };
      util_dynarray_append(&gsub->apple_count_patches, ap);
      /* INDEX_LIST2 (the count) is the last word written for a one-instance draw */
      const struct pvr_apple_count_patch cp = {
         .word = (uint32_t *)gsub->control_stream.next - 1,
         .src = (const uint32_t *)((const uint8_t *)pvr_bo_suballoc_get_map_addr(blob_bo) + (tp.out_draws - blob)),
      };
      util_dynarray_append(&gsub->apple_count_patches, cp);
   }

   dyn->ia.primitive_topology = saved_topo;
   dyn->ia.primitive_restart_enable = saved_restart;
   state->index_buffer_binding.type = saved_itype;
   dyn->rs.front_face = saved_ff;
   BITSET_SET(dyn->dirty, MESA_VK_DYNAMIC_IA_PRIMITIVE_TOPOLOGY);
   BITSET_SET(dyn->dirty, MESA_VK_DYNAMIC_IA_PRIMITIVE_RESTART_ENABLE);
   BITSET_SET(dyn->dirty, MESA_VK_DYNAMIC_RS_FRONT_FACE);
   state->dirty.isp_userpass = true;

   if (dbg)
      mesa_loge("g4p poly tess draw: %s count %u inst %u, %u-vertex patches, %" PRIu64 " patches, %s, heap %" PRIu64
                " B at %#" PRIx64 ", tcs stride %u B%s",
                indexed ? "indexed" : "direct", count, instances, ips, unrolled, tess_kernel, heap_B, heap_mem,
                p->tcs_stride_B, result == VK_SUCCESS ? "" : " (not drawn)");
   return true;
}

/*
 * 2026-12-24: a primitives generated query counts what the geometry shader emits; the draw's own primitives were
 * counted before (GLES3.1 geometry_shading.query.primitives_generated_amplification / _instanced: 8 of 24). A static
 * topology's count is known here, a dynamic one's is read from the index buffer after the draw (pvr_query.c).
 */
static void pvr_apple_poly_count_gen(struct pvr_cmd_buffer *cmd_buffer, const struct pvr_apple_poly_pipeline *p,
                                     const struct poly_geometry_params *gp, uint32_t count, uint32_t instances)
{
   struct pvr_cmd_buffer_xfb_state *xs = &cmd_buffer->state.xfb_state;
   const struct pvr_winsys *ws = cmd_buffer->device->ws;
   const enum poly_gs_shape shape = (enum poly_gs_shape)p->gs_shape;
   const enum mesa_prim mode = (enum mesa_prim)p->gs_mode;
   const uint64_t own =
      apple_topo_prims(cmd_buffer->vk.dynamic_graphics_state.ia.primitive_topology, count) * instances;
   struct pvr_apple_xfb_rec rec = {
      .gen_vpp = mesa_vertices_per_prim(mode),
      .gen_list = mode == MESA_PRIM_POINTS || mode == MESA_PRIM_LINES || mode == MESA_PRIM_TRIANGLES,
   };

   if (shape == POLY_GS_SHAPE_DYNAMIC_INDEXED) {
      uint64_t avail = 0;
      const uint32_t *idx =
         ws->ops->apple_cpu_ptr ? ws->ops->apple_cpu_ptr(cmd_buffer->device->ws, gp->output_index_buffer, &avail) : NULL;
      struct pvr_apple_xfb_rec *r = idx ? pvr_apple_xfb_rec_add(cmd_buffer, false) : NULL;
      if (!r)
         return;
      r->gen_vpp = rec.gen_vpp;
      r->gen_list = rec.gen_list;
      r->gen_idx_count = (uint32_t)MIN2(gp->draw.index_count, avail / 4);
      r->gen_idx = idx;
      xs->apple_gen -= own;
      return;
   }

   uint64_t per_prim;
   if (shape == POLY_GS_SHAPE_STATIC_INDEXED) {
      unsigned run = 0;
      per_prim = 0;
      for (unsigned i = 0; i < MIN2(p->gs_max_indices, ARRAY_SIZE(p->gs_topology)); i++) {
         run = p->gs_topology[i] == 0xff ? 0 : run + 1;
         per_prim += run && (rec.gen_list ? run % rec.gen_vpp == 0 : run >= rec.gen_vpp);
      }
   } else {
      per_prim = u_decomposed_prims_for_vertices(mode, p->gs_max_indices);
   }
   xs->apple_gen += per_prim * gp->input_primitives - own;
}

/*
 * apple-g4p: the @count indices at @src (@avail readable ones of @isz bytes, the rest read as 0) as a list draw without
 * primitive restart: poly's vertex fetch knows no restart index (it was fetched as a vertex: device loss). Returns the
 * list's index count and writes them to @list (NULL: only counted); @any: whether there was a restart index at all.
 */
static uint32_t pvr_apple_unroll_restart(const void *src, uint64_t avail, uint32_t isz, enum mesa_prim mode,
                                         bool first_vtx, uint32_t count, uint32_t *list, bool *any)
{
   const uint32_t cut = isz == 4 ? UINT32_MAX : isz == 2 ? UINT16_MAX : UINT8_MAX;
   const unsigned vpp = mesa_vertices_per_prim(mode);
   uint32_t n = 0;
#define UNROLL_IDX(i)                                                                                                 \
   ((i) >= avail ? 0u                                                                                                  \
    : isz == 4   ? ((const uint32_t *)src)[i]                                                                          \
    : isz == 2   ? ((const uint16_t *)src)[i]                                                                          \
                 : ((const uint8_t *)src)[i])

   *any = false;
   for (uint32_t start = 0, i = 0; i <= count; i++) {
      if (i < count && UNROLL_IDX(i) != cut)
         continue;
      *any |= i < count;
      const uint32_t np = u_decomposed_prims_for_vertices(mode, i - start);
      for (uint32_t q = 0; list && q < np; q++)
         for (unsigned v = 0; v < vpp; v++)
            list[n + q * vpp + v] = UNROLL_IDX(start + poly_vertex_id_for_topology(mode, first_vtx, q, v, np));
      n += np * vpp;
      start = i + 1;
   }
#undef UNROLL_IDX
   return n;
}

static bool pvr_apple_first_vertex_provokes(const struct pvr_cmd_buffer *cmd_buffer)
{
   return cmd_buffer->vk.dynamic_graphics_state.rs.provoking_vertex != VK_PROVOKING_VERTEX_MODE_LAST_VERTEX_EXT;
}

/*
 * apple-g4p (2026-12-24): an indexed draw with primitive restart that cannot wait for the submission
 * (pvr_apple_poly_late_ok): its indices are read now, wrong when they are written later. Returns the address of the
 * list's 32-bit indices and sets its topology and count (0: nothing to draw); returns 0 when @count's indices hold no
 * restart, or cannot be read.
 */
static uint64_t pvr_apple_poly_unroll_restart(struct pvr_cmd_buffer *cmd_buffer, enum mesa_prim *prim, uint32_t *count,
                                              uint32_t first)
{
   struct pvr_cmd_buffer_state *state = &cmd_buffer->state;
   struct pvr_winsys *ws = cmd_buffer->device->ws;
   const struct pvr_buffer *ib = state->index_buffer_binding.buffer;
   const uint32_t isz = vk_index_type_to_bytes(state->index_buffer_binding.type);
   const uint64_t off = state->index_buffer_binding.offset + (uint64_t)first * isz;
   const bool first_vtx = pvr_apple_first_vertex_provokes(cmd_buffer);

   if (!ib || off >= ib->vk.size || !ws->ops->apple_cpu_ptr)
      return 0;
   uint64_t avail = 0;
   const void *src = ws->ops->apple_cpu_ptr(ws, ib->dev_addr.addr + off, &avail);
   if (!src) {
      pvr_g4p_not_done("primitive restart of a geometry shader draw: the index buffer cannot be read");
      return 0;
   }
   avail = MIN2(avail, ib->vk.size - off) / isz;

   bool any;
   const uint32_t n = pvr_apple_unroll_restart(src, avail, isz, *prim, first_vtx, *count, NULL, &any);
   if (!any)
      return 0;
   struct pvr_suballoc_bo *bo = NULL;
   if (n) {
      const VkResult result =
         pvr_arch_cmd_buffer_alloc_mem(cmd_buffer, cmd_buffer->device->heaps.general_heap, n * 4ull, &bo);
      if (result != VK_SUCCESS) {
         *count = 0;
         return 0;
      }
      pvr_apple_unroll_restart(src, avail, isz, *prim, first_vtx, *count, pvr_bo_suballoc_get_map_addr(bo), &any);
   }
   *count = n;
   *prim = u_decomposed_prim(*prim);
   return bo ? bo->dev_addr.addr : 0;
}

/*
 * The draw @first, @count of a fixup with primitive restart as a list: its address (0: no restart index, or nothing to
 * draw), its topology and count
 */
static uint64_t pvr_apple_gsind_unroll(const struct pvr_apple_gsind_fixup *f, uint32_t first, enum mesa_prim *prim,
                                       uint32_t *count)
{
   const uint64_t off = (uint64_t)first * f->index_size;
   uint64_t avail = 0;
   const void *src = first < f->index_range ? f->ws->ops->apple_cpu_ptr(f->ws, f->index_base + off, &avail) : NULL;

   if (!src || *count > 1u << 24)
      return 0;
   avail = MIN2(avail / f->index_size, f->index_range - first);
   bool any;
   const uint32_t n =
      pvr_apple_unroll_restart(src, avail, f->index_size, *prim, f->first_vtx, *count, NULL, &any);
   if (!any)
      return 0;
   uint32_t *list = f->list;
   uint64_t addr = f->list_addr, room = 0;
   if (n * 4ull > f->list_B) {
      addr = pvr_apple_tess_heap_take(f->heap, n * 4ull);
      list = addr ? f->ws->ops->apple_cpu_ptr(f->ws, addr, &room) : NULL;
      if (!list || room < n * 4ull) {
         pvr_g4p_not_done("geometry shader draw dropped: no room for its indices without restarts");
         *count = 0;
         return 0;
      }
   }
   if (n)
      pvr_apple_unroll_restart(src, avail, f->index_size, *prim, f->first_vtx, *count, list, &any);
   *count = n;
   *prim = u_decomposed_prim(*prim);
   return n ? addr : 0;
}

/* struct pvr_apple_gsind_fixup: before the draw's pre-pass is submitted */
static void pvr_apple_gsind_fixup_fn(const struct pvr_apple_gsind_fixup *f)
{
   struct poly_vertex_params *vp = f->vp;
   struct poly_geometry_params *gp = f->gp;
   const volatile uint32_t *src = f->src;
   uint32_t count = src[0], instances = src[1];
   const uint32_t first = src[2], base_instance = src[f->indexed ? 4 : 3];
   const uint32_t first_vertex = f->indexed ? src[3] : first;
   enum mesa_prim prim = (enum mesa_prim)f->prim;
   const enum poly_gs_shape shape = (enum poly_gs_shape)f->shape;
   const uint64_t list = f->restart && count && instances ? pvr_apple_gsind_unroll(f, first, &prim, &count) : 0;

   const uint64_t inputs = (uint64_t)u_decomposed_prims_for_vertices(prim, count) * instances;
   if (!pvr_apple_poly_fits((uint64_t)count * instances, inputs, f->max_indices) || inputs > f->max_inputs) {
      pvr_g4p_not_done("indirect geometry shader draw dropped: %u vertices x %u instances", count, instances);
      count = 0;
   }
   if (!instances || !u_decomposed_prims_for_vertices(prim, count))
      count = instances = 0;

   poly_geometry_params_set_draw(gp, prim, shape, f->max_indices, count, instances);
   const bool dyn_idx = shape == POLY_GS_SHAPE_DYNAMIC_INDEXED;
   const uint64_t vb_B = (uint64_t)count * instances * util_bitcount64(f->vs_outputs) * 16;
   const uint64_t ib_B = dyn_idx && count ? (uint64_t)gp->draw.index_count * 4 : 0;
   uint64_t vb = vb_B <= f->own_vb_B ? f->own_vb : 0;
   uint64_t ib = ib_B <= f->own_ib_B ? f->own_ib : 0;
   if (vb_B && !vb)
      vb = pvr_apple_tess_heap_take(f->heap, vb_B);
   if (ib_B && !ib)
      ib = pvr_apple_tess_heap_take(f->heap, ib_B);
   if ((vb_B && !vb) || (ib_B && !ib)) {
      pvr_g4p_not_done("indirect geometry shader draw dropped: the tessellation heap is full");
      count = instances = 0;
      poly_geometry_params_set_draw(gp, prim, shape, f->max_indices, 0, 0);
   }
   poly_vertex_params_set_draw(vp, count, instances);
   vp->output_buffer = vb ? vb : f->ro_sink;
   if (dyn_idx && ib)
      gp->output_index_buffer = ib;
   gp->draw.first_index = 0;
   if (!count)
      gp->draw.index_count = 0;
   gp->input_topology = prim;
   if (list) {
      vp->index_size_B = 4;
      vp->index_buffer = list;
      vp->index_buffer_range_el = count;
   } else if (f->indexed) {
      vp->index_size_B = f->index_size;
      vp->index_buffer = poly_index_buffer(f->index_base, f->index_range, first, f->index_size, f->ro_sink);
      vp->index_buffer_range_el = poly_index_buffer_range_el(f->index_range, first);
   }
   for (uint32_t i = 0; i < f->pc_count; i++) {
      f->pc[i][PVR_POLY_PC_FIRST_VERTEX / 4] = first_vertex;
      f->pc[i][PVR_POLY_PC_BASE_INSTANCE / 4] = base_instance;
      f->pc[i][PVR_POLY_PC_TOPOLOGY / 4] = prim;
   }
   if (g4p_opt(POLYDBG))
      mesa_loge("g4p poly indirect: %u x %u from %u (vertex %d, instance %u) read at submission: %u rast indices x %u",
                count, instances, first, (int32_t)first_vertex, base_instance, gp->draw.index_count,
                gp->draw.instance_count);
}

/* the push constants at @addr, for the fixup to write; false: they cannot be */
static bool pvr_apple_gsind_add_pc(struct pvr_cmd_buffer *cmd_buffer, struct pvr_apple_gsind_fixup *f, uint64_t addr)
{
   struct pvr_winsys *ws = cmd_buffer->device->ws;
   uint64_t avail = 0;
   uint32_t *m = addr ? (uint32_t *)ws->ops->apple_cpu_ptr(ws, addr, &avail) : NULL;

   if (!m || avail < PVR_POLY_PC_OFFSET + PVR_APPLE_POLY_PC_SIZE || f->pc_count >= ARRAY_SIZE(f->pc)) {
      pvr_g4p_not_done("an indirect geometry shader draw's push constants were not found");
      return false;
   }
   f->pc[f->pc_count++] = m;
   return true;
}

/*
 * apple-g4p (2026-12-27): whether an indirect draw of the bound geometry pipeline reads its parameters at submission
 * (struct pvr_apple_gsind_fixup). Not with tessellation, transform feedback or a primitives-generated query (sized or
 * counted on the CPU at record time). G4P_INDIRECTREC=1: at record time, as before.
 */
static bool pvr_apple_poly_late_ok(struct pvr_cmd_buffer *cmd_buffer)
{
   const struct pvr_cmd_buffer_state *state = &cmd_buffer->state;
   const struct pvr_apple_poly_pipeline *p = state->gfx_pipeline ? state->gfx_pipeline->apple_poly : NULL;
   uint64_t mem, heap;

   return p && !p->tess && !g4p_opt(INDIRECTREC) && !state->xfb_state.apple_active &&
          !state->xfb_state.apple_gen_pool && !pvr_cmd_uses_deferred_cs_cmds(cmd_buffer) &&
          pvr_apple_tess_heap(cmd_buffer->device, &mem, &heap);
}

/*
 * true: the bound pipeline is a geometry pipeline and the draw was handled here (drawn or dropped)
 *
 * @src (NULL: a direct draw): an indirect draw whose parameters are read at submission (pvr_apple_poly_late_ok); the
 * others are those read now, for its buffers' sizes. @new_pre: in a pre-pass after what is recorded so far, which
 * may write the parameters.
 */
static bool pvr_apple_poly_draw_src(struct pvr_cmd_buffer *cmd_buffer,
                                    bool indexed,
                                    uint32_t count,
                                    uint32_t instances,
                                    uint32_t first,
                                    int32_t vertex_offset,
                                    uint32_t first_instance,
                                    const uint32_t *src,
                                    bool new_pre)
{
   struct pvr_cmd_buffer_state *state = &cmd_buffer->state;
   struct vk_dynamic_graphics_state *const dyn = &cmd_buffer->vk.dynamic_graphics_state;
   const struct pvr_apple_poly_pipeline *p = state->gfx_pipeline ? state->gfx_pipeline->apple_poly : NULL;
   const bool dbg = g4p_opt(POLYDBG);
   VkResult result;

   if (!p)
      return false;
   if (!count || !instances)
      return true;
   if (p->tess)
      return pvr_apple_poly_tess_draw(cmd_buffer, p, indexed, count, instances, first, vertex_offset, first_instance);
   if (dbg)
      mesa_loge("g4p poly draw: xfb %d (static %d) active %d", p->xfb, p->xfb_static_prims, state->xfb_state.apple_active);
   const bool xfb = state->xfb_state.apple_active && p->xfb && (p->xfb_static_prims >= 0 || p->gs_count);
   /* resolved before the render: a count from the GPU, or after a draw whose count is */
   const bool late_xfb = xfb && (p->xfb_static_prims < 0 || state->xfb_state.apple_rec_xfb);
   if (state->xfb_state.apple_active && p->xfb && !xfb)
      pvr_g4p_not_done("transform feedback of a geometry shader whose output count is not known at compile "
                     "time is not captured");
   /*
    * M4: a layered GS draws layer 0's primitives only (PVR_POLY_PC_LAYER 0) unless G4P_LAYERREPLAY=1 renders once
    * per layer (below, pvr_arch_queue.c)
    */
   const bool layered = pvr_apple_poly_layered(cmd_buffer, p);

   enum mesa_prim prim = pvr_apple_mesa_prim(dyn->ia.primitive_topology);
   const uint32_t draw_count = count;
   const enum mesa_prim draw_prim = prim;
   const bool restart = indexed && dyn->ia.primitive_restart_enable;
   const uint64_t unrolled = restart && !src ? pvr_apple_poly_unroll_restart(cmd_buffer, &prim, &count, first) : 0;
   if (restart && src) {
      /* unrolled at submission: the longest list the draw can become sizes its buffers */
      count = u_decomposed_prims_for_vertices(prim, count) * mesa_vertices_per_prim(prim);
      prim = u_decomposed_prim(prim);
   }
   const enum poly_gs_shape shape = (enum poly_gs_shape)p->gs_shape;
   const uint32_t wg[3] = { 1, 1, 1 };
   const uint32_t prims = u_decomposed_prims_for_vertices(prim, count);

   if (!prims && !src)
      return true;
   if (!pvr_apple_poly_fits((uint64_t)count * instances, (uint64_t)prims * instances, p->gs_max_indices)) {
      pvr_g4p_not_done("geometry shader draw dropped: %u vertices x %u instances", count, instances);
      return true;
   }

   result = pvr_arch_cmd_buffer_start_sub_cmd(cmd_buffer, PVR_SUB_CMD_TYPE_GRAPHICS);
   if (result != VK_SUCCESS)
      return true;
   struct pvr_sub_cmd *pre = NULL;
   if (new_pre && state->current_sub_cmd->gfx.apple_poly_pre) {
      result = pvr_apple_poly_pre_finish(cmd_buffer, &state->current_sub_cmd->gfx);
      if (result != VK_SUCCESS) {
         pvr_cmd_buffer_set_error_unwarned(cmd_buffer, result);
         return true;
      }
   }
   if (pvr_apple_poly_pre(cmd_buffer, &pre) != VK_SUCCESS)
      return true;

   /* a zeroed sink for reads that must not fault (poly's ro_sink, unbound vertex buffers, no outputs) */
   static const uint8_t zeros[64];
   const uint64_t ro_sink = pvr_apple_poly_upload(cmd_buffer, zeros, sizeof(zeros));

   struct poly_vertex_params vp;
   poly_vertex_params_init(&vp, p->vs_outputs, wg);
   if (unrolled) {
      vp.index_size_B = 4;
      vp.index_buffer = unrolled;
      vp.index_buffer_range_el = count;
   } else if (indexed) {
      const struct pvr_buffer *ib = state->index_buffer_binding.buffer;
      const uint32_t isz = vk_index_type_to_bytes(state->index_buffer_binding.type);
      const uint64_t off = state->index_buffer_binding.offset;
      const uint64_t avail = ib && ib->vk.size > off ? ib->vk.size - off : 0;
      const uint32_t range_el = (uint32_t)MIN2(avail / isz, UINT32_MAX);

      vp.index_size_B = isz;
      vp.index_buffer = poly_index_buffer(ib ? ib->dev_addr.addr + off : ro_sink, range_el, first, isz, ro_sink);
      vp.index_buffer_range_el = poly_index_buffer_range_el(range_el, first);
   }
   poly_vertex_params_set_draw(&vp, count, instances);
   const uint64_t vb_size = (uint64_t)poly_tcs_in_size(count * instances, p->vs_outputs);

   struct poly_geometry_params gp;
   poly_geometry_params_init(&gp, prim, wg);
   poly_geometry_params_set_draw(&gp, prim, shape, p->gs_max_indices, count, instances);
   const uint64_t idx_bytes = shape == POLY_GS_SHAPE_DYNAMIC_INDEXED ? (uint64_t)gp.draw.index_count * 4
                              : shape == POLY_GS_SHAPE_STATIC_INDEXED ? (uint64_t)p->gs_max_indices * 4
                                                                      : 0;
   if (vb_size > PVR_APPLE_POLY_MAX_BUFFER || idx_bytes > PVR_APPLE_POLY_MAX_BUFFER) {
      pvr_g4p_not_done("geometry shader draw dropped: vertex outputs %" PRIu64 " bytes, indices %" PRIu64
                " bytes (cap %llu)",
                vb_size, idx_bytes, PVR_APPLE_POLY_MAX_BUFFER);
      return true;
   }
   vp.output_buffer = vb_size ? pvr_apple_poly_alloc_dumped(cmd_buffer, vb_size) : ro_sink;
   struct pvr_apple_gsind_fixup late = { .fn = pvr_apple_gsind_fixup_fn, .src = src };
   uint64_t heap_mem = 0, heap_addr = 0;
   if (src) {
      struct pvr_suballoc_bo *heap_bo = pvr_apple_tess_heap(cmd_buffer->device, &heap_mem, &heap_addr);
      if (!heap_bo) {
         pvr_cmd_buffer_set_error_unwarned(cmd_buffer, VK_ERROR_OUT_OF_DEVICE_MEMORY);
         return true;
      }
      late.heap = (uint8_t *)pvr_bo_suballoc_get_map_addr(heap_bo) + cmd_buffer->device->apple_tess_heap_B;
      late.own_vb = vb_size ? vp.output_buffer : 0;
      late.own_vb_B = vb_size;
      pre->compute.apple_tess = true; /* the heap is emptied before the render's first pre-pass */
   }
   if (shape == POLY_GS_SHAPE_DYNAMIC_INDEXED) {
      gp.output_index_buffer = pvr_apple_poly_alloc_dumped(cmd_buffer, MAX2(idx_bytes, 4));
      gp.draw.first_index = 0;
      if (src) {
         /* the list's address: its low word is patched before the render, the high part is the heap's */
         if (gp.output_index_buffer && gp.output_index_buffer >> 32 == heap_mem >> 32) {
            late.own_ib = gp.output_index_buffer;
            late.own_ib_B = idx_bytes;
         }
         gp.output_index_buffer = heap_mem;
      }
   } else if (shape == POLY_GS_SHAPE_STATIC_INDEXED) {
      /* poly's 8-bit static topology as 32-bit indices, 0xff restarts as 0xffffffff (the draw's cut index) */
      uint32_t idx[ARRAY_SIZE(p->gs_topology)];
      for (unsigned i = 0; i < p->gs_max_indices && i < ARRAY_SIZE(idx); i++)
         idx[i] = p->gs_topology[i] == 0xff ? ~0u : p->gs_topology[i];
      gp.output_index_buffer = pvr_apple_poly_upload(cmd_buffer, idx, idx_bytes);
   }
   /*
    * apple-g4p (2026-12-03): transform feedback from the GS, counted on the CPU as the vertex shader's (apple_xfb_draw):
    * with stream 0's primitives per input primitive known at compile time, the draw writes input primitives x that
    * many; the primitives that fit every buffer are captured (the rast VS writes vertices below xfb_verts only, at
    * xfb_base + vertex x stride), the rest dropped as Vulkan does. Not capturing: xfb_verts 0, nothing written.
    */
   if (xfb && !late_xfb) {
      struct pvr_cmd_buffer_xfb_state *xs = &state->xfb_state;
      const uint64_t total = (uint64_t)gp.input_primitives * (uint64_t)p->xfb_static_prims;
      uint64_t fit = total;
      for (unsigned b = 0; b < 4; b++) {
         const struct pvr_xfb_binding *bd = &xs->bindings[b];
         const uint64_t stride = p->xfb_stride[b];
         if (!(p->xfb_buffers & (1u << b)) || !stride)
            continue;
         const uint64_t cap = bd->buffer_addr.addr && bd->buffer_limit.addr > bd->buffer_addr.addr
                                 ? bd->buffer_limit.addr - bd->buffer_addr.addr
                                 : 0;
         const uint64_t room = cap > xs->apple_written[b] ? cap - xs->apple_written[b] : 0;
         fit = MIN2(fit, room / (p->xfb_vpp * stride));
      }
      for (unsigned b = 0; b < 4; b++) {
         if (!(p->xfb_buffers & (1u << b)) || !p->xfb_stride[b])
            continue;
         gp.xfb_base[b] = xs->bindings[b].buffer_addr.addr + xs->apple_written[b];
         xs->apple_written[b] += fit * p->xfb_vpp * p->xfb_stride[b];
      }
      gp.xfb_verts[0] = (uint32_t)MIN2(fit * p->xfb_vpp, UINT32_MAX);
      xs->apple_prims += fit;
      xs->apple_needed += total;
      /* past the buffer's end nothing is captured: as it should be (the query counts them) */
      if (dbg)
         mesa_loge("g4p poly xfb: %" PRIu64 " primitives (%d per input), %" PRIu64 " captured, base0 %#" PRIx64,
                   total, p->xfb_static_prims, fit, (uint64_t)gp.xfb_base[0]);
   }
   struct pvr_suballoc_bo *vp_bo = NULL;
   const uint64_t vp_addr =
      pvr_arch_cmd_buffer_upload_general(cmd_buffer, &vp, sizeof(vp), &vp_bo) == VK_SUCCESS ? vp_bo->dev_addr.addr : 0;
   /* a late draw: as many input primitives as a dispatch takes */
   const uint64_t max_inputs =
      src ? MAX2(PVR_APPLE_POLY_ATOMIC_TESS_INVOCATIONS, gp.input_primitives) : gp.input_primitives;
   uint32_t *counts;
   struct pvr_suballoc_bo *gp_bo;
   if (!pvr_apple_poly_count_buffer(cmd_buffer, p, &gp, max_inputs, &counts) ||
       pvr_apple_poly_upload_gp_bo(cmd_buffer, &gp, p, max_inputs, &gp_bo) != VK_SUCCESS)
      return true;
   const uint64_t gp_addr = gp_bo->dev_addr.addr;
   if (xfb && p->xfb_static_prims >= 0)
      pvr_apple_poly_fill_counts(counts, p->gs_count_words, gp.input_primitives, p->xfb_static_prims);
   if (!ro_sink || !vp_addr || !gp_addr || !vp.output_buffer || (idx_bytes && !gp.output_index_buffer))
      return true;
   if (dbg)
      mesa_loge("g4p poly draw: vp at %#" PRIx64 ": index_buffer %#" PRIx64 " size %u range %u verts %u output_buffer %#" PRIx64
                " outputs %#" PRIx64 "; gp at %#" PRIx64 "; ro_sink %#" PRIx64,
                vp_addr, vp.index_buffer, vp.index_size_B, vp.index_buffer_range_el, vp.verts_per_instance,
                vp.output_buffer, vp.outputs, gp_addr, ro_sink);

   /* the per-draw push constant block (pvr_poly.h PVR_POLY_PC_*) */
   uint32_t blk[PVR_APPLE_POLY_PC_SIZE / 4] = { 0 };
#define POLY_PC64(off, v)                                                                                             \
   do {                                                                                                               \
      blk[((off) - PVR_POLY_PC_OFFSET) / 4] = (uint32_t)(v);                                                          \
      blk[((off) - PVR_POLY_PC_OFFSET) / 4 + 1] = (uint32_t)((uint64_t)(v) >> 32);                                    \
   } while (0)
#define POLY_PC32(off, v) blk[((off) - PVR_POLY_PC_OFFSET) / 4] = (uint32_t)(v)
   POLY_PC64(PVR_POLY_PC_VERTEX_PARAMS, vp_addr);
   POLY_PC64(PVR_POLY_PC_GEOMETRY_PARAMS, gp_addr);
   POLY_PC64(PVR_POLY_PC_RO_SINK, ro_sink);
   POLY_PC32(PVR_POLY_PC_TOPOLOGY, prim);
   POLY_PC32(PVR_POLY_PC_PROVOKING_LAST, dyn->rs.provoking_vertex == VK_PROVOKING_VERTEX_MODE_LAST_VERTEX_EXT);
   POLY_PC32(PVR_POLY_PC_FIRST_VERTEX, indexed ? (uint32_t)vertex_offset : first);
   POLY_PC32(PVR_POLY_PC_BASE_INSTANCE, first_instance);
   POLY_PC32(PVR_POLY_PC_DRAW_ID, state->draw_index);
   for (unsigned b = 0; b < ARRAY_SIZE(p->vbo_slot); b++) {
      if (!p->vbo_slot[b])
         continue;
      const struct pvr_vertex_binding *vb = &state->vertex_bindings[b];
      POLY_PC64(PVR_POLY_PC_VBO + 8 * (p->vbo_slot[b] - 1),
                (vb->buffer ? vb->buffer->dev_addr.addr + vb->offset : ro_sink) | (uint64_t)dyn->vi_binding_strides[b] << 40);
      POLY_PC32(PVR_POLY_PC_VBO_SIZE + 4 * (p->vbo_slot[b] - 1), vb->buffer ? MIN2(vb->size, UINT32_MAX) : 0);
   }
#undef POLY_PC64
#undef POLY_PC32

   /* the variants' push constants: the application's vertex / geometry ones, then the block */
   struct pvr_push_constants pc = state->push_consts[PVR_STAGE_ALLOCATION_VERTEX_GEOMETRY];
   pc.dev_addr = PVR_DEV_ADDR_INVALID;
   update_push_constants(&pc, PVR_POLY_PC_OFFSET, sizeof(blk), blk);

   if (pvr_flush_push_descriptors(cmd_buffer, &state->gfx_desc_state) != VK_SUCCESS)
      return true;
   const uint32_t vs_grid[3] = { count, instances, 1 };
   const uint32_t gs_grid[3] = { gp.grid[0], gp.grid[1], 1 };
   uint8_t *vp_map = pvr_bo_suballoc_get_map_addr(vp_bo), *gp_map = pvr_bo_suballoc_get_map_addr(gp_bo);
   bool late_ok = true;
   if (src) {
      /* (CPU views of packed structs: by offset) */
      pvr_apple_poly_dispatch_patched(cmd_buffer, pre, p->vs, &pc, wg,
                                      (const uint32_t *)(vp_map + offsetof(struct poly_vertex_params, grid)));
      late_ok &= pvr_apple_gsind_add_pc(cmd_buffer, &late, pre->compute.apple_last_pc);
      if (p->gs) {
         pvr_apple_poly_dispatch_patched(cmd_buffer, pre, p->gs, &pc, wg,
                                         (const uint32_t *)(gp_map + offsetof(struct poly_geometry_params, grid)));
         late_ok &= pvr_apple_gsind_add_pc(cmd_buffer, &late, pre->compute.apple_last_pc);
      }
   } else {
      pvr_apple_poly_dispatch(cmd_buffer, pre, p->vs, &pc, vs_grid);
      if (p->gs)
         pvr_apple_poly_dispatch(cmd_buffer, pre, p->gs, &pc, gs_grid);
   }
   if (late_xfb) {
      if (p->xfb_static_prims < 0)
         pvr_apple_poly_dispatch(cmd_buffer, pre, p->gs_count, &pc, gs_grid);
      pvr_apple_poly_gsxfb(cmd_buffer, p, pvr_bo_suballoc_get_map_addr(gp_bo), counts, gp.input_primitives);
   }
   if (state->xfb_state.apple_gen_pool)
      pvr_apple_poly_count_gen(cmd_buffer, p, &gp, draw_count, instances);

   /* the rasterisation draw: poly's shape, the rast VS (the pipeline's vertex shader) */
   const bool hw_indexed = poly_gs_indexed(shape);
   const VkPrimitiveTopology rast_topo = pvr_apple_rast_topology((enum mesa_prim)p->gs_mode);
   const VkPrimitiveTopology saved_topo = dyn->ia.primitive_topology;
   const bool saved_restart = dyn->ia.primitive_restart_enable;
   const VkIndexType saved_itype = state->index_buffer_binding.type;
   const struct pvr_cmd_buffer_draw_state draw_state = { .draw_indexed = hw_indexed };

   struct pvr_apple_poly_viewports vps;
   pvr_apple_poly_viewports_save(dyn, p, &vps);
   dyn->ia.primitive_topology = rast_topo;
   dyn->ia.primitive_restart_enable = hw_indexed;
   state->index_buffer_binding.type = VK_INDEX_TYPE_UINT32;
   BITSET_SET(dyn->dirty, MESA_VK_DYNAMIC_IA_PRIMITIVE_TOPOLOGY);
   BITSET_SET(dyn->dirty, MESA_VK_DYNAMIC_IA_PRIMITIVE_RESTART_ENABLE);
   BITSET_SET(dyn->dirty, MESA_VK_DYNAMIC_RS_FRONT_FACE);
   for (uint32_t v = 0; v < vps.count; v++) {
      blk[(PVR_POLY_PC_VIEWPORT - PVR_POLY_PC_OFFSET) / 4] = v;
      update_push_constants(&state->push_consts[PVR_STAGE_ALLOCATION_VERTEX_GEOMETRY], PVR_POLY_PC_OFFSET, sizeof(blk),
                            blk);
      pvr_apple_poly_viewports_select(dyn, &vps, v);
      state->dirty.isp_userpass = true;
      /* the FS's gl_Layer word (pvr_poly_link_fs_layer), rewritten before each layer's render as the rast VS's */
      if (layered) {
         const uint32_t zero = 0;
         update_push_constants(&state->push_consts[PVR_STAGE_ALLOCATION_FRAGMENT], PVR_POLY_PC_LAYER, 4, &zero);
      }
      pvr_update_draw_state(state, &draw_state);
      result = pvr_validate_draw_state(cmd_buffer);
      /*
       * G4P_LAYERREPLAY=1: the push constants this draw reads were uploaded by the validation (dirty above): their
       * PVR_POLY_PC_LAYER word is set to each layer before its render is submitted
       */
      if (result == VK_SUCCESS)
         state->current_sub_cmd->gfx.apple_poly_draws++;
      if (result == VK_SUCCESS && layered)
         pvr_apple_poly_mark_layered(cmd_buffer);
      if (result == VK_SUCCESS && src) {
         struct pvr_sub_cmd_gfx *gsub = &state->current_sub_cmd->gfx;
         late_ok &= pvr_apple_gsind_add_pc(
            cmd_buffer, &late, state->push_consts[PVR_STAGE_ALLOCATION_VERTEX_GEOMETRY].dev_addr.addr);
         /* placeholders: one index, two instances (INDEX_LIST3 present) */
         pvr_apple_poly_emit_index_list(cmd_buffer, gsub, rast_topo,
                                        hw_indexed ? PVR_DEV_ADDR(gp.output_index_buffer) : PVR_DEV_ADDR_INVALID, 1, 2);
         uint32_t *end = (uint32_t *)gsub->control_stream.next;
         const struct pvr_apple_count_patch cps[] = {
            { .word = end - 2,
              .src = (const uint32_t *)(gp_map + offsetof(struct poly_geometry_params, draw.index_count)) },
            { .word = end - 1,
              .src = (const uint32_t *)(gp_map + offsetof(struct poly_geometry_params, draw.instance_count)),
              .bias = -1 },
            { .word = end - 3,
              .src = (const uint32_t *)(gp_map + offsetof(struct poly_geometry_params, output_index_buffer)),
              .mul = 1 },
         };
         for (unsigned i = 0; i < (shape == POLY_GS_SHAPE_DYNAMIC_INDEXED ? 3 : 2); i++)
            util_dynarray_append(&gsub->apple_count_patches, cps[i]);
      } else if (result == VK_SUCCESS)
         pvr_apple_poly_emit_index_list(cmd_buffer, &state->current_sub_cmd->gfx, rast_topo,
                                        hw_indexed ? PVR_DEV_ADDR(gp.output_index_buffer + 4ull * gp.draw.first_index)
                                                   : PVR_DEV_ADDR_INVALID,
                                        gp.draw.index_count, gp.draw.instance_count);
   }
   pvr_apple_poly_viewports_restore(dyn, &vps);
   if (src) {
      const struct pvr_buffer *ib = state->index_buffer_binding.buffer;
      const uint32_t isz = indexed ? vk_index_type_to_bytes(saved_itype) : 0;
      const uint64_t off = state->index_buffer_binding.offset;
      late.indexed = indexed;
      late.vp = vp_map;
      late.gp = gp_map;
      late.vs_outputs = p->vs_outputs;
      late.ro_sink = ro_sink;
      if (indexed) {
         late.index_base = ib ? ib->dev_addr.addr + off : ro_sink;
         late.index_range = ib && ib->vk.size > off ? (uint32_t)MIN2((ib->vk.size - off) / isz, UINT32_MAX) : 0;
         late.index_size = isz;
      }
      late.prim = draw_prim;
      struct pvr_suballoc_bo *list_bo;
      if (restart) {
         late.restart = true;
         late.first_vtx = pvr_apple_first_vertex_provokes(cmd_buffer);
         late.ws = cmd_buffer->device->ws;
         if (count && pvr_arch_cmd_buffer_alloc_mem(cmd_buffer, cmd_buffer->device->heaps.general_heap, count * 4ull,
                                                    &list_bo) == VK_SUCCESS) {
            late.list = pvr_bo_suballoc_get_map_addr(list_bo);
            late.list_addr = list_bo->dev_addr.addr;
            late.list_B = count * 4ull;
         }
      }
      late.shape = shape;
      late.max_indices = p->gs_max_indices;
      /* the count buffer and the atomic results are sized at record time (@max_inputs above) */
      late.max_inputs = p->gs_count_words || p->gs_atomic_results ? (uint32_t)max_inputs : UINT32_MAX;
      if (late_ok)
         util_dynarray_append(&pre->compute.apple_gsind_fixups, late);
   }

   /* the application's state back for the next draw */
   dyn->ia.primitive_topology = saved_topo;
   dyn->ia.primitive_restart_enable = saved_restart;
   state->index_buffer_binding.type = saved_itype;
   BITSET_SET(dyn->dirty, MESA_VK_DYNAMIC_IA_PRIMITIVE_TOPOLOGY);
   BITSET_SET(dyn->dirty, MESA_VK_DYNAMIC_IA_PRIMITIVE_RESTART_ENABLE);
   BITSET_SET(dyn->dirty, MESA_VK_DYNAMIC_RS_FRONT_FACE);
   state->dirty.isp_userpass = true;

   if (dbg)
      mesa_loge("g4p poly draw: %s count %u inst %u first %u voff %d finst %u prim %u -> %u prims, shape %u mode %u "
                "max_indices %u; vertex outputs %" PRIu64 " B at %#" PRIx64 ", indices %" PRIu64 " B at %#" PRIx64
                "; VS grid %ux%u, GS grid %ux%u%s; rast %s topo %d count %u inst %u%s",
                indexed ? "indexed" : "direct", count, instances, first, vertex_offset, first_instance, prim, prims,
                shape, p->gs_mode, p->gs_max_indices, vb_size, vp.output_buffer, idx_bytes, gp.output_index_buffer,
                vs_grid[0], vs_grid[1], gs_grid[0], gs_grid[1], p->gs ? "" : " (none)",
                hw_indexed ? "indexed" : "direct", rast_topo, gp.draw.index_count, gp.draw.instance_count,
                result == VK_SUCCESS ? "" : " (not drawn)");
   return true;
}

static bool pvr_apple_poly_draw(struct pvr_cmd_buffer *cmd_buffer, bool indexed, uint32_t count, uint32_t instances,
                                uint32_t first, int32_t vertex_offset, uint32_t first_instance)
{
   const struct pvr_graphics_pipeline *gfx = cmd_buffer->state.gfx_pipeline;

   /* primitive restart: as an indirect draw, so that the indices are read when they are final */
   if (gfx && gfx->apple_poly && indexed && cmd_buffer->vk.dynamic_graphics_state.ia.primitive_restart_enable &&
       pvr_apple_poly_late_ok(cmd_buffer)) {
      const VkDrawIndexedIndirectCommand d = { count, instances, first, vertex_offset, first_instance };
      struct pvr_suballoc_bo *bo;

      if (!count || !instances || pvr_arch_cmd_buffer_upload_general(cmd_buffer, &d, sizeof(d), &bo) != VK_SUCCESS)
         return true;
      return pvr_apple_poly_draw_src(cmd_buffer, true, count, instances, first, vertex_offset, first_instance,
                                     pvr_bo_suballoc_get_map_addr(bo), false);
   }
   return pvr_apple_poly_draw_src(cmd_buffer, indexed, count, instances, first, vertex_offset, first_instance, NULL,
                                  false);
}

/* @ap: the parameters of @draw_count indirect draws, @stride bytes apart (CPU view) */
static void pvr_apple_poly_draw_late(struct pvr_cmd_buffer *cmd_buffer, bool indexed, const uint32_t *ap,
                                     uint32_t draw_count, uint32_t stride)
{
   for (uint32_t i = 0; i < draw_count; i++) {
      const uint32_t *d = (const uint32_t *)((const uint8_t *)ap + (size_t)i * stride);
      /* what is there now sizes the draw's own buffers, when it is a draw that can be */
      const bool ok = d[0] && d[1] && (uint64_t)d[0] * d[1] <= 65535 / 3;
      cmd_buffer->state.draw_index = i;
      pvr_apple_poly_draw_src(cmd_buffer, indexed, ok ? d[0] : 3, ok ? d[1] : 1, 0, 0, 0, d, i == 0);
   }
   cmd_buffer->state.draw_index = 0;
}

void PVR_PER_ARCH(CmdDraw)(VkCommandBuffer commandBuffer,
                           uint32_t vertexCount,
                           uint32_t instanceCount,
                           uint32_t firstVertex,
                           uint32_t firstInstance)
{
   const struct pvr_cmd_buffer_draw_state draw_state = {
      .base_vertex = firstVertex,
      .base_instance = firstInstance,
   };

   VK_FROM_HANDLE(pvr_cmd_buffer, cmd_buffer, commandBuffer);
   struct vk_dynamic_graphics_state *const dynamic_state =
      &cmd_buffer->vk.dynamic_graphics_state;
   struct pvr_cmd_buffer_state *state = &cmd_buffer->state;
   VkResult result;

   PVR_CHECK_COMMAND_BUFFER_BUILDING_STATE(cmd_buffer);
   /*
    * apple-g4p (2026-12-10): a draw of no instances draws nothing; the VDM header leaves the instance count out for
    * fewer than two, so it drew one instance (Vulkan draw multi_draw *.no_instances.*).
    */
   if (!instanceCount && cmd_buffer->device->ws->features.apple_usc)
      return;
   if ((state->apple_cond || state->apple_cond_inherit) && !state->apple_patch_draw) {
      const uint32_t d[4] = { vertexCount, instanceCount, firstVertex, firstInstance };
      const uint32_t *p = apple_draw_patchable(cmd_buffer) ? apple_cond_params(cmd_buffer, d, sizeof(d)) : NULL;
      if (p) {
         apple_draw_patched(cmd_buffer, p, false);
         return;
      }
      if (apple_cond_skip_now(cmd_buffer))
         return;
   }
   {
      /* the part that fits the transform feedback buffers, then the rest (to scratch) */
      const uint32_t fit = apple_xfb_fit(cmd_buffer, vertexCount, instanceCount);
      if (fit && fit < vertexCount) {
         PVR_PER_ARCH(CmdDraw)(commandBuffer, fit, instanceCount, firstVertex, firstInstance);
         PVR_PER_ARCH(CmdDraw)(commandBuffer, vertexCount - fit, instanceCount, firstVertex + fit, firstInstance);
         return;
      }
   }
   apple_count_prims(cmd_buffer, vertexCount, instanceCount);
   if (apple_skip_stub_draw(cmd_buffer))
      return;
   /* apple-g4p (2026-12-02, M3): a geometry pipeline (G4P_POLYGS=1) draws through the emulation */
   if (pvr_apple_poly_draw(cmd_buffer, false, vertexCount, instanceCount, firstVertex, 0, firstInstance))
      return;

   PVR_TRACE_BEGIN_DRAW(cmd_buffer, PVR_DRAW);

   struct pvr_apple_gsxfb_fixup late_xfb = { 0 };
   apple_xfb_draw(cmd_buffer, firstVertex, vertexCount, instanceCount, &late_xfb);
   pvr_update_draw_state(state, &draw_state);

   result = pvr_validate_draw_state(cmd_buffer);
   if (result != VK_SUCCESS)
      goto end_cmd_draw;
   apple_xfb_draw_late(cmd_buffer, &late_xfb);

   /* Write the VDM control stream for the primitive. */
   pvr_emit_vdm_index_list(cmd_buffer,
                           &state->current_sub_cmd->gfx,
                           dynamic_state->ia.primitive_topology,
                           firstVertex,
                           0U,
                           vertexCount,
                           instanceCount,
                           NULL,
                           0U,
                           0U,
                           0U);

end_cmd_draw:
   PVR_TRACE_END_DRAW(cmd_buffer);
}

/* VK_EXT_multi_draw: one draw per entry (apple-g4p, 9.69) */
void PVR_PER_ARCH(CmdDrawMultiEXT)(VkCommandBuffer commandBuffer,
                                   uint32_t drawCount,
                                   const VkMultiDrawInfoEXT *pVertexInfo,
                                   uint32_t instanceCount,
                                   uint32_t firstInstance,
                                   uint32_t stride)
{
   VK_FROM_HANDLE(pvr_cmd_buffer, cmd_buffer, commandBuffer);
   const uint8_t *p = (const uint8_t *)pVertexInfo;
   for (uint32_t i = 0; i < drawCount; i++, p += stride) {
      const VkMultiDrawInfoEXT *d = (const VkMultiDrawInfoEXT *)p;
      cmd_buffer->state.draw_index = i;
      PVR_PER_ARCH(CmdDraw)(commandBuffer, d->vertexCount, instanceCount, d->firstVertex, firstInstance);
   }
   cmd_buffer->state.draw_index = 0;
}

void PVR_PER_ARCH(CmdDrawMultiIndexedEXT)(VkCommandBuffer commandBuffer,
                                          uint32_t drawCount,
                                          const VkMultiDrawIndexedInfoEXT *pIndexInfo,
                                          uint32_t instanceCount,
                                          uint32_t firstInstance,
                                          uint32_t stride,
                                          const int32_t *pVertexOffset)
{
   VK_FROM_HANDLE(pvr_cmd_buffer, cmd_buffer, commandBuffer);
   const uint8_t *p = (const uint8_t *)pIndexInfo;
   for (uint32_t i = 0; i < drawCount; i++, p += stride) {
      const VkMultiDrawIndexedInfoEXT *d = (const VkMultiDrawIndexedInfoEXT *)p;
      cmd_buffer->state.draw_index = i;
      PVR_PER_ARCH(CmdDrawIndexed)(commandBuffer, d->indexCount, instanceCount, d->firstIndex,
                                   pVertexOffset ? *pVertexOffset : d->vertexOffset, firstInstance);
   }
   cmd_buffer->state.draw_index = 0;
}

void PVR_PER_ARCH(CmdDrawIndexed)(VkCommandBuffer commandBuffer,
                                  uint32_t indexCount,
                                  uint32_t instanceCount,
                                  uint32_t firstIndex,
                                  int32_t vertexOffset,
                                  uint32_t firstInstance)
{
   const struct pvr_cmd_buffer_draw_state draw_state = {
      .base_vertex = vertexOffset,
      .base_instance = firstInstance,
      .draw_indexed = true,
   };

   VK_FROM_HANDLE(pvr_cmd_buffer, cmd_buffer, commandBuffer);
   struct vk_dynamic_graphics_state *const dynamic_state =
      &cmd_buffer->vk.dynamic_graphics_state;
   struct pvr_cmd_buffer_state *state = &cmd_buffer->state;
   VkResult result;

   PVR_CHECK_COMMAND_BUFFER_BUILDING_STATE(cmd_buffer);
   /* apple-g4p (2026-12-10): no instances, nothing drawn (as CmdDraw) */
   if (!instanceCount && cmd_buffer->device->ws->features.apple_usc)
      return;
   if ((state->apple_cond || state->apple_cond_inherit) && !state->apple_patch_draw) {
      const uint32_t d[5] = { indexCount, instanceCount, firstIndex, (uint32_t)vertexOffset, firstInstance };
      const uint32_t *p = apple_draw_patchable(cmd_buffer) ? apple_cond_params(cmd_buffer, d, sizeof(d)) : NULL;
      if (p) {
         apple_draw_patched(cmd_buffer, p, true);
         return;
      }
      if (apple_cond_skip_now(cmd_buffer))
         return;
   }
   apple_count_prims(cmd_buffer, indexCount, instanceCount);
   if (state->index_buffer_binding.buffer && state->index_buffer_binding.buffer == cmd_buffer->device->null_index_buffer &&
       ((uint64_t)firstIndex + indexCount) * vk_index_type_to_bytes(state->index_buffer_binding.type) > PVR_NULL_INDEX_BYTES) {
      pvr_g4p_not_done("a draw of %u indices from a null index buffer: past its %u bytes of zeros", indexCount,
                       PVR_NULL_INDEX_BYTES);
      return;
   }
   if (apple_skip_stub_draw(cmd_buffer))
      return;
   /* apple-g4p (2026-12-02, M3): a geometry pipeline (G4P_POLYGS=1) draws through the emulation */
   if (pvr_apple_poly_draw(cmd_buffer, true, indexCount, instanceCount, firstIndex, vertexOffset, firstInstance))
      return;

   PVR_TRACE_BEGIN_DRAW(cmd_buffer, PVR_DRAW_INDEXED);

   apple_xfb_sink(cmd_buffer);
   pvr_update_draw_state(state, &draw_state);

   result = pvr_validate_draw_state(cmd_buffer);
   if (result != VK_SUCCESS)
      goto end_cmd_draw_indexed;

   /* Write the VDM control stream for the primitive. */
   pvr_emit_vdm_index_list(cmd_buffer,
                           &state->current_sub_cmd->gfx,
                           dynamic_state->ia.primitive_topology,
                           vertexOffset,
                           firstIndex,
                           indexCount,
                           instanceCount,
                           NULL,
                           0U,
                           0U,
                           0U);

end_cmd_draw_indexed:
   PVR_TRACE_END_DRAW(cmd_buffer);
}

/*
 * apple-g4p (9.69): indirect draws / dispatches were never brought up on the A8 (they hung the GPU under the CTS):
 * the parameters are read at record time through the winsys's CPU mapping and the direct call is made (wrong only
 * when the GPU writes them later in the same command buffer).
 */
static const uint32_t *apple_indirect_params(struct pvr_cmd_buffer *cmd_buffer, struct pvr_buffer *buffer,
                                             VkDeviceSize offset)
{
   struct pvr_winsys *ws = cmd_buffer->device->ws;
   if (!ws->features.apple_usc || !ws->ops->apple_cpu_ptr)
      return NULL;
   uint64_t avail = 0;
   const uint32_t *p = ws->ops->apple_cpu_ptr(ws, buffer->dev_addr.addr + offset, &avail);
   if (p && avail < 20 * 1) /* at least one draw's parameters */
      return NULL;
   if (p)
      mesa_logw_once("apple-g4p: indirect draws / dispatches emulated with the parameters at record time");
   return p;
}

/*
 * apple-g4p (2026-12-19): indirect draws with their parameters read at submission (struct pvr_apple_draw_patch): the
 * render job runs after the compute jobs before it (the A8's jobs are synchronous), so parameters a compute shader
 * wrote earlier in the command buffer are in memory then. Read at record time they were the buffer before any of the
 * command buffer ran (GLES3.1 draw_indirect.compute_interop.*_compute_cmd*). Not with transform feedback or a
 * geometry pipeline (their draws are split / emulated): those keep the record-time path. G4P_INDIRECTREC=1: every
 * draw at record time, as before.
 */
static bool apple_draw_patchable(struct pvr_cmd_buffer *cmd_buffer)
{
   const struct pvr_cmd_buffer_state *state = &cmd_buffer->state;
   /* not in a secondary whose control stream is copied into the primary (the patches point at this copy) */
   return !g4p_opt(INDIRECTREC) && state->gfx_pipeline && !state->gfx_pipeline->apple_poly &&
          !state->xfb_state.apple_active && !pvr_cmd_uses_deferred_cs_cmds(cmd_buffer);
}

static void apple_draw_patched(struct pvr_cmd_buffer *cmd_buffer, const uint32_t *d, bool indexed)
{
   struct pvr_cmd_buffer_state *state = &cmd_buffer->state;
   VkCommandBuffer cb = pvr_cmd_buffer_to_handle(cmd_buffer);

   /* the record-time values where plausible (the base instance stays), one vertex / instance otherwise */
   const bool ok = d[0] && d[1] && d[0] <= (1u << 24) && d[1] <= (1u << 16) && d[2] <= (1u << 26);
   state->apple_patch_draw = true;
   state->apple_patch_list = NULL;
   state->apple_patch_base_instance = state->apple_patch_base_vertex = NULL;
   if (indexed)
      PVR_PER_ARCH(CmdDrawIndexed)(cb, ok ? d[0] : 1, ok ? d[1] : 1, ok ? d[2] : 0, ok ? (int32_t)d[3] : 0, d[4]);
   else
      PVR_PER_ARCH(CmdDraw)(cb, ok ? d[0] : 1, ok ? d[1] : 1, ok ? d[2] : 0, d[3]);
   state->apple_patch_draw = false;
   /* the next draw writes its own data section again (this one's words change at submission) */
   state->dirty.draw_variant = true;

   uint32_t *list = state->apple_patch_list;
   struct pvr_sub_cmd *sub = state->current_sub_cmd;
   if (!list || !sub || sub->type != PVR_SUB_CMD_TYPE_GRAPHICS) {
      pvr_g4p_not_done("an indirect draw's index list was not found: drawn with the record-time parameters");
      return;
   }
   struct pvr_csb *csb = &sub->gfx.control_stream;
   const unsigned nwords = indexed ? 5 : 4;
   if (!csb->pvr_bo || (uint8_t *)list < (uint8_t *)csb->start || (uint8_t *)(list + nwords) > (uint8_t *)csb->next) {
      pvr_g4p_not_done("an indirect draw's index list was not found: drawn with the record-time parameters");
      return;
   }
   const uint64_t next_va = csb->pvr_bo->vma->dev_addr.addr + ((uint8_t *)(list + nwords) - (uint8_t *)csb->start);
   struct pvr_apple_draw_patch dp = {
      .list = list,
      .saved = { list[0], list[1] },
      .src = d,
      .base_instance = state->apple_patch_base_instance,
      .base_vertex = state->apple_patch_base_vertex,
      .indexed = indexed,
      .cond = state->apple_cond,
      .cond_inv = state->cond_render_invert,
      .cond_inherit = !state->apple_cond && state->apple_cond_inherit,
   };
   pvr_csb_pack (&dp.link[0], VDMCTRL_STREAM_LINK0, link) {
      link.link_addrmsb = PVR_DEV_ADDR(next_va);
   }
   pvr_csb_pack (&dp.link[1], VDMCTRL_STREAM_LINK1, link) {
      link.link_addrlsb = PVR_DEV_ADDR(next_va);
   }
   if (indexed) {
      dp.index_stride = vk_index_type_to_bytes(state->index_buffer_binding.type);
      dp.index_base = list[1] - (ok ? d[2] : 0) * dp.index_stride;
   }
   util_dynarray_append(&sub->gfx.apple_draw_patches, dp);
}


/*
 * apple-g4p (2026-12-29): vkCmdDraw*IndirectCount. Patched draws (apple_draw_patched) get the count's CPU view: one
 * at or past min(count, maxDrawCount) at submission is linked over, as a draw of no vertices. maxDrawCount is capped
 * to the parameters the buffer holds. Other pipelines (geometry, transform feedback) take the count at record time.
 */
#define PVR_APPLE_COUNT_DRAWS_MAX 4096u
static void apple_draw_indirect_count(struct pvr_cmd_buffer *cmd_buffer, VkBuffer _buffer, VkDeviceSize offset,
                                      VkBuffer _count_buffer, VkDeviceSize count_offset, uint32_t max, uint32_t stride,
                                      bool indexed)
{
   VK_FROM_HANDLE(pvr_buffer, buffer, _buffer);
   VK_FROM_HANDLE(pvr_buffer, count_buffer, _count_buffer);
   struct pvr_cmd_buffer_state *state = &cmd_buffer->state;
   struct pvr_winsys *ws = cmd_buffer->device->ws;
   const uint32_t size = indexed ? 20 : 16;

   PVR_CHECK_COMMAND_BUFFER_BUILDING_STATE(cmd_buffer);
   if ((cmd_buffer->state.apple_cond || cmd_buffer->state.apple_cond_inherit) && !apple_draw_patchable(cmd_buffer) &&
       apple_cond_skip_now(cmd_buffer))
      return; /* VK_EXT_conditional_rendering at record time (patched draws read it at submission) */
   if (!max)
      return;
   uint64_t cavail = 0, avail = 0;
   const uint32_t *cp = ws->features.apple_usc && ws->ops->apple_cpu_ptr
                           ? ws->ops->apple_cpu_ptr(ws, count_buffer->dev_addr.addr + count_offset, &cavail)
                           : NULL;
   const uint32_t *ap = cp && cavail >= 4 ? apple_indirect_params(cmd_buffer, buffer, offset) : NULL;
   if (ap)
      ws->ops->apple_cpu_ptr(ws, buffer->dev_addr.addr + offset, &avail);
   if (!ap || avail < size) {
      pvr_g4p_not_done("an indirect count draw whose buffers the CPU cannot read: dropped");
      return;
   }
   if (!stride)
      stride = size;
   const uint64_t fit = (avail - size) / stride + 1;
   uint32_t n = (uint32_t)MIN2((uint64_t)max, fit);
   if (apple_skip_stub_draw(cmd_buffer))
      return;
   if (n <= PVR_APPLE_COUNT_DRAWS_MAX && apple_draw_patchable(cmd_buffer)) {
      for (uint32_t i = 0; i < n; i++) {
         struct pvr_sub_cmd *sub = state->current_sub_cmd;
         const unsigned before =
            sub && sub->type == PVR_SUB_CMD_TYPE_GRAPHICS
               ? util_dynarray_num_elements(&sub->gfx.apple_draw_patches, struct pvr_apple_draw_patch)
               : 0;
         state->draw_index = i;
         apple_draw_patched(cmd_buffer, (const uint32_t *)((const uint8_t *)ap + (size_t)i * stride), indexed);
         sub = state->current_sub_cmd;
         if (!sub || sub->type != PVR_SUB_CMD_TYPE_GRAPHICS ||
             util_dynarray_num_elements(&sub->gfx.apple_draw_patches, struct pvr_apple_draw_patch) <= before)
            continue;
         struct pvr_apple_draw_patch *dp =
            util_dynarray_top_ptr(&sub->gfx.apple_draw_patches, struct pvr_apple_draw_patch);
         dp->count = cp;
         dp->count_index = i;
         dp->count_max = max;
      }
      state->draw_index = 0;
      return;
   }
   /* the count at record time (wrong only when the GPU writes it later in the same command buffer) */
   n = MIN2(n, *cp);
   if (!n)
      return;
   if (indexed)
      PVR_PER_ARCH(CmdDrawIndexedIndirect)(pvr_cmd_buffer_to_handle(cmd_buffer), _buffer, offset, n, stride);
   else
      PVR_PER_ARCH(CmdDrawIndirect)(pvr_cmd_buffer_to_handle(cmd_buffer), _buffer, offset, n, stride);
}

void PVR_PER_ARCH(CmdDrawIndirectCount)(VkCommandBuffer commandBuffer, VkBuffer buffer, VkDeviceSize offset,
                                        VkBuffer countBuffer, VkDeviceSize countBufferOffset, uint32_t maxDrawCount,
                                        uint32_t stride)
{
   apple_draw_indirect_count(pvr_cmd_buffer_from_handle(commandBuffer), buffer, offset, countBuffer,
                             countBufferOffset, maxDrawCount, stride, false);
}

void PVR_PER_ARCH(CmdDrawIndexedIndirectCount)(VkCommandBuffer commandBuffer, VkBuffer buffer, VkDeviceSize offset,
                                               VkBuffer countBuffer, VkDeviceSize countBufferOffset,
                                               uint32_t maxDrawCount, uint32_t stride)
{
   apple_draw_indirect_count(pvr_cmd_buffer_from_handle(commandBuffer), buffer, offset, countBuffer,
                             countBufferOffset, maxDrawCount, stride, true);
}

void PVR_PER_ARCH(CmdDrawIndexedIndirect)(VkCommandBuffer commandBuffer,
                                          VkBuffer _buffer,
                                          VkDeviceSize offset,
                                          uint32_t drawCount,
                                          uint32_t stride)
{
   const struct pvr_cmd_buffer_draw_state draw_state = {
      .draw_indirect = true,
      .draw_indexed = true,
   };

   VK_FROM_HANDLE(pvr_cmd_buffer, cmd_buffer, commandBuffer);
   struct pvr_cmd_buffer_state *state = &cmd_buffer->state;
   struct vk_dynamic_graphics_state *const dynamic_state =
      &cmd_buffer->vk.dynamic_graphics_state;
   VK_FROM_HANDLE(pvr_buffer, buffer, _buffer);
   VkResult result;

   PVR_CHECK_COMMAND_BUFFER_BUILDING_STATE(cmd_buffer);
   if ((cmd_buffer->state.apple_cond || cmd_buffer->state.apple_cond_inherit) && !apple_draw_patchable(cmd_buffer) &&
       apple_cond_skip_now(cmd_buffer))
      return; /* VK_EXT_conditional_rendering at record time (patched draws read it at submission) */
   if (apple_skip_stub_draw(cmd_buffer))
      return;

   const uint32_t *ap = apple_indirect_params(cmd_buffer, buffer, offset);
   if (ap && apple_draw_patchable(cmd_buffer)) {
      for (uint32_t i = 0; i < drawCount; i++) {
         state->draw_index = i;
         apple_draw_patched(cmd_buffer, (const uint32_t *)((const uint8_t *)ap + (size_t)i * (drawCount > 1 ? stride : 20)),
                            true);
      }
      state->draw_index = 0;
      return;
   }
   if (ap && pvr_apple_poly_late_ok(cmd_buffer)) {
      pvr_apple_poly_draw_late(cmd_buffer, true, ap, drawCount, drawCount > 1 ? stride : 20);
      return;
   }
   if (ap) {
      for (uint32_t i = 0; i < drawCount; i++) {
         const uint32_t *d = (const uint32_t *)((const uint8_t *)ap + (size_t)i * (drawCount > 1 ? stride : 20));
         state->draw_index = i;
         /* implausible counts (parameters a GPU job writes later, read too early) are skipped: they hung the GPU */
         if (d[0] && d[1] && d[0] <= (1u << 24) && d[1] <= (1u << 16) && d[2] <= (1u << 26))
            PVR_PER_ARCH(CmdDrawIndexed)(commandBuffer, d[0], d[1], d[2], (int32_t)d[3], d[4]);
         else if (d[0] && d[1])
            pvr_g4p_not_done("an indirect indexed draw of %u indices x %u instances at record time: dropped", d[0], d[1]);
      }
      state->draw_index = 0;
      return;
   }

   /* apple-g4p (2026-12-02): GPU-side parameters with a geometry pipeline: not emulated yet (M5) */
   if (state->gfx_pipeline && state->gfx_pipeline->apple_poly) {
      pvr_g4p_not_done("indirect geometry shader draws with GPU-side parameters are skipped");
      return;
   }

   PVR_TRACE_BEGIN_DRAW(cmd_buffer, PVR_DRAW_INDEXED_INDIRECT);

   apple_xfb_sink(cmd_buffer); /* GPU-side parameters: indices unknown */
   pvr_update_draw_state(state, &draw_state);

   result = pvr_validate_draw_state(cmd_buffer);
   if (result != VK_SUCCESS)
      goto end_cmd_draw_indexed_indirect;

   /* Write the VDM control stream for the primitive. */
   pvr_emit_vdm_index_list(cmd_buffer,
                           &state->current_sub_cmd->gfx,
                           dynamic_state->ia.primitive_topology,
                           0U,
                           0U,
                           0U,
                           0U,
                           buffer,
                           offset,
                           drawCount,
                           stride);

end_cmd_draw_indexed_indirect:
   PVR_TRACE_END_DRAW(cmd_buffer);
}

void PVR_PER_ARCH(CmdDrawIndirect)(VkCommandBuffer commandBuffer,
                                   VkBuffer _buffer,
                                   VkDeviceSize offset,
                                   uint32_t drawCount,
                                   uint32_t stride)
{
   const struct pvr_cmd_buffer_draw_state draw_state = {
      .draw_indirect = true,
   };

   VK_FROM_HANDLE(pvr_cmd_buffer, cmd_buffer, commandBuffer);
   struct pvr_cmd_buffer_state *state = &cmd_buffer->state;
   VK_FROM_HANDLE(pvr_buffer, buffer, _buffer);
   struct vk_dynamic_graphics_state *const dynamic_state =
      &cmd_buffer->vk.dynamic_graphics_state;
   VkResult result;

   PVR_CHECK_COMMAND_BUFFER_BUILDING_STATE(cmd_buffer);
   if ((cmd_buffer->state.apple_cond || cmd_buffer->state.apple_cond_inherit) && !apple_draw_patchable(cmd_buffer) &&
       apple_cond_skip_now(cmd_buffer))
      return; /* VK_EXT_conditional_rendering at record time (patched draws read it at submission) */
   if (apple_skip_stub_draw(cmd_buffer))
      return;

   const uint32_t *ap = apple_indirect_params(cmd_buffer, buffer, offset);
   if (ap && apple_draw_patchable(cmd_buffer)) {
      for (uint32_t i = 0; i < drawCount; i++) {
         state->draw_index = i;
         apple_draw_patched(cmd_buffer, (const uint32_t *)((const uint8_t *)ap + (size_t)i * (drawCount > 1 ? stride : 16)),
                            false);
      }
      state->draw_index = 0;
      return;
   }
   if (ap && pvr_apple_poly_late_ok(cmd_buffer)) {
      pvr_apple_poly_draw_late(cmd_buffer, false, ap, drawCount, drawCount > 1 ? stride : 16);
      return;
   }
   if (ap) {
      for (uint32_t i = 0; i < drawCount; i++) {
         const uint32_t *d = (const uint32_t *)((const uint8_t *)ap + (size_t)i * (drawCount > 1 ? stride : 16));
         state->draw_index = i;
         if (d[0] && d[1] && d[0] <= (1u << 24) && d[1] <= (1u << 16) && d[2] <= (1u << 26))
            PVR_PER_ARCH(CmdDraw)(commandBuffer, d[0], d[1], d[2], d[3]);
         else if (d[0] && d[1])
            pvr_g4p_not_done("an indirect draw of %u vertices x %u instances at record time: dropped", d[0], d[1]);
      }
      state->draw_index = 0;
      return;
   }

   /* apple-g4p (2026-12-02): GPU-side parameters with a geometry pipeline: not emulated yet (M5) */
   if (state->gfx_pipeline && state->gfx_pipeline->apple_poly) {
      pvr_g4p_not_done("indirect geometry shader draws with GPU-side parameters are skipped");
      return;
   }

   PVR_TRACE_BEGIN_DRAW(cmd_buffer, PVR_DRAW_INDIRECT);

   apple_xfb_sink(cmd_buffer); /* GPU-side parameters: indices unknown */
   pvr_update_draw_state(state, &draw_state);

   result = pvr_validate_draw_state(cmd_buffer);
   if (result != VK_SUCCESS)
      goto end_cmd_draw_indirect;

   /* Write the VDM control stream for the primitive. */
   pvr_emit_vdm_index_list(cmd_buffer,
                           &state->current_sub_cmd->gfx,
                           dynamic_state->ia.primitive_topology,
                           0U,
                           0U,
                           0U,
                           0U,
                           buffer,
                           offset,
                           drawCount,
                           stride);

end_cmd_draw_indirect:
   PVR_TRACE_END_DRAW(cmd_buffer);
}

static VkResult
pvr_cmd_buffer_insert_barrier_event(struct pvr_cmd_buffer *cmd_buffer,
                                    uint32_t src_stage_mask,
                                    uint32_t dst_stage_mask)
{
   VkResult result;

   result =
      pvr_arch_cmd_buffer_start_sub_cmd(cmd_buffer, PVR_SUB_CMD_TYPE_EVENT);
   if (result != VK_SUCCESS)
      return result;

   cmd_buffer->state.current_sub_cmd->event = (struct pvr_sub_cmd_event){
      .type = PVR_EVENT_TYPE_BARRIER,
      .barrier = {
         .wait_for_stage_mask = src_stage_mask,
         .wait_at_stage_mask = dst_stage_mask,
      },
   };

   return pvr_arch_cmd_buffer_end_sub_cmd(cmd_buffer);
}

static VkResult
pvr_update_indirect_draw_byte_count_ext(struct pvr_cmd_buffer *cmd_buffer,
                                        uint32_t instance_count,
                                        uint32_t first_instance,
                                        VkBuffer _counter_buffer,
                                        VkDeviceSize counter_buffer_offset,
                                        uint32_t counter_offset,
                                        uint32_t vertex_stride)
{
   VK_FROM_HANDLE(pvr_buffer, counter_buffer, _counter_buffer);
   const struct pvr_graphics_pipeline *pipeline =
      cmd_buffer->state.gfx_pipeline;
   const struct pvr_xfb_shader_state *xfb_shader_state =
      &pipeline->shader_state.xfb_shader_state;
   struct pvr_program_info *draw_program_info =
      &cmd_buffer->state.xfb_state.pds_draw_program;
   const struct pvr_device_info *dev_info =
      &cmd_buffer->device->pdevice->dev_info;
   const uint32_t cache_line_size = pvr_get_slc_cache_line_size(dev_info);
   struct pvr_cmd_buffer_state *const state = &cmd_buffer->state;
   struct pvr_ppp_state *const ppp_state = &state->ppp_state;
   uint32_t stream0, stream1, stream2;
   pdsc_program **draw_program;
   VkResult result;

   const pvr_dev_addr_t counter_addr =
      PVR_DEV_ADDR_OFFSET(counter_buffer->dev_addr, counter_buffer_offset);

   /* PDS LD needs 16-byte alignment; select the dword in the program. */
   const uint32_t dword_select = (counter_addr.addr & 0xF) / sizeof(uint32_t);

   struct pvr_pds_xfb_draw_program_input input = {
      .first_instance = first_instance,
      .instance_count = instance_count,
      .counter_offset = counter_offset,
      .vertex_stride = vertex_stride,
      .data = {
         .counter_buffer_addr =
            PVR_DEV_ADDR(counter_addr.addr & ~UINT64_C(0xF)),
         .output_count_buffer_addr =
            xfb_shader_state->indirect_byte_count->dev_addr,
      },
   };

   draw_program = &cmd_buffer->device->pdsc_precomp_programs.xfb_vertex_count;
   *draw_program = pdsc_precomp_xfb_vertex_count_variant(NULL, 0);
   pdsc_finalize_program(*draw_program);

   draw_program_info->temp_size = pdsc_program_temps_used(*draw_program);

   struct pdsc_ld64_src0 counter_buffer_ld_src0 = {
      .slcmode = PDSC_SLC_MODE_LD_CACHED,
      .ccpri = 0,
      .ccslc = PDSC_CCSLC_LD_NORMAL,
      .ccmcu = PDSC_CCMCU_LD_NORMAL,
      .dest = pdsc_load_ref(*draw_program,
                            PVR_XFB_VERTEX_COUNT_REF_ID_COUNTER_BUFFER_LD_DEST),
      .cmode = PDSC_CMODE_LD_CACHED,
      .count8 = 2, /* 16 aligned bytes containing the 32-bit counter */
      .srcadd = input.data.counter_buffer_addr.addr,
   };

   struct pdsc_st32_src0 output_count_buffer_st_src0 = {
      .cmode = PDSC_CMODE_ST_WRITE_THROUGH,
      .slcmode = PDSC_SLC_MODE_ST_WRITE_THROUGH,
      .ccpri = 0,
      .ccslc = PDSC_CCSLC_LD_NORMAL,
      .ccmcu = PDSC_CCMCU_LD_NORMAL,
      .count4 = sizeof(VkDrawIndirectCommand) / sizeof(uint32_t),
      .src = pdsc_load_ref(
         *draw_program,
         PVR_XFB_VERTEX_COUNT_REF_ID_OUTPUT_COUNT_BUFFER_ST_SRC0),
      .dstadd = input.data.output_count_buffer_addr.addr,
   };

   pdsc_patch patches[] = {
      { .patch_id = PVR_XFB_VERTEX_COUNT_PATCH_ID_NEGATIVE_COUNTER_OFFSET,
        .value = (uint64_t)(-(int64_t)input.counter_offset) },
      /* Reciprocal for magic-number multiply division in the pdsc program.
       * GPU computes: vertex_count = hi32(byte_count * recip).
       */
      { .patch_id = PVR_XFB_VERTEX_COUNT_PATCH_ID_VERTEX_STRIDE_RECIP,
        .value = input.vertex_stride ? (uint32_t)((((uint64_t)1 << 32) +
                                                   input.vertex_stride - 1) /
                                                  input.vertex_stride)
                                     : 0 },
      { .patch_id = PVR_XFB_VERTEX_COUNT_PATCH_ID_INSTANCE_COUNT,
        .value = input.instance_count },
      { .patch_id = PVR_XFB_VERTEX_COUNT_PATCH_ID_FIRST_INSTANCE,
        .value = input.first_instance },
      { .patch_id = PVR_XFB_VERTEX_COUNT_PATCH_ID_COUNTER_BUFFER_LD_SRC0,
        .value = pdsc_ld64_src0_pack(*draw_program, &counter_buffer_ld_src0) },
      { .patch_id = PVR_XFB_VERTEX_COUNT_PATCH_ID_OUTPUT_COUNT_BUFFER_ST_SRC0,
        .value =
           pdsc_st32_src0_pack(*draw_program, &output_count_buffer_st_src0) },
      { .patch_id = PVR_XFB_VERTEX_COUNT_PATCH_ID_COUNTER_DWORD_SELECT,
        .value = dword_select },
      { .patch_id = PVR_XFB_VERTEX_COUNT_PATCH_ID_DIVIDE_ENABLE,
        .value = input.vertex_stride > 1 },
   };

   assert(ARRAY_SIZE(patches) < pdsc_program_data_size(*draw_program));
   pdsc_patch_program(*draw_program, ARRAY_SIZE(patches), patches, NULL);

   result = pvr_arch_cmd_buffer_upload_pds(
      cmd_buffer,
      pdsc_program_data(*draw_program),
      pdsc_program_data_size(*draw_program) / sizeof(uint32_t),
      ROGUE_TA_STATE_STREAM_OUT1_PDS_DATA_SIZE_UNIT_SIZE,
      pdsc_program_code(*draw_program),
      pdsc_program_code_size(*draw_program) / sizeof(uint32_t),
      ROGUE_TA_STATE_STREAM_OUT1_PDS_DATA_SIZE_UNIT_SIZE,
      cache_line_size,
      &draw_program_info->pds_program);
   if (result != VK_SUCCESS)
      return result;

   /* Emit sync state */
   stream0 = ppp_state->stream_out.so0;
   stream1 = ppp_state->stream_out.so1;
   stream2 = ppp_state->stream_out.so2;

   result = pvr_arch_emit_xfb_sync_state(cmd_buffer, draw_program_info);
   if (result != VK_SUCCESS)
      return result;

   ppp_state->stream_out.so0 = stream0;
   ppp_state->stream_out.so1 = stream1;
   ppp_state->stream_out.so2 = stream2;

   return VK_SUCCESS;
}

void PVR_PER_ARCH(CmdDrawIndirectByteCountEXT)(VkCommandBuffer commandBuffer,
                                               uint32_t drawCount,
                                               uint32_t firstInstance,
                                               VkBuffer counterBuffer,
                                               VkDeviceSize counterBufferOffset,
                                               uint32_t counterOffset,
                                               uint32_t vertexStride)
{
   const struct pvr_cmd_buffer_draw_state draw_state = {
      .draw_indirect = true,
   };

   VK_FROM_HANDLE(pvr_cmd_buffer, cmd_buffer, commandBuffer);
   struct pvr_cmd_buffer_state *state = &cmd_buffer->state;
   struct vk_dynamic_graphics_state *const dynamic_state =
      &cmd_buffer->vk.dynamic_graphics_state;
   const struct pvr_graphics_pipeline *pipeline =
      cmd_buffer->state.gfx_pipeline;
   const struct pvr_xfb_shader_state *xfb_shader_state =
      &pipeline->shader_state.xfb_shader_state;
   struct pvr_buffer arg_buffer = {
      .dev_addr = xfb_shader_state->indirect_byte_count->dev_addr
   };
   VkResult result;

   PVR_CHECK_COMMAND_BUFFER_BUILDING_STATE(cmd_buffer);
   if ((cmd_buffer->state.apple_cond || cmd_buffer->state.apple_cond_inherit) && !apple_draw_patchable(cmd_buffer) &&
       apple_cond_skip_now(cmd_buffer))
      return; /* VK_EXT_conditional_rendering at record time (patched draws read it at submission) */

   result = pvr_update_indirect_draw_byte_count_ext(cmd_buffer,
                                                    drawCount,
                                                    firstInstance,
                                                    counterBuffer,
                                                    counterBufferOffset,
                                                    counterOffset,
                                                    vertexStride);
   if (result != VK_SUCCESS)
      return;

   pvr_update_draw_state(state, &draw_state);

   result = pvr_cmd_buffer_insert_barrier_event(cmd_buffer,
                                                PVR_PIPELINE_STAGE_GEOM_BIT,
                                                PVR_PIPELINE_STAGE_GEOM_BIT);
   if (result != VK_SUCCESS)
      return;

   result = pvr_validate_draw_state(cmd_buffer);
   if (result != VK_SUCCESS)
      return;

   /* Write the VDM control stream for the primitive. */
   pvr_emit_vdm_index_list(cmd_buffer,
                           &state->current_sub_cmd->gfx,
                           dynamic_state->ia.primitive_topology,
                           0U,
                           0U,
                           0U,
                           0U,
                           &arg_buffer,
                           0U,
                           1U,
                           0U);
}

void PVR_PER_ARCH(CmdEndRenderPass2)(VkCommandBuffer commandBuffer,
                                     const VkSubpassEndInfo *pSubpassEndInfo)
{
   VK_FROM_HANDLE(pvr_cmd_buffer, cmd_buffer, commandBuffer);
   struct pvr_cmd_buffer_state *state = &cmd_buffer->state;
   struct pvr_image_view **attachments;
   VkClearValue *clear_values;
   VkResult result;

   PVR_CHECK_COMMAND_BUFFER_BUILDING_STATE(cmd_buffer);

   assert(state->render_pass_info.pass);
   assert(state->render_pass_info.framebuffer);

   result = pvr_arch_cmd_buffer_end_sub_cmd(cmd_buffer);
   if (result != VK_SUCCESS)
      return;

   result = pvr_resolve_unemitted_resolve_attachments(cmd_buffer,
                                                      &state->render_pass_info);
   if (result != VK_SUCCESS)
      return;

   /* Save the required fields before clearing render_pass_info struct. */
   attachments = state->render_pass_info.attachments;
   clear_values = state->render_pass_info.clear_values;

   memset(&state->render_pass_info, 0, sizeof(state->render_pass_info));

   state->render_pass_info.attachments = attachments;
   state->render_pass_info.clear_values = clear_values;
}

static VkResult
pvr_execute_deferred_cmd_buffer(struct pvr_cmd_buffer *cmd_buffer,
                                const struct pvr_cmd_buffer *sec_cmd_buffer)
{
   struct vk_dynamic_graphics_state *const dynamic_state =
      &cmd_buffer->vk.dynamic_graphics_state;
   const uint32_t prim_db_elems =
      util_dynarray_num_elements(&cmd_buffer->depth_bias_array,
                                 struct pvr_depth_bias_state);
   const uint32_t prim_scissor_elems =
      util_dynarray_num_elements(&cmd_buffer->scissor_array,
                                 struct pvr_scissor_words);

   util_dynarray_foreach (&sec_cmd_buffer->deferred_csb_commands,
                          struct pvr_deferred_cs_command,
                          cmd) {
      switch (cmd->type) {
      case PVR_DEFERRED_CS_COMMAND_TYPE_DBSC: {
         const uint32_t scissor_idx =
            prim_scissor_elems + cmd->dbsc.state.scissor_index;
         const uint32_t db_idx =
            prim_db_elems + cmd->dbsc.state.depthbias_index;
         const uint32_t num_dwords =
            pvr_cmd_length(TA_STATE_HEADER) + pvr_cmd_length(TA_STATE_ISPDBSC);
         struct pvr_suballoc_bo *suballoc_bo;
         uint32_t ppp_state[num_dwords];
         VkResult result;

         pvr_csb_pack (&ppp_state[0], TA_STATE_HEADER, header) {
            header.pres_ispctl_dbsc = true;
         }

         pvr_csb_pack (&ppp_state[1], TA_STATE_ISPDBSC, ispdbsc) {
            ispdbsc.dbindex = db_idx;
            ispdbsc.scindex = scissor_idx;
         }

         result = pvr_arch_cmd_buffer_upload_general(cmd_buffer,
                                                     &ppp_state[0],
                                                     sizeof(ppp_state),
                                                     &suballoc_bo);
         if (result != VK_SUCCESS)
            return result;

         pvr_csb_pack (&cmd->dbsc.vdm_state[0], VDMCTRL_PPP_STATE0, state) {
            state.word_count = num_dwords;
            state.addrmsb = suballoc_bo->dev_addr;
         }

         pvr_csb_pack (&cmd->dbsc.vdm_state[1], VDMCTRL_PPP_STATE1, state) {
            state.addrlsb = suballoc_bo->dev_addr;
         }

         break;
      }

      case PVR_DEFERRED_CS_COMMAND_TYPE_DBSC2: {
         const uint32_t scissor_idx =
            prim_scissor_elems + cmd->dbsc2.state.scissor_index;
         const uint32_t db_idx =
            prim_db_elems + cmd->dbsc2.state.depthbias_index;

         uint32_t *const addr =
            (uint32_t *)pvr_bo_suballoc_get_map_addr(cmd->dbsc2.ppp_cs_bo) +
            cmd->dbsc2.patch_offset;

         assert(pvr_bo_suballoc_get_map_addr(cmd->dbsc2.ppp_cs_bo));

         pvr_csb_pack (addr, TA_STATE_ISPDBSC, ispdbsc) {
            ispdbsc.dbindex = db_idx;
            ispdbsc.scindex = scissor_idx;
         }

         break;
      }

      default:
         UNREACHABLE("Invalid deferred control stream command type.");
         break;
      }
   }

   /*
    * apple-g4p (2027-01-01): executed in a secondary (nested command buffers): the inner one's patches move to the
    * outer one's list, as indices into its arrays, so that executing the outer one in a primary patches them again
    * (the inner one is not deferred: no simultaneous use in a secondary)
    */
   if (cmd_buffer->vk.level == VK_COMMAND_BUFFER_LEVEL_SECONDARY) {
      util_dynarray_foreach (&sec_cmd_buffer->deferred_csb_commands, struct pvr_deferred_cs_command, cmd) {
         struct pvr_deferred_cs_command moved = *cmd;
         struct pvr_ppp_dbsc *st = moved.type == PVR_DEFERRED_CS_COMMAND_TYPE_DBSC ? &moved.dbsc.state
                                                                                    : &moved.dbsc2.state;
         st->scissor_index += prim_scissor_elems;
         st->depthbias_index += prim_db_elems;
         util_dynarray_append(&cmd_buffer->deferred_csb_commands, moved);
      }
   }

   util_dynarray_append_dynarray(&cmd_buffer->depth_bias_array,
                                 &sec_cmd_buffer->depth_bias_array);

   util_dynarray_append_dynarray(&cmd_buffer->scissor_array,
                                 &sec_cmd_buffer->scissor_array);

   BITSET_SET(dynamic_state->dirty, MESA_VK_DYNAMIC_RS_DEPTH_BIAS_FACTORS);
   cmd_buffer->scissor_words = (struct pvr_scissor_words){ 0 };

   return VK_SUCCESS;
}

/* Caller needs to make sure that it ends the current sub_cmd. This function
 * only creates a copy of sec_sub_cmd and links it to the cmd_buffer's
 * sub_cmd list.
 */
/*
 * apple-g4p (2026-12-30): inherited conditional rendering. The draw patches a secondary recorded with
 * conditionalRenderingEnable (copied into the primary's list from @first on) and its dispatch patches take the
 * primary's predicate as it is open now (none: they run). The dispatch patches are the secondary's own array (the
 * compute sub-command is shared): a secondary executed under two predicates keeps the last one.
 */
static void pvr_apple_cond_inherit(const struct pvr_cmd_buffer *primary, struct util_dynarray *draws, unsigned first,
                                   struct util_dynarray *dispatches)
{
   const struct pvr_cmd_buffer_state *ps = &primary->state;
   /*
    * 2027-01-01, nested command buffers: executed in a secondary that inherits conditional rendering and has none of
    * its own open, the patches stay inherited (the primary sets them); in any other secondary they take its own
    * predicate (or none) for good
    */
   const bool nested = primary->vk.level == VK_COMMAND_BUFFER_LEVEL_SECONDARY;
   if (nested && !ps->apple_cond && ps->apple_cond_inherit)
      return;
   if (draws) {
      struct pvr_apple_draw_patch *dp = util_dynarray_begin(draws);
      const unsigned n = util_dynarray_num_elements(draws, struct pvr_apple_draw_patch);
      for (unsigned i = first; i < n; i++) {
         if (!dp[i].cond_inherit)
            continue;
         dp[i].cond = ps->apple_cond;
         dp[i].cond_inv = ps->cond_render_invert;
         dp[i].cond_inherit = !nested;
      }
   }
   if (dispatches) {
      util_dynarray_foreach (dispatches, struct pvr_apple_indirect_patch, ip) {
         if (!ip->cond_inherit)
            continue;
         ip->cond = ps->apple_cond;
         ip->cond_inv = ps->cond_render_invert;
         ip->cond_inherit = !nested;
      }
   }
}

static VkResult pvr_execute_sub_cmd(struct pvr_cmd_buffer *cmd_buffer,
                                    struct pvr_sub_cmd *sec_sub_cmd)
{
   struct pvr_sub_cmd *primary_sub_cmd =
      vk_zalloc(&cmd_buffer->vk.pool->alloc,
                sizeof(*primary_sub_cmd),
                8,
                VK_SYSTEM_ALLOCATION_SCOPE_OBJECT);
   if (!primary_sub_cmd) {
      return vk_command_buffer_set_error(&cmd_buffer->vk,
                                         VK_ERROR_OUT_OF_HOST_MEMORY);
   }

   primary_sub_cmd->type = sec_sub_cmd->type;
   primary_sub_cmd->owned = false;
   primary_sub_cmd->is_dynamic_render = sec_sub_cmd->is_dynamic_render;
   primary_sub_cmd->is_suspend = sec_sub_cmd->is_suspend;
   primary_sub_cmd->is_resume = sec_sub_cmd->is_resume;

   list_addtail(&primary_sub_cmd->link, &cmd_buffer->sub_cmds);

   switch (sec_sub_cmd->type) {
   case PVR_SUB_CMD_TYPE_GRAPHICS:
      primary_sub_cmd->gfx = sec_sub_cmd->gfx;
      break;

   case PVR_SUB_CMD_TYPE_QUERY:
   case PVR_SUB_CMD_TYPE_COMPUTE:
      primary_sub_cmd->compute = sec_sub_cmd->compute;
      if (sec_sub_cmd->type == PVR_SUB_CMD_TYPE_COMPUTE)
         pvr_apple_cond_inherit(cmd_buffer, NULL, 0, &primary_sub_cmd->compute.apple_indirect_patches);
      break;

   case PVR_SUB_CMD_TYPE_TRANSFER:
      primary_sub_cmd->transfer = sec_sub_cmd->transfer;
      break;

   case PVR_SUB_CMD_TYPE_EVENT:
      primary_sub_cmd->event = sec_sub_cmd->event;
      break;

   default:
      UNREACHABLE("Unsupported sub-command type");
   }

   return VK_SUCCESS;
}

static VkResult
pvr_execute_graphics_cmd_buffer(struct pvr_cmd_buffer *cmd_buffer,
                                struct pvr_cmd_buffer *sec_cmd_buffer)
{
   const struct pvr_device_info *dev_info =
      &cmd_buffer->device->pdevice->dev_info;
   struct pvr_cmd_buffer_state *state = &cmd_buffer->state;
   struct pvr_sub_cmd *primary_sub_cmd = state->current_sub_cmd;
   struct pvr_sub_cmd *first_sec_cmd;
   VkResult result;

   /*
    * Inherited queries are not supported. apple-g4p (2027-01-01): an outer secondary has it from its inheritance info
    * (occlusionQueryEnable, nested command buffers); the inner one's query indices join it as in a primary
    */
   assert(!state->vis_test_enabled || cmd_buffer->vk.level == VK_COMMAND_BUFFER_LEVEL_SECONDARY);

   if (list_is_empty(&sec_cmd_buffer->sub_cmds))
      return VK_SUCCESS;

   first_sec_cmd =
      list_first_entry(&sec_cmd_buffer->sub_cmds, struct pvr_sub_cmd, link);

   /* Kick a render if we have a new base address. */
   if (primary_sub_cmd->gfx.query_pool && first_sec_cmd->gfx.query_pool &&
       primary_sub_cmd->gfx.query_pool != first_sec_cmd->gfx.query_pool) {
      state->current_sub_cmd->gfx.barrier_store = true;

      result = pvr_arch_cmd_buffer_end_sub_cmd(cmd_buffer);
      if (result != VK_SUCCESS)
         return result;

      result = pvr_arch_cmd_buffer_start_sub_cmd(cmd_buffer,
                                                 PVR_SUB_CMD_TYPE_GRAPHICS);
      if (result != VK_SUCCESS)
         return result;

      primary_sub_cmd = state->current_sub_cmd;

      /* Use existing render setup, but load color attachments from HW
       * Background object.
       */
      primary_sub_cmd->gfx.barrier_load = true;
      primary_sub_cmd->gfx.barrier_store = false;
   }

   list_for_each_entry (struct pvr_sub_cmd,
                        sec_sub_cmd,
                        &sec_cmd_buffer->sub_cmds,
                        link) {
      /*
       * apple-g4p (2026-12-03): the compute pre-pass of a geometry shader draw recorded in the secondary (and its
       * barrier, pvr_apple_poly_pre): before the primary's render, as for a draw recorded in the primary
       */
      if (sec_sub_cmd->type == PVR_SUB_CMD_TYPE_COMPUTE || sec_sub_cmd->type == PVR_SUB_CMD_TYPE_EVENT) {
         struct pvr_sub_cmd *c = vk_zalloc(&cmd_buffer->vk.pool->alloc, sizeof(*c), 8, VK_SYSTEM_ALLOCATION_SCOPE_OBJECT);
         if (!c)
            return vk_command_buffer_set_error(&cmd_buffer->vk, VK_ERROR_OUT_OF_HOST_MEMORY);
         c->type = sec_sub_cmd->type;
         c->owned = false;
         if (c->type == PVR_SUB_CMD_TYPE_COMPUTE) {
            c->compute = sec_sub_cmd->compute;
            pvr_apple_cond_inherit(cmd_buffer, NULL, 0, &c->compute.apple_indirect_patches);
         }
         else
            c->event = sec_sub_cmd->event;
         list_addtail(&c->link, &primary_sub_cmd->link);
         continue;
      }

      /* Only graphics secondary execution supported within a renderpass. */
      assert(sec_sub_cmd->type == PVR_SUB_CMD_TYPE_GRAPHICS);

      if (!sec_sub_cmd->gfx.empty_cmd)
         primary_sub_cmd->gfx.empty_cmd = false;

      /* M6: the secondary's GPU-written index counts are applied with the primary's render */
      util_dynarray_append_dynarray(&primary_sub_cmd->gfx.apple_count_patches, &sec_sub_cmd->gfx.apple_count_patches);
      const unsigned dp_before =
         util_dynarray_num_elements(&primary_sub_cmd->gfx.apple_draw_patches, struct pvr_apple_draw_patch);
      util_dynarray_append_dynarray(&primary_sub_cmd->gfx.apple_draw_patches, &sec_sub_cmd->gfx.apple_draw_patches);
      pvr_apple_cond_inherit(cmd_buffer, &primary_sub_cmd->gfx.apple_draw_patches, dp_before, NULL);
      util_dynarray_append_dynarray(&primary_sub_cmd->gfx.apple_tb_patches, &sec_sub_cmd->gfx.apple_tb_patches);
      util_dynarray_append_dynarray(&primary_sub_cmd->gfx.apple_gsxfb_fixups, &sec_sub_cmd->gfx.apple_gsxfb_fixups);
      /* 2026-12-26: and its layered draws make the primary's render one per layer */
      util_dynarray_append_dynarray(&primary_sub_cmd->gfx.apple_layer_words, &sec_sub_cmd->gfx.apple_layer_words);
      util_dynarray_append_dynarray(&primary_sub_cmd->gfx.apple_clear_patches, &sec_sub_cmd->gfx.apple_clear_patches);
      primary_sub_cmd->gfx.apple_draws += sec_sub_cmd->gfx.apple_draws;
      primary_sub_cmd->gfx.apple_layered_draws += sec_sub_cmd->gfx.apple_layered_draws;
      primary_sub_cmd->gfx.apple_poly_draws += sec_sub_cmd->gfx.apple_poly_draws;

      if (sec_sub_cmd->gfx.query_pool) {
         primary_sub_cmd->gfx.query_pool = sec_sub_cmd->gfx.query_pool;

         util_dynarray_append_dynarray(&state->query_indices,
                                       &sec_sub_cmd->gfx.sec_query_indices);
      }

      if (!PVR_HAS_FEATURE(dev_info, gs_rta_support)) {
         util_dynarray_foreach (&sec_sub_cmd->gfx.unbound_deferred_clears,
                                struct pvr_unbound_deferred_clear,
                                recorded_clear) {
            result =
               pvr_bind_unbound_deferred_clear(cmd_buffer, recorded_clear);
            if (result != VK_SUCCESS)
               return result;
         }
      }

      if (pvr_cmd_uses_deferred_cs_cmds(sec_cmd_buffer)) {
         /* TODO: In case if secondary buffer is created with
          * VK_COMMAND_BUFFER_USAGE_SIMULTANEOUS_USE_BIT, then we patch the
          * stream and copy it to primary stream using pvr_arch_csb_copy below.
          * This will need locking if the same secondary command buffer is
          * executed in multiple primary buffers at the same time.
          */
         result = pvr_execute_deferred_cmd_buffer(cmd_buffer, sec_cmd_buffer);
         if (result != VK_SUCCESS)
            return result;

         result = pvr_arch_csb_copy(&primary_sub_cmd->gfx.control_stream,
                                    &sec_sub_cmd->gfx.control_stream);
         if (result != VK_SUCCESS)
            return pvr_cmd_buffer_set_error_unwarned(cmd_buffer, result);
      } else {
         result = pvr_execute_deferred_cmd_buffer(cmd_buffer, sec_cmd_buffer);
         if (result != VK_SUCCESS)
            return result;

         const pvr_dev_addr_t callee = pvr_csb_get_start_address(&sec_sub_cmd->gfx.control_stream);
         struct pvr_csb *csb = &primary_sub_cmd->gfx.control_stream;
         if (csb->stream_type == PVR_CMD_STREAM_TYPE_GRAPHICS_DEFERRED) {
            /*
             * apple-g4p (2027-01-01): nested in a deferred secondary (render pass continue + simultaneous use): the
             * call's words in its host stream, copied into the primary's stream with the rest
             */
            uint32_t *w = pvr_arch_csb_alloc_dwords(csb, pvr_cmd_length(VDMCTRL_STREAM_LINK0) +
                                                            pvr_cmd_length(VDMCTRL_STREAM_LINK1));
            if (!w)
               return pvr_cmd_buffer_set_error_unwarned(cmd_buffer, pvr_csb_get_status(csb));
            pvr_csb_pack (&w[0], VDMCTRL_STREAM_LINK0, link) {
               link.link_addrmsb = callee;
               link.with_return = true;
            }
            pvr_csb_pack (&w[pvr_cmd_length(VDMCTRL_STREAM_LINK0)], VDMCTRL_STREAM_LINK1, link) {
               link.link_addrlsb = callee;
            }
         } else {
            pvr_arch_csb_emit_link(csb, callee, true);
         }
      }

      if (PVR_HAS_FEATURE(&cmd_buffer->device->pdevice->dev_info,
                          compute_overlap)) {
         primary_sub_cmd->gfx.job.disable_compute_overlap |=
            sec_sub_cmd->gfx.job.disable_compute_overlap;
      }

      primary_sub_cmd->gfx.job.get_vis_results |=
         sec_sub_cmd->gfx.job.get_vis_results;
      primary_sub_cmd->gfx.view_index_wanted |=
         sec_sub_cmd->gfx.view_index_wanted;

      primary_sub_cmd->gfx.max_tiles_in_flight =
         MIN2(primary_sub_cmd->gfx.max_tiles_in_flight,
              sec_sub_cmd->gfx.max_tiles_in_flight);

      /* Pass loaded depth/stencil usage from secondary command buffer. */
      if (sec_sub_cmd->gfx.depth_usage == PVR_DEPTH_STENCIL_USAGE_NEEDED)
         primary_sub_cmd->gfx.depth_usage = PVR_DEPTH_STENCIL_USAGE_NEEDED;

      if (sec_sub_cmd->gfx.stencil_usage == PVR_DEPTH_STENCIL_USAGE_NEEDED)
         primary_sub_cmd->gfx.stencil_usage = PVR_DEPTH_STENCIL_USAGE_NEEDED;

      /* Pass depth/stencil modification state from secondary command buffer. */
      if (sec_sub_cmd->gfx.modifies_depth)
         primary_sub_cmd->gfx.modifies_depth = true;

      if (sec_sub_cmd->gfx.modifies_stencil)
         primary_sub_cmd->gfx.modifies_stencil = true;

      if (sec_sub_cmd->gfx.barrier_store) {
         struct pvr_sub_cmd *sec_next =
            list_entry(sec_sub_cmd->link.next, struct pvr_sub_cmd, link);

         /* This shouldn't be the last sub cmd. There should be a barrier load
          * subsequent to the barrier store.
          */
         assert(list_last_entry(&sec_cmd_buffer->sub_cmds,
                                struct pvr_sub_cmd,
                                link) != sec_sub_cmd);

         /* Kick render to store stencil. */
         state->current_sub_cmd->gfx.barrier_store = true;
         state->current_sub_cmd->gfx.empty_cmd = false;

         result = pvr_arch_cmd_buffer_end_sub_cmd(cmd_buffer);
         if (result != VK_SUCCESS)
            return result;

         result = pvr_arch_cmd_buffer_start_sub_cmd(cmd_buffer,
                                                    PVR_SUB_CMD_TYPE_GRAPHICS);
         if (result != VK_SUCCESS)
            return result;

         primary_sub_cmd = state->current_sub_cmd;

         /* Use existing render setup, but load color attachments from HW
          * Background object.
          */
         primary_sub_cmd->gfx.barrier_load = sec_next->gfx.barrier_load;
         primary_sub_cmd->gfx.barrier_store = sec_next->gfx.barrier_store;
         primary_sub_cmd->gfx.empty_cmd = false;
      }

      if (!PVR_HAS_FEATURE(dev_info, gs_rta_support)) {
         list_splicetail(&sec_cmd_buffer->deferred_clears,
                         &cmd_buffer->deferred_clears);
      }
   }

   return VK_SUCCESS;
}

void PVR_PER_ARCH(CmdExecuteCommands)(VkCommandBuffer commandBuffer,
                                      uint32_t commandBufferCount,
                                      const VkCommandBuffer *pCommandBuffers)
{
   VK_FROM_HANDLE(pvr_cmd_buffer, cmd_buffer, commandBuffer);
   struct pvr_cmd_buffer_state *state = &cmd_buffer->state;
   struct pvr_cmd_buffer *last_cmd_buffer;
   VkResult result;

   PVR_CHECK_COMMAND_BUFFER_BUILDING_STATE(cmd_buffer);

   /* apple-g4p (2027-01-01): or a secondary (VK_EXT_nested_command_buffer) */

   /* Reset the CPU copy of the most recent PPP state of the primary command
    * buffer.
    *
    * The next draw call in the primary after CmdExecuteCommands may send
    * redundant state, if it all goes in the same geom job.
    *
    * Can't just copy state from the secondary because the recording state of
    * the secondary command buffers would have been deleted at this point.
    */
   pvr_arch_reset_graphics_dirty_state(cmd_buffer, false);

   if (state->current_sub_cmd &&
       state->current_sub_cmd->type == PVR_SUB_CMD_TYPE_GRAPHICS) {
      for (uint32_t i = 0; i < commandBufferCount; i++) {
         VK_FROM_HANDLE(pvr_cmd_buffer, sec_cmd_buffer, pCommandBuffers[i]);

         assert(sec_cmd_buffer->vk.level == VK_COMMAND_BUFFER_LEVEL_SECONDARY);

         /* apple-g4p (2026-12-02): the secondary's clears before its commands (rogue/pvr_blit.c) */
         if (sec_cmd_buffer->apple_sec_clears.size)
            pvr_arch_apple_sec_clears_execute(cmd_buffer, sec_cmd_buffer);

         result = pvr_execute_graphics_cmd_buffer(cmd_buffer, sec_cmd_buffer);
         if (result != VK_SUCCESS)
            return;
      }

      last_cmd_buffer =
         pvr_cmd_buffer_from_handle(pCommandBuffers[commandBufferCount - 1]);

      /* Set barriers from final command secondary command buffer. */
      for (uint32_t i = 0; i != PVR_NUM_SYNC_PIPELINE_STAGES; i++) {
         state->barriers_needed[i] |=
            last_cmd_buffer->state.barriers_needed[i] &
            PVR_PIPELINE_STAGE_ALL_GRAPHICS_BITS;
      }
   } else {
      for (uint32_t i = 0; i < commandBufferCount; i++) {
         VK_FROM_HANDLE(pvr_cmd_buffer, sec_cmd_buffer, pCommandBuffers[i]);

         assert(sec_cmd_buffer->vk.level == VK_COMMAND_BUFFER_LEVEL_SECONDARY);

         result = pvr_arch_cmd_buffer_end_sub_cmd(cmd_buffer);
         if (result != VK_SUCCESS)
            return;

         list_for_each_entry_safe (struct pvr_sub_cmd,
                                   sec_sub_cmd,
                                   &sec_cmd_buffer->sub_cmds,
                                   link) {
            result = pvr_execute_sub_cmd(cmd_buffer, sec_sub_cmd);
            if (result != VK_SUCCESS)
               return;
         }
      }

      last_cmd_buffer =
         pvr_cmd_buffer_from_handle(pCommandBuffers[commandBufferCount - 1]);

      memcpy(state->barriers_needed,
             last_cmd_buffer->state.barriers_needed,
             sizeof(state->barriers_needed));
   }
}

static void pvr_insert_transparent_obj(struct pvr_cmd_buffer *const cmd_buffer,
                                       struct pvr_sub_cmd_gfx *const sub_cmd)
{
   struct pvr_device *const device = cmd_buffer->device;
   /* Yes we want a copy. The user could be recording multiple command buffers
    * in parallel so writing the template in place could cause problems.
    */
   struct pvr_static_clear_ppp_template clear =
      device->static_clear_state->ppp_templates[VK_IMAGE_ASPECT_COLOR_BIT];
   uint32_t pds_state[PVR_PDS_STATE_LENGTH] = { 0 };
   struct pvr_csb *csb = &sub_cmd->control_stream;
   struct pvr_suballoc_bo *ppp_bo;

   assert(clear.requires_pds_state);

   /* Patch the template. */

   pvr_csb_pack (&pds_state[PVR_STATIC_CLEAR_PPP_PDS_TYPE_SHADERBASE],
                 TA_STATE_PDS_SHADERBASE,
                 shaderbase) {
      shaderbase.addr = PVR_DEV_ADDR(device->nop_program.pds.data_offset);
   }

   clear.config.pds_state = &pds_state;

   clear.config.ispctl.upass = cmd_buffer->state.render_pass_info.isp_userpass;

   /* Emit PPP state from template. */

   pvr_emit_ppp_from_template(csb, &clear, &ppp_bo);
   list_add(&ppp_bo->link, &cmd_buffer->bo_list);

   /* Emit VDM state. */

   pvr_emit_clear_words(cmd_buffer, sub_cmd);

   /* Reset graphics state. */
   pvr_arch_reset_graphics_dirty_state(cmd_buffer, false);
}

static inline struct pvr_render_subpass *
pvr_get_current_subpass(const struct pvr_cmd_buffer_state *const state)
{
   const uint32_t subpass_idx = state->render_pass_info.subpass_idx;

   return &state->render_pass_info.pass->subpasses[subpass_idx];
}

void PVR_PER_ARCH(CmdNextSubpass2)(VkCommandBuffer commandBuffer,
                                   const VkSubpassBeginInfo *pSubpassBeginInfo,
                                   const VkSubpassEndInfo *pSubpassEndInfo)
{
   VK_FROM_HANDLE(pvr_cmd_buffer, cmd_buffer, commandBuffer);
   struct pvr_cmd_buffer_state *state = &cmd_buffer->state;
   struct pvr_render_pass_info *rp_info = &state->render_pass_info;
   const struct pvr_renderpass_hwsetup_subpass *hw_subpass;
   struct pvr_renderpass_hwsetup_render *next_hw_render;
   const struct pvr_render_pass *pass = rp_info->pass;
   const struct pvr_renderpass_hw_map *current_map;
   const struct pvr_renderpass_hw_map *next_map;
   struct pvr_load_op *hw_subpass_load_op;
   VkResult result;

   PVR_CHECK_COMMAND_BUFFER_BUILDING_STATE(cmd_buffer);

   current_map = &pass->hw_setup->subpass_map[rp_info->subpass_idx];
   next_map = &pass->hw_setup->subpass_map[rp_info->subpass_idx + 1];
   next_hw_render = &pass->hw_setup->renders[next_map->render];

   if (current_map->render != next_map->render) {
      result = pvr_arch_cmd_buffer_end_sub_cmd(cmd_buffer);
      if (result != VK_SUCCESS)
         return;

      result = pvr_resolve_unemitted_resolve_attachments(cmd_buffer, rp_info);
      if (result != VK_SUCCESS)
         return;

      rp_info->current_hw_subpass = next_map->render;

      result = pvr_arch_cmd_buffer_start_sub_cmd(cmd_buffer,
                                                 PVR_SUB_CMD_TYPE_GRAPHICS);
      if (result != VK_SUCCESS)
         return;

      rp_info->enable_bg_tag = false;
      rp_info->process_empty_tiles = false;

      /* If this subpass contains any load ops the HW Background Object must be
       * run to do the clears/loads.
       */
      if (next_hw_render->color_init_count > 0) {
         rp_info->enable_bg_tag = true;

         if (pass->multiview_enabled) {
            /* TODO: A more optimized fix would be to selectively enable empty
             * tile processing for renders depending on whether the render is
             * the first use of a particular view in a renderpass. This would be
             * a much larger and more invasive change but could be considered if
             * empty tile processing in multiview workloads becomes a
             * performance issue.
             */
            rp_info->process_empty_tiles = true;
         } else {
            for (uint32_t i = 0; i < next_hw_render->color_init_count; i++) {
               /* Empty tiles need to be cleared too. */
               if (next_hw_render->color_init[i].op ==
                   VK_ATTACHMENT_LOAD_OP_CLEAR) {
                  rp_info->process_empty_tiles = true;
                  break;
               }
            }
         }
      }

      /* Set isp_userpass to zero for new hw_render. This will be used to set
       * ROGUE_CR_ISP_CTL::upass_start.
       */
      rp_info->isp_userpass = 0;
   }

   hw_subpass = &next_hw_render->subpasses[next_map->subpass];
   hw_subpass_load_op = hw_subpass->load_op;

   if (hw_subpass_load_op) {
      result = pvr_cs_write_load_op(cmd_buffer,
                                    &state->current_sub_cmd->gfx,
                                    hw_subpass_load_op,
                                    rp_info->isp_userpass);
   }

   /* Pipelines are created for a particular subpass so unbind but leave the
    * vertex and descriptor bindings intact as they are orthogonal to the
    * subpass.
    */
   state->gfx_pipeline = NULL;

   /* User-pass spawn is 4 bits so if the driver has to wrap it, it will emit a
    * full screen transparent object to flush all tags up until now, then the
    * user-pass spawn value will implicitly be reset to 0 because
    * pvr_render_subpass::isp_userpass values are stored ANDed with
    * ROGUE_CR_ISP_CTL_UPASS_START_SIZE_MAX.
    */
   /* If hw_subpass_load_op is valid then pvr_write_load_op_control_stream
    * has already done a full-screen transparent object.
    */
   if (rp_info->isp_userpass == ROGUE_CR_ISP_CTL_UPASS_START_SIZE_MAX &&
       !hw_subpass_load_op) {
      pvr_insert_transparent_obj(cmd_buffer, &state->current_sub_cmd->gfx);
   }

   rp_info->subpass_idx++;

   rp_info->isp_userpass = pass->subpasses[rp_info->subpass_idx].isp_userpass;
   state->dirty.isp_userpass = true;

   rp_info->pipeline_bind_point =
      pass->subpasses[rp_info->subpass_idx].pipeline_bind_point;

   pvr_stash_depth_format(state, &state->current_sub_cmd->gfx);
}

static bool
pvr_stencil_has_self_dependency(const struct pvr_cmd_buffer_state *const state)
{
   const struct pvr_render_subpass *const current_subpass =
      pvr_get_current_subpass(state);
   const struct pvr_render_attachment *const input_attachments =
      current_subpass->input_attachments;

   if (current_subpass->depth_stencil_attachment == VK_ATTACHMENT_UNUSED)
      return false;

   /* We only need to check the current software subpass as we don't support
    * merging to/from a subpass with self-dep stencil.
    */

   for (uint32_t i = 0; i < current_subpass->input_count; i++) {
      if (input_attachments[i].attachment_idx ==
          current_subpass->depth_stencil_attachment) {
         return input_attachments[i].aspect_mask & VK_IMAGE_ASPECT_STENCIL_BIT;
      }
   }

   return false;
}

static bool pvr_is_stencil_store_load_needed(
   const struct pvr_cmd_buffer *const cmd_buffer,
   VkPipelineStageFlags2 vk_src_stage_mask,
   VkPipelineStageFlags2 vk_dst_stage_mask,
   uint32_t memory_barrier_count,
   const VkMemoryBarrier2 *const memory_barriers,
   uint32_t image_barrier_count,
   const VkImageMemoryBarrier2 *const image_barriers)
{
   const struct pvr_cmd_buffer_state *const state = &cmd_buffer->state;
   const uint32_t fragment_test_stages =
      VK_PIPELINE_STAGE_EARLY_FRAGMENT_TESTS_BIT |
      VK_PIPELINE_STAGE_LATE_FRAGMENT_TESTS_BIT;
   const struct pvr_render_pass *const pass = state->render_pass_info.pass;
   const struct pvr_renderpass_hwsetup_render *hw_render;
   struct pvr_image_view **const attachments =
      state->render_pass_info.attachments;
   const struct pvr_image_view *attachment;
   uint32_t hw_render_idx;

   if (!pass)
      return false;

   hw_render_idx = state->current_sub_cmd->gfx.hw_render_idx;
   hw_render =
      pvr_arch_pass_info_get_hw_render(&state->render_pass_info, hw_render_idx);

   if (hw_render->ds_attach_idx == VK_ATTACHMENT_UNUSED)
      return false;

   if (cmd_buffer->vk.level == VK_COMMAND_BUFFER_LEVEL_PRIMARY) {
      attachment = attachments[hw_render->ds_attach_idx];
   } else {
      assert(!attachments);
      attachment = NULL;
   }

   if (!(vk_src_stage_mask & fragment_test_stages) &&
       vk_dst_stage_mask & VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT)
      return false;

   for (uint32_t i = 0; i < memory_barrier_count; i++) {
      const uint32_t stencil_write_bit =
         VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT;
      const uint32_t input_attachment_read_bit =
         VK_ACCESS_INPUT_ATTACHMENT_READ_BIT;

      if (!(memory_barriers[i].srcAccessMask & stencil_write_bit))
         continue;

      if (!(memory_barriers[i].dstAccessMask & input_attachment_read_bit))
         continue;

      return pvr_stencil_has_self_dependency(state);
   }

   for (uint32_t i = 0; i < image_barrier_count; i++) {
      VK_FROM_HANDLE(pvr_image, image, image_barriers[i].image);
      const uint32_t stencil_bit = VK_IMAGE_ASPECT_STENCIL_BIT;

      if (!(image_barriers[i].subresourceRange.aspectMask & stencil_bit))
         continue;

      if (attachment && image != vk_to_pvr_image(attachment->vk.image))
         continue;

      if (!vk_format_has_stencil(image->vk.format))
         continue;

      return pvr_stencil_has_self_dependency(state);
   }

   return false;
}

VkResult
pvr_cmd_buffer_insert_mid_frag_barrier_event(struct pvr_cmd_buffer *cmd_buffer,
                                             uint32_t src_stage_mask,
                                             uint32_t dst_stage_mask)
{
   struct pvr_sub_cmd *prev_sub_cmd = cmd_buffer->state.current_sub_cmd;
   VkResult result;

   assert(cmd_buffer->state.current_sub_cmd->type == PVR_SUB_CMD_TYPE_GRAPHICS);

   cmd_buffer->state.current_sub_cmd->gfx.empty_cmd = false;

   cmd_buffer->state.current_sub_cmd->gfx.barrier_store = true;

   result = pvr_arch_cmd_buffer_end_sub_cmd(cmd_buffer);
   if (result != VK_SUCCESS)
      return result;

   result =
      pvr_arch_cmd_buffer_start_sub_cmd(cmd_buffer, PVR_SUB_CMD_TYPE_EVENT);
   if (result != VK_SUCCESS)
      return result;

   cmd_buffer->state.current_sub_cmd->event = (struct pvr_sub_cmd_event){
      .type = PVR_EVENT_TYPE_BARRIER,
      .barrier = {
         .wait_for_stage_mask = src_stage_mask,
         .wait_at_stage_mask = dst_stage_mask,
      },
   };

   result = pvr_arch_cmd_buffer_end_sub_cmd(cmd_buffer);
   if (result != VK_SUCCESS)
      return result;

   result =
      pvr_arch_cmd_buffer_start_sub_cmd(cmd_buffer, PVR_SUB_CMD_TYPE_GRAPHICS);
   if (result != VK_SUCCESS)
      return result;

   cmd_buffer->state.current_sub_cmd->gfx.dr_info = prev_sub_cmd->gfx.dr_info;
   prev_sub_cmd->gfx.dr_info = NULL;
   assert(cmd_buffer->state.current_sub_cmd->gfx.dr_info ==
          cmd_buffer->state.render_pass_info.dr_info);

   /* Use existing render setup, but load color attachments from HW BGOBJ */
   cmd_buffer->state.current_sub_cmd->gfx.barrier_load = true;
   cmd_buffer->state.current_sub_cmd->gfx.barrier_store = false;
   cmd_buffer->state.current_sub_cmd->gfx.empty_cmd = false;

   cmd_buffer->state.current_sub_cmd->is_dynamic_render =
      prev_sub_cmd->is_dynamic_render;
   cmd_buffer->state.current_sub_cmd->is_suspend = prev_sub_cmd->is_suspend;

   return VK_SUCCESS;
}

/*
 * apple-g4p (2026-12-23): in a render pass, a barrier before the depth / stencil attachment is read as an input
 * attachment: the render ends with its attachments stored and starts again with them loaded (pvr_hw_pass.h
 * apple_can_split). Dynamic rendering: pvr_apple_split_rendering. false: the pass does not allow it.
 */
static bool pvr_apple_split_pass_render(struct pvr_cmd_buffer *cmd_buffer)
{
   struct pvr_cmd_buffer_state *state = &cmd_buffer->state;
   struct pvr_sub_cmd *cur = state->current_sub_cmd;

   if (!state->render_pass_info.pass || state->render_pass_info.dynamic_render || !cur ||
       cur->type != PVR_SUB_CMD_TYPE_GRAPHICS || cmd_buffer->vk.level != VK_COMMAND_BUFFER_LEVEL_PRIMARY)
      return false;
   const struct pvr_renderpass_hwsetup_render *hw_render =
      pvr_arch_pass_info_get_hw_render(&state->render_pass_info, cur->gfx.hw_render_idx);
   if (g4p_opt(WSIDBG))
      mesa_loge("g4p: pass split at a barrier: can %d empty %d resumed %d", hw_render->apple_can_split,
                cur->gfx.empty_cmd, cur->gfx.apple_split_load);
   if (!hw_render->apple_can_split)
      return false;
   /* nothing drawn or cleared since the attachments were last in memory */
   if (cur->gfx.empty_cmd && (cur->gfx.apple_split_load || (hw_render->depth_init == VK_ATTACHMENT_LOAD_OP_LOAD &&
                                                            hw_render->stencil_init != VK_ATTACHMENT_LOAD_OP_CLEAR)))
      return true;

   cur->gfx.empty_cmd = false;
   cur->gfx.apple_split_store = true;
   if (pvr_arch_cmd_buffer_end_sub_cmd(cmd_buffer) != VK_SUCCESS ||
       pvr_arch_cmd_buffer_start_sub_cmd(cmd_buffer, PVR_SUB_CMD_TYPE_EVENT) != VK_SUCCESS)
      return true; /* the command buffer has the error */
   state->current_sub_cmd->event = (struct pvr_sub_cmd_event){
      .type = PVR_EVENT_TYPE_BARRIER,
      .barrier = {
         .wait_for_stage_mask = PVR_PIPELINE_STAGE_FRAG_BIT,
         .wait_at_stage_mask = PVR_PIPELINE_STAGE_FRAG_BIT,
      },
   };
   if (pvr_arch_cmd_buffer_end_sub_cmd(cmd_buffer) != VK_SUCCESS ||
       pvr_arch_cmd_buffer_start_sub_cmd(cmd_buffer, PVR_SUB_CMD_TYPE_GRAPHICS) != VK_SUCCESS)
      return true;
   state->current_sub_cmd->gfx.apple_split_load = true;
   /* the depth's copy in the tile */
   if (hw_render->subpasses[0].load_op)
      pvr_cs_write_load_op(cmd_buffer,
                           &state->current_sub_cmd->gfx,
                           hw_render->subpasses[0].load_op,
                           state->render_pass_info.isp_userpass);
   return true;
}

/* This is just enough to handle vkCmdPipelineBarrier().
 * TODO: Complete?
 */
void PVR_PER_ARCH(CmdPipelineBarrier2)(VkCommandBuffer commandBuffer,
                                       const VkDependencyInfo *pDependencyInfo)
{
   VK_FROM_HANDLE(pvr_cmd_buffer, cmd_buffer, commandBuffer);
   struct pvr_cmd_buffer_state *const state = &cmd_buffer->state;
   const struct pvr_render_pass *const render_pass =
      state->render_pass_info.pass;
   VkPipelineStageFlags2 vk_src_stage_mask = 0U;
   VkPipelineStageFlags2 vk_dst_stage_mask = 0U;
   bool is_stencil_store_load_needed;
   uint32_t required_stage_mask = 0U;
   uint32_t src_stage_mask;
   uint32_t dst_stage_mask;
   bool is_barrier_needed;
   VkResult result;

   PVR_CHECK_COMMAND_BUFFER_BUILDING_STATE(cmd_buffer);

   const bool dyn_split = state->apple_ri.valid && pvr_apple_ds_local_read(cmd_buffer->device, &state->apple_ri.info);
   if (dyn_split || (cmd_buffer->device->ws->features.apple_usc && render_pass)) {
      const VkPipelineStageFlags2 ds_stages = VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT |
                                              VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT |
                                              VK_PIPELINE_STAGE_2_ALL_GRAPHICS_BIT | VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
      const VkAccessFlags2 reads = VK_ACCESS_2_INPUT_ATTACHMENT_READ_BIT | VK_ACCESS_2_MEMORY_READ_BIT;
      bool ds_read = false;
      for (uint32_t i = 0; i < pDependencyInfo->memoryBarrierCount; i++)
         ds_read |= (pDependencyInfo->pMemoryBarriers[i].srcStageMask & ds_stages) &&
                    (pDependencyInfo->pMemoryBarriers[i].dstAccessMask & reads);
      for (uint32_t i = 0; i < pDependencyInfo->imageMemoryBarrierCount; i++)
         ds_read |= (pDependencyInfo->pImageMemoryBarriers[i].srcStageMask & ds_stages) &&
                    (pDependencyInfo->pImageMemoryBarriers[i].dstAccessMask & reads);
      if (ds_read && (dyn_split ? pvr_apple_split_rendering(cmd_buffer) : pvr_apple_split_pass_render(cmd_buffer)))
         return;
   }

   for (uint32_t i = 0; i < pDependencyInfo->memoryBarrierCount; i++) {
      vk_src_stage_mask |= pDependencyInfo->pMemoryBarriers[i].srcStageMask;
      vk_dst_stage_mask |= pDependencyInfo->pMemoryBarriers[i].dstStageMask;
   }

   for (uint32_t i = 0; i < pDependencyInfo->bufferMemoryBarrierCount; i++) {
      vk_src_stage_mask |=
         pDependencyInfo->pBufferMemoryBarriers[i].srcStageMask;
      vk_dst_stage_mask |=
         pDependencyInfo->pBufferMemoryBarriers[i].dstStageMask;
   }

   for (uint32_t i = 0; i < pDependencyInfo->imageMemoryBarrierCount; i++) {
      vk_src_stage_mask |=
         pDependencyInfo->pImageMemoryBarriers[i].srcStageMask;
      vk_dst_stage_mask |=
         pDependencyInfo->pImageMemoryBarriers[i].dstStageMask;
   }

   src_stage_mask = pvr_stage_mask_src(vk_src_stage_mask);
   dst_stage_mask = pvr_stage_mask_dst(vk_dst_stage_mask);

   for (uint32_t stage = 0U; stage != PVR_NUM_SYNC_PIPELINE_STAGES; stage++) {
      if (!(dst_stage_mask & BITFIELD_BIT(stage)))
         continue;

      required_stage_mask |= state->barriers_needed[stage];
   }

   src_stage_mask &= required_stage_mask;
   for (uint32_t stage = 0U; stage != PVR_NUM_SYNC_PIPELINE_STAGES; stage++) {
      if (!(dst_stage_mask & BITFIELD_BIT(stage)))
         continue;

      state->barriers_needed[stage] &= ~src_stage_mask;
   }

   if (src_stage_mask == 0 || dst_stage_mask == 0) {
      is_barrier_needed = false;
   } else if (src_stage_mask == PVR_PIPELINE_STAGE_GEOM_BIT &&
              dst_stage_mask == PVR_PIPELINE_STAGE_FRAG_BIT) {
      /* This is implicit so no need to barrier. */
      is_barrier_needed = false;
   } else if (src_stage_mask == dst_stage_mask &&
              util_bitcount(src_stage_mask) == 1) {
      struct pvr_sub_cmd *const current_sub_cmd = state->current_sub_cmd;

      switch (src_stage_mask) {
      case PVR_PIPELINE_STAGE_FRAG_BIT:
         is_barrier_needed = false;

         if (!render_pass)
            break;

         assert(current_sub_cmd->type == PVR_SUB_CMD_TYPE_GRAPHICS);

         /* Flush all fragment work up to this point. */
         /*
          * apple-g4p: not on the A8: the transparent flush object hung every render with a fragment -> fragment
          * barrier inside the pass (Vulkan renderpasses *.self_dep_*: 23 device losses); the A8 orders a pixel's
          * fragments and its input-attachment reads come from the tile (14 of them pass without it).
          */
         if (!cmd_buffer->device->ws->features.apple_usc)
            pvr_insert_transparent_obj(cmd_buffer, &current_sub_cmd->gfx);
         break;

      case PVR_PIPELINE_STAGE_COMPUTE_BIT:
         is_barrier_needed = false;

         if (!current_sub_cmd ||
             current_sub_cmd->type != PVR_SUB_CMD_TYPE_COMPUTE) {
            break;
         }

         /* Multiple dispatches can be merged into a single job. When back to
          * back dispatches have a sequential dependency (Compute -> compute
          * pipeline barrier) we need to do the following.
          *   - Dispatch a kernel which fences all previous memory writes and
          *     flushes the MADD cache.
          *   - Issue a compute fence which ensures all previous tasks emitted
          *     by the compute data master are completed before starting
          *     anything new.
          */

         /* Issue Data Fence, Wait for Data Fence (IDFWDF) makes the PDS wait
          * for data.
          */
         pvr_compute_generate_idfwdf(cmd_buffer, &current_sub_cmd->compute);

         pvr_arch_compute_generate_fence(cmd_buffer,
                                         &current_sub_cmd->compute,
                                         false);
         break;

      default:
         is_barrier_needed = false;
         break;
      };
   } else {
      is_barrier_needed = true;
   }

   /*
    * apple-g4p (2026-12-27): a barrier inside a render orders that render's own work only. The event ended the render
    * and its rest began with the pass's load operations again: a clear lost what was drawn before (renderpass
    * subpass_dependencies.self_dependency.*.geometry_to_indirectdraw; the indirect stage counts as geometry or
    * compute). Emulated geometry work runs in pre-passes in order (pvr_apple_poly_draw_src); the renders that must be
    * stored and loaded again are split above.
    */
   if (is_barrier_needed && cmd_buffer->device->ws->features.apple_usc &&
       (render_pass || state->apple_ri.valid) && state->current_sub_cmd &&
       state->current_sub_cmd->type == PVR_SUB_CMD_TYPE_GRAPHICS)
      is_barrier_needed = false;

   is_stencil_store_load_needed =
      pvr_is_stencil_store_load_needed(cmd_buffer,
                                       vk_src_stage_mask,
                                       vk_dst_stage_mask,
                                       pDependencyInfo->memoryBarrierCount,
                                       pDependencyInfo->pMemoryBarriers,
                                       pDependencyInfo->imageMemoryBarrierCount,
                                       pDependencyInfo->pImageMemoryBarriers);

   /*
    * apple-g4p (2026-12-11): no store / reload split on the A8: its barrier store and load run Rogue's SPM end-of-tile
    * and background programs, which faulted at 0x1000 (renderpass1 formats.d32_sfloat_s8_uint.input *self_dep*: 18
    * device losses).
    */
   if (is_stencil_store_load_needed && cmd_buffer->device->ws->features.apple_usc)
      is_stencil_store_load_needed = false;

   if (is_stencil_store_load_needed) {
      assert(render_pass);
      result = pvr_cmd_buffer_insert_mid_frag_barrier_event(cmd_buffer,
                                                            src_stage_mask,
                                                            dst_stage_mask);
      if (result != VK_SUCCESS)
         mesa_loge("Failed to insert mid frag barrier event.");
   } else if (is_barrier_needed) {
      result = pvr_cmd_buffer_insert_barrier_event(cmd_buffer,
                                                   src_stage_mask,
                                                   dst_stage_mask);
      if (result != VK_SUCCESS)
         mesa_loge("Failed to insert pipeline barrier event.");
   }
}

void PVR_PER_ARCH(CmdResetEvent2)(VkCommandBuffer commandBuffer,
                                  VkEvent _event,
                                  VkPipelineStageFlags2 stageMask)
{
   VK_FROM_HANDLE(pvr_cmd_buffer, cmd_buffer, commandBuffer);
   VK_FROM_HANDLE(pvr_event, event, _event);
   VkResult result;

   PVR_CHECK_COMMAND_BUFFER_BUILDING_STATE(cmd_buffer);

   result =
      pvr_arch_cmd_buffer_start_sub_cmd(cmd_buffer, PVR_SUB_CMD_TYPE_EVENT);
   if (result != VK_SUCCESS)
      return;

   cmd_buffer->state.current_sub_cmd->event = (struct pvr_sub_cmd_event){
      .type = PVR_EVENT_TYPE_RESET,
      .set_reset = {
         .event = event,
         .wait_for_stage_mask = pvr_stage_mask_src(stageMask),
      },
   };

   pvr_arch_cmd_buffer_end_sub_cmd(cmd_buffer);
}

void PVR_PER_ARCH(CmdSetEvent2)(VkCommandBuffer commandBuffer,
                                VkEvent _event,
                                const VkDependencyInfo *pDependencyInfo)
{
   VK_FROM_HANDLE(pvr_cmd_buffer, cmd_buffer, commandBuffer);
   VK_FROM_HANDLE(pvr_event, event, _event);
   VkResult result;

   PVR_CHECK_COMMAND_BUFFER_BUILDING_STATE(cmd_buffer);

   result =
      pvr_arch_cmd_buffer_start_sub_cmd(cmd_buffer, PVR_SUB_CMD_TYPE_EVENT);
   if (result != VK_SUCCESS)
      return;

   VkPipelineStageFlags2 stage_mask =
      vk_collect_dependency_info_src_stages(pDependencyInfo);

   cmd_buffer->state.current_sub_cmd->event = (struct pvr_sub_cmd_event){
      .type = PVR_EVENT_TYPE_SET,
      .set_reset = {
         .event = event,
         .wait_for_stage_mask = pvr_stage_mask_dst(stage_mask),
      },
   };

   pvr_arch_cmd_buffer_end_sub_cmd(cmd_buffer);
}

void PVR_PER_ARCH(CmdWaitEvents2)(VkCommandBuffer commandBuffer,
                                  uint32_t eventCount,
                                  const VkEvent *pEvents,
                                  const VkDependencyInfo *pDependencyInfos)
{
   VK_FROM_HANDLE(pvr_cmd_buffer, cmd_buffer, commandBuffer);
   struct pvr_event **events_array;
   uint32_t *stage_masks;
   VkResult result;

   PVR_CHECK_COMMAND_BUFFER_BUILDING_STATE(cmd_buffer);

   VK_MULTIALLOC(ma);
   vk_multialloc_add(&ma, &events_array, __typeof__(*events_array), eventCount);
   vk_multialloc_add(&ma, &stage_masks, __typeof__(*stage_masks), eventCount);

   if (!vk_multialloc_alloc(&ma,
                            &cmd_buffer->vk.pool->alloc,
                            VK_SYSTEM_ALLOCATION_SCOPE_OBJECT)) {
      vk_command_buffer_set_error(&cmd_buffer->vk, VK_ERROR_OUT_OF_HOST_MEMORY);
      return;
   }

   result =
      pvr_arch_cmd_buffer_start_sub_cmd(cmd_buffer, PVR_SUB_CMD_TYPE_EVENT);
   if (result != VK_SUCCESS) {
      vk_free(&cmd_buffer->vk.pool->alloc, events_array);
      return;
   }

   memcpy(events_array, pEvents, sizeof(*events_array) * eventCount);

   for (uint32_t i = 0; i < eventCount; i++) {
      const VkDependencyInfo *info = &pDependencyInfos[i];
      VkPipelineStageFlags2 mask = 0;

      for (uint32_t j = 0; j < info->memoryBarrierCount; j++)
         mask |= info->pMemoryBarriers[j].dstStageMask;

      for (uint32_t j = 0; j < info->bufferMemoryBarrierCount; j++)
         mask |= info->pBufferMemoryBarriers[j].dstStageMask;

      for (uint32_t j = 0; j < info->imageMemoryBarrierCount; j++)
         mask |= info->pImageMemoryBarriers[j].dstStageMask;

      stage_masks[i] = pvr_stage_mask_dst(mask);
   }

   cmd_buffer->state.current_sub_cmd->event = (struct pvr_sub_cmd_event){
      .type = PVR_EVENT_TYPE_WAIT,
      .wait = {
         .count = eventCount,
         .events = events_array,
         .wait_at_stage_masks = stage_masks,
      },
   };

   pvr_arch_cmd_buffer_end_sub_cmd(cmd_buffer);
}

void PVR_PER_ARCH(CmdWriteTimestamp2)(VkCommandBuffer commandBuffer,
                                      VkPipelineStageFlags2 stage,
                                      VkQueryPool queryPool,
                                      uint32_t query)
{
   /*
    * apple-g4p: timestampValidBits is 0, so a timestamp write is not valid usage; CTS multiview queries write one
    * anyway and check the values only in their _and_timestamps variants (NotSupported). Nothing is written, the query
    * stays unavailable (was UNREACHABLE: undefined behaviour in a release build).
    */
}

VkResult PVR_PER_ARCH(EndCommandBuffer)(VkCommandBuffer commandBuffer)
{
   VK_FROM_HANDLE(pvr_cmd_buffer, cmd_buffer, commandBuffer);
   struct pvr_cmd_buffer_state *state = &cmd_buffer->state;
   VkResult result;

   if (vk_command_buffer_has_error(&cmd_buffer->vk))
      return vk_command_buffer_end(&cmd_buffer->vk);

   /* apple-g4p (9.69): CPU-counted query results queued within renders (pvr_arch_xfb.c), outside any render pass */
   result = PVR_PER_ARCH(apple_flush_query_results)(cmd_buffer);
   if (result != VK_SUCCESS)
      return result;

   /* TODO: We should be freeing all the resources, allocated for recording,
    * here.
    */
   result = pvr_arch_cmd_buffer_end_sub_cmd(cmd_buffer);
   if (result != VK_SUCCESS)
      pvr_cmd_buffer_set_error_unwarned(cmd_buffer, result);

   util_dynarray_fini(&state->query_indices);

   return vk_command_buffer_end(&cmd_buffer->vk);
}

void PVR_PER_ARCH(GetRenderingAreaGranularity)(
   VkDevice _device,
   const VkRenderingAreaInfoKHR *pRenderingAreaInfo,
   VkExtent2D *pGranularity)
{
   VK_FROM_HANDLE(pvr_device, device, _device);
   pvr_get_render_area_granularity(device->pdevice, pGranularity);
}

void pvr_CmdBeginConditionalRenderingEXT(
   VkCommandBuffer commandBuffer,
   const VkConditionalRenderingBeginInfoEXT *pConditionalRenderingBegin)
{
   VK_FROM_HANDLE(pvr_cmd_buffer, cmd_buffer, commandBuffer);
   struct pvr_cmd_buffer_state *state = &cmd_buffer->state;

   vk_foreach_struct_const (sType, ext, pConditionalRenderingBegin->pNext) {
      vk_debug_ignored_stype(sType);
   }

   VK_FROM_HANDLE(pvr_buffer, buffer, pConditionalRenderingBegin->buffer);
   state->cond_render_buffer_addr =
      buffer->dev_addr.addr + pConditionalRenderingBegin->offset;

   state->cond_render_invert = pConditionalRenderingBegin->flags &
                               VK_CONDITIONAL_RENDERING_INVERTED_BIT_EXT;

   struct pvr_winsys *ws = cmd_buffer->device->ws;
   uint64_t avail = 0;
   state->apple_cond = ws->features.apple_usc && ws->ops->apple_cpu_ptr
                          ? ws->ops->apple_cpu_ptr(ws, state->cond_render_buffer_addr, &avail)
                          : NULL;
   if (ws->features.apple_usc && (!state->apple_cond || avail < 4)) {
      state->apple_cond = NULL;
      pvr_g4p_not_done("a conditional rendering predicate the CPU cannot read: ignored");
   }
}

void pvr_CmdEndConditionalRenderingEXT(VkCommandBuffer commandBuffer)
{
   VK_FROM_HANDLE(pvr_cmd_buffer, cmd_buffer, commandBuffer);
   struct pvr_cmd_buffer_state *state = &cmd_buffer->state;

   state->cond_render_buffer_addr = 0;
   state->cond_render_invert = true;
   state->apple_cond = NULL;
}
