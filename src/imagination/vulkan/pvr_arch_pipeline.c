/*
 * Copyright © 2022 Imagination Technologies Ltd.
 *
 * based in part on v3dv driver which is:
 * Copyright © 2019 Raspberry Pi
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
#include "pvr_fp64.h"
#include "pvr_pipeline.h"

#include <assert.h>
#include <stdbool.h>
#include <stdint.h>
#include <string.h>
#include <errno.h>
#include <sys/wait.h>
#include <unistd.h>
#include <vulkan/vulkan.h>

#include "compiler/shader_enums.h"
#include "hwdef/rogue_hw_utils.h"
#include "nir/nir.h"
#include "nir/nir_lower_blend.h"
#include "pco/pco.h"
#include "pco/pco_data.h"

#include "pvr_bo.h"
#include "pvr_csb.h"
#include "pvr_csb_enum_helpers.h"
#include "pvr_descriptor_set.h"
#include "pvr_device.h"
#include "pvr_entrypoints.h"
#include "pvr_hw_pass.h"
#include "pvr_macros.h"
#include "pvr_nir_lower_ycbcr.h"
#include "pvr_pass.h"
#include "pvr_physical_device.h"
#include "pvr_robustness.h"

/*
 * apple-g4p (2026-12-29): a set is the stage's when its stage flags name the stage or when the shader uses it. A
 * shader reading a set its stage may not see is invalid, but the CTS does it (synchronization2 multi_queue
 * intermediate_barrier_use_all: the extra write op's pipeline gets the first write op's vertex shader with its own
 * fragment-only set): it asserted in set_resource_used, the phone crashed. Every set's bindings are filled in.
 */
static inline bool pvr_set_for_stage(const struct pvr_descriptor_set_layout *sl, mesa_shader_stage stage, bool used)
{
   return (BITFIELD_BIT(stage) & sl->stage_flags) || used;
}

/* robustBufferAccess, or robustness2's (exact ranges: the same checks, the sizes not rounded up) */
static inline bool pvr_robust_buffers(const struct pvr_device *device)
{
   return device->vk.enabled_features.robustBufferAccess || device->vk.enabled_features.robustBufferAccess2;
}
#include "pvr_sampler.h"
#include "pvr_types.h"
#include "pvr_usc.h"
#include "poly/pvr_poly.h"
#include "pvr_poly_compiler_hash.h"
#include "util/mesa-blake3.h"
#include "util/os_time.h"
#include <dlfcn.h>
#include <fcntl.h>
#include <sys/stat.h>

#include "util/log.h"
#include "util/macros.h"
#include "util/ralloc.h"
#include "util/shader_stats.h"
#include "util/u_dynarray.h"
#include "util/u_math.h"
#include "vk_alloc.h"
#include "vk_blend.h"
#include "vk_format.h"
#include "vk_graphics_state.h"
#include "vk_log.h"
#include "vk_object.h"
#include "pvr_compile_cache.h"
#include "vk_pipeline_cache.h"
#include "vk_pipeline_layout.h"
#include "vk_render_pass.h"
#include "vk_shader_module.h"
#include "vk_util.h"
#include "vulkan/runtime/vk_pipeline.h"
#include "vulkan/vulkan_core.h"
#include "common/pvr_apple_options.h"

/*****************************************************************************
   PDS functions
*****************************************************************************/

/* If allocator == NULL, the internal one will be used. */
/*
 * apple-g4p (9.69): a user pipeline with a shader the A8 encoder cannot encode fails to create: the stand-in program
 * gave wrong pixels at best and hung renders with several targets (device lost under the CTS). G4P_STUBPIPE=1 keeps
 * the stand-in.
 */
static bool pvr_apple_stub_refused(const struct pvr_device *device, pco_shader *shader)
{
   /*
    * opt-in (G4P_REFUSEPIPE=1, the Vulkan CTS runs): Zink does not expect a pipeline to fail and crashes, so GL keeps
    * the stand-in (wrong pixels, no hang since the emit word and target count are right)
    */
   if (!device->ws->features.apple_usc || !pco_shader_data(shader)->common.apple_stub || !g4p_opt(REFUSEPIPE))
      return false;
   mesa_loge("apple-g4p: pipeline not created: a shader is not encodable for the A8 yet");
   /*
    * apple-g4p (2026-12-06): G4P_REFUSEABORT=1 (full-suite shim triage): the refusal ends the process with its reason,
    * so deqp-runner records it as a crash with the log (on the shim every image comparison fails anyway)
    */
   if (g4p_opt(REFUSEABORT)) {
      fprintf(stderr, "G4P-REFUSED: %s\n", pco_apple_refusal[0] ? pco_apple_refusal : "(no reason recorded)");
      abort();
   }
   return true;
}

static VkResult pvr_pds_coeff_program_create_and_upload(
   struct pvr_device *device,
   const VkAllocationCallbacks *allocator,
   struct pvr_fragment_shader_state *fragment_state)
{
   struct pvr_pds_coeff_loading_program *program =
      &fragment_state->pds_coeff_program;
   uint32_t staging_buffer_size;
   uint32_t *staging_buffer;

   assert(program->num_fpu_iterators < PVR_MAXIMUM_ITERATIONS);

   /* Get the size of the program and then allocate that much memory. */
   pvr_pds_coefficient_loading(program, NULL, PDS_GENERATE_SIZES);

   if (!program->code_size) {
      fragment_state->pds_coeff_program_buffer = NULL;
      fragment_state->stage_state.pds_temps_count = 0;

      return VK_SUCCESS;
   }

   staging_buffer_size =
      PVR_DW_TO_BYTES(program->code_size + program->data_size);

   staging_buffer = vk_alloc2(&device->vk.alloc,
                              allocator,
                              staging_buffer_size,
                              8,
                              VK_SYSTEM_ALLOCATION_SCOPE_OBJECT);
   if (!staging_buffer)
      return vk_error(device, VK_ERROR_OUT_OF_HOST_MEMORY);

   /* Generate the program into is the staging_buffer. */
   pvr_pds_coefficient_loading(program,
                               staging_buffer,
                               PDS_GENERATE_CODEDATA_SEGMENTS);

   fragment_state->pds_coeff_program_buffer = staging_buffer;
   fragment_state->stage_state.pds_temps_count = program->temps_used;

   return VK_SUCCESS;
}

/* If allocator == NULL, the internal one will be used. */
static VkResult pvr_pds_fragment_program_create(
   struct pvr_device *device,
   const VkAllocationCallbacks *allocator,
   const pco_data *fs_data,
   struct pvr_fragment_shader_state *fragment_state)
{
   struct pvr_pds_kickusc_program *program =
      &fragment_state->pds_fragment_program;
   uint32_t staging_buffer_size;
   uint32_t *staging_buffer;

   const pvr_dev_addr_t exec_addr =
      PVR_DEV_ADDR_OFFSET(fragment_state->shader_bo->dev_addr,
                          fs_data->common.entry_offset);

   /* Note this is not strictly required to be done before calculating the
    * staging_buffer_size in this particular case. It can also be done after
    * allocating the buffer. The size from pvr_pds_kick_usc() is constant.
    */
   pvr_pds_setup_doutu(&program->usc_task_control,
                       exec_addr.addr,
                       fs_data->common.temps,
                       ROGUE_PDSINST_DOUTU_SAMPLE_RATE_INSTANCE,
                       fs_data->fs.uses.phase_change);

   pvr_pds_kick_usc(program, NULL, 0, false, PDS_GENERATE_SIZES);

   staging_buffer_size =
      PVR_DW_TO_BYTES(program->code_size + program->data_size);

   staging_buffer = vk_alloc2(&device->vk.alloc,
                              allocator,
                              staging_buffer_size,
                              8,
                              VK_SYSTEM_ALLOCATION_SCOPE_OBJECT);
   if (!staging_buffer)
      return vk_error(device, VK_ERROR_OUT_OF_HOST_MEMORY);

   pvr_pds_kick_usc(program,
                    staging_buffer,
                    0,
                    false,
                    PDS_GENERATE_CODEDATA_SEGMENTS);

   fragment_state->pds_fragment_program_buffer = staging_buffer;

   return VK_SUCCESS;
}

static inline size_t pvr_pds_get_max_vertex_program_const_map_size_in_bytes(
   const struct pvr_device_info *dev_info,
   bool robust_buffer_access)
{
   /* FIXME: Use more local variable to improve formatting. */

   /* Maximum memory allocation needed for const map entries in
    * pvr_pds_generate_vertex_primary_program().
    * When robustBufferAccess is disabled, it must be >= 410.
    * When robustBufferAccess is enabled, it must be >= 570.
    *
    * 1. Size of entry for base instance
    *        (pvr_const_map_entry_base_instance)
    *
    * 2. Max. number of vertex inputs (PVR_MAX_VERTEX_INPUT_BINDINGS) * (
    *     if (!robustBufferAccess)
    *         size of vertex attribute entry
    *             (pvr_const_map_entry_vertex_attribute_address) +
    *     else
    *         size of robust vertex attribute entry
    *             (pvr_const_map_entry_robust_vertex_attribute_address) +
    *         size of entry for max attribute index
    *             (pvr_const_map_entry_vertex_attribute_max_index) +
    *     fi
    *     size of Unified Store burst entry
    *         (pvr_const_map_entry_literal32) +
    *     size of entry for vertex stride
    *         (pvr_const_map_entry_literal32) +
    *     size of entries for DDMAD control word
    *         (num_ddmad_literals * pvr_const_map_entry_literal32))
    *
    * 3. Size of entry for DOUTW vertex/instance control word
    *     (pvr_const_map_entry_literal32)
    *
    * 4. Size of DOUTU entry (pvr_const_map_entry_doutu_address)
    */

   const size_t attribute_size =
      (!robust_buffer_access)
         ? sizeof(struct pvr_const_map_entry_vertex_attribute_address)
         : 2 * sizeof(struct pvr_const_map_entry_robust_vertex_attribute_address) +
              sizeof(struct pvr_const_map_entry_vertex_attribute_max_index);

   /* If has_pds_ddmadt the DDMAD control word is now a DDMADT control word
    * and is increased by one DWORD to contain the data for the DDMADT's
    * out-of-bounds check.
    */
   const size_t pvr_pds_const_map_vertex_entry_num_ddmad_literals =
      1U + (size_t)PVR_HAS_FEATURE(dev_info, pds_ddmadt);

   return (sizeof(struct pvr_const_map_entry_base_instance) +
           PVR_MAX_VERTEX_INPUT_BINDINGS *
              (attribute_size +
               (2 + pvr_pds_const_map_vertex_entry_num_ddmad_literals) *
                  sizeof(struct pvr_const_map_entry_literal32)) +
           sizeof(struct pvr_const_map_entry_literal32) +
           sizeof(struct pvr_const_map_entry_doutu_address));
}

static inline void
pvr_pds_free_pds_info_map_entries(struct pvr_device *const device,
                                  const VkAllocationCallbacks *const allocator,
                                  struct pvr_const_map_entry **const entries)
{
   if (entries && *entries) {
      vk_free2(&device->vk.alloc, allocator, *entries);
      *entries = NULL;
   }
}

/*
 * Range-checked vertex fetches: VkPipelineRobustnessCreateInfo::vertexInputs, else the device's robustness.
 * (pipeline_robustness.robustness2 vertex_attribute_fetch: the device has none, the pipeline asks for it; the
 * unchecked fetch read past the buffer and hung the GPU when the next page was unmapped.)
 */
static bool pvr_robust_vertex_inputs(const struct pvr_device *device, const VkGraphicsPipelineCreateInfo *ci)
{
   const VkPipelineRobustnessCreateInfoEXT *rs =
      ci ? vk_find_struct_const(ci->pNext, PIPELINE_ROBUSTNESS_CREATE_INFO_EXT) : NULL;
   if (!rs || rs->vertexInputs == VK_PIPELINE_ROBUSTNESS_BUFFER_BEHAVIOR_DEVICE_DEFAULT_EXT)
      return pvr_robust_buffers(device);
   return rs->vertexInputs != VK_PIPELINE_ROBUSTNESS_BUFFER_BEHAVIOR_DISABLED_EXT;
}

static VkResult pvr_pds_vertex_attrib_program_create_and_upload(
   struct pvr_device *const device,
   const VkAllocationCallbacks *const allocator,
   struct pvr_pds_vertex_primary_program_input *const input,
   struct pvr_pds_attrib_program *const program_out,
   bool robust)
{
   const size_t const_entries_size_in_bytes =
      pvr_pds_get_max_vertex_program_const_map_size_in_bytes(
         &device->pdevice->dev_info,
         robust);
   struct pvr_pds_upload *const program = &program_out->program;
   struct pvr_pds_info *const info = &program_out->info;
   struct pvr_const_map_entry *new_entries;
   ASSERTED uint32_t code_size_in_dwords;
   size_t staging_buffer_size;
   uint32_t *staging_buffer;
   VkResult result;

   memset(info, 0, sizeof(*info));

   info->entries = vk_alloc2(&device->vk.alloc,
                             allocator,
                             const_entries_size_in_bytes,
                             8,
                             VK_SYSTEM_ALLOCATION_SCOPE_OBJECT);
   if (!info->entries) {
      result = vk_error(device, VK_ERROR_OUT_OF_HOST_MEMORY);
      goto err_out;
   }

   info->entries_size_in_bytes = const_entries_size_in_bytes;

   pvr_pds_generate_vertex_primary_program(
      input,
      NULL,
      info,
      robust,
      &device->pdevice->dev_info);

   code_size_in_dwords = info->code_size_in_dwords;
   staging_buffer_size = PVR_DW_TO_BYTES(info->code_size_in_dwords);

   staging_buffer = vk_alloc2(&device->vk.alloc,
                              allocator,
                              staging_buffer_size,
                              8,
                              VK_SYSTEM_ALLOCATION_SCOPE_COMMAND);
   if (!staging_buffer) {
      result = vk_error(device, VK_ERROR_OUT_OF_HOST_MEMORY);
      goto err_free_entries;
   }

   /* This also fills in info->entries. */
   pvr_pds_generate_vertex_primary_program(
      input,
      staging_buffer,
      info,
      robust,
      &device->pdevice->dev_info);

   assert(info->code_size_in_dwords <= code_size_in_dwords);

   new_entries = vk_realloc2(&device->vk.alloc,
                             allocator,
                             info->entries,
                             info->entries_written_size_in_bytes,
                             8,
                             VK_SYSTEM_ALLOCATION_SCOPE_OBJECT);
   if (!new_entries) {
      result = vk_error(device, VK_ERROR_OUT_OF_HOST_MEMORY);
      goto err_free_staging_buffer;
   }

   info->entries = new_entries;
   info->entries_size_in_bytes = info->entries_written_size_in_bytes;

   /* FIXME: Figure out the define for alignment of 16. */
   result = pvr_gpu_upload_pds(device,
                               NULL,
                               0,
                               0,
                               staging_buffer,
                               info->code_size_in_dwords,
                               16,
                               16,
                               program);
   if (result != VK_SUCCESS)
      goto err_free_staging_buffer;

   vk_free2(&device->vk.alloc, allocator, staging_buffer);

   return VK_SUCCESS;

err_free_staging_buffer:
   vk_free2(&device->vk.alloc, allocator, staging_buffer);

err_free_entries:
   pvr_pds_free_pds_info_map_entries(device, allocator, &info->entries);

err_out:
   return result;
}

static inline void pvr_pds_vertex_attrib_program_destroy(
   struct pvr_device *const device,
   const struct VkAllocationCallbacks *const allocator,
   struct pvr_pds_attrib_program *const program)
{
   pvr_bo_suballoc_free(program->program.pvr_bo);
   pvr_pds_free_pds_info_map_entries(device, allocator, &program->info.entries);
}

/* This is a const pointer to an array of pvr_pds_attrib_program structs.
 * The array being pointed to is of PVR_PDS_VERTEX_ATTRIB_PROGRAM_COUNT size.
 */
typedef struct pvr_pds_attrib_program (*const pvr_pds_attrib_programs_array_ptr)
   [PVR_PDS_VERTEX_ATTRIB_PROGRAM_COUNT];

/* Generate and uploads a PDS program for DMAing vertex attribs into USC vertex
 * inputs. This will bake the code segment and create a template of the data
 * segment for the command buffer to fill in.
 */
/* If allocator == NULL, the internal one will be used.
 *
 * programs_out_ptr is a pointer to the array where the outputs will be placed.
 */
static VkResult pvr_pds_vertex_attrib_programs_create_and_upload(
   struct pvr_device *device,
   const VkAllocationCallbacks *const allocator,
   pco_data *shader_data,
   const struct pvr_pds_vertex_dma
      dma_descriptions[static const PVR_MAX_VERTEX_ATTRIB_DMAS],
   uint32_t dma_count,
   pvr_pds_attrib_programs_array_ptr programs_out_ptr,
   bool robust)
{
   struct pvr_pds_vertex_primary_program_input input = {
      .dma_list = dma_descriptions,
      .dma_count = dma_count,
   };
   /* apple-g4p (2026-12-21): DOUTU's bank-1 temporaries at 4 / 8 / 16 made no difference (glperf verts) */
   uint32_t usc_temp_count = shader_data->common.temps;
   struct pvr_pds_attrib_program *const programs_out = *programs_out_ptr;
   VkResult result;

   pco_range *sys_vals = shader_data->common.sys_vals;
   if (sys_vals[SYSTEM_VALUE_VERTEX_ID].count > 0) {
      input.flags |= PVR_PDS_VERTEX_FLAGS_VERTEX_ID_REQUIRED;
      input.vertex_id_register = sys_vals[SYSTEM_VALUE_VERTEX_ID].start;
   }

   if (sys_vals[SYSTEM_VALUE_INSTANCE_ID].count > 0) {
      input.flags |= PVR_PDS_VERTEX_FLAGS_INSTANCE_ID_REQUIRED;
      input.instance_id_register = sys_vals[SYSTEM_VALUE_INSTANCE_ID].start;
   }

   if (sys_vals[SYSTEM_VALUE_BASE_INSTANCE].count > 0) {
      input.flags |= PVR_PDS_VERTEX_FLAGS_BASE_INSTANCE_REQUIRED;
      input.base_instance_register = sys_vals[SYSTEM_VALUE_BASE_INSTANCE].start;
   }

   if (sys_vals[SYSTEM_VALUE_BASE_VERTEX].count > 0) {
      input.flags |= PVR_PDS_VERTEX_FLAGS_BASE_VERTEX_REQUIRED;
      input.base_vertex_register = sys_vals[SYSTEM_VALUE_BASE_VERTEX].start;
   }

   if (sys_vals[SYSTEM_VALUE_DRAW_ID].count > 0) {
      input.flags |= PVR_PDS_VERTEX_FLAGS_DRAW_INDEX_REQUIRED;
      input.draw_index_register = sys_vals[SYSTEM_VALUE_DRAW_ID].start;
   }

   if (sys_vals[SYSTEM_VALUE_VIEW_INDEX].count > 0) {
      input.flags |= PVR_PDS_VERTEX_FLAGS_VIEW_INDEX_REQUIRED;
      input.view_index_register = sys_vals[SYSTEM_VALUE_VIEW_INDEX].start;
   }

   pvr_pds_setup_doutu(&input.usc_task_control,
                       0,
                       usc_temp_count,
                       ROGUE_PDSINST_DOUTU_SAMPLE_RATE_INSTANCE,
                       false);

   /* Note: programs_out_ptr is a pointer to an array so this is fine. See the
    * typedef.
    */
   for (uint32_t i = 0; i < ARRAY_SIZE(*programs_out_ptr); i++) {
      uint32_t extra_flags;

      switch (i) {
      case PVR_PDS_VERTEX_ATTRIB_PROGRAM_BASIC:
         extra_flags = 0;
         break;

      case PVR_PDS_VERTEX_ATTRIB_PROGRAM_BASE_INSTANCE:
         extra_flags = PVR_PDS_VERTEX_FLAGS_BASE_INSTANCE_VARIANT;
         break;

      case PVR_PDS_VERTEX_ATTRIB_PROGRAM_DRAW_INDIRECT:
         extra_flags = PVR_PDS_VERTEX_FLAGS_DRAW_INDIRECT_VARIANT;
         break;

      default:
         UNREACHABLE("Invalid vertex attrib program type.");
      }

      input.flags |= extra_flags;

      result =
         pvr_pds_vertex_attrib_program_create_and_upload(device,
                                                         allocator,
                                                         &input,
                                                         &programs_out[i],
                                                         robust);
      if (result != VK_SUCCESS) {
         for (uint32_t j = 0; j < i; j++) {
            pvr_pds_vertex_attrib_program_destroy(device,
                                                  allocator,
                                                  &programs_out[j]);
         }

         return result;
      }

      input.flags &= ~extra_flags;
   }

   return VK_SUCCESS;
}

/* apple-g4p: the DMAs a descriptor PDS program can hold: three dwords of data each, 128 addressable */
#define PVR_APPLE_PDS_MAX_DMAS 42

static VkResult pvr_pds_descriptor_program_create_and_upload(
   struct pvr_device *const device,
   const VkAllocationCallbacks *const allocator,
   const struct vk_pipeline_layout *const layout,
   mesa_shader_stage stage,
   pco_data *data,
   struct pvr_stage_allocation_descriptor_state *const descriptor_state,
   struct pvr_suballoc_bo *shader_bo)
{
   const size_t const_entries_size_in_bytes = PVR_PDS_MAX_DESC_UPLOAD_BYTES;
   struct pvr_pds_info *const pds_info = &descriptor_state->pds_info;
   struct pvr_pds_descriptor_program_input program = { 0 };
   struct pvr_const_map_entry *new_entries;
   ASSERTED uint32_t code_size_in_dwords;
   uint32_t staging_buffer_size;
   uint32_t *staging_buffer;
   VkResult result;

   *pds_info = (struct pvr_pds_info){ 0 };

   for (unsigned desc_set = 0; desc_set < layout->set_count; ++desc_set) {
      const struct pvr_descriptor_set_layout *set_layout =
         vk_to_pvr_descriptor_set_layout(layout->set_layouts[desc_set]);
      if (!set_layout) /* a null set layout (independent sets / graphics pipeline library) */
         continue;

      const pco_descriptor_set_data *desc_set_data =
         &data->common.desc_sets[desc_set];
      const pco_range *desc_set_range = &desc_set_data->range;
      const pco_range *desc_set_dynamic_range = &desc_set_data->dynamic_range;

      /* If the descriptor set isn't for this stage or is unused, skip it. */
      if (!pvr_set_for_stage(set_layout, stage, desc_set_data->used))
         continue;

      if (!desc_set_data->used)
         continue;

      if (desc_set_data->apple_addr.count) {
         /* apple-g4p: the set's address (pvr_setup_descriptors: kept in memory, or read at a dynamic index) */
         program.buffers[program.buffer_count++] = (struct pvr_pds_buffer){
            .type = PVR_BUFFER_TYPE_APPLE_SETADDR,
            .size_in_dwords = desc_set_data->apple_addr.count,
            .destination = desc_set_data->apple_addr.start,
            .desc_set = desc_set,
         };
      }
      if (desc_set_range->count > 0 && desc_set_range->start < PCO_APPLE_DESC_VIRT_BASE) {
         program.descriptor_sets[program.descriptor_set_count++] =
            (struct pvr_pds_descriptor_set){
               .descriptor_set = desc_set,
               .size_in_dwords = desc_set_range->count,
               .destination = desc_set_range->start,
            };
      }

      if (desc_set_dynamic_range->count > 0) {
         program.buffers[program.buffer_count++] = (struct pvr_pds_buffer){
            .type = PVR_BUFFER_TYPE_DYNAMIC,
            .size_in_dwords = desc_set_dynamic_range->count,
            .destination = desc_set_dynamic_range->start,
            .desc_set = desc_set,
         };
      }
   }

   pds_info->entries = vk_alloc2(&device->vk.alloc,
                                 allocator,
                                 const_entries_size_in_bytes,
                                 8,
                                 VK_SYSTEM_ALLOCATION_SCOPE_OBJECT);
   if (!pds_info->entries) {
      result = vk_error(device, VK_ERROR_OUT_OF_HOST_MEMORY);
      goto err_free_static_consts;
   }

   for (unsigned u = 0; u < data->common.apple_smp_count; u++) {
      if (program.buffer_count >= PVR_PDS_MAX_BUFFERS) {
         pvr_g4p_not_done("PDS buffer list full: sampler state %u not loaded", u);
         break;
      }
      program.buffers[program.buffer_count++] = (struct pvr_pds_buffer){
         .type = PVR_BUFFER_TYPE_APPLE_SMP,
         .size_in_dwords = ROGUE_NUM_TEXSTATE_DWORDS,
         .destination = data->common.apple_smp[u].start,
         .desc_set = data->common.apple_smp[u].set,
         .source_offset = data->common.apple_smp[u].src_dw,
      };
   }

   for (unsigned u = 0; u < data->common.apple_img_count; u++) {
      if (!data->common.apple_img[u].dma_dw)
         continue; /* came with the one before */
      if (program.buffer_count >= PVR_PDS_MAX_BUFFERS) {
         pvr_g4p_not_done("PDS buffer list full: image state %u not loaded", u);
         break;
      }
      /* the same DMA as a sampler state's: four dwords from the bound set */
      program.buffers[program.buffer_count++] = (struct pvr_pds_buffer){
         .type = PVR_BUFFER_TYPE_APPLE_SMP,
         .size_in_dwords = data->common.apple_img[u].dma_dw,
         .destination = data->common.apple_img[u].start,
         .desc_set = data->common.apple_img[u].set,
         .source_offset = data->common.apple_img[u].src_dw,
      };
   }

   for (unsigned desc_set = 0; data->common.apple_fs_ubo && desc_set < PVR_MAX_DESCRIPTOR_SETS; ++desc_set) {
      const pco_descriptor_set_data *dsd = &data->common.desc_sets[desc_set];
      for (unsigned binding = 0; binding < dsd->binding_count; ++binding) {
         if (!dsd->bindings[binding].apple_ubo.count)
            continue;
         /* one DMA per element read (9.69: block arrays), element e's descriptor (data bits 8..15) */
         const unsigned edw = dsd->bindings[binding].apple_ubo_dw;
         for (unsigned e = 0; e < MAX2(dsd->bindings[binding].apple_ubo_elems, 1); e++) {
            if (program.buffer_count >= PVR_PDS_MAX_BUFFERS) {
               pvr_g4p_not_done("PDS buffer list full: uniform buffer %u/%u not loaded", desc_set, binding);
               break;
            }
            program.buffers[program.buffer_count++] = (struct pvr_pds_buffer){
               .type = PVR_BUFFER_TYPE_APPLE_UBO,
               .size_in_dwords = edw,
               .destination = dsd->bindings[binding].apple_ubo.start + e * edw,
               .desc_set = desc_set,
               .binding = binding,
               .source_offset = e,
            };
         }
      }
   }

   if (g4p_opt(SHDBG)) /* apple-g4p: the stage's shared-register count (what the hardware allocates) */
      mesa_loge("g4p sh: stage %d shareds %u", stage, data->common.shareds);
   if (g4p_opt(SHDBG))
      for (unsigned ds = 0; ds < PVR_MAX_DESCRIPTOR_SETS; ds++) {
         const pco_descriptor_set_data *d = &data->common.desc_sets[ds];
         if (d->range.count)
            mesa_loge("g4p sh: stage %d set %u range sh%u+%u", stage, ds, d->range.start, d->range.count);
         for (unsigned b = 0; b < d->binding_count; b++)
            if (d->bindings[b].range.count)
               mesa_loge("g4p sh:   binding %u sh%u+%u (stride %u)%s", b, d->bindings[b].range.start,
                         d->bindings[b].range.count, d->bindings[b].range.stride, d->bindings[b].used ? " used" : "");
      }
   if (g4p_opt(SHDBG)) { /* apple-g4p: the stage's shared-register DMA plan */
      for (unsigned i = 0; i < program.descriptor_set_count; i++)
         mesa_loge("g4p sh: stage %d set %u -> sh%u..%u", stage, program.descriptor_sets[i].descriptor_set,
                   program.descriptor_sets[i].destination,
                   program.descriptor_sets[i].destination + program.descriptor_sets[i].size_in_dwords - 1);
      for (unsigned i = 0; i < program.buffer_count; i++)
         mesa_loge("g4p sh: stage %d buffer type %d set %u src dw %u -> sh%u..%u", stage, program.buffers[i].type,
                   program.buffers[i].desc_set, program.buffers[i].source_offset, program.buffers[i].destination,
                   program.buffers[i].destination + program.buffers[i].size_in_dwords - 1);
   }

   if (data->common.push_consts.range.count > 0) {
      program.buffers[program.buffer_count++] = (struct pvr_pds_buffer){
         .type = PVR_BUFFER_TYPE_PUSH_CONSTS,
         .size_in_dwords = data->common.push_consts.range.count - data->common.apple_pc_skip,
         .destination = data->common.push_consts.range.start + data->common.apple_pc_skip,
         .source_offset = data->common.apple_pc_skip,
      };
   }

   if (stage == MESA_SHADER_FRAGMENT && data->fs.blend_consts.count > 0) {
      program.buffers[program.buffer_count++] = (struct pvr_pds_buffer){
         .type = PVR_BUFFER_TYPE_BLEND_CONSTS,
         .size_in_dwords = data->fs.blend_consts.count,
         .destination = data->fs.blend_consts.start,
      };
   }

   if (data->common.point_sampler.count > 0) {
      program.buffers[program.buffer_count++] = (struct pvr_pds_buffer){
         .type = PVR_BUFFER_TYPE_POINT_SAMPLER,
         .size_in_dwords = data->common.point_sampler.count,
         .destination = data->common.point_sampler.start,
      };
   }

   if (data->common.ia_sampler.count > 0) {
      program.buffers[program.buffer_count++] = (struct pvr_pds_buffer){
         .type = PVR_BUFFER_TYPE_IA_SAMPLER,
         .size_in_dwords = data->common.ia_sampler.count,
         .destination = data->common.ia_sampler.start,
      };
   }

   if (data->common.spill_info.count > 0) {
      program.buffers[program.buffer_count++] = (struct pvr_pds_buffer){
         .type = PVR_BUFFER_TYPE_SPILL_INFO,
         .size_in_dwords = data->common.spill_info.count,
         .destination = data->common.spill_info.start,
      };
   }

   if (data->common.scratch_info.count > 0) {
      program.buffers[program.buffer_count++] = (struct pvr_pds_buffer){
         .type = PVR_BUFFER_TYPE_SCRATCH_INFO,
         .size_in_dwords = data->common.scratch_info.count,
         .destination = data->common.scratch_info.start,
      };
   }

   if (stage == MESA_SHADER_FRAGMENT &&
       data->common.sys_vals[SYSTEM_VALUE_FRONT_FACE].count > 0) {
      program.buffers[program.buffer_count++] = (struct pvr_pds_buffer){
         .type = PVR_BUFFER_TYPE_FRONT_FACE_OP,
         .size_in_dwords = data->common.sys_vals[SYSTEM_VALUE_FRONT_FACE].count,
         .destination = data->common.sys_vals[SYSTEM_VALUE_FRONT_FACE].start,
      };
   }

   if (stage == MESA_SHADER_FRAGMENT && data->fs.meta.count > 0) {
      program.buffers[program.buffer_count++] = (struct pvr_pds_buffer){
         .type = PVR_BUFFER_TYPE_FS_META,
         .size_in_dwords = data->fs.meta.count,
         .destination = data->fs.meta.start,
      };
   }

   if (stage == MESA_SHADER_FRAGMENT && data->fs.tile_buffers.count > 0) {
      program.buffers[program.buffer_count++] = (struct pvr_pds_buffer){
         .type = PVR_BUFFER_TYPE_TILE_BUFFERS,
         .size_in_dwords = data->fs.tile_buffers.count,
         .destination = data->fs.tile_buffers.start,
      };
   }

   if (stage == MESA_SHADER_FRAGMENT && data->fs.sample_locations.count > 0) {
      program.buffers[program.buffer_count++] = (struct pvr_pds_buffer){
         .type = PVR_BUFFER_TYPE_SAMPLE_LOCATIONS,
         .size_in_dwords = data->fs.sample_locations.count,
         .destination = data->fs.sample_locations.start,
      };
   }

   /* Pass the 64-bit address (as 2x32-bit regs) of the global shmem buffer. */
   if (stage == MESA_SHADER_COMPUTE && data->cs.shmem.count > 0 &&
       data->cs.global_shmem) {
      program.buffers[program.buffer_count++] = (struct pvr_pds_buffer){
         .type = PVR_BUFFER_TYPE_GLOBAL_SHMEM,
         .size_in_dwords = sizeof(uint64_t) / sizeof(uint32_t),
         .destination = data->cs.shmem.start,
      };
   }

   pds_info->entries_size_in_bytes = const_entries_size_in_bytes;

   if (shader_bo && data->common.uses.preamble) {
      const pvr_dev_addr_t exec_addr =
         PVR_DEV_ADDR_OFFSET(shader_bo->dev_addr,
                             data->common.preamble_offset);

      program.secondary_program_present = true;
      pvr_pds_setup_doutu(&program.secondary_task_control,
                          exec_addr.addr,
                          data->common.preamble_temps,
                          ROGUE_PDSINST_DOUTU_SAMPLE_RATE_INSTANCE,
                          false);
   }

   pvr_pds_generate_descriptor_upload_program(&program, NULL, pds_info);

   code_size_in_dwords = pds_info->code_size_in_dwords;
   staging_buffer_size = PVR_DW_TO_BYTES(pds_info->code_size_in_dwords);

   if (!staging_buffer_size) {
      vk_free2(&device->vk.alloc, allocator, pds_info->entries);

      *descriptor_state = (struct pvr_stage_allocation_descriptor_state){ 0 };

      return VK_SUCCESS;
   }

   staging_buffer = vk_alloc2(&device->vk.alloc,
                              allocator,
                              staging_buffer_size,
                              8,
                              VK_SYSTEM_ALLOCATION_SCOPE_COMMAND);
   if (!staging_buffer) {
      result = vk_error(device, VK_ERROR_OUT_OF_HOST_MEMORY);
      goto err_free_entries;
   }

   pvr_pds_generate_descriptor_upload_program(&program,
                                              staging_buffer,
                                              pds_info);

   assert(pds_info->code_size_in_dwords <= code_size_in_dwords);
   if (g4p_opt(SHDBG) || g4p_opt(WSIDBG))
      mesa_loge("g4p sh: stage %d descriptor PDS program: %u buffers, %u sets, %u data + %u code dwords", stage,
                program.buffer_count, program.descriptor_set_count, pds_info->data_size_in_dwords,
                pds_info->code_size_in_dwords);
   /*
    * apple-g4p (2026-12-27): the program addresses 128 dwords of data (PVR_APPLE_PDS_MAX_DMAS of three each); past
    * them it took other DMAs' words and the shader read VA 0: refused instead of a hang.
    */
   if (device->ws->features.apple_usc && pds_info->data_size_in_dwords > 128) {
      mesa_loge("apple-g4p: stage %d needs %u dwords of descriptor PDS data, at most 128: pipeline not created", stage,
                pds_info->data_size_in_dwords);
      result = VK_ERROR_INITIALIZATION_FAILED;
      goto err_free_staging_buffer;
   }

   new_entries = vk_realloc2(&device->vk.alloc,
                             allocator,
                             pds_info->entries,
                             pds_info->entries_written_size_in_bytes,
                             8,
                             VK_SYSTEM_ALLOCATION_SCOPE_OBJECT);
   if (!new_entries) {
      result = vk_error(device, VK_ERROR_OUT_OF_HOST_MEMORY);
      goto err_free_staging_buffer;
   }

   pds_info->entries = new_entries;
   pds_info->entries_size_in_bytes = pds_info->entries_written_size_in_bytes;

   /* FIXME: Figure out the define for alignment of 16. */
   result = pvr_gpu_upload_pds(device,
                               NULL,
                               0,
                               0,
                               staging_buffer,
                               pds_info->code_size_in_dwords,
                               16,
                               16,
                               &descriptor_state->pds_code);
   if (result != VK_SUCCESS)
      goto err_free_staging_buffer;

   vk_free2(&device->vk.alloc, allocator, staging_buffer);

   return VK_SUCCESS;

err_free_staging_buffer:
   vk_free2(&device->vk.alloc, allocator, staging_buffer);

err_free_entries:
   pvr_pds_free_pds_info_map_entries(device, allocator, &pds_info->entries);

err_free_static_consts:
   pvr_bo_suballoc_free(descriptor_state->static_consts);

   return result;
}

static void pvr_pds_descriptor_program_destroy(
   struct pvr_device *const device,
   const struct VkAllocationCallbacks *const allocator,
   struct pvr_stage_allocation_descriptor_state *const descriptor_state)
{
   if (!descriptor_state)
      return;

   pvr_bo_suballoc_free(descriptor_state->pds_code.pvr_bo);
   pvr_pds_free_pds_info_map_entries(device,
                                     allocator,
                                     &descriptor_state->pds_info.entries);
   pvr_bo_suballoc_free(descriptor_state->static_consts);
}

/******************************************************************************
   Generic pipeline functions
 ******************************************************************************/

static void pvr_pipeline_init(struct pvr_device *device,
                              enum pvr_pipeline_type type,
                              const VkPipelineLayout layout,
                              struct pvr_pipeline *const pipeline)
{
   vk_object_base_init(&device->vk, &pipeline->base, VK_OBJECT_TYPE_PIPELINE);

   pipeline->type = type;

   assert(!pipeline->layout);
   pipeline->layout = vk_pipeline_layout_from_handle(layout);
   /* apple-g4p (2026-12-07): a pipeline library without shaders may have no layout (VK_NULL_HANDLE) */
   if (pipeline->layout)
      vk_pipeline_layout_ref(pipeline->layout);
}

static void pvr_pipeline_finish(struct pvr_device *device,
                                struct pvr_pipeline *pipeline)
{
   if (pipeline->layout)
      vk_pipeline_layout_unref(&device->vk, pipeline->layout);
   vk_object_base_finish(&pipeline->base);
}

static void pvr_early_init_shader_data(pco_data *data,
                                       nir_shader *nir,
                                       const void *pCreateInfo,
                                       struct pvr_device *const device);

static void
pvr_preprocess_shader_data(pco_data *data,
                           nir_shader *nir,
                           const void *pCreateInfo,
                           struct vk_pipeline_layout *layout,
                           const struct vk_graphics_pipeline_state *state,
                           struct usc_mrt_setup *mrt_setup);

static void pvr_postprocess_shader_data(pco_data *data,
                                        nir_shader *nir,
                                        const void *pCreateInfo,
                                        struct vk_pipeline_layout *layout,
                                        struct usc_mrt_setup *setup);

struct lower_ycbcr_state {
   uint32_t set_layout_count;
   struct vk_descriptor_set_layout *const *set_layouts;
};

static const struct vk_ycbcr_conversion_state *
lookup_ycbcr_conversion(const void *_state,
                        uint32_t set,
                        uint32_t binding,
                        uint32_t array_index)
{
   const struct lower_ycbcr_state *state = _state;
   assert(set < state->set_layout_count);
   assert(state->set_layouts[set] != NULL);
   const struct pvr_descriptor_set_layout *set_layout =
      vk_to_pvr_descriptor_set_layout(state->set_layouts[set]);
   assert(binding < set_layout->binding_count);

   const struct pvr_descriptor_set_layout_binding *bind_layout =
      &set_layout->bindings[binding];

   if (bind_layout->immutable_samplers == NULL)
      return NULL;

   array_index = MIN2(array_index, bind_layout->immutable_sampler_count - 1);

   const struct pvr_sampler *sampler =
      bind_layout->immutable_samplers[array_index];

   return sampler && sampler->vk.ycbcr_conversion
             ? &sampler->vk.ycbcr_conversion->state
             : NULL;
}

/******************************************************************************
   Compute pipeline functions
 ******************************************************************************/

static void
pvr_compute_state_save(struct pvr_compute_pipeline *compute_pipeline,
                       pco_shader *cs)
{
   const pco_data *shader_data = pco_shader_data(cs);
   memcpy(&compute_pipeline->cs_data, shader_data, sizeof(*shader_data));
}

/*
 * apple-g4p (2026-12-27): no further compile of a refused program once its allocations took this much work (spill
 * rounds times values: the same on every machine). Programs a retry got through took at most 5.5 M in all, two that no
 * retry gets through (robustness2 r32ui unroll null_descriptor 2d_array / 3d frag) 24 M and 84 M in the first compile
 * alone, and more than 20 minutes in all of them. G4P_RETRYWORK=n: millions.
 */
static bool pvr_apple_retry_ok(void)
{
   const uint64_t limit = g4p_opt(RETRYWORK) ? strtoull(g4p_opt(RETRYWORK), NULL, 10) : 16;
   return !g4p_opt(NORETRY) && pco_apple_ra_work < limit * 1000000;
}

/*
 * apple-g4p: the next compile does without one more of the emulations the last one had (enum pco_apple_extra); without
 * all of them when that one was long, as it compiles as long again each time (robustness2 null_descriptor programs:
 * 11 to 24 M of register allocation work, 20 s on the laptop, and none fits without the first alone)
 */
static void pvr_apple_drop_extra(void)
{
   static const char *const lost[] = {
      "the swizzle of RG16 integer views is ignored",
      "gathers clamp to the edge instead of the border colour",
      "cube arrays are filtered within a face",
      "samples clamp to the edge instead of the border colour",
   };
   uint8_t drop = pco_apple_extras_used & ~pco_apple_extras_off;

   if (pco_apple_ra_work < 4000000)
      drop &= -drop;
   pco_apple_extras_off |= drop;
   u_foreach_bit (i, drop)
      pvr_g4p_not_done("a shader does not fit the registers, compiled again: %s", lost[i]);
}

/* Compiles and uploads shaders and PDS programs. */
/*
 * apple-g4p: a refused shader whose allocation already spilled for this many rounds is not compiled again with fewer
 * temporaries (that spills more: opaque_type_indexing compute, 450 homes in 62 rounds, three compiles past the
 * phone's 120 s timeout). G4P_RETRYROUNDS=n: the limit (default 40).
 */
static unsigned pvr_apple_retry_rounds(void)
{
   const char *s = g4p_opt(RETRYROUNDS);
   return s ? (unsigned)atoi(s) : 40u;
}

/*
 * apple-g4p (2026-12-24): a compute shader over the register budget of Apple's workgroup barrier (four tasks of
 * instances: 32 registers each) is cut at the barriers instead, one pipeline and dispatch per part: a dispatch that
 * finished is a barrier for every group. The part to compile, plus one (0: the whole shader), and how many there are
 * (0: this shader cannot be cut).
 */
static __thread unsigned pvr_apple_cs_part;
static __thread unsigned pvr_apple_cs_parts;

static bool pvr_apple_is_group_barrier(const nir_instr *instr)
{
   if (instr->type != nir_instr_type_intrinsic)
      return false;
   const nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
   return intr->intrinsic == nir_intrinsic_barrier && nir_intrinsic_execution_scope(intr) >= SCOPE_WORKGROUP;
}

/* an instruction of another part: false: it stays (it has no effect and gives the same value in every part) */
static bool pvr_apple_cs_drop(nir_builder *b, nir_instr *instr)
{
   if (instr->type != nir_instr_type_intrinsic)
      return false;
   nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
   const nir_intrinsic_info *info = &nir_intrinsic_infos[intr->intrinsic];
   const unsigned pure = NIR_INTRINSIC_CAN_ELIMINATE | NIR_INTRINSIC_CAN_REORDER;
   if ((info->flags & pure) == pure)
      return false;
   if (intr->intrinsic == nir_intrinsic_load_deref &&
       nir_deref_mode_is_in_set(nir_src_as_deref(intr->src[0]),
                                nir_var_mem_ubo | nir_var_mem_push_const | nir_var_uniform | nir_var_system_value))
      return false;
   if (info->has_dest) {
      /* a value read from memory, an atomic's result: undefined here, pvr_apple_cs_phase looks for uses */
      b->cursor = nir_before_instr(instr);
      nir_def_rewrite_uses(&intr->def, nir_undef(b, intr->def.num_components, intr->def.bit_size));
   }
   nir_instr_remove(instr);
   return true;
}

static bool pvr_apple_has_undef(nir_function_impl *impl)
{
   nir_foreach_block (block, impl)
      nir_foreach_instr (instr, block)
         if (instr->type == nir_instr_type_undef)
            return true;
   return false;
}

/*
 * Leaves part @part (0..) of @nir and returns the number of parts; 0 (and @nir unusable) when the shader cannot be cut:
 * no barrier, one inside control flow, shared memory or variables (their contents would have to survive the
 * dispatch), or a part that uses a value another part read from memory.
 */
static unsigned pvr_apple_cs_phase(nir_shader *nir, unsigned part)
{
   nir_function_impl *impl = nir_shader_get_entrypoint(nir);
   unsigned barriers = 0;

   if (nir->info.shared_size || nir->scratch_size || !exec_list_is_empty(&impl->locals))
      return 0;
   nir_foreach_variable_in_shader (var, nir)
      if (var->data.mode & (nir_var_mem_shared | nir_var_shader_temp))
         return 0;
   NIR_PASS(_, nir, nir_opt_dce);
   if (pvr_apple_has_undef(impl))
      return 0;
   nir_foreach_block (block, impl) {
      nir_foreach_instr (instr, block) {
         if (!pvr_apple_is_group_barrier(instr))
            continue;
         if (block->cf_node.parent != &impl->cf_node)
            return 0;
         barriers++;
      }
   }
   if (!barriers)
      return 0;

   nir_builder b = nir_builder_create(impl);
   unsigned at = 0;
   /* source order: a block's successors in the list come after it */
   nir_foreach_block_safe (block, impl) {
      nir_foreach_instr_safe (instr, block) {
         if (pvr_apple_is_group_barrier(instr)) {
            nir_instr_remove(instr);
            at++;
         } else if (at != part) {
            pvr_apple_cs_drop(&b, instr);
         }
      }
   }
   nir_progress(true, impl, nir_metadata_control_flow);
   /* and the control flow left empty, whose conditions may be another part's values */
   for (bool progress = true; progress;) {
      progress = false;
      NIR_PASS(progress, nir, nir_opt_dce);
      NIR_PASS(progress, nir, nir_opt_dead_cf);
   }
   return pvr_apple_has_undef(impl) ? 0 : barriers + 1;
}

static VkResult pvr_compute_pipeline_init(struct pvr_device *device,
                                          struct vk_pipeline_cache *cache,
                                          const VkComputePipelineCreateInfo *pCreateInfo,
                                          const VkAllocationCallbacks *allocator,
                                          struct pvr_compute_pipeline *compute_pipeline);

static void pvr_compute_pipeline_destroy(struct pvr_device *const device,
                                         const VkAllocationCallbacks *const allocator,
                                         struct pvr_compute_pipeline *const compute_pipeline);

static VkResult pvr_compute_pipeline_compile(
   struct pvr_device *const device,
   struct vk_pipeline_cache *cache,
   const VkComputePipelineCreateInfo *pCreateInfo,
   const VkAllocationCallbacks *const allocator,
   struct pvr_compute_pipeline *const compute_pipeline);

/* the shader cut at its barriers: this pipeline the first part, the rest in apple_next; false: it cannot be */
static bool pvr_apple_cs_split(struct pvr_device *const device,
                               struct vk_pipeline_cache *cache,
                               const VkComputePipelineCreateInfo *pCreateInfo,
                               const VkAllocationCallbacks *const allocator,
                               struct pvr_compute_pipeline *const compute_pipeline)
{
   struct pvr_compute_pipeline *rest = NULL, **tail = &rest;
   VkResult result = VK_SUCCESS;
   unsigned parts = 2;

   /* the later parts first: @compute_pipeline is only filled in once they all exist */
   for (unsigned p = 1; p < parts && result == VK_SUCCESS; p++) {
      struct pvr_compute_pipeline *cp =
         vk_zalloc2(&device->vk.alloc, allocator, sizeof(*cp), 8, VK_SYSTEM_ALLOCATION_SCOPE_DEVICE);
      if (!cp) {
         result = VK_ERROR_OUT_OF_HOST_MEMORY;
         break;
      }
      pvr_apple_cs_part = p + 1;
      pvr_apple_cs_parts = 0;
      result = pvr_compute_pipeline_init(device, cache, pCreateInfo, allocator, cp);
      parts = pvr_apple_cs_parts;
      if (result != VK_SUCCESS) {
         vk_free2(&device->vk.alloc, allocator, cp);
         break;
      }
      *tail = cp;
      tail = &cp->apple_next;
      if (cp->cs_data.common.apple_stub)
         result = VK_ERROR_INITIALIZATION_FAILED;
   }
   if (result == VK_SUCCESS) {
      pvr_apple_cs_part = 1;
      result = pvr_compute_pipeline_compile(device, cache, pCreateInfo, allocator, compute_pipeline);
   }
   pvr_apple_cs_part = 0;
   if (result == VK_SUCCESS) {
      compute_pipeline->apple_next = rest;
      return true;
   }
   while (rest) {
      struct pvr_compute_pipeline *next = rest->apple_next;
      rest->apple_next = NULL;
      pvr_compute_pipeline_destroy(device, allocator, rest);
      rest = next;
   }
   return false;
}

/* what the coefficient program needs of the fragment shader's inputs */
struct pvr_fs_inputs {
   uint64_t inputs_read;
   uint8_t interpolation[VARYING_SLOT_VAR0 + MAX_VARYING]; /* enum glsl_interp_mode */
};

static void pvr_fs_inputs_gather(const nir_shader *fs, struct pvr_fs_inputs *inputs)
{
   memset(inputs, 0, sizeof(*inputs));
   inputs->inputs_read = fs->info.inputs_read;

   u_foreach_bit64 (varying, inputs->inputs_read & BITFIELD64_RANGE(VARYING_SLOT_VAR0, MAX_VARYING)) {
      nir_variable *var = nir_find_variable_with_location((nir_shader *)fs, nir_var_shader_in, varying);
      assert(var);
      inputs->interpolation[varying] = var->data.interpolation;
   }
}

static void pvr_pipeline_destroy_shader_data(pco_data *data, bool vs);

/*
 * apple-g4p (2026-12-27): the compiled code of a pipeline for the compile cache (pvr_compile_cache.c): a header, the
 * geometry / tessellation emulation's description and one record a program (its pco_data, what that points to, its
 * code). Uploads and PDS programs are made anew from it. The compile functions append their finished programs to the
 * capture of the pipeline being created.
 */
#define PVR_CODE_MAGIC 0x43505650u /* "PVPC" */

enum pvr_code_id {
   PVR_CODE_CS,
   PVR_CODE_VS,
   PVR_CODE_FS,
   PVR_CODE_POLY_VS,
   PVR_CODE_POLY_TCS,
   PVR_CODE_POLY_TES,
   PVR_CODE_POLY_GS,
   PVR_CODE_POLY_COUNT,
   PVR_CODE_COUNT,
};

static const char *const pvr_poly_code_kinds[PVR_CODE_COUNT] = {
   [PVR_CODE_POLY_VS] = "vs-compute",   [PVR_CODE_POLY_TCS] = "tcs",        [PVR_CODE_POLY_TES] = "tes-compute",
   [PVR_CODE_POLY_GS] = "gs-main",      [PVR_CODE_POLY_COUNT] = "gs-count",
};

struct pvr_code_header {
   uint32_t magic;
   uint32_t record_count;
   uint32_t data_size; /* sizeof(pco_data) */
   uint32_t apple_stub, has_poly, is_passthrough;
};

struct pvr_code_capture {
   struct blob records;
   uint32_t record_count;
   struct pvr_fs_inputs fs_inputs;
   bool is_passthrough;
};

static __thread struct pvr_code_capture *pvr_capture;

static enum pvr_code_id pvr_poly_code_id(const char *kind)
{
   for (unsigned i = 0; i < PVR_CODE_COUNT; i++) {
      if (pvr_poly_code_kinds[i] && !strcmp(kind, pvr_poly_code_kinds[i]))
         return i;
   }
   UNREACHABLE("Unknown emulation program.");
}

static void pvr_capture_reset(void)
{
   if (!pvr_capture)
      return;
   blob_finish(&pvr_capture->records);
   blob_init(&pvr_capture->records);
   pvr_capture->record_count = 0;
}

static void pvr_capture_code(enum pvr_code_id id, const pco_data *data, const void *bin, uint32_t bin_size)
{
   if (!pvr_capture)
      return;

   struct blob *b = &pvr_capture->records;
   const nir_xfb_info *xfb = id == PVR_CODE_VS ? data->vs.xfb_info : NULL;
   pco_data d;

   memcpy(&d, data, sizeof(d));
   d.common.apple_wg_ids = NULL;
   if (id == PVR_CODE_VS)
      d.vs.xfb_info = NULL;
   for (unsigned i = 0; i < ARRAY_SIZE(d.common.desc_sets); i++)
      d.common.desc_sets[i].bindings = NULL;

   blob_write_uint32(b, id);
   blob_write_bytes(b, &d, sizeof(d));
   for (unsigned i = 0; i < ARRAY_SIZE(d.common.desc_sets); i++) {
      const pco_descriptor_set_data *set = &data->common.desc_sets[i];
      const uint32_t count = set->bindings ? set->binding_count : 0;
      blob_write_uint32(b, count);
      blob_write_bytes(b, set->bindings, count * sizeof(*set->bindings));
   }
   const uint32_t xfb_size = xfb ? nir_xfb_info_size(xfb->output_count) : 0;
   blob_write_uint32(b, xfb_size);
   blob_write_bytes(b, xfb, xfb_size);
   blob_write_uint32(b, bin_size);
   blob_write_bytes(b, bin, bin_size);
   pvr_capture->record_count++;
}

static void pvr_capture_fs_inputs(const struct pvr_fs_inputs *inputs, bool is_passthrough)
{
   if (!pvr_capture)
      return;
   pvr_capture->fs_inputs = *inputs;
   pvr_capture->is_passthrough = is_passthrough;
}

/* one record: @data owns the copies of what it points to (pvr_pipeline_destroy_shader_data); @bin points into the blob */
static bool pvr_code_read(struct blob_reader *r, enum pvr_code_id *id, pco_data *data, const void **bin, uint32_t *bin_size)
{
   *id = blob_read_uint32(r);
   blob_copy_bytes(r, data, sizeof(*data));
   if (r->overrun || *id >= PVR_CODE_COUNT)
      return false;

   for (unsigned i = 0; i < ARRAY_SIZE(data->common.desc_sets); i++) {
      pco_descriptor_set_data *set = &data->common.desc_sets[i];
      const uint32_t count = blob_read_uint32(r);
      const size_t size = (size_t)count * sizeof(*set->bindings);
      const void *src = blob_read_bytes(r, size);
      if (!count || r->overrun)
         continue;
      set->bindings = ralloc_size(NULL, size);
      if (set->bindings)
         memcpy(set->bindings, src, size);
      else
         r->overrun = true;
   }
   const uint32_t xfb_size = blob_read_uint32(r);
   const void *xfb = blob_read_bytes(r, xfb_size);
   if (xfb_size && !r->overrun && *id == PVR_CODE_VS) {
      data->vs.xfb_info = ralloc_size(NULL, xfb_size);
      if (data->vs.xfb_info)
         memcpy(data->vs.xfb_info, xfb, xfb_size);
      else
         r->overrun = true;
   }
   *bin_size = blob_read_uint32(r);
   *bin = blob_read_bytes(r, *bin_size);
   if (!r->overrun)
      return true;

   pvr_pipeline_destroy_shader_data(data, *id == PVR_CODE_VS);
   return false;
}

/* --- the key: everything a compilation reads --- */

#define PVR_HASH(ctx, x) _mesa_blake3_update(ctx, &(x), sizeof(x))

static void pvr_hash_robustness(struct mesa_blake3 *ctx, const void *pNext)
{
   const VkPipelineRobustnessCreateInfoEXT *rs = vk_find_struct_const(pNext, PIPELINE_ROBUSTNESS_CREATE_INFO_EXT);
   const uint32_t v[5] = { !!rs,
                           rs ? rs->storageBuffers : 0,
                           rs ? rs->uniformBuffers : 0,
                           rs ? rs->vertexInputs : 0,
                           rs ? rs->images : 0 };
   PVR_HASH(ctx, v);
}

static void pvr_hash_stage(struct mesa_blake3 *ctx,
                           VkPipelineCreateFlags2KHR flags,
                           const VkPipelineShaderStageCreateInfo *stage)
{
   blake3_hash h;
   vk_pipeline_hash_shader_stage(flags, stage, NULL, h);
   PVR_HASH(ctx, h);
   pvr_hash_robustness(ctx, stage->pNext);
}

/* false: not known to be complete (immutable samplers: a YCbCr conversion is compiled in) */
static bool pvr_hash_layout(struct mesa_blake3 *ctx, const struct vk_pipeline_layout *layout)
{
   if (!layout)
      return false;

   PVR_HASH(ctx, layout->create_flags);
   PVR_HASH(ctx, layout->set_count);
   PVR_HASH(ctx, layout->push_descriptor_idx);
   PVR_HASH(ctx, layout->push_range_count);
   _mesa_blake3_update(ctx, layout->push_ranges, layout->push_range_count * sizeof(layout->push_ranges[0]));

   for (unsigned i = 0; i < layout->set_count; i++) {
      PVR_HASH(ctx, layout->dynamic_descriptor_offset[i]);
      const uint32_t present = !!layout->set_layouts[i];
      PVR_HASH(ctx, present);
      if (!present)
         continue;

      const struct pvr_descriptor_set_layout *set = vk_to_pvr_descriptor_set_layout(layout->set_layouts[i]);
      if (set->immutable_sampler_count)
         return false;
      const uint32_t v[6] = { set->flags,         set->descriptor_count, set->dynamic_buffer_count,
                              set->binding_count, set->stage_flags,      set->size };
      PVR_HASH(ctx, v);
      for (unsigned b = 0; b < set->binding_count; b++) {
         const struct pvr_descriptor_set_layout_binding *bind = &set->bindings[b];
         const uint32_t w[8] = { bind->type,   bind->flags,              bind->stage_flags, bind->descriptor_count,
                                 bind->offset, bind->dynamic_buffer_idx, bind->stride,      bind->planes };
         PVR_HASH(ctx, w);
      }
   }
   return true;
}

static void pvr_hash_begin(struct mesa_blake3 *ctx, struct pvr_device *device, enum pvr_pipeline_type type,
                           VkPipelineCreateFlags2KHR flags)
{
   const uint32_t v[3] = { PVR_CODE_MAGIC, sizeof(pco_data), type };

   /* these ask for a behaviour of this call, not for other code */
   flags &= ~(VK_PIPELINE_CREATE_2_FAIL_ON_PIPELINE_COMPILE_REQUIRED_BIT_KHR |
              VK_PIPELINE_CREATE_2_EARLY_RETURN_ON_FAILURE_BIT_KHR);
   _mesa_blake3_init(ctx);
   PVR_HASH(ctx, v);
   PVR_HASH(ctx, device->compile_cache.device_hash);
   PVR_HASH(ctx, flags);
}

/* statistics and NIR come from the compiler; a code dump wants every shader compiled */
static bool pvr_pipeline_cacheable(VkPipelineCreateFlags2KHR flags)
{
   return !(flags & (VK_PIPELINE_CREATE_2_CAPTURE_STATISTICS_BIT_KHR |
                     VK_PIPELINE_CREATE_2_CAPTURE_INTERNAL_REPRESENTATIONS_BIT_KHR |
                     VK_PIPELINE_CREATE_2_LIBRARY_BIT_KHR)) &&
          !g4p_opt(NOPIPECACHE) && !g4p_opt(CODEDUMP);
}

static bool pvr_compute_pipeline_key(struct pvr_device *device, const VkComputePipelineCreateInfo *ci,
                                     VkPipelineCreateFlags2KHR flags, blake3_hash key)
{
   struct mesa_blake3 ctx;

   if (!pvr_pipeline_cacheable(flags))
      return false;
   pvr_hash_begin(&ctx, device, PVR_PIPELINE_TYPE_COMPUTE, flags);
   pvr_hash_robustness(&ctx, ci->pNext);
   pvr_hash_stage(&ctx, flags, &ci->stage);
   if (!pvr_hash_layout(&ctx, vk_pipeline_layout_from_handle(ci->layout)))
      return false;
   _mesa_blake3_final(&ctx, key);
   return true;
}

/* what pvr_init_fs_outputs(), pvr_init_fs_input_attachments() and their pvr_setup_ halves read of a render pass */
static void pvr_hash_render_pass(struct mesa_blake3 *ctx, const struct pvr_render_pass *pass, uint32_t subpass_index)
{
   const struct pvr_render_subpass *subpass = &pass->subpasses[subpass_index];
   const struct pvr_renderpass_hw_map *map = &pass->hw_setup->subpass_map[subpass_index];
   const struct pvr_renderpass_hwsetup_subpass *hw = &pass->hw_setup->renders[map->render].subpasses[map->subpass];
   const struct usc_mrt_setup *setup = &hw->setup;
   const uint32_t v[] = { pass->multiview_enabled,
                          subpass->view_mask,
                          subpass->sample_count,
                          subpass->color_count,
                          subpass->input_count,
                          subpass->depth_stencil_attachment,
                          hw->z_replicate,
                          hw->output_register_mask,
                          hw->has_stencil_self_dep,
                          setup->num_render_targets,
                          setup->num_output_regs,
                          setup->num_tile_buffers };

   PVR_HASH(ctx, v);
   for (uint32_t i = 0; i < pass->attachment_count; i++) {
      const struct pvr_render_pass_attachment *a = &pass->attachments[i];
      const uint32_t w[] = { a->vk_format, a->sample_count, a->aspects };
      PVR_HASH(ctx, w);
   }
   for (uint32_t i = 0; i < subpass->color_count; i++)
      PVR_HASH(ctx, subpass->color_attachments[i]);
   for (uint32_t i = 0; i < subpass->input_count; i++) {
      const uint32_t w[] = { subpass->input_attachments[i].attachment_idx, subpass->input_attachments[i].aspect_mask,
                             hw->input_access[i].type, hw->input_access[i].on_chip_rt };
      PVR_HASH(ctx, w);
   }
   for (uint32_t i = 0; i < setup->num_render_targets; i++) {
      const struct usc_mrt_resource *r = &setup->mrt_resources[i];
      const bool reg = r->type == USC_MRT_RESOURCE_TYPE_OUTPUT_REG;
      const uint32_t w[] = { r->type,
                             r->intermediate_size,
                             r->apple_packed,
                             reg ? r->reg.output_reg : r->mem.tile_buffer,
                             reg ? r->reg.offset : r->mem.offset_dw,
                             r->mrt_desc.intermediate_size,
                             r->mrt_desc.valid_mask[0],
                             r->mrt_desc.valid_mask[1],
                             r->mrt_desc.valid_mask[2],
                             r->mrt_desc.valid_mask[3] };
      PVR_HASH(ctx, w);
   }
}

static bool pvr_graphics_pipeline_key(struct pvr_device *device, const VkGraphicsPipelineCreateInfo *ci,
                                      const struct vk_graphics_pipeline_state *state, VkPipelineCreateFlags2KHR flags,
                                      blake3_hash key)
{
   struct mesa_blake3 ctx;

   if (!pvr_pipeline_cacheable(flags) ||
       vk_find_struct_const(ci->pNext, PIPELINE_LIBRARY_CREATE_INFO_KHR))
      return false;

   pvr_hash_begin(&ctx, device, PVR_PIPELINE_TYPE_GRAPHICS, flags);
   pvr_hash_robustness(&ctx, ci->pNext);
   PVR_HASH(&ctx, ci->stageCount);
   for (uint32_t i = 0; i < ci->stageCount; i++)
      pvr_hash_stage(&ctx, flags, &ci->pStages[i]);
   if (!pvr_hash_layout(&ctx, vk_pipeline_layout_from_handle(ci->layout)))
      return false;

   const uint32_t has_pass = !!ci->renderPass;
   PVR_HASH(&ctx, has_pass);
   if (has_pass)
      pvr_hash_render_pass(&ctx, pvr_render_pass_from_handle(ci->renderPass), ci->subpass);

   PVR_HASH(&ctx, state->dynamic);
   PVR_HASH(&ctx, state->shader_stages);
   PVR_HASH(&ctx, state->feedback_loop_not_input_only);
   PVR_HASH(&ctx, state->rasterization_order_access);
#define HASH_STATE(x)                                                                                                \
   do {                                                                                                              \
      const uint8_t present = !!state->x;                                                                            \
      PVR_HASH(&ctx, present);                                                                                       \
      if (present)                                                                                                   \
         PVR_HASH(&ctx, *state->x);                                                                                  \
   } while (0)
   HASH_STATE(vi);
   HASH_STATE(ia);
   HASH_STATE(ts);
   HASH_STATE(vp);
   HASH_STATE(dr);
   HASH_STATE(rs);
   HASH_STATE(fsr);
   HASH_STATE(ds);
   HASH_STATE(cb);
   HASH_STATE(ial);
   HASH_STATE(cal);
   HASH_STATE(mv);
   HASH_STATE(rp);
#undef HASH_STATE
   if (state->ms) {
      struct vk_multisample_state ms;
      memcpy(&ms, state->ms, sizeof(ms));
      ms.sample_locations = NULL;
      PVR_HASH(&ctx, ms);
      if (state->ms->sample_locations)
         PVR_HASH(&ctx, *state->ms->sample_locations);
   }
   _mesa_blake3_final(&ctx, key);
   return true;
}

/* the captured pipeline as one cache entry */
static void pvr_capture_store(struct pvr_device *device, struct vk_pipeline_cache *cache, const blake3_hash key,
                              const struct pvr_graphics_pipeline *gfx_pipeline, const void *old, size_t old_size)
{
   /*
    * apple-g4p (2027-01-01): a pipeline created while this one compiled (its own capture ended: pvr_capture NULL)
    * leaves this one's records incomplete: not kept (memory_model *physbuffer* compute pipelines segfaulted here
    * under G4P_BDA=1)
    */
   if (!pvr_capture)
      return;
   struct pvr_code_header h = {
      .magic = PVR_CODE_MAGIC,
      .record_count = pvr_capture->record_count,
      .data_size = sizeof(pco_data),
      .apple_stub = gfx_pipeline && gfx_pipeline->apple_stub,
      .has_poly = gfx_pipeline && gfx_pipeline->apple_poly,
      .is_passthrough = pvr_capture->is_passthrough,
   };
   struct blob b;

   blob_init(&b);
   blob_write_bytes(&b, &h, sizeof(h));
   blob_write_bytes(&b, &pvr_capture->fs_inputs, sizeof(pvr_capture->fs_inputs));
   if (h.has_poly) {
      struct pvr_apple_poly_pipeline p;
      memcpy(&p, gfx_pipeline->apple_poly, sizeof(p));
      p.vs = p.tcs = p.tes = p.gs = p.gs_count = NULL;
      blob_write_bytes(&b, &p, sizeof(p));
   }
   blob_write_bytes(&b, pvr_capture->records.data, pvr_capture->records.size);

   if (!b.out_of_memory && !pvr_capture->records.out_of_memory && pvr_capture->record_count) {
      if (!old)
         pvr_compile_cache_add(device, cache, key, b.data, b.size);
      else if (old_size != b.size || memcmp(old, b.data, b.size))
         mesa_loge("pvr: compile cache: the entry differs from the pipeline compiled again (%zu / %zu bytes)", old_size,
                   b.size);
   }
   blob_finish(&b);
}

/* the compute program's code and its descriptor PDS program, from compute_pipeline->cs_data */
static VkResult pvr_compute_pipeline_upload(
   struct pvr_device *const device,
   const VkAllocationCallbacks *const allocator,
   struct vk_pipeline_layout *layout,
   const void *bin,
   uint32_t bin_size,
   struct pvr_compute_pipeline *const compute_pipeline)
{
   VkResult result;

   result = pvr_gpu_upload_usc(device,
                               bin,
                               bin_size,
                               pvr_get_slc_cache_line_size(&device->pdevice->dev_info),
                               &compute_pipeline->shader_state.shader_bo);
   if (result != VK_SUCCESS)
      return result;

   /* Don't pass the shader bo for compute, as the preamble shader will be
    * processed as a coefficient update program rather than a descriptor
    * secondary program.
    */
   result = pvr_pds_descriptor_program_create_and_upload(
      device,
      allocator,
      layout,
      MESA_SHADER_COMPUTE,
      &compute_pipeline->cs_data,
      &compute_pipeline->descriptor_state,
      NULL);
   if (result != VK_SUCCESS)
      pvr_bo_suballoc_free(compute_pipeline->shader_state.shader_bo);

   return result;
}

static VkResult pvr_compute_pipeline_compile(
   struct pvr_device *const device,
   struct vk_pipeline_cache *cache,
   const VkComputePipelineCreateInfo *pCreateInfo,
   const VkAllocationCallbacks *const allocator,
   struct pvr_compute_pipeline *const compute_pipeline)
{
   struct vk_pipeline_layout *layout = compute_pipeline->base.layout;
   pco_ctx *pco_ctx = device->pdevice->pco_ctx;
   void *shader_mem_ctx = ralloc_context(NULL);
   pco_data shader_data = { 0 };
   nir_shader *nir;
   pco_shader *cs;

   VkResult result;

   pco_apple_border_emitted = 0;
   pco_apple_extras_used = 0;
   result =
      vk_pipeline_shader_stage_to_nir(&device->vk,
                                      compute_pipeline->base.pipeline_flags,
                                      &pCreateInfo->stage,
                                      pco_spirv_options(),
                                      pco_nir_options(),
                                      shader_mem_ctx,
                                      &nir);
   if (result != VK_SUCCESS)
      goto err_free_build_context;
   pvr_lower_fp64(nir); /* apple-g4p (2026-12-06): shaderFloat64 in software */

   pvr_early_init_shader_data(&shader_data, nir, pCreateInfo, device);
   shader_data.cs.apple_dispatch_base = device->ws->features.apple_usc &&
                                        (compute_pipeline->base.pipeline_flags & VK_PIPELINE_CREATE_2_DISPATCH_BASE_BIT);
   pco_preprocess_nir(pco_ctx, nir, &shader_data);
   if (pvr_apple_cs_part) {
      pvr_apple_cs_parts = pvr_apple_cs_phase(nir, pvr_apple_cs_part - 1);
      if (!pvr_apple_cs_parts) {
         result = VK_ERROR_INITIALIZATION_FAILED;
         goto err_free_build_context;
      }
   }
   pvr_preprocess_shader_data(&shader_data,
                              nir,
                              pCreateInfo,
                              layout,
                              NULL,
                              NULL);

   const struct lower_ycbcr_state ycbcr_state = {
      .set_layout_count = layout->set_count,
      .set_layouts = layout->set_layouts,
   };
   NIR_PASS(_,
            nir,
            nir_pvr_lower_ycbcr_tex,
            lookup_ycbcr_conversion,
            &ycbcr_state);
   pco_lower_nir(pco_ctx, nir, &shader_data);
   pco_postprocess_nir(pco_ctx, nir, &shader_data);
   pvr_postprocess_shader_data(&shader_data, nir, pCreateInfo, layout, NULL);

   cs = pco_trans_nir(pco_ctx, nir, &shader_data, shader_mem_ctx);
   if (!cs) {
      result = VK_ERROR_INITIALIZATION_FAILED;
      goto err_free_build_context;
   }

   pco_apple_wg3d_retry = !pco_apple_no_wg3d;
   pco_process_ir(pco_ctx, cs);
   pco_apple_wg3d_retry = false;
   pco_encode_ir(pco_ctx, cs);
   /*
    * apple-g4p (2026-12-21): a program bank 1 refused (samples, threadgroup memory, atomics, barriers) was allocated
    * for bank 1's budget (52), which bank 3 (24) refuses (its frame mask past r31 too, a form refusal) and the cuts
    * below never reach: compiled again for bank 3, the retries below with it (Vulkan robustness2
    * *null_descriptor.sampled_image*samples_4*comp; GLES3.1 bitfield* geometry: the stand-in hung the compute job)
    */
   /* 2026-12-22: a spill frame with the 3-D group ID (pco_apple.c): compiled again with the linear grid */
   if (device->ws->features.apple_usc && pco_shader_data(cs)->common.apple_stub &&
       pco_shader_data(cs)->common.apple_wg3d_refused && !pco_apple_no_wg3d) {
      ralloc_free(shader_mem_ctx);
      pco_apple_no_wg3d = true;
      result = pvr_compute_pipeline_compile(device, cache, pCreateInfo, allocator, compute_pipeline);
      pco_apple_no_wg3d = false;
      return result;
   }
   if (device->ws->features.apple_usc && pco_shader_data(cs)->common.apple_stub &&
       pco_shader_data(cs)->common.apple_b1_refused && !pco_apple_no_b1) {
      ralloc_free(shader_mem_ctx);
      pco_apple_no_b1 = true;
      result = pvr_compute_pipeline_compile(device, cache, pCreateInfo, allocator, compute_pipeline);
      pco_apple_no_b1 = false;
      return result;
   }
   /* apple-g4p: compiled again with fewer temporaries when the A8 encoder refused it (as for graphics stages) */
   for (unsigned cut = 4; device->ws->features.apple_usc && pco_shader_data(cs)->common.apple_stub &&
                          pco_shader_data(cs)->common.apple_spill_rounds <= pvr_apple_retry_rounds() && cut <= 8 &&
                          !g4p_opt(NORETRY);
        cut += 4) {
      pco_apple_temp_cut = cut;
      ralloc_free(cs);
      cs = pco_trans_nir(pco_ctx, nir, &shader_data, shader_mem_ctx);
      if (cs) {
         pco_process_ir(pco_ctx, cs);
         pco_encode_ir(pco_ctx, cs);
      }
      pco_apple_temp_cut = 0;
      if (!cs) {
         result = VK_ERROR_INITIALIZATION_FAILED;
         goto err_free_build_context;
      }
      mesa_loge("g4p: compute compiled again with %u fewer temporaries: %s", cut,
                pco_shader_data(cs)->common.apple_stub ? "still refused" : "encoded");
   }
   /*
    * apple-g4p (2026-12-18): over the register budget of Apple's workgroup barrier (pco_apple.c): compiled again
    * without it, as before the barrier was the default (the shared-memory clear without a barrier; a shader's own
    * barrier refused)
    */
   if (device->ws->features.apple_usc && pco_shader_data(cs)->common.apple_stub &&
       pco_shader_data(cs)->common.apple_tgbar_budget_refusal && !pvr_apple_tgbar_fallback) {
      ralloc_free(shader_mem_ctx);
      if (!pvr_apple_cs_part &&
          pvr_apple_cs_split(device, cache, pCreateInfo, allocator, compute_pipeline))
         return VK_SUCCESS;
      pvr_apple_tgbar_fallback = true;
      result = pvr_compute_pipeline_compile(device, cache, pCreateInfo, allocator, compute_pipeline);
      pvr_apple_tgbar_fallback = false;
      mesa_loge("g4p: compute compiled again without the workgroup barrier (register budget): %s",
                result == VK_SUCCESS ? "created" : "still refused");
      return result;
   }
   /* apple-g4p: still refused: compiled again without the first of its emulations that is left (enum pco_apple_extra) */
   if (device->ws->features.apple_usc && pco_shader_data(cs)->common.apple_stub &&
       (pco_apple_extras_used & ~pco_apple_extras_off)) {
      const uint8_t off = pco_apple_extras_off;

      ralloc_free(shader_mem_ctx);
      pvr_apple_drop_extra();
      result = pvr_compute_pipeline_compile(device, cache, pCreateInfo, allocator, compute_pipeline);
      pco_apple_extras_off = off;
      return result;
   }
   if (pvr_apple_stub_refused(device, cs)) {
      result = VK_ERROR_INITIALIZATION_FAILED;
      goto err_free_build_context;
   }

   pvr_compute_state_save(compute_pipeline, cs);

   if (pCreateInfo->flags & VK_PIPELINE_CREATE_CAPTURE_STATISTICS_BIT_KHR ||
       compute_pipeline->base.pipeline_flags &
          VK_PIPELINE_CREATE_2_CAPTURE_STATISTICS_BIT_KHR) {
      struct pvr_stats stats = pco_get_pvr_stats(cs);
      compute_pipeline->cs_stats =
         vk_zalloc2(&device->vk.alloc,
                    allocator,
                    sizeof(stats),
                    8,
                    VK_SYSTEM_ALLOCATION_SCOPE_OBJECT);

      if (!compute_pipeline->cs_stats)
         return vk_error(device, VK_ERROR_OUT_OF_HOST_MEMORY);

      memcpy(compute_pipeline->cs_stats, &stats, sizeof(stats));
   }

   if (pCreateInfo->flags &
          VK_PIPELINE_CREATE_CAPTURE_INTERNAL_REPRESENTATIONS_BIT_KHR ||
       compute_pipeline->base.pipeline_flags &
          VK_PIPELINE_CREATE_2_CAPTURE_INTERNAL_REPRESENTATIONS_BIT_KHR) {
      compute_pipeline->cs_nir_str = nir_shader_as_str(nir, NULL);
   }

   if (!pvr_apple_cs_part)
      pvr_capture_code(PVR_CODE_CS, pco_shader_data(cs), pco_shader_binary_data(cs), pco_shader_binary_size(cs));

   result = pvr_compute_pipeline_upload(device,
                                        allocator,
                                        layout,
                                        pco_shader_binary_data(cs),
                                        pco_shader_binary_size(cs),
                                        compute_pipeline);

err_free_build_context:
   ralloc_free(shader_mem_ctx);
   return result;
}

/* VK_INCOMPLETE: the entry can't be read */
static VkResult pvr_compute_pipeline_from_cache(struct pvr_device *device,
                                                const VkAllocationCallbacks *allocator,
                                                struct pvr_compute_pipeline *compute_pipeline,
                                                const void *cached,
                                                size_t size)
{
   struct pvr_code_header h;
   struct blob_reader r;
   enum pvr_code_id id;
   const void *bin;
   uint32_t bin_size;

   blob_reader_init(&r, cached, size);
   blob_copy_bytes(&r, &h, sizeof(h));
   blob_skip_bytes(&r, sizeof(struct pvr_fs_inputs));
   if (r.overrun || h.magic != PVR_CODE_MAGIC || h.data_size != sizeof(pco_data) || h.record_count != 1 ||
       !pvr_code_read(&r, &id, &compute_pipeline->cs_data, &bin, &bin_size))
      return VK_INCOMPLETE;
   assert(id == PVR_CODE_CS);

   const VkResult result = pvr_compute_pipeline_upload(device, allocator, compute_pipeline->base.layout, bin, bin_size,
                                                       compute_pipeline);
   if (result != VK_SUCCESS)
      pvr_pipeline_destroy_shader_data(&compute_pipeline->cs_data, false);
   return result;
}

static VkResult
pvr_compute_pipeline_init(struct pvr_device *device,
                          struct vk_pipeline_cache *cache,
                          const VkComputePipelineCreateInfo *pCreateInfo,
                          const VkAllocationCallbacks *allocator,
                          struct pvr_compute_pipeline *compute_pipeline)
{
   VkResult result;

   /* apple-g4p (2026-12-07): this pipeline's first refusal, not one left over from an earlier shader of the thread */
   pco_apple_refusal[0] = 0;

   compute_pipeline->base.pipeline_flags =
      vk_compute_pipeline_create_flags(pCreateInfo);

   pvr_pipeline_init(device,
                     PVR_PIPELINE_TYPE_COMPUTE,
                     pCreateInfo->layout,
                     &compute_pipeline->base);

   blake3_hash key;
   size_t size = 0;
   void *cached = NULL;
   const bool cacheable = pvr_compute_pipeline_key(device, pCreateInfo, compute_pipeline->base.pipeline_flags, key);

   if (cacheable)
      cached = pvr_compile_cache_lookup(device, cache, key, &size);
   if (cached && !g4p_opt(PIPECACHEVERIFY)) {
      result = pvr_compute_pipeline_from_cache(device, allocator, compute_pipeline, cached, size);
      if (result != VK_INCOMPLETE)
         goto out;
      free(cached); /* not readable: compiled as if it were not there */
      cached = NULL;
   }
   if (compute_pipeline->base.pipeline_flags & VK_PIPELINE_CREATE_2_FAIL_ON_PIPELINE_COMPILE_REQUIRED_BIT_KHR) {
      result = VK_PIPELINE_COMPILE_REQUIRED;
      goto out;
   }

   struct pvr_code_capture capture = { 0 };
   blob_init(&capture.records);
   if (cacheable)
      pvr_capture = &capture;
   result = pvr_compute_pipeline_compile(device,
                                         cache,
                                         pCreateInfo,
                                         allocator,
                                         compute_pipeline);
   /* one cut at its barriers has a pipeline a part: not kept */
   if (cacheable && result == VK_SUCCESS && !compute_pipeline->apple_next)
      pvr_capture_store(device, cache, key, NULL, cached, size);
   pvr_capture = NULL;
   blob_finish(&capture.records);

out:
   free(cached);
   if (result != VK_SUCCESS)
      pvr_pipeline_finish(device, &compute_pipeline->base);

   return result;
}

static VkResult
pvr_compute_pipeline_create(struct pvr_device *device,
                            struct vk_pipeline_cache *cache,
                            const VkComputePipelineCreateInfo *pCreateInfo,
                            const VkAllocationCallbacks *allocator,
                            VkPipeline *const pipeline_out)
{
   struct pvr_compute_pipeline *compute_pipeline;
   VkResult result;

   compute_pipeline = vk_zalloc2(&device->vk.alloc,
                                 allocator,
                                 sizeof(*compute_pipeline),
                                 8,
                                 VK_SYSTEM_ALLOCATION_SCOPE_DEVICE);
   if (!compute_pipeline)
      return vk_error(device, VK_ERROR_OUT_OF_HOST_MEMORY);

   /* Compiles and uploads shaders and PDS programs. */
   result = pvr_compute_pipeline_init(device,
                                      cache,
                                      pCreateInfo,
                                      allocator,
                                      compute_pipeline);
   if (result != VK_SUCCESS) {
      vk_free2(&device->vk.alloc, allocator, compute_pipeline);
      return result;
   }

   *pipeline_out = pvr_pipeline_to_handle(&compute_pipeline->base);

   return VK_SUCCESS;
}

static void pvr_pipeline_destroy_shader_data(pco_data *data, bool vs);

static void pvr_compute_pipeline_destroy(
   struct pvr_device *const device,
   const VkAllocationCallbacks *const allocator,
   struct pvr_compute_pipeline *const compute_pipeline)
{
   if (compute_pipeline->apple_next)
      pvr_compute_pipeline_destroy(device, allocator, compute_pipeline->apple_next);

   pvr_pds_descriptor_program_destroy(device,
                                      allocator,
                                      &compute_pipeline->descriptor_state);
   pvr_bo_suballoc_free(compute_pipeline->shader_state.shader_bo);

   pvr_pipeline_destroy_shader_data(&compute_pipeline->cs_data, false);

   pvr_pipeline_finish(device, &compute_pipeline->base);

   vk_free2(&device->vk.alloc, allocator, compute_pipeline->cs_stats);
   ralloc_free((void *)compute_pipeline->cs_nir_str);

   vk_free2(&device->vk.alloc, allocator, compute_pipeline);
}

VkResult PVR_PER_ARCH(CreateComputePipelines)(
   VkDevice _device,
   VkPipelineCache pipelineCache,
   uint32_t createInfoCount,
   const VkComputePipelineCreateInfo *pCreateInfos,
   const VkAllocationCallbacks *pAllocator,
   VkPipeline *pPipelines)
{
   VK_FROM_HANDLE(vk_pipeline_cache, cache, pipelineCache);
   VK_FROM_HANDLE(pvr_device, device, _device);
   VkResult result = VK_SUCCESS;

   for (uint32_t i = 0; i < createInfoCount; i++) {
      const VkResult local_result =
         pvr_compute_pipeline_create(device,
                                     cache,
                                     &pCreateInfos[i],
                                     pAllocator,
                                     &pPipelines[i]);
      if (local_result != VK_SUCCESS) {
         /* VK_PIPELINE_COMPILE_REQUIRED is no error: one is kept */
         if (result >= VK_SUCCESS)
            result = local_result;
         pPipelines[i] = VK_NULL_HANDLE;
         if (vk_compute_pipeline_create_flags(&pCreateInfos[i]) &
             VK_PIPELINE_CREATE_2_EARLY_RETURN_ON_FAILURE_BIT_KHR) {
            for (uint32_t j = i + 1; j < createInfoCount; j++)
               pPipelines[j] = VK_NULL_HANDLE;
            break;
         }
      }
   }

   return result;
}

/******************************************************************************
   Graphics pipeline functions
 ******************************************************************************/
static void pvr_pipeline_xfb_shader_state_fini(
   struct pvr_device *const device,
   struct pvr_graphics_pipeline *const gfx_pipeline,
   const VkAllocationCallbacks *const allocator)
{
   struct pvr_xfb_shader_state *const local_xfb_state =
      &gfx_pipeline->shader_state.xfb_shader_state;

   pvr_bo_suballoc_free(local_xfb_state->indirect_byte_count);
   local_xfb_state->indirect_byte_count = NULL;

   pvr_bo_suballoc_free(local_xfb_state->counter_buffer_offsets);
   local_xfb_state->counter_buffer_offsets = NULL;

   vk_free2(&device->vk.alloc, allocator, local_xfb_state->varyings);
   local_xfb_state->varyings = NULL;
}

static void pvr_pipeline_destroy_shader_data(pco_data *data, bool vs)
{
   for (unsigned u = 0; u < ARRAY_SIZE(data->common.desc_sets); ++u) {
      ralloc_free(data->common.desc_sets[u].bindings);
   }

   if (vs)
      ralloc_free(data->vs.xfb_info);
}

static void pvr_poly_pipeline_destroy(struct pvr_device *device,
                                      const VkAllocationCallbacks *allocator,
                                      struct pvr_graphics_pipeline *gfx_pipeline);

static void
pvr_graphics_pipeline_destroy(struct pvr_device *const device,
                              const VkAllocationCallbacks *const allocator,
                              struct pvr_graphics_pipeline *const gfx_pipeline)
{
   const uint32_t num_vertex_attrib_programs =
      ARRAY_SIZE(gfx_pipeline->shader_state.vertex.pds_attrib_programs);
   struct pvr_fragment_shader_state *fragment_state =
      &gfx_pipeline->shader_state.fragment;

   pvr_pds_descriptor_program_destroy(
      device,
      allocator,
      &gfx_pipeline->shader_state.fragment.descriptor_state);

   pvr_pds_descriptor_program_destroy(
      device,
      allocator,
      &gfx_pipeline->shader_state.vertex.descriptor_state);

   for (uint32_t i = 0; i < num_vertex_attrib_programs; i++) {
      struct pvr_pds_attrib_program *const attrib_program =
         &gfx_pipeline->shader_state.vertex.pds_attrib_programs[i];

      pvr_pds_vertex_attrib_program_destroy(device, allocator, attrib_program);
   }

   vk_free2(&device->vk.alloc,
            allocator,
            fragment_state->pds_fragment_program_buffer);
   vk_free2(&device->vk.alloc,
            allocator,
            fragment_state->pds_coeff_program_buffer);

   pvr_bo_suballoc_free(gfx_pipeline->shader_state.fragment.shader_bo);
   pvr_bo_suballoc_free(gfx_pipeline->shader_state.vertex.shader_bo);
   pvr_pipeline_xfb_shader_state_fini(device, gfx_pipeline, allocator);
   pvr_poly_pipeline_destroy(device, allocator, gfx_pipeline);

   pvr_pipeline_finish(device, &gfx_pipeline->base);

   pvr_pipeline_destroy_shader_data(&gfx_pipeline->vs_data, true);
   pvr_pipeline_destroy_shader_data(&gfx_pipeline->fs_data, false);

   vk_free2(&device->vk.alloc, allocator, gfx_pipeline->vs_stats);
   vk_free2(&device->vk.alloc, allocator, gfx_pipeline->fs_stats);

   ralloc_free((void *)gfx_pipeline->vs_nir_str);
   ralloc_free((void *)gfx_pipeline->fs_nir_str);

   vk_free2(&device->vk.alloc, allocator, gfx_pipeline);
}

static void pvr_vertex_state_save(struct pvr_graphics_pipeline *gfx_pipeline,
                                  const pco_data *shader_data)
{
   struct pvr_vertex_shader_state *vertex_state =
      &gfx_pipeline->shader_state.vertex;

   memcpy(&gfx_pipeline->vs_data, shader_data, sizeof(*shader_data));

   /* This ends up unused since we'll use the temp_usage for the PDS program we
    * end up selecting, and the descriptor PDS program doesn't use any temps.
    * Let's set it to ~0 in case it ever gets used.
    */
   vertex_state->stage_state.pds_temps_count = ~0;
}

static void pvr_fragment_state_save(pco_data *fs_data_out,
                                    struct pvr_fragment_shader_state *fragment_state,
                                    const pco_data *shader_data)
{
   memcpy(fs_data_out, shader_data, sizeof(*shader_data));

   if (shader_data->fs.uses.depth_feedback)
      fragment_state->pass_type = ROGUE_TA_PASSTYPE_DEPTH_FEEDBACK;
   else if (shader_data->fs.uses.discard)
      fragment_state->pass_type = ROGUE_TA_PASSTYPE_PUNCH_THROUGH;
   else if (shader_data->fs.uses.fbfetch)
      fragment_state->pass_type = ROGUE_TA_PASSTYPE_TRANSLUCENT;
   else
      fragment_state->pass_type = ROGUE_TA_PASSTYPE_OPAQUE;

   /* We can't initialize it yet since we still need to generate the PDS
    * programs so set it to `~0` to make sure that we set this up later on.
    */
   fragment_state->stage_state.pds_temps_count = ~0;
}

static void pvr_graphics_pipeline_setup_vertex_dma(
   struct pvr_graphics_pipeline *gfx_pipeline,
   const VkPipelineVertexInputStateCreateInfo *const vertex_input_state,
   const struct vk_vertex_input_state *vi,
   struct pvr_pds_vertex_dma *const dma_descriptions,
   uint32_t *const dma_count)
{
   pco_vs_data *vs_data = &gfx_pipeline->vs_data.vs;

   const VkVertexInputBindingDescription
      *sorted_bindings[PVR_MAX_VERTEX_INPUT_BINDINGS] = { 0 };

   /* Vertex attributes map to the `layout(location = x)` annotation in the
    * shader where `x` is the attribute's location.
    * Vertex bindings have NO relation to the shader. They have nothing to do
    * with the `layout(set = x, binding = y)` notation. They instead indicate
    * where the data for a collection of vertex attributes comes from. The
    * application binds a VkBuffer with vkCmdBindVertexBuffers() to a specific
    * binding number and based on that we'll know which buffer to DMA the data
    * from, to fill in the collection of vertex attributes.
    */

   for (uint32_t i = 0; i < vertex_input_state->vertexBindingDescriptionCount;
        i++) {
      const VkVertexInputBindingDescription *binding_desc =
         &vertex_input_state->pVertexBindingDescriptions[i];

      sorted_bindings[binding_desc->binding] = binding_desc;
   }

   for (uint32_t i = 0; i < vertex_input_state->vertexAttributeDescriptionCount;
        i++) {
      const VkVertexInputAttributeDescription *attribute =
         &vertex_input_state->pVertexAttributeDescriptions[i];

      gl_vert_attrib location = attribute->location + VERT_ATTRIB_GENERIC0;
      const VkVertexInputBindingDescription *binding =
         sorted_bindings[attribute->binding];
      struct pvr_pds_vertex_dma *dma_desc = &dma_descriptions[*dma_count];
      const struct util_format_description *fmt_description =
         vk_format_description(attribute->format);

      const pco_range *attrib_range = &vs_data->attribs[location];

      /* Skip unused attributes. */
      if (!attrib_range->count)
         continue;

      /* DMA setup. */

      /* The PDS program sets up DDMADs to DMA attributes into vtxin regs.
       *
       * DDMAD -> Multiply, add, and DOUTD (i.e. DMA from that address).
       *          DMA source addr = src0 * src1 + src2
       *          DMA params = src3
       *
       * In the PDS program we setup src0 with the binding's stride and src1
       * with either the instance id or vertex id (both of which get filled by
       * the hardware). We setup src2 later on once we know which VkBuffer to
       * DMA the data from so it's saved for later when we patch the data
       * section.
       */

      /* TODO: Right now we're setting up a DMA per attribute. In a case where
       * there are multiple attributes packed into a single binding with
       * adjacent locations we'd still be DMAing them separately. This is not
       * great so the DMA setup should be smarter and could do with some
       * optimization.
       */

      *dma_desc = (struct pvr_pds_vertex_dma){ 0 };

      /* In relation to the Vulkan spec. 22.4. Vertex Input Address Calculation
       * this corresponds to `attribDesc.offset`.
       * The PDS program doesn't do anything with it but just save it in the
       * PDS program entry.
       */
      dma_desc->offset = attribute->offset;

      /* In relation to the Vulkan spec. 22.4. Vertex Input Address Calculation
       * this corresponds to `bindingDesc.stride`.
       * The PDS program will calculate the `effectiveVertexOffset` with this
       * and add it to the address provided in the patched data segment.
       */
      dma_desc->stride = binding->stride;

      dma_desc->flags = 0;
      if (binding->inputRate == VK_VERTEX_INPUT_RATE_INSTANCE)
         dma_desc->flags |= PVR_PDS_VERTEX_DMA_FLAGS_INSTANCE_RATE;

      /* Size to DMA per vertex attribute. Used to setup src3 in the DDMAD. */
      dma_desc->size_in_dwords = attrib_range->count;

      /* Vtxin reg offset to start DMAing into. */
      dma_desc->destination = attrib_range->start;

      /* Will be used by the driver to figure out buffer address to patch in the
       * data section. I.e. which binding we should DMA from.
       */
      dma_desc->binding_index = attribute->binding;

      dma_desc->divisor = 1;
      if (binding->inputRate == VK_VERTEX_INPUT_RATE_INSTANCE)
         dma_desc->divisor = vi->bindings[attribute->binding].divisor;

      /* Will be used to generate PDS code that takes care of robust buffer
       * access, and later on by the driver to write the correct robustness
       * buffer address to DMA the fallback values from.
       */
      dma_desc->robustness_buffer_offset =
         pvr_get_robustness_buffer_format_offset(attribute->format);

      /* Used by later on by the driver to figure out if the buffer is being
       * accessed out of bounds, for robust buffer access.
       */
      dma_desc->attrib_size_in_bytes = fmt_description->block.bits / 8;

      ++*dma_count;
   }
}

static void pvr_graphics_pipeline_setup_fragment_coeff_program(
   pco_vs_data *vs_data,
   pco_fs_data *fs_data,
   struct pvr_fragment_shader_state *fragment_state,
   const struct pvr_fs_inputs *fs_inputs)
{
   struct pvr_pds_coeff_loading_program *frag_coeff_program =
      &fragment_state->pds_coeff_program;

   uint64_t varyings_used = fs_inputs->inputs_read &
                            BITFIELD64_RANGE(VARYING_SLOT_VAR0, MAX_VARYING);
   if (g4p_opt(WSIDBG))
      mesa_loge("g4p: FS inputs_read %#" PRIx64 ", varyings used %#" PRIx64, (uint64_t)fs_inputs->inputs_read, varyings_used);
   unsigned fpu = 0;
   unsigned dest = 0;

   /* apple-g4p (2026-12-19): W first when both (pco_trans_nir.c pco_apple_w_first) */
   const bool w_first = fs_data->apple && fs_data->uses.z && fs_data->uses.w;
   frag_coeff_program->z_iterator = ~0u;
   for (unsigned zw = 0; zw < 2; zw++) {
      if ((zw == 0) != w_first) {
         if (fs_data->uses.z) {
            pvr_csb_pack (&frag_coeff_program->FPU_iterators[fpu],
                          PDSINST_DOUT_FIELDS_DOUTI_SRC,
                          douti_src) {
               /* TODO: define instead of sizeof(uint16_t). */
               douti_src.f32_offset = fs_data->uses.w ? 1 * sizeof(uint16_t) : 0;
               douti_src.f16_offset = douti_src.f32_offset;
               douti_src.shademodel = ROGUE_PDSINST_DOUTI_SHADEMODEL_GOURUAD;
               douti_src.size = ROGUE_PDSINST_DOUTI_SIZE_1D;
            }

            frag_coeff_program->z_iterator = fpu;
            frag_coeff_program->destination[fpu++] = dest++;
         }
      } else {
         if (fs_data->uses.w) {
            pvr_csb_pack (&frag_coeff_program->FPU_iterators[fpu],
                          PDSINST_DOUT_FIELDS_DOUTI_SRC,
                          douti_src) {
               douti_src.f32_offset = 0;
               douti_src.f16_offset = douti_src.f32_offset;
               douti_src.shademodel = ROGUE_PDSINST_DOUTI_SHADEMODEL_GOURUAD;
               douti_src.size = ROGUE_PDSINST_DOUTI_SIZE_1D;
               /*
                * apple-g4p: noperspective but no perspective inputs: the W slot from the vertex output fixed at 1.0
                * (pco_nir.c apple_link_ones); offsets as the varyings' below (past pos.z / w)
                */
               if (fs_data->apple_ones_loc && vs_data->varyings[fs_data->apple_ones_loc].count) {
                  unsigned vo = vs_data->varyings[fs_data->apple_ones_loc].start - 2 - !fs_data->uses.z;
                  douti_src.f32_offset = vo * sizeof(uint16_t);
                  douti_src.f16_offset = douti_src.f32_offset;
               }
            }

            frag_coeff_program->destination[fpu++] = dest++;
         }
      }
   }

   if (fs_data->uses.pntc) {
      pvr_csb_pack (&frag_coeff_program->FPU_iterators[fpu],
                    PDSINST_DOUT_FIELDS_DOUTI_SRC,
                    douti_src) {
         douti_src.shademodel = ROGUE_PDSINST_DOUTI_SHADEMODEL_GOURUAD;
         douti_src.size = ROGUE_PDSINST_DOUTI_SIZE_2D;
         douti_src.pointsprite = true;
      }

      frag_coeff_program->destination[fpu++] = dest;
      dest += 2;
   }

   /*
    * Iterators in the order of their coefficient destinations: the A8 places the coefficients one iterator after
    * the other (a float varying allocated before a vec2 in the fragment shader but after it in the vertex
    * shader came out wrong, re/GPU-BRINGUP.md 9.59); the explicit destinations stay as they are.
    */
   unsigned order[64], norder = 0;
   u_foreach_bit64 (varying, varyings_used)
      order[norder++] = varying;
   for (unsigned a = 1; a < norder; a++)
      for (unsigned b = a; b > 0 && fs_data->varyings[order[b - 1]].start > fs_data->varyings[order[b]].start; b--) {
         const unsigned t = order[b];
         order[b] = order[b - 1];
         order[b - 1] = t;
      }

   for (unsigned oi = 0; oi < norder; oi++) {
      const unsigned varying = order[oi];
      pco_range *cf_range = &fs_data->varyings[varying];
      assert(cf_range->count > 0);
      assert(!(cf_range->start % ROGUE_USC_COEFFICIENT_SET_SIZE));
      assert(!(cf_range->count % ROGUE_USC_COEFFICIENT_SET_SIZE));

      pco_range *vtxout_range = &vs_data->varyings[varying];
      assert(vtxout_range->count > 0);
      assert(vtxout_range->start >= 4);

      if (vtxout_range->count !=
          cf_range->count / ROGUE_USC_COEFFICIENT_SET_SIZE) {
         pvr_finishme("Mismatch in vs output/fs input counts; "
                      "amend nir var linking.");
      }

      unsigned count = cf_range->count / ROGUE_USC_COEFFICIENT_SET_SIZE;

      unsigned vtxout = vtxout_range->start;

      /* pos.x, pos.y unused. */
      vtxout -= 2;

      /* pos.z unused. */
      if (!fs_data->uses.z)
         vtxout -= 1;

      /* pos.w unused. */
      if (!fs_data->uses.w)
         vtxout -= 1;

      pvr_csb_pack (&frag_coeff_program->FPU_iterators[fpu],
                    PDSINST_DOUT_FIELDS_DOUTI_SRC,
                    douti_src) {
         /* TODO: define instead of sizeof(uint16_t). */
         douti_src.f32_offset = vtxout * sizeof(uint16_t);
         /* TODO: f16 support. */
         douti_src.f16 = false;
         douti_src.f16_offset = douti_src.f32_offset;

         switch (fs_inputs->interpolation[varying]) {
         case INTERP_MODE_SMOOTH:
            douti_src.perspective = true;
            FALLTHROUGH;

         case INTERP_MODE_NOPERSPECTIVE:
            douti_src.shademodel = ROGUE_PDSINST_DOUTI_SHADEMODEL_GOURUAD;
            break;

         case INTERP_MODE_FLAT:
            /* Shademodel will be set up later for flat. */
            BITSET_SET(frag_coeff_program->flat_iter_mask, fpu);
            break;

         default:
            UNREACHABLE("Unimplemented interpolation type.");
         }

         douti_src.size = ROGUE_PDSINST_DOUTI_SIZE_1D + count - 1;
      }

      if (g4p_opt(WSIDBG))
         mesa_loge("g4p: varying %u: vs out %u..+%u (offset %u), cf %u..+%u, interp %u", varying,
                   vtxout_range->start, vtxout_range->count, vtxout, cf_range->start, cf_range->count,
                   fs_inputs->interpolation[varying]);
      frag_coeff_program->destination[fpu++] =
         cf_range->start / ROGUE_USC_COEFFICIENT_SET_SIZE;
   }

   frag_coeff_program->num_fpu_iterators = fpu;
}

static void set_var(pco_range *allocation_list,
                    unsigned to,
                    nir_variable *var,
                    unsigned dwords_each)
{
   unsigned slots = glsl_count_dword_slots(var->type, false);

   allocation_list[var->data.location] = (pco_range){
      .start = to,
      .count = slots * dwords_each,
   };
   if (g4p_opt(WSIDBG))
      mesa_loge("g4p: set_var location %d: %u slots x %u dwords at %u", var->data.location, slots, dwords_each, to);
}

static void allocate_var(pco_range *allocation_list,
                         unsigned *counter,
                         nir_variable *var,
                         unsigned dwords_each)
{
   unsigned slots = glsl_count_dword_slots(var->type, false);

   allocation_list[var->data.location] = (pco_range){
      .start = *counter,
      .count = slots * dwords_each,
   };

   *counter += slots * dwords_each;
}

static void try_allocate_var(pco_range *allocation_list,
                             unsigned *counter,
                             nir_shader *nir,
                             uint64_t bitset,
                             nir_variable_mode mode,
                             int location,
                             unsigned dwords_each)
{
   if (!(bitset & BITFIELD64_BIT(location)))
      return;

   nir_variable *var = nir_find_variable_with_location(nir, mode, location);
   assert(var);

   allocate_var(allocation_list, counter, var, dwords_each);
}

static void allocate_val(pco_range *allocation_list,
                         unsigned *counter,
                         unsigned location,
                         unsigned dwords_each)
{
   allocation_list[location] = (pco_range){
      .start = *counter,
      .count = dwords_each,
   };

   *counter += dwords_each;
}

static void try_allocate_vars(pco_range *allocation_list,
                              unsigned *counter,
                              nir_shader *nir,
                              uint64_t *bitset,
                              nir_variable_mode mode,
                              bool any,
                              bool f16,
                              enum glsl_interp_mode interp_mode,
                              unsigned dwords_each)
{
   uint64_t skipped = 0;

   while (*bitset) {
      int location = u_bit_scan64(bitset);
      unsigned accum = 0;

      nir_foreach_variable_with_modes (var, nir, mode) {
         if (var->data.location != location)
            continue;

         if (!any && (glsl_type_is_16bit(
                         glsl_without_array_or_matrix(var->type)) != f16 ||
                      var->data.interpolation != interp_mode)) {
            skipped |= BITFIELD64_BIT(location);
            break;
         }

         accum += glsl_count_dword_slots(var->type, false);
      }

      if (skipped & BITFIELD64_BIT(location))
         continue;

      accum *= dwords_each;
      allocate_val(allocation_list, counter, location, accum);
   }

   *bitset |= skipped;
}

static void check_unused_sysvals(
   BITSET_WORD system_values_read[static BITSET_WORDS(SYSTEM_VALUE_MAX)])
{
   /* apple-g4p: named in every build (the full-suite triage runs release builds) */
   if (!__bitset_is_empty(system_values_read, BITSET_WORDS(SYSTEM_VALUE_MAX))) {
      gl_system_value sysval;
      BITSET_FOREACH_SET (sysval, system_values_read, SYSTEM_VALUE_MAX) {
         mesa_loge("unhandled sysval: %s", gl_system_value_name(sysval));
      }
   }
}

static void pvr_alloc_vs_sysvals(pco_data *data, nir_shader *nir)
{
   BITSET_DECLARE(system_values_read, SYSTEM_VALUE_MAX);
   BITSET_COPY(system_values_read, nir->info.system_values_read);

   gl_system_value sys_vals[] = {
      SYSTEM_VALUE_VERTEX_ID,     SYSTEM_VALUE_INSTANCE_ID,
      SYSTEM_VALUE_BASE_INSTANCE, SYSTEM_VALUE_BASE_VERTEX,
      SYSTEM_VALUE_DRAW_ID,       SYSTEM_VALUE_VIEW_INDEX,
   };

   for (unsigned u = 0; u < ARRAY_SIZE(sys_vals); ++u) {
      if (BITSET_TEST(system_values_read, sys_vals[u])) {
         nir_intrinsic_op op = nir_intrinsic_from_system_value(sys_vals[u]);
         unsigned dwords = nir_intrinsic_infos[op].dest_components;
         assert(dwords > 0);

         allocate_val(data->common.sys_vals,
                      &data->common.vtxins,
                      sys_vals[u],
                      dwords);

         BITSET_CLEAR(system_values_read, sys_vals[u]);
      }
   }

   check_unused_sysvals(system_values_read);
   assert(BITSET_IS_EMPTY(system_values_read));
}

static void pvr_init_vs_attribs(
   pco_data *data,
   const VkPipelineVertexInputStateCreateInfo *const vertex_input_state)
{
   for (unsigned u = 0; u < vertex_input_state->vertexAttributeDescriptionCount;
        ++u) {
      const VkVertexInputAttributeDescription *attrib =
         &vertex_input_state->pVertexAttributeDescriptions[u];

      gl_vert_attrib location = attrib->location + VERT_ATTRIB_GENERIC0;

      data->vs.attrib_formats[location] =
         vk_format_to_pipe_format(attrib->format);
   }
}

static void pvr_alloc_vs_attribs(pco_data *data, nir_shader *nir)
{
   nir_foreach_shader_in_variable (var, nir) {
      allocate_var(data->vs.attribs, &data->common.vtxins, var, 1);
   }
}

static void pvr_alloc_vs_varyings(pco_data *data, nir_shader *nir)
{
   uint64_t vars_mask = nir->info.outputs_written &
                        BITFIELD64_RANGE(VARYING_SLOT_VAR0, MAX_VARYING);

   /* Varying ordering is specific. */
   try_allocate_var(data->vs.varyings,
                    &data->vs.vtxouts,
                    nir,
                    nir->info.outputs_written,
                    nir_var_shader_out,
                    VARYING_SLOT_POS,
                    1);
   /*
    * Position's outputs come first in every program: the fragment coefficients count from them. One that never writes
    * it (transform feedback without rasterization) had its first varying there (KHR-GLES31 vertex_attrib_binding).
    */
   if (!(nir->info.outputs_written & VARYING_BIT_POS))
      data->vs.vtxouts += 4;

   /* Save varying counts. */
   nir_foreach_variable_with_modes (var, nir, nir_var_shader_out) {
      if (var->data.location < VARYING_SLOT_VAR0 ||
          var->data.location >= VARYING_SLOT_VAR0 + MAX_VARYING) {
         continue;
      }

      /* TODO: f16 support. */
      bool f16 = glsl_type_is_16bit(glsl_without_array_or_matrix(var->type));
      assert(!f16);
      unsigned components = glsl_get_components(var->type);

      switch (var->data.interpolation) {
      case INTERP_MODE_NONE:
         /* pco_rev_link_nir didn't run, probably xfb; override here. */
         var->data.interpolation = INTERP_MODE_SMOOTH;
         FALLTHROUGH;

      case INTERP_MODE_SMOOTH:
         if (f16)
            data->vs.f16_smooth += components;
         else
            data->vs.f32_smooth += components;

         break;

      case INTERP_MODE_FLAT:
         if (f16)
            data->vs.f16_flat += components;
         else
            data->vs.f32_flat += components;

         break;

      case INTERP_MODE_NOPERSPECTIVE:
         if (f16)
            data->vs.f16_npc += components;
         else
            data->vs.f32_npc += components;

         break;

      default:
         UNREACHABLE("");
      }
   }

   for (unsigned f16 = 0; f16 <= 1; ++f16) {
      for (enum glsl_interp_mode interp_mode = INTERP_MODE_SMOOTH;
           interp_mode <= INTERP_MODE_NOPERSPECTIVE;
           ++interp_mode) {
         try_allocate_vars(data->vs.varyings,
                           &data->vs.vtxouts,
                           nir,
                           &vars_mask,
                           nir_var_shader_out,
                           false,
                           f16,
                           interp_mode,
                           1);
      }
   }

   assert(!vars_mask);

   const gl_varying_slot last_slots[] = {
      VARYING_SLOT_PSIZ,       VARYING_SLOT_VIEWPORT,   VARYING_SLOT_LAYER,
      VARYING_SLOT_CLIP_DIST0, VARYING_SLOT_CLIP_DIST1,
   };

   for (unsigned u = 0; u < ARRAY_SIZE(last_slots); ++u) {
      try_allocate_var(data->vs.varyings,
                       &data->vs.vtxouts,
                       nir,
                       nir->info.outputs_written,
                       nir_var_shader_out,
                       last_slots[u],
                       1);
   }
}

static void pvr_alloc_fs_sysvals(pco_data *data, nir_shader *nir)
{
   BITSET_DECLARE(system_values_read, SYSTEM_VALUE_MAX);
   BITSET_COPY(system_values_read, nir->info.system_values_read);

   gl_system_value sys_vals[] = {
      SYSTEM_VALUE_FRONT_FACE,
   };

   for (unsigned u = 0; u < ARRAY_SIZE(sys_vals); ++u) {
      if (BITSET_TEST(system_values_read, sys_vals[u])) {
         nir_intrinsic_op op = nir_intrinsic_from_system_value(sys_vals[u]);
         unsigned dwords = nir_intrinsic_infos[op].dest_components;
         assert(dwords > 0);

         allocate_val(data->common.sys_vals,
                      &data->common.shareds,
                      sys_vals[u],
                      dwords);

         BITSET_CLEAR(system_values_read, sys_vals[u]);
      }
   }

   /* Clear built-in sysvals. */
   gl_system_value builtin_sys_vals[] = {
      SYSTEM_VALUE_SAMPLE_ID,
      SYSTEM_VALUE_LAYER_ID,
      SYSTEM_VALUE_SAMPLE_POS,
      SYSTEM_VALUE_BARYCENTRIC_LINEAR_CENTROID,
      SYSTEM_VALUE_BARYCENTRIC_LINEAR_COORD,
      SYSTEM_VALUE_BARYCENTRIC_LINEAR_PIXEL,
      SYSTEM_VALUE_BARYCENTRIC_LINEAR_SAMPLE,
      SYSTEM_VALUE_BARYCENTRIC_PERSP_CENTROID,
      SYSTEM_VALUE_BARYCENTRIC_PERSP_COORD,
      SYSTEM_VALUE_BARYCENTRIC_PERSP_PIXEL,
      SYSTEM_VALUE_BARYCENTRIC_PERSP_SAMPLE,
      SYSTEM_VALUE_BARYCENTRIC_PULL_MODEL,
   };

   for (unsigned u = 0; u < ARRAY_SIZE(builtin_sys_vals); ++u)
      BITSET_CLEAR(system_values_read, builtin_sys_vals[u]);

   check_unused_sysvals(system_values_read);
   assert(BITSET_IS_EMPTY(system_values_read));

   data->fs.meta = (pco_range){
      .start = data->common.shareds,
      .count = 1,
   };

   ++data->common.shareds;
}

static void pvr_alloc_fs_varyings(pco_data *data, nir_shader *nir)
{
   uint64_t vars_mask = nir->info.inputs_read &
                        BITFIELD64_RANGE(VARYING_SLOT_VAR0, MAX_VARYING);

   assert(!data->common.coeffs);

   /* Save the z/w locations. */
   unsigned zw_count = !!data->fs.uses.z + !!data->fs.uses.w;
   allocate_val(data->fs.varyings,
                &data->common.coeffs,
                VARYING_SLOT_POS,
                zw_count * ROGUE_USC_COEFFICIENT_SET_SIZE);

   /* If point coords are used, they come after z/w (if present). */
   nir_variable *var = nir_find_variable_with_location(nir,
                                                       nir_var_shader_in,
                                                       VARYING_SLOT_PNTC);
   if (var) {
      assert(!var->data.location_frac);
      unsigned count = glsl_get_components(var->type);
      assert(count == 2);

      allocate_var(data->fs.varyings,
                   &data->common.coeffs,
                   var,
                   ROGUE_USC_COEFFICIENT_SET_SIZE);

      data->fs.uses.pntc = true;
   }

   /* Allocate the rest of the input varyings. */
   try_allocate_vars(data->fs.varyings,
                     &data->common.coeffs,
                     nir,
                     &vars_mask,
                     nir_var_shader_in,
                     true,
                     false,
                     0,
                     ROGUE_USC_COEFFICIENT_SET_SIZE);

   /*
    * apple-g4p (9.59): a single coefficient set is iterated as a pair, which reads the next set: one set of room
    * past the last one. Not only for odd component counts: flat values are iterated one by one, and gl_FragCoord.z
    * + W + two flat values fill the 16-dword allocation unit exactly (the last value came out as garbage; Vulkan
    * rasterization_order_attachment_access.format_*: endless loops).
    */
   nir_foreach_variable_with_modes (v, nir, nir_var_shader_in) {
      if (glsl_get_components(v->type) % 2 ||
          (data->fs.apple && v->data.location >= VARYING_SLOT_VAR0)) {
         data->common.coeffs += ROGUE_USC_COEFFICIENT_SET_SIZE;
         break;
      }
   }
}

static void
pvr_init_fs_outputs(pco_data *data,
                    const struct pvr_render_pass *pass,
                    const struct pvr_render_subpass *const subpass,
                    const struct pvr_renderpass_hwsetup_subpass *hw_subpass)
{
   unsigned u;
   pco_fs_data *fs = &data->fs;

   for (u = 0; u < subpass->color_count; ++u) {
      unsigned idx = subpass->color_attachments[u];
      const struct usc_mrt_resource *mrt_resource;
      bool tile_buffer;

      if (idx == VK_ATTACHMENT_UNUSED)
         continue;

      gl_frag_result location = FRAG_RESULT_DATA0 + u;
      VkFormat vk_format = pass->attachments[idx].vk_format;
      fs->output_formats[location] = vk_format_to_pipe_format(vk_format);

      mrt_resource = &hw_subpass->setup.mrt_resources[u];
      tile_buffer = mrt_resource->type != USC_MRT_RESOURCE_TYPE_OUTPUT_REG;

      if (tile_buffer) {
         fs->num_tile_buffers =
            MAX2(fs->num_tile_buffers, mrt_resource->mem.tile_buffer + 1);
         fs->output_tile_buffers |= BITFIELD_BIT(u);
      } else if (mrt_resource->apple_packed) {
         fs->output_packed |= BITFIELD_BIT(u);
      }
   }

   fs->z_replicate = ~0u;
   if (hw_subpass->z_replicate >= 0) {
      gl_frag_result location = FRAG_RESULT_DATA0 + u;
      const struct usc_mrt_resource *mrt_resource =
         &hw_subpass->setup.mrt_resources[u];
      bool tile_buffer = mrt_resource->type != USC_MRT_RESOURCE_TYPE_OUTPUT_REG;

      fs->output_formats[location] = PIPE_FORMAT_R32_FLOAT;
      fs->z_replicate = location;

      if (tile_buffer) {
         fs->num_tile_buffers =
            MAX2(fs->num_tile_buffers, mrt_resource->mem.tile_buffer + 1);
         fs->output_tile_buffers |= BITFIELD_BIT(u);
      }
   }
}

static void pvr_init_fs_outputs_mrt(pco_data *data,
                                    const struct vk_render_pass_state *rp,
                                    const struct usc_mrt_setup *setup)
{
   unsigned u;
   pco_fs_data *fs = &data->fs;

   if (!vk_render_pass_state_has_attachment_info(rp))
      goto early_exit;

   for (u = 0; u < PVR_MAX_COLOR_ATTACHMENTS; u++) {
      if (!(rp->attachments & MESA_VK_RP_ATTACHMENT_COLOR_BIT(u)))
         continue;

      const struct usc_mrt_resource *mrt_resource = &setup->mrt_resources[u];
      bool tile_buffer;

      gl_frag_result location = FRAG_RESULT_DATA0 + u;
      VkFormat vk_format = rp->color_attachment_formats[u];
      fs->output_formats[location] = vk_format_to_pipe_format(vk_format);

      tile_buffer = mrt_resource->type != USC_MRT_RESOURCE_TYPE_OUTPUT_REG;

      if (tile_buffer) {
         fs->num_tile_buffers =
            MAX2(fs->num_tile_buffers, mrt_resource->mem.tile_buffer + 1);
         fs->output_tile_buffers |= BITFIELD_BIT(u);
      } else if (mrt_resource->apple_packed) {
         fs->output_packed |= BITFIELD_BIT(u);
      }
   }

early_exit:
   fs->z_replicate = ~0u;
}

static void
pvr_setup_fs_outputs(pco_data *data,
                     nir_shader *nir,
                     const struct pvr_render_subpass *const subpass,
                     const struct pvr_renderpass_hwsetup_subpass *hw_subpass)
{
   uint64_t outputs_written = nir->info.outputs_written;
   pco_fs_data *fs = &data->fs;

   unsigned u;
   for (u = 0; u < subpass->color_count; ++u) {
      gl_frag_result location = FRAG_RESULT_DATA0 + u;
      unsigned idx = subpass->color_attachments[u];
      const struct usc_mrt_resource *mrt_resource;
      bool tile_buffer;
      nir_variable *var;

      if (idx == VK_ATTACHMENT_UNUSED)
         continue;

      var = nir_find_variable_with_location(nir, nir_var_shader_out, location);
      if (!var)
         continue;

      mrt_resource = &hw_subpass->setup.mrt_resources[u];
      tile_buffer = fs->output_tile_buffers & BITFIELD_BIT(u);

      set_var(fs->outputs,
              tile_buffer ? mrt_resource->mem.tile_buffer
                          : mrt_resource->reg.output_reg,
              var,
              DIV_ROUND_UP(mrt_resource->intermediate_size, sizeof(uint32_t)));

      if (tile_buffer)
         fs->outputs[location].offset = mrt_resource->mem.offset_dw;

      outputs_written &= ~BITFIELD64_BIT(location);
   }

   if (hw_subpass->z_replicate >= 0) {
      const struct usc_mrt_resource *mrt_resource =
         &hw_subpass->setup.mrt_resources[hw_subpass->z_replicate];
      gl_frag_result location = FRAG_RESULT_DATA0 + u;
      nir_variable *var =
         nir_find_variable_with_location(nir, nir_var_shader_out, location);
      if (var) {
         bool tile_buffer = fs->output_tile_buffers & BITFIELD_BIT(u);

         set_var(fs->outputs,
                 tile_buffer ? mrt_resource->mem.tile_buffer
                             : mrt_resource->reg.output_reg,
                 var,
                 DIV_ROUND_UP(mrt_resource->intermediate_size,
                              sizeof(uint32_t)));

         if (tile_buffer)
            fs->outputs[location].offset = mrt_resource->mem.offset_dw;

         outputs_written &= ~BITFIELD64_BIT(location);
      }
   }

   assert(!outputs_written);
}

static void pvr_setup_fs_outputs_mrt(pco_data *data,
                                     nir_shader *nir,
                                     const struct usc_mrt_setup *setup)
{
   uint64_t outputs_written = nir->info.outputs_written;
   pco_fs_data *fs = &data->fs;

   unsigned u;
   for (u = 0; u < setup->num_render_targets; u++) {
      gl_frag_result location = FRAG_RESULT_DATA0 + u;
      const struct usc_mrt_resource *mrt_resource = &setup->mrt_resources[u];
      bool tile_buffer;
      nir_variable *var;

      var = nir_find_variable_with_location(nir, nir_var_shader_out, location);
      if (!var)
         continue;

      tile_buffer = fs->output_tile_buffers & BITFIELD_BIT(u);

      set_var(fs->outputs,
              tile_buffer ? mrt_resource->mem.tile_buffer
                          : mrt_resource->reg.output_reg,
              var,
              DIV_ROUND_UP(mrt_resource->intermediate_size, sizeof(uint32_t)));

      if (tile_buffer)
         fs->outputs[location].offset = mrt_resource->mem.offset_dw;

      outputs_written &= ~BITFIELD64_BIT(location);
   }

   assert(!outputs_written);
}

static void pvr_init_fs_input_attachments(
   pco_data *data,
   const struct pvr_render_pass *pass,
   const struct pvr_render_subpass *const subpass,
   const struct pvr_renderpass_hwsetup_subpass *hw_subpass)
{
   pco_fs_data *fs = &data->fs;
   for (unsigned u = 0; u < subpass->input_count; ++u) {
      unsigned idx = subpass->input_attachments[u].attachment_idx;
      if (idx == VK_ATTACHMENT_UNUSED)
         continue;

      bool onchip = hw_subpass->input_access[u].type !=
                    PVR_RENDERPASS_HWSETUP_INPUT_ACCESS_OFFCHIP;
      if (!onchip)
         continue;

      VkFormat vk_format = pass->attachments[idx].vk_format;
      bool has_stencil = vk_format_has_stencil(vk_format);
      if (hw_subpass->input_access[u].type ==
          PVR_RENDERPASS_HWSETUP_INPUT_ACCESS_ONCHIP_ZREPLICATE) {
         vk_format = VK_FORMAT_R32_SFLOAT;
      }

      fs->ia_formats[u] = vk_format_to_pipe_format(vk_format);
      assert(fs->ia_formats[u] != PIPE_FORMAT_NONE);
      if (has_stencil)
         fs->ia_has_stencil |= BITFIELD_BIT(u);

      unsigned mrt_idx = hw_subpass->input_access[u].on_chip_rt;
      const struct usc_mrt_resource *mrt_resource =
         &hw_subpass->setup.mrt_resources[mrt_idx];

      bool tile_buffer = mrt_resource->type != USC_MRT_RESOURCE_TYPE_OUTPUT_REG;

      if (tile_buffer) {
         fs->num_tile_buffers =
            MAX2(fs->num_tile_buffers, mrt_resource->mem.tile_buffer + 1);
         fs->ia_tile_buffers |= BITFIELD_BIT(u);
      } else if (mrt_resource->apple_packed) {
         fs->ia_packed |= BITFIELD_BIT(u);
      }
   }
}

/*
 * Dynamic rendering (VK_KHR_dynamic_rendering_local_read): the input attachment tables are indexed by the shader's
 * InputAttachmentIndex, which VkRenderingInputAttachmentIndexInfo maps to colour attachments. An index no colour
 * attachment has stays out of the tables: read from memory through its descriptor.
 */
static void
pvr_init_fs_input_attachments_mrt(pco_data *data,
                                  const struct vk_render_pass_state *rp,
                                  const struct vk_input_attachment_location_state *ial,
                                  const struct usc_mrt_setup *setup)
{
   pco_fs_data *fs = &data->fs;
   for (unsigned u = 0; u < rp->color_attachment_count; u++) {
      VkFormat vk_format = rp->color_attachment_formats[u];
      bool has_stencil = vk_format_has_stencil(vk_format);

      if (vk_format == VK_FORMAT_UNDEFINED)
         continue;

      const unsigned idx = ial && u < ARRAY_SIZE(ial->color_map) ? ial->color_map[u] : u;
      if (idx >= ARRAY_SIZE(fs->ia_formats))
         continue;

      fs->ia_formats[idx] = vk_format_to_pipe_format(vk_format);
      assert(fs->ia_formats[idx] != PIPE_FORMAT_NONE);
      fs->ia_color_att[idx] = u;
      if (has_stencil)
         fs->ia_has_stencil |= BITFIELD_BIT(idx);

      const struct usc_mrt_resource *mrt_resource = &setup->mrt_resources[u];
      bool tile_buffer = mrt_resource->type != USC_MRT_RESOURCE_TYPE_OUTPUT_REG;

      if (tile_buffer) {
         fs->num_tile_buffers =
            MAX2(fs->num_tile_buffers, mrt_resource->mem.tile_buffer + 1);
         fs->ia_tile_buffers |= BITFIELD_BIT(idx);
      } else if (mrt_resource->apple_packed) {
         fs->ia_packed |= BITFIELD_BIT(idx);
      }
   }
}

/*
 * Dynamic rendering: VkRenderingAttachmentLocationInfo maps colour attachments to shader output locations. The rest
 * of the driver has location = attachment (blending, masks, formats, tile registers), so the outputs are renamed to
 * the attachment they go to; outputs of no attachment are discarded.
 */
static void
pvr_remap_fs_outputs(nir_shader *nir, const struct vk_color_attachment_location_state *cal)
{
   if (!cal || vk_color_attachment_location_state_is_identity(cal))
      return;

   NIR_PASS(_, nir, nir_lower_io_array_vars_to_elements_no_indirects, true);

   bool demoted = false;
   nir_foreach_variable_with_modes_safe (var, nir, nir_var_shader_out) {
      if (var->data.location < FRAG_RESULT_DATA0)
         continue;

      const unsigned loc = var->data.location - FRAG_RESULT_DATA0;
      unsigned att;
      for (att = 0; att < ARRAY_SIZE(cal->color_map) && cal->color_map[att] != loc; att++)
         ;
      if (att < ARRAY_SIZE(cal->color_map)) {
         var->data.location = FRAG_RESULT_DATA0 + att;
      } else {
         var->data.mode = nir_var_shader_temp;
         var->data.location = 0;
         demoted = true;
      }
   }

   if (demoted)
      nir_fixup_deref_modes(nir);
   nir_shader_gather_info(nir, nir_shader_get_entrypoint(nir));
}

static void pvr_init_fs_blend(pco_data *data,
                              const struct vk_color_blend_state *cb,
                              const struct vk_color_attachment_location_state *cal)
{
   nir_lower_blend_options *blend_opts = &data->fs.blend_opts;
   if (!cb)
      return;

   blend_opts->scalar_blend_const = true;
   blend_opts->logicop_enable = cb->logic_op_enable;
   blend_opts->logicop_func = vk_logic_op_to_pipe(cb->logic_op);

   unsigned count = cb->attachment_count;
   for (unsigned u = 0; u < count; ++u) {
      const struct vk_color_blend_attachment_state *rt = &cb->attachments[u];
      gl_frag_result location = FRAG_RESULT_DATA0 + u;
      blend_opts->rt[u].format = data->fs.output_formats[location];

      if (cb->logic_op_enable) {
         /* No blending, but we get the colour mask below */
      } else if (!rt->blend_enable) {
         const nir_lower_blend_channel replace = {
            .func = PIPE_BLEND_ADD,
            .src_factor = PIPE_BLENDFACTOR_ONE,
            .dst_factor = PIPE_BLENDFACTOR_ZERO,
         };

         blend_opts->rt[u].rgb = replace;
         blend_opts->rt[u].alpha = replace;
      } else {
         blend_opts->rt[u].rgb.func = vk_blend_op_to_pipe(rt->color_blend_op);
         blend_opts->rt[u].rgb.src_factor =
            vk_blend_factor_to_pipe(rt->src_color_blend_factor);
         blend_opts->rt[u].rgb.dst_factor =
            vk_blend_factor_to_pipe(rt->dst_color_blend_factor);

         blend_opts->rt[u].alpha.func = vk_blend_op_to_pipe(rt->alpha_blend_op);
         blend_opts->rt[u].alpha.src_factor =
            vk_blend_factor_to_pipe(rt->src_alpha_blend_factor);
         blend_opts->rt[u].alpha.dst_factor =
            vk_blend_factor_to_pipe(rt->dst_alpha_blend_factor);
      }

      blend_opts->rt[u].colormask = rt->write_mask;
      /* no output location maps to this attachment: it keeps its contents */
      if (cal && u < ARRAY_SIZE(cal->color_map) && cal->color_map[u] == MESA_VK_ATTACHMENT_UNUSED)
         blend_opts->rt[u].colormask = 0;
   }
}

static void pvr_setup_fs_input_attachments(
   pco_data *data,
   nir_shader *nir,
   const struct pvr_render_subpass *const subpass,
   const struct pvr_renderpass_hwsetup_subpass *hw_subpass)
{
   pco_fs_data *fs = &data->fs;
   for (unsigned u = 0; u < subpass->input_count; ++u) {
      unsigned idx = subpass->input_attachments[u].attachment_idx;
      if (idx == VK_ATTACHMENT_UNUSED)
         continue;

      bool onchip = hw_subpass->input_access[u].type !=
                    PVR_RENDERPASS_HWSETUP_INPUT_ACCESS_OFFCHIP;
      if (!onchip)
         continue;

      unsigned mrt_idx = hw_subpass->input_access[u].on_chip_rt;
      const struct usc_mrt_resource *mrt_resource =
         &hw_subpass->setup.mrt_resources[mrt_idx];

      bool tile_buffer = fs->ia_tile_buffers & BITFIELD_BIT(u);

      fs->ias_onchip[u] = (pco_range){
         .start = tile_buffer ? mrt_resource->mem.tile_buffer
                              : mrt_resource->reg.output_reg,
         .count =
            DIV_ROUND_UP(mrt_resource->intermediate_size, sizeof(uint32_t)),
      };

      if (tile_buffer)
         fs->ias_onchip[u].offset = mrt_resource->mem.offset_dw;
   }
}

static void pvr_setup_fs_input_attachments_mrt(pco_data *data,
                                               nir_shader *nir,
                                               struct usc_mrt_setup *setup)
{
   pco_fs_data *fs = &data->fs;
   for (unsigned u = 0; u < ARRAY_SIZE(fs->ia_formats); ++u) {
      if (fs->ia_formats[u] == PIPE_FORMAT_NONE)
         continue;

      const struct usc_mrt_resource *mrt_resource = &setup->mrt_resources[fs->ia_color_att[u]];

      bool tile_buffer = fs->ia_tile_buffers & BITFIELD_BIT(u);

      fs->ias_onchip[u] = (pco_range){
         .start = tile_buffer ? mrt_resource->mem.tile_buffer
                              : mrt_resource->reg.output_reg,
         .count =
            DIV_ROUND_UP(mrt_resource->intermediate_size, sizeof(uint32_t)),
      };

      if (tile_buffer)
         fs->ias_onchip[u].offset = mrt_resource->mem.offset_dw;
   }
}

static void pvr_setup_fs_blend(pco_data *data)
{
   unsigned num_blend_consts = util_bitcount(data->fs.blend_consts_needed);
   if (!num_blend_consts)
      return;

   data->fs.blend_consts = (pco_range){
      .start = data->common.shareds,
      .count = num_blend_consts,
   };

   data->common.shareds += num_blend_consts;
}

static void pvr_init_fs_tile_buffers(pco_data *data)
{
   if (!data->fs.num_tile_buffers)
      return;

   unsigned tile_buffer_addr_dwords =
      data->fs.num_tile_buffers * (sizeof(uint64_t) / sizeof(uint32_t));

   data->fs.tile_buffers = (pco_range){
      .count = tile_buffer_addr_dwords,
      .stride = sizeof(uint64_t) / sizeof(uint32_t),
   };
}

static void pvr_setup_fs_tile_buffers(pco_data *data)
{
   if (!data->fs.tile_buffers.count)
      return;

   data->fs.tile_buffers.start = data->common.shareds;
   data->common.shareds += data->fs.tile_buffers.count;
}

static void pvr_setup_fs_sample_locations(pco_data *data)
{
   if (!data->fs.uses.sample_locations)
      return;

   data->fs.sample_locations.start = data->common.shareds;
   data->fs.sample_locations.count = 4; /* TODO */
   data->common.shareds += data->fs.sample_locations.count;
}

static void pvr_alloc_cs_sysvals(pco_data *data, nir_shader *nir)
{
   BITSET_DECLARE(system_values_read, SYSTEM_VALUE_MAX);
   BITSET_COPY(system_values_read, nir->info.system_values_read);

   gl_system_value vtxin_sys_vals[] = {
      SYSTEM_VALUE_LOCAL_INVOCATION_INDEX,
   };

   gl_system_value coeff_sys_vals[] = {
      SYSTEM_VALUE_WORKGROUP_ID,
      SYSTEM_VALUE_NUM_WORKGROUPS,
   };

   for (unsigned u = 0; u < ARRAY_SIZE(vtxin_sys_vals); ++u) {
      if (BITSET_TEST(system_values_read, vtxin_sys_vals[u])) {
         nir_intrinsic_op op =
            nir_intrinsic_from_system_value(vtxin_sys_vals[u]);
         unsigned dwords = nir_intrinsic_infos[op].dest_components;
         assert(dwords > 0);

         allocate_val(data->common.sys_vals,
                      &data->common.vtxins,
                      vtxin_sys_vals[u],
                      dwords);

         BITSET_CLEAR(system_values_read, vtxin_sys_vals[u]);
      }
   }

   for (unsigned u = 0; u < ARRAY_SIZE(coeff_sys_vals); ++u) {
      if (BITSET_TEST(system_values_read, coeff_sys_vals[u])) {
         nir_intrinsic_op op =
            nir_intrinsic_from_system_value(coeff_sys_vals[u]);
         unsigned dwords = nir_intrinsic_infos[op].dest_components;
         assert(dwords > 0);

         if (dwords > 1 && data->common.coeffs & 1)
            ++data->common.coeffs;

         allocate_val(data->common.sys_vals,
                      &data->common.coeffs,
                      coeff_sys_vals[u],
                      dwords);

         BITSET_CLEAR(system_values_read, coeff_sys_vals[u]);
      }
   }

   check_unused_sysvals(system_values_read);
   assert(BITSET_IS_EMPTY(system_values_read));
}

static void pvr_alloc_cs_shmem(pco_data *data, nir_shader *nir)
{
   assert(!nir->info.cs.has_variable_shared_mem);

   data->cs.zero_shmem = nir->info.zero_initialize_shared_memory;
   data->cs.shmem.count = nir->info.shared_size;

   if (data->cs.global_shmem) {
      /* Reserve space for the shared memory buffer base address. */
      data->cs.shmem.start = data->common.shareds;
      data->common.shareds += 2;
   } else {
      /* Reserve space in coefficients for use as shared memory. */
      data->cs.shmem.start = data->common.coeffs;

      /* DWORD granularity (apple-g4p 2026-12-06: rounded up: 16-bit shared data can end inside a word) */
      data->cs.shmem.count = DIV_ROUND_UP(data->cs.shmem.count, 4);
      data->common.coeffs += data->cs.shmem.count;
   }
}

static void pvr_init_descriptors(pco_data *data,
                                 nir_shader *nir,
                                 struct vk_pipeline_layout *layout)
{
   for (unsigned desc_set = 0; desc_set < layout->set_count; ++desc_set) {
      const struct pvr_descriptor_set_layout *set_layout =
         vk_to_pvr_descriptor_set_layout(layout->set_layouts[desc_set]);
      pco_descriptor_set_data *desc_set_data =
         &data->common.desc_sets[desc_set];
      /* 2026-12-30: a null set layout (VK_EXT_graphics_pipeline_library, independent sets): no bindings */
      if (!set_layout)
         continue;

      /* apple-g4p: every set (pvr_set_for_stage) */
      desc_set_data->binding_count = set_layout->binding_count;
      desc_set_data->bindings =
         rzalloc_array_size(NULL,
                            sizeof(*desc_set_data->bindings),
                            set_layout->binding_count);

      for (unsigned binding = 0; binding < set_layout->binding_count;
           ++binding) {
         const struct pvr_descriptor_set_layout_binding *layout_binding =
            &set_layout->bindings[binding];
         pco_binding_data *binding_data = &desc_set_data->bindings[binding];

         binding_data->is_img_smp = layout_binding->type ==
                                    VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;

         binding_data->is_inline_ubo = layout_binding->type ==
                                       VK_DESCRIPTOR_TYPE_INLINE_UNIFORM_BLOCK;
      }
   }
}

/*
 * apple-g4p: whether a descriptor set may stay in memory: every used binding the texture unit reads (its state must
 * be in shareds) has each element in the low copies (apple_img / apple_smp), which are DMA'd from the set itself
 */
static bool pvr_apple_set_texstate_low(const pco_data *data, const struct pvr_descriptor_set_layout *sl,
                                       unsigned ds)
{
   const pco_descriptor_set_data *d = &data->common.desc_sets[ds];
   for (unsigned b = 0; b < sl->binding_count && b < d->binding_count; b++) {
      if (!d->bindings || !d->bindings[b].used)
         continue;
      const VkDescriptorType t = sl->bindings[b].type;
      if (t == VK_DESCRIPTOR_TYPE_MUTABLE_EXT) /* its type is known when written only */
         return false;
      const bool smp = t == VK_DESCRIPTOR_TYPE_SAMPLER || t == VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
      const bool img = t == VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER || t == VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE ||
                       t == VK_DESCRIPTOR_TYPE_STORAGE_IMAGE || t == VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER ||
                       t == VK_DESCRIPTOR_TYPE_STORAGE_TEXEL_BUFFER || t == VK_DESCRIPTOR_TYPE_INPUT_ATTACHMENT;
      for (unsigned e = 0; e < MAX2(sl->bindings[b].descriptor_count * sl->bindings[b].planes, 1) && (smp || img); e++) {
         bool hs = !smp, hi = !img;
         for (unsigned u = 0; u < data->common.apple_smp_count && !hs; u++)
            hs = data->common.apple_smp[u].set == ds && data->common.apple_smp[u].binding == b &&
                 data->common.apple_smp[u].elem == e;
         for (unsigned u = 0; u < data->common.apple_img_count && !hi; u++)
            hi = data->common.apple_img[u].set == ds && data->common.apple_img[u].binding == b &&
                 data->common.apple_img[u].elem == e;
         if (!hs || !hi)
            return false;
      }
   }
   return true;
}

/* apple-g4p: the dwords after the API's push constants a compute program reads: the group count, then the base */
static unsigned pvr_apple_wg_dwords(const pco_data *data, mesa_shader_stage stage)
{
   if (stage != MESA_SHADER_COMPUTE || !data->common.apple_num_wgs)
      return 0;
   return data->cs.apple_dispatch_base ? 6 : 3;
}

static void pvr_setup_descriptors(pco_data *data,
                                  nir_shader *nir,
                                  struct vk_pipeline_layout *layout)
{
   mesa_shader_stage stage = nir->info.stage;

   data->common.shareds = ALIGN_POT(data->common.shareds, 4);

   /*
    * apple-g4p (2026-11-29): the A8 has 256 shareds; past them pco reached the descriptors through idx0, which the
    * A8 does not have (Vulkan binding_model.descriptorset_random.sets4: 342, refused 'mbyp form'). When the sets,
    * the dynamic descriptors, the push constants and a reserve would pass 256, the largest sets stay in memory: a
    * virtual range (pco_data.h PCO_APPLE_DESC_VIRT_BASE), their address in two shareds, each word read with a load
    * (pco_trans_nir.c apple_desc_ref). The sampler / image state the texture unit reads comes from its low copies
    * (apple_smp / apple_img). G4P_DESCMEM=1: every used set in memory (a test).
    */
   bool apple_mem[PVR_MAX_DESCRIPTOR_SETS] = { false };
   if (data->common.apple_desc_mem) {
      /*
       * the reserve: what is allocated after the descriptors and the push constants (system values, preamble).
       * 2026-12-07: plus the tail of this function where the shader uses it: the input-attachment and point sampler
       * states (4 dwords each, aligned to 4: up to 7) and the scratch info (3). A flat 8 left Vulkan
       * descriptorset_random.sets4.*.ialimitlow frag programs at sh256..259 through idx0 ("mbyp form"); a flat 16
       * moved a set of GLES3 texture.units.8_units.only_2d_array.5 / only_3d.5 to memory (then refused).
       * G4P_DESCRESV=n: a flat reserve.
       */
      const unsigned resv = g4p_opt(DESCRESV) ? atoi(g4p_opt(DESCRESV))
                                                   : 8 + (data->common.uses.ia_sampler ? 7 : 0) +
                                                        (data->common.uses.point_sampler ? 7 : 0) +
                                                        (data->common.scratch ? 3 : 0);
      unsigned need = data->common.shareds + resv, size[PVR_MAX_DESCRIPTOR_SETS] = { 0 };
      bool ok[PVR_MAX_DESCRIPTOR_SETS] = { false };
      for (unsigned ds = 0; ds < layout->set_count; ++ds) {
         const struct pvr_descriptor_set_layout *sl = vk_to_pvr_descriptor_set_layout(layout->set_layouts[ds]);
         if (!sl || !data->common.desc_sets[ds].used)
            continue;
         size[ds] = sl->size / sizeof(uint32_t);
         ok[ds] = pvr_apple_set_texstate_low(data, sl, ds);
         need += size[ds] + sl->dynamic_buffer_count * sizeof(struct pvr_buffer_descriptor) / sizeof(uint32_t) +
                 (data->common.desc_sets[ds].apple_dyn ? 4 : 0);
      }
      if (data->common.push_consts.used > 0) {
         unsigned pc = 0;
         for (unsigned u = 0; u < layout->push_range_count; ++u)
            if (mesa_to_vk_shader_stage(stage) & layout->push_ranges[u].stageFlags)
               pc = MAX2(pc, layout->push_ranges[u].offset + layout->push_ranges[u].size);
         /*
          * 2026-12-19: a known count is what gets allocated (below): a geometry program's rasterization VS uses
          * the geometry stage's ranges, which the vertex stage's flags miss (GLES3.1 opaque_type_indexing.sampler
          * geometry: 50 dwords not counted, the set's address at sh274 through idx0)
          */
         if (data->common.push_consts.used != ~0U)
            pc = MAX2(pc, data->common.push_consts.used * 4);
         /* compute: the workgroup count and base (the dwords before it are skipped: apple_pc_skip) */
         need += pc / 4 + pvr_apple_wg_dwords(data, stage);
      }
      while (need > 256 || g4p_opt(DESCMEM)) {
         /*
          * sets whose texture state is all in the low copies first; then (the stage does not fit in any case: it
          * would be refused) the others, whose samples of uncopied state are then refused alone
          */
         unsigned big = ~0U;
         for (unsigned pass = 0; pass < 2 && big == ~0U; pass++)
            for (unsigned ds = 0; ds < layout->set_count; ++ds)
               if (!apple_mem[ds] && (ok[ds] || (pass && need > 256)) && size[ds] > 2 &&
                   (big == ~0U || size[ds] > size[big]))
                  big = ds;
         if (big == ~0U)
            break;
         apple_mem[big] = true;
         need -= size[big] - 2;
         if (g4p_opt(WSIDBG) || g4p_opt(SHDBG))
            mesa_loge("apple-g4p: stage %d descriptor set %u (%u dwords) kept in memory", stage, big, size[big]);
      }
      if (g4p_opt(SHDBG))
         mesa_loge("apple-g4p: stage %d shareds estimate %u (before the descriptors %u)", stage, need,
                   data->common.shareds);
   }

   /* Allocate shareds for the descriptors. */
   for (unsigned desc_set = 0; desc_set < layout->set_count; ++desc_set) {
      const struct pvr_descriptor_set_layout *set_layout =
         vk_to_pvr_descriptor_set_layout(layout->set_layouts[desc_set]);
      if (!set_layout)
         continue;
      const unsigned desc_set_size_dw = set_layout->size / sizeof(uint32_t);
      pco_descriptor_set_data *desc_set_data =
         &data->common.desc_sets[desc_set];
      pco_range *desc_set_range = &desc_set_data->range;

      assert(!(set_layout->size % sizeof(uint32_t)));

      /* If the descriptor set isn't for this stage or is unused, skip it. */
      if (!pvr_set_for_stage(set_layout, stage, desc_set_data->used))
         continue;

      if (!desc_set_data->used)
         continue;

      if (apple_mem[desc_set]) {
         desc_set_range->start = PCO_APPLE_DESC_VIRT_BASE + desc_set * PCO_APPLE_DESC_VIRT_SPAN;
         desc_set_range->count = desc_set_size_dw;
         assert(desc_set_size_dw <= PCO_APPLE_DESC_VIRT_SPAN);
      } else {
         desc_set_range->start = data->common.shareds;
         desc_set_range->count = desc_set_size_dw;
         data->common.shareds += desc_set_size_dw;
      }
      if (g4p_opt(SHDBG))
         mesa_loge("apple-g4p: stage %d set %u at sh%u (%u dwords)%s", stage, desc_set, desc_set_range->start,
                   desc_set_size_dw, apple_mem[desc_set] ? " in memory" : "");
      /* in memory, or read at a dynamic index (apple_dynidx): the set's address */
      if (apple_mem[desc_set] || (data->common.apple_desc_mem && desc_set_data->apple_dyn)) {
         /* + the address of the dynamic descriptors' upload when the set has any (two more) */
         const unsigned n = set_layout->dynamic_buffer_count ? 4 : 2;
         data->common.shareds = ALIGN_POT(data->common.shareds, 2);
         desc_set_data->apple_addr = (pco_range){ .start = data->common.shareds, .count = n };
         data->common.shareds += n;
      }

      for (unsigned binding = 0; binding < set_layout->binding_count;
           ++binding) {
         const struct pvr_descriptor_set_layout_binding *layout_binding =
            &set_layout->bindings[binding];
         pco_binding_data *binding_data = &desc_set_data->bindings[binding];

         /* Skip dynamic buffer bindings. */
         if (layout_binding->offset == ~0)
            continue;

         binding_data->range = (pco_range){
            .start = desc_set_range->start +
                     (layout_binding->offset / sizeof(uint32_t)),
            .count =
               (layout_binding->stride * layout_binding->descriptor_count) /
               sizeof(uint32_t),
            .stride = layout_binding->stride / MAX2(layout_binding->planes, 1) / sizeof(uint32_t), /* no planes: an unused binding */
         };
      }
   }

   /* apple-g4p (9.60): uniform buffer contents for the fragment shader's constant-offset loads */
   /*
    * 2026-11-27: a buffer that would take the shareds past 256 (the sampler / image copies are already counted: they
    * come first) less a reserve for what is allocated after it stays in memory (fragment loads work since
    * 2026-11-27, vertex ones always did). GLES3 texture.units 8_units: 192 uniform dwords + 64 for the samplers
    * reached sh377 through an index register ("bbyp0bm_imm32 (60) not encodable").
    */
   const unsigned ubo_reserve = 16; /* allocated after the buffers: dynamic descriptors, preamble, system values */
   for (unsigned desc_set = 0; desc_set < layout->set_count; ++desc_set) {
      pco_descriptor_set_data *desc_set_data = &data->common.desc_sets[desc_set];
      for (unsigned binding = 0; binding < desc_set_data->binding_count; ++binding) {
         pco_binding_data *binding_data = &desc_set_data->bindings[binding];
         if (!data->common.apple_fs_ubo || !binding_data->apple_ubo_dw)
            continue;
         if (data->common.shareds + binding_data->apple_ubo_dw * MAX2(binding_data->apple_ubo_elems, 1) + ubo_reserve >
                256) {
            if (g4p_opt(WSIDBG))
               mesa_loge("apple-g4p: uniform buffer %u.%u (%u dwords) left in memory: %u shareds + %u reserved",
                         desc_set, binding, binding_data->apple_ubo_dw, data->common.shareds, ubo_reserve);
            binding_data->apple_ubo_dw = 0;
            continue;
         }
         binding_data->apple_ubo = (pco_range){
            .start = data->common.shareds,
            .count = binding_data->apple_ubo_dw * MAX2(binding_data->apple_ubo_elems, 1),
         };
         data->common.shareds += binding_data->apple_ubo.count;
      }
   }

   /* Allocate shareds for the dynamic descriptors. */
   for (unsigned desc_set = 0; desc_set < layout->set_count; ++desc_set) {
      const struct pvr_descriptor_set_layout *set_layout =
         vk_to_pvr_descriptor_set_layout(layout->set_layouts[desc_set]);
      if (!set_layout)
         continue;
      const unsigned desc_set_dynamic_size_dw =
         (set_layout->dynamic_buffer_count *
          sizeof(struct pvr_buffer_descriptor)) /
         sizeof(uint32_t);
      pco_descriptor_set_data *desc_set_data =
         &data->common.desc_sets[desc_set];
      pco_range *desc_set_dynamic_range = &desc_set_data->dynamic_range;

      if (!desc_set_dynamic_size_dw)
         continue;

      /* If the descriptor set isn't for this stage or is unused, skip it. */
      if (!pvr_set_for_stage(set_layout, stage, desc_set_data->used))
         continue;

      if (!desc_set_data->used)
         continue;

      desc_set_dynamic_range->start = data->common.shareds;
      desc_set_dynamic_range->count = desc_set_dynamic_size_dw;
      data->common.shareds += desc_set_dynamic_size_dw;

      for (unsigned binding = 0; binding < set_layout->binding_count;
           ++binding) {
         const struct pvr_descriptor_set_layout_binding *layout_binding =
            &set_layout->bindings[binding];
         pco_binding_data *binding_data = &desc_set_data->bindings[binding];

         /* Skip non-dynamic bindings. */
         if (layout_binding->dynamic_buffer_idx == ~0)
            continue;

         binding_data->range = (pco_range){
            .start = desc_set_dynamic_range->start +
                     ((layout_binding->dynamic_buffer_idx *
                       sizeof(struct pvr_buffer_descriptor)) /
                      sizeof(uint32_t)),
            .count =
               (layout_binding->stride * layout_binding->descriptor_count) /
               sizeof(uint32_t),
            .stride = layout_binding->stride / sizeof(uint32_t),
         };
      }
   }

   if (data->common.push_consts.used > 0) {
      unsigned count = data->common.push_consts.used;

      if (count == ~0U) {
         count = 0;
         for (unsigned u = 0; u < layout->push_range_count; ++u) {
            VkPushConstantRange *range = &layout->push_ranges[u];
            if (!(mesa_to_vk_shader_stage(stage) & range->stageFlags))
               continue;

            count = MAX2(count, range->offset + range->size);
         }

         assert(!(count % 4));
         count = count / 4;
         /* apple-g4p: the workgroup count after the API's push constants (9.69) */
         if (pvr_apple_wg_dwords(data, stage)) {
            /*
             * 2026-11-28: no API push constants: only these dwords are DMA'd and allocated, the range
             * starting where the skipped ones would be (GLES3.1 opaque_type_indexing compute: 274 shareds, 242)
             */
            count = PVR_APPLE_NUM_WGS_OFFSET / 4 + pvr_apple_wg_dwords(data, stage);
         }
         /*
          * 2027-01-01: and whatever constant-offset reads lie past the API's ranges (the driver's own blocks after
          * them: poly's tessellation compute with a dynamically indexed API push constant read past its 35 words;
          * trans_load_common_store asserted)
          */
         count = MAX2(count, data->common.push_consts.apple_const_end);
      }
      if (pvr_apple_wg_dwords(data, stage) &&
          count == PVR_APPLE_NUM_WGS_OFFSET / 4 + pvr_apple_wg_dwords(data, stage) &&
          data->common.shareds >= PVR_APPLE_NUM_WGS_OFFSET / 4) {
         unsigned api = 0;
         for (unsigned u = 0; u < layout->push_range_count; ++u)
            if (mesa_to_vk_shader_stage(stage) & layout->push_ranges[u].stageFlags)
               api = MAX2(api, layout->push_ranges[u].offset + layout->push_ranges[u].size);
         if (!api)
            data->common.apple_pc_skip = PVR_APPLE_NUM_WGS_OFFSET / 4;
      }

      data->common.push_consts.range = (pco_range){
         .start = data->common.shareds - data->common.apple_pc_skip,
         .count = count,
      };
      if (g4p_opt(XFBDBG))
         mesa_loge("g4p: stage %d push constants: used %u -> shareds %u + %u", stage, data->common.push_consts.used,
                   data->common.push_consts.range.start, count);

      data->common.shareds += count - data->common.apple_pc_skip;
   }

   if (data->common.uses.point_sampler && !data->common.point_sampler.count) {
      data->common.shareds = ALIGN_POT(data->common.shareds, 4);
      data->common.point_sampler = (pco_range){
         .start = data->common.shareds,
         .count = ROGUE_NUM_TEXSTATE_DWORDS,
      };

      data->common.shareds += ROGUE_NUM_TEXSTATE_DWORDS;
   }

   if (data->common.uses.ia_sampler && !data->common.ia_sampler.count) {
      data->common.shareds = ALIGN_POT(data->common.shareds, 4);
      data->common.ia_sampler = (pco_range){
         .start = data->common.shareds,
         .count = ROGUE_NUM_TEXSTATE_DWORDS,
      };

      data->common.shareds += ROGUE_NUM_TEXSTATE_DWORDS;
   }

   if (true || data->common.spilled_temps) {
      data->common.spill_info = (pco_range){
         .start = data->common.shareds,
         .count = 3,
      };

      data->common.shareds += 3;
   }

   if (data->common.scratch) {
      data->common.scratch_info = (pco_range){
         .start = data->common.shareds,
         .count = 3,
      };

      data->common.shareds += 3;
   }
}

static void
pvr_preprocess_shader_data(pco_data *data,
                           nir_shader *nir,
                           const void *pCreateInfo,
                           struct vk_pipeline_layout *layout,
                           const struct vk_graphics_pipeline_state *state,
                           struct usc_mrt_setup *mrt_setup)
{
   const VkGraphicsPipelineCreateInfo *pGraphicsCreateInfo = pCreateInfo;

   switch (nir->info.stage) {
   case MESA_SHADER_VERTEX: {
      const VkPipelineVertexInputStateCreateInfo *const vertex_input_state =
         pGraphicsCreateInfo->pVertexInputState;

      pvr_init_vs_attribs(data, vertex_input_state);
      break;
   }

   case MESA_SHADER_FRAGMENT: {
      if (pGraphicsCreateInfo->renderPass) {
         VK_FROM_HANDLE(pvr_render_pass, pass, pGraphicsCreateInfo->renderPass);
         const struct pvr_render_subpass *const subpass =
            &pass->subpasses[pGraphicsCreateInfo->subpass];
         const struct pvr_renderpass_hw_map *subpass_map =
            &pass->hw_setup->subpass_map[pGraphicsCreateInfo->subpass];
         const struct pvr_renderpass_hwsetup_subpass *hw_subpass =
            &pass->hw_setup->renders[subpass_map->render]
                .subpasses[subpass_map->subpass];

         pvr_init_fs_outputs(data, pass, subpass, hw_subpass);
         pvr_init_fs_input_attachments(data, pass, subpass, hw_subpass);
         /*
          * apple-g4p (2026-12-07): a depth replicated into a colour target (z_replicate) by a shader that writes no
          * depth: the replicated value is the fragment's z, read here (gl_FragCoord.z) while the varyings and
          * system values are still to be allocated (pco_nir_pvfio.c z_replicate runs after that and had no source:
          * "z replicate without a depth source", Vulkan renderpass*.formats.*depth* / rasterization_order_attachment_
          * access). Not a depth write: no late Z, per-sample depth kept.
          */
         if (pvr_apple_f16_outputs && data->fs.z_replicate != ~0u &&
             !(nir->info.outputs_written & BITFIELD64_BIT(FRAG_RESULT_DEPTH)) &&
             !nir_find_variable_with_location(nir, nir_var_shader_out, data->fs.z_replicate)) {
            nir_function_impl *impl = nir_shader_get_entrypoint(nir);
            nir_builder b = nir_builder_at(nir_after_impl(impl));
            nir_variable *v =
               nir_create_variable_with_location(nir, nir_var_shader_out, data->fs.z_replicate, glsl_float_type());
            nir_store_var(&b, v, nir_channel(&b, nir_load_frag_coord(&b), 2), 0x1);
            nir_progress(true, impl, nir_metadata_none);
            /* as pco_preprocess_nir does for the shader's own reads: gl_FragCoord as the position varying */
            const struct nir_lower_sysvals_to_varyings_options fc = { .frag_coord = true };
            nir_lower_sysvals_to_varyings(nir, &fc);
            /* window-space position: not perspective-divided (as pco_nir_pvfio.c lower_isp_fb sets it) */
            nir_variable *pos = nir_find_variable_with_location(nir, nir_var_shader_in, VARYING_SLOT_POS);
            if (pos)
               pos->data.interpolation = INTERP_MODE_NOPERSPECTIVE;
            nir_shader_gather_info(nir, impl);
         }
      } else {
         pvr_init_fs_outputs_mrt(data, state->rp, mrt_setup);
         pvr_init_fs_input_attachments_mrt(data, state->rp, state->ial, mrt_setup);
      }

      pvr_init_fs_blend(data, state->cb, pGraphicsCreateInfo->renderPass ? NULL : state->cal);
      pvr_init_fs_tile_buffers(data);

      data->fs.uses.alpha_to_coverage = false;
      if (state->ms)
         data->fs.uses.alpha_to_coverage = state->ms->alpha_to_coverage_enable;
      /*
       * apple-g4p (2026-12-26): enabled dynamically: the program has it and reads the fs meta bit (multisample
       * a2c_with_a2one.dynamic_a2c*, extended_dynamic_state *_alpha_to_coverage_enable: it was compiled without).
       * Not with a dynamic sample count, as the sample mask below.
       */
      const bool apple_dyn_samples = BITSET_TEST(state->dynamic, MESA_VK_DYNAMIC_MS_RASTERIZATION_SAMPLES);
      if (state->ms && !apple_dyn_samples &&
          BITSET_TEST(state->dynamic, MESA_VK_DYNAMIC_MS_ALPHA_TO_COVERAGE_ENABLE))
         data->fs.uses.alpha_to_coverage = true;

      data->fs.uses.apple_alpha_to_one =
         state->ms &&
         (BITSET_TEST(state->dynamic, MESA_VK_DYNAMIC_MS_ALPHA_TO_ONE_ENABLE) ? !apple_dyn_samples
                                                                              : state->ms->alpha_to_one_enable);

      /* apple-g4p (2026-12-15): see pco_fs_data.uses.apple_sample_mask */
      data->fs.uses.apple_sample_mask = false;
      /*
       * not with a dynamic sample count (Zink's pipelines: every GLES fragment program would carry the feedback and
       * lose the opaque pass): those keep ignoring the mask, as before
       */
      if (state->ms && !BITSET_TEST(state->dynamic, MESA_VK_DYNAMIC_MS_RASTERIZATION_SAMPLES)) {
         const unsigned ns = MAX2(state->ms->rasterization_samples, 1);
         if (BITSET_TEST(state->dynamic, MESA_VK_DYNAMIC_MS_SAMPLE_MASK))
            data->fs.uses.apple_sample_mask = true;
         else
            data->fs.uses.apple_sample_mask = (state->ms->sample_mask & BITFIELD_MASK(ns)) != BITFIELD_MASK(ns);
      }

      if (BITSET_TEST(state->dynamic, MESA_VK_DYNAMIC_CB_COLOR_WRITE_ENABLES) ||
          (state->cb && state->cb->color_write_enables !=
                           BITFIELD_MASK(MESA_VK_MAX_COLOR_ATTACHMENTS))) {
         data->fs.meta_present.color_write_enable = true;
      }

      if (state->ms)
         nir->info.fs.uses_sample_shading |= state->ms->sample_shading_enable;

      /* TODO: push consts, dynamic state, etc. */
      break;
   }

   case MESA_SHADER_COMPUTE: {
      break;
   }

   default:
      UNREACHABLE("");
   }

   pvr_init_descriptors(data, nir, layout);

   /* TODO: common things, like large constants being put into shareds. */
}

static void pvr_postprocess_shader_data(pco_data *data,
                                        nir_shader *nir,
                                        const void *pCreateInfo,
                                        struct vk_pipeline_layout *layout,
                                        struct usc_mrt_setup *mrt_setup)
{
   const VkGraphicsPipelineCreateInfo *pGraphicsCreateInfo = pCreateInfo;

   /*
    * apple-g4p (9.60, 9.63): the shader's sampler states first, in four-dword slots from shared 0 (the sample's
    * sampler field: slot 0..11); up to twelve distinct ones at constant indices, else none
    */
   data->common.apple_smp_count = 0;
   data->common.apple_img_count = 0;
   /* 9.63: vertex shaders too (terrain's height map: a vertex texture) */
   /*
    * compute too: its descriptor sets put sampler states past sh60, beyond the sample's
    * sampler field (Vulkan binding_model / robustness2 compute samples refused: sampler at sh64 / sh72)
    */
   const bool cs_low = nir->info.stage == MESA_SHADER_COMPUTE && pvr_apple_f16_outputs;
   if ((((nir->info.stage == MESA_SHADER_FRAGMENT || nir->info.stage == MESA_SHADER_VERTEX) && data->common.apple_fs_ubo) ||
        cs_low)) {
      bool ok = true;
      nir_foreach_function_impl (impl, nir) {
         nir_foreach_block (block, impl) {
            nir_foreach_instr (instr, block) {
               if (instr->type != nir_instr_type_intrinsic)
                  continue;
               nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
               if (intr->intrinsic == nir_intrinsic_load_tex_state_pco) {
                  /*
                   * 9.63: an image state, copied after the sampler slots. 2026-11-28: an image that cannot be
                   * copied (dynamic index, a seventeenth) stays where its set puts it (pco_trans_nir.c looks the
                   * copies up by constant index) instead of cancelling the sampler move too (binding_model
                   * descriptorset_random: 16+ images, samplers past sh60 refused).
                   */
                  if (!nir_src_is_const(intr->src[0]))
                     continue;
                  const unsigned set = nir_intrinsic_desc_set(intr), binding = nir_intrinsic_binding(intr);
                  const unsigned elem = nir_src_as_uint(intr->src[0]);
                  bool seen = false;
                  for (unsigned u = 0; u < data->common.apple_img_count; u++)
                     seen |= data->common.apple_img[u].set == set && data->common.apple_img[u].binding == binding &&
                             data->common.apple_img[u].elem == elem;
                  if (seen)
                     continue;
                  if (data->common.apple_img_count == ARRAY_SIZE(data->common.apple_img) ||
                      set >= layout->set_count) {
                     if (set >= layout->set_count)
                        ok = false;
                     continue;
                  }
                  const struct pvr_descriptor_set_layout *sl =
                     vk_to_pvr_descriptor_set_layout(layout->set_layouts[set]);
                  if (!sl || binding >= sl->binding_count || sl->bindings[binding].offset == ~0u) {
                     ok = false;
                     continue;
                  }
                  const struct pvr_descriptor_set_layout_binding *lb = &sl->bindings[binding];
                  const unsigned u = data->common.apple_img_count++;
                  data->common.apple_img[u].set = set;
                  data->common.apple_img[u].binding = binding;
                  data->common.apple_img[u].elem = elem;
                  data->common.apple_img[u].src_dw = (lb->offset + elem * (lb->stride / lb->planes)) / 4;
                  continue;
               }
               if (intr->intrinsic != nir_intrinsic_load_smp_state_pco)
                  continue;
               if (nir_intrinsic_flags(intr) || !nir_src_is_const(intr->src[0])) {
                  if (g4p_opt(WSIDBG))
                     mesa_loge("apple-g4p: stage %d sampler state %u/%u not low: flags %#x, index %s", nir->info.stage,
                               nir_intrinsic_desc_set(intr), nir_intrinsic_binding(intr), nir_intrinsic_flags(intr),
                               nir_src_is_const(intr->src[0]) ? "constant" : "dynamic");
                  ok = false;
                  continue;
               }
               const unsigned set = nir_intrinsic_desc_set(intr), binding = nir_intrinsic_binding(intr);
               const unsigned elem = nir_src_as_uint(intr->src[0]);
               bool seen = false;
               for (unsigned u = 0; u < data->common.apple_smp_count; u++)
                  seen |= data->common.apple_smp[u].set == set && data->common.apple_smp[u].binding == binding &&
                          data->common.apple_smp[u].elem == elem;
               if (seen)
                  continue;
               /*
                * 2026-11-28: pco's own point / input-attachment samplers (set PCO_POINT_SAMPLER / PCO_IA_SAMPLER,
                * pco_trans_nir.c places them) are not moved, and no longer cancel moving the others
                */
               if (set == PCO_POINT_SAMPLER || set == PCO_IA_SAMPLER)
                  continue;
               if (set >= layout->set_count) {
                  ok = false;
                  continue;
               }
               if (data->common.apple_smp_count == ARRAY_SIZE(data->common.apple_smp)) {
                  /*
                   * 9.63: the sample addresses sixteen four-dword sampler slots (brkosebay's multi-image form: W0
                   * bits 15:14 and W2 bits 10:9; 12 until 2026-11-27); a seventeenth or later shares the last
                   */
                  pvr_g4p_not_done("more than sixteen sampler states in a shader: the extra ones share the last");
                  continue;
               }
               const struct pvr_descriptor_set_layout *sl =
                  vk_to_pvr_descriptor_set_layout(layout->set_layouts[set]);
               if (!sl || binding >= sl->binding_count || sl->bindings[binding].offset == ~0u) {
                  ok = false;
                  continue;
               }
               const struct pvr_descriptor_set_layout_binding *lb = &sl->bindings[binding];
               unsigned dw = (lb->offset + elem * (lb->stride / lb->planes)) / 4;
               if (lb->type == VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER)
                  dw += ROGUE_NUM_TEXSTATE_DWORDS + PCO_IMAGE_META_COUNT;
               const unsigned u = data->common.apple_smp_count++;
               data->common.apple_smp[u].set = set;
               data->common.apple_smp[u].binding = binding;
               data->common.apple_smp[u].elem = elem;
               data->common.apple_smp[u].src_dw = dw;
            }
         }
      }
      if (g4p_opt(WSIDBG) && !cs_low)
         mesa_loge("apple-g4p: stage %d samplers low: ok %d, %u shareds before, %u samplers, %u images", nir->info.stage,
                   ok, data->common.shareds, data->common.apple_smp_count, data->common.apple_img_count);
      for (unsigned u = 0; g4p_opt(WSIDBG) && u < data->common.apple_smp_count; u++)
         mesa_loge("apple-g4p:   low sampler %u: %u/%u[%u] from dword %u", u, data->common.apple_smp[u].set,
                   data->common.apple_smp[u].binding, data->common.apple_smp[u].elem, data->common.apple_smp[u].src_dw);
      if (g4p_opt(WSIDBG) && cs_low)
         mesa_loge("apple-g4p: compute samplers low: ok %d, %u shareds before, %u samplers, %u images", ok,
                   data->common.shareds, data->common.apple_smp_count, data->common.apple_img_count);
      if ((!ok || data->common.shareds) && data->common.apple_smp_count && g4p_opt(WSIDBG))
         mesa_loge("apple-g4p: stage %d samplers not moved low (%s, %u shareds before)", nir->info.stage,
                   ok ? "ok" : "more than four or dynamic", data->common.shareds);
      if (!ok || data->common.shareds)
         data->common.apple_smp_count = data->common.apple_img_count = 0;
      for (unsigned u = 0; u < data->common.apple_smp_count; u++)
         data->common.apple_smp[u].start = 4 * u;
      /*
       * 2026-11-28: pco's point / input-attachment samplers (image loads, texelFetch, subpass loads) in the next
       * sampler slots, so the sample reaches them: allocated last (pvr_setup_descriptors) they landed past sh255 in
       * descriptor-heavy shaders (binding_model descriptorset_random: index-register accesses, refused).
       */
      unsigned slot = data->common.apple_smp_count;
      if (ok && !data->common.shareds) {
         if (data->common.uses.point_sampler && slot < 16)
            data->common.point_sampler = (pco_range){ .start = 4 * slot++, .count = ROGUE_NUM_TEXSTATE_DWORDS };
         if (data->common.uses.ia_sampler && slot < 16)
            data->common.ia_sampler = (pco_range){ .start = 4 * slot++, .count = ROGUE_NUM_TEXSTATE_DWORDS };
      }
      /*
       * 2026-12-07: up to 31 image copies (was 16): the sample's image field reaches sh124, 32 four-dword slots with
       * the samplers'; capped so they also fit the PDS buffer list (64: the sets and their dynamic ranges, the
       * samplers, these, the uniform-buffer copies) with room to spare. The rest stay in their sets as before
       * (Vulkan descriptorset_random.sets4 *.sampledimglow: 17+ images, the rest refused at sh132..210: "smp").
       */
      {
         const unsigned field_max = slot < 32 ? 32 - slot : 0;
         /* 2026-12-30: the layout's sets (2 words each), not the limit (8 since then) */
         const unsigned pds_max = 64 - MIN2(64u, 2 * MAX2(layout->set_count, 4u) + data->common.apple_smp_count + 16);
         unsigned img_max = MIN2(field_max, pds_max);
         if (data->common.apple_img_count > img_max)
            data->common.apple_img_count = img_max;
      }
      /*
       * 2026-12-27: the descriptor PDS program takes PVR_APPLE_PDS_MAX_DMAS DMAs, not 64. Where that is short, two
       * states eight dwords apart in a set come with one DMA of twelve, the four between them in a slot of their own
       * (descriptorset_random.sets4.noarray *.outimgtexlow: 22 and 23 images, 43 and 45 DMAs, device lost). The
       * number is an estimate from above, the uniform buffers' copies are only known later.
       */
      unsigned dmas = data->common.apple_smp_count + data->common.apple_img_count + 5;
      for (unsigned ds = 0; ds < layout->set_count; ds++) {
         const struct pvr_descriptor_set_layout *sl = vk_to_pvr_descriptor_set_layout(layout->set_layouts[ds]);
         if (!sl || !pvr_set_for_stage(sl, nir->info.stage, data->common.desc_sets[ds].used))
            continue;
         dmas += 1 + (sl->dynamic_buffer_count > 0);
         for (unsigned b = 0; b < sl->binding_count; b++)
            if (sl->bindings[b].type == VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER ||
                sl->bindings[b].type == VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC ||
                sl->bindings[b].type == VK_DESCRIPTOR_TYPE_MUTABLE_EXT /* may hold one */)
               dmas += sl->bindings[b].descriptor_count;
      }
      unsigned join = dmas > PVR_APPLE_PDS_MAX_DMAS ? dmas - PVR_APPLE_PDS_MAX_DMAS : 0;
      join = MIN2(join, slot + data->common.apple_img_count < 32 ? 32 - slot - data->common.apple_img_count : 0);
      unsigned first = 0; /* the state whose DMA the last one came with */
      for (unsigned u = 0; u < data->common.apple_img_count; u++) {
         const bool joined = join && u && data->common.apple_img[u].set == data->common.apple_img[u - 1].set &&
                             data->common.apple_img[u].src_dw == data->common.apple_img[u - 1].src_dw + 8;
         if (joined) {
            join--;
            slot++;
            data->common.apple_img[first].dma_dw += 8;
         } else {
            first = u;
         }
         data->common.apple_img[u].dma_dw = joined ? 0 : ROGUE_NUM_TEXSTATE_DWORDS;
         data->common.apple_img[u].start = 4 * (slot + u);
      }
      data->common.shareds += 4 * (slot + data->common.apple_img_count);
   }

   if (data->common.uses.preamble) {
      if (g4p_opt(SHDBG))
         mesa_loge("apple-g4p: stage %d preamble at sh%u (%u dwords)", nir->info.stage, data->common.shareds,
                   data->common.preamble.count);
      data->common.preamble.start = data->common.shareds;
      data->common.shareds += data->common.preamble.count;
   }

   switch (nir->info.stage) {
   case MESA_SHADER_VERTEX: {
      pvr_alloc_vs_sysvals(data, nir);
      pvr_alloc_vs_attribs(data, nir);
      pvr_alloc_vs_varyings(data, nir);
      break;
   }

   case MESA_SHADER_FRAGMENT: {
      pvr_alloc_fs_sysvals(data, nir);
      pvr_alloc_fs_varyings(data, nir);

      if (pGraphicsCreateInfo->renderPass) {
         VK_FROM_HANDLE(pvr_render_pass, pass, pGraphicsCreateInfo->renderPass);
         const struct pvr_render_subpass *const subpass =
            &pass->subpasses[pGraphicsCreateInfo->subpass];
         const struct pvr_renderpass_hw_map *subpass_map =
            &pass->hw_setup->subpass_map[pGraphicsCreateInfo->subpass];
         const struct pvr_renderpass_hwsetup_subpass *hw_subpass =
            &pass->hw_setup->renders[subpass_map->render]
                .subpasses[subpass_map->subpass];
         pvr_setup_fs_outputs(data, nir, subpass, hw_subpass);
         pvr_setup_fs_input_attachments(data, nir, subpass, hw_subpass);
      } else {
         pvr_setup_fs_outputs_mrt(data, nir, mrt_setup);
         pvr_setup_fs_input_attachments_mrt(data, nir, mrt_setup);
      }

      pvr_setup_fs_blend(data);
      pvr_setup_fs_tile_buffers(data);
      pvr_setup_fs_sample_locations(data);

      /* TODO: push consts, blend consts, dynamic state, etc. */
      break;
   }

   case MESA_SHADER_COMPUTE: {
      pvr_alloc_cs_sysvals(data, nir);
      pvr_alloc_cs_shmem(data, nir);
      break;
   }

   default:
      UNREACHABLE("");
   }

   pvr_setup_descriptors(data, nir, layout);

   /* TODO: common things, like large constants being put into shareds. */
}

static void pvr_early_init_shader_data(pco_data *data,
                                       nir_shader *nir,
                                       const void *pCreateInfo,
                                       struct pvr_device *const device)
{
   const VkGraphicsPipelineCreateInfo *pGraphicsCreateInfo = pCreateInfo;

   /* 2026-12-29: robustness2's features imply the checks too (rob2-ckc: none were made, BIF faults) */
   data->common.robust_buffer_access = pvr_robust_buffers(device);
   data->common.robust_buffer_access2 = device->vk.enabled_features.robustBufferAccess2;
   data->common.robust_image_access =
      device->vk.enabled_features.robustImageAccess || device->vk.enabled_features.robustImageAccess2;
   data->common.robust_image_access2 = device->vk.enabled_features.robustImageAccess2;
   /*
    * apple-g4p (2026-12-21): VK_EXT_pipeline_robustness. Zink asks for none in GL contexts that are not robust; the
    * bounds checks cost the glperf compute kernel 5 registers and ~40 instructions per store. The pipeline's
    * structure, then the stage's (a per-stage one overrides).
    */
   if (pCreateInfo) {
      const VkBaseInStructure *ci = pCreateInfo;
      const VkPipelineRobustnessCreateInfoEXT *rs =
         vk_find_struct_const(ci->pNext, PIPELINE_ROBUSTNESS_CREATE_INFO_EXT);
      if (ci->sType == VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO) {
         const VkPipelineRobustnessCreateInfoEXT *srs = vk_find_struct_const(
            ((const VkComputePipelineCreateInfo *)pCreateInfo)->stage.pNext, PIPELINE_ROBUSTNESS_CREATE_INFO_EXT);
         if (srs)
            rs = srs;
      } else if (ci->sType == VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO) {
         const VkShaderStageFlagBits stage = mesa_to_vk_shader_stage(nir->info.stage);
         for (uint32_t i = 0; i < pGraphicsCreateInfo->stageCount; i++) {
            if (pGraphicsCreateInfo->pStages[i].stage != stage)
               continue;
            const VkPipelineRobustnessCreateInfoEXT *srs =
               vk_find_struct_const(pGraphicsCreateInfo->pStages[i].pNext, PIPELINE_ROBUSTNESS_CREATE_INFO_EXT);
            if (srs)
               rs = srs;
            break;
         }
      }
      if (rs) {
         const bool dflt = pvr_robust_buffers(device);
         const VkPipelineRobustnessBufferBehaviorEXT b[2] = { rs->storageBuffers, rs->uniformBuffers };
         bool robust = false;
         for (unsigned i = 0; i < 2; i++)
            robust |= b[i] == VK_PIPELINE_ROBUSTNESS_BUFFER_BEHAVIOR_DEVICE_DEFAULT_EXT
                         ? dflt
                         : b[i] != VK_PIPELINE_ROBUSTNESS_BUFFER_BEHAVIOR_DISABLED_EXT;
         data->common.robust_buffer_access = robust;
         bool robust2 = false;
         for (unsigned i = 0; i < 2; i++)
            robust2 |= b[i] == VK_PIPELINE_ROBUSTNESS_BUFFER_BEHAVIOR_DEVICE_DEFAULT_EXT
                          ? device->vk.enabled_features.robustBufferAccess2
                          : b[i] == VK_PIPELINE_ROBUSTNESS_BUFFER_BEHAVIOR_ROBUST_BUFFER_ACCESS_2_EXT;
         data->common.robust_buffer_access2 = robust2;
         if (rs->images != VK_PIPELINE_ROBUSTNESS_IMAGE_BEHAVIOR_DEVICE_DEFAULT_EXT) {
            data->common.robust_image_access = rs->images != VK_PIPELINE_ROBUSTNESS_IMAGE_BEHAVIOR_DISABLED_EXT;
            data->common.robust_image_access2 = rs->images == VK_PIPELINE_ROBUSTNESS_IMAGE_BEHAVIOR_ROBUST_IMAGE_ACCESS_2_EXT;
         }
      }
   }

   data->common.null_descriptor = device->vk.enabled_features.nullDescriptor;
   /*
    * apple-g4p (2026-11-28): null texture / image descriptors guarded in the shader for Vulkan applications
    * (robustness2: 7 crashes gone, +4 passes) but not for Zink, which enables nullDescriptor for GL and whose shaders
    * lost cases to the guards' registers (GLES3 / GLES3.1 quick -2 each). G4P_NULLGUARD=1: for Zink too;
    */
   {
      const char *eng = device->vk.physical->instance->app_info.engine_name;
      const bool zink = eng && !strcmp(eng, "mesa zink");
      data->common.apple_null_tex_guard = g4p_opt(NULLGUARD) || !zink;
      /*
       * 2026-12-26: storage images bounds-checked without robustImageAccess for GL, where an access past the level does
       * nothing / gives zero (pco_nir.c); for Vulkan applications it is undefined, and the checks cost registers
       * (robustness2 ...storage_image.no_fmt_qual.null_descriptor.*.frag refused).
       */
      data->common.apple_image_oob = zink;
   }

   data->common.image_2d_view_of_3d =
      device->vk.enabled_features.image2DViewOf3D;

   data->common.image_sliced_view_of_3d =
      device->vk.enabled_features.imageSlicedViewOf3D;

   switch (nir->info.stage) {
   case MESA_SHADER_VERTEX:
   case MESA_SHADER_FRAGMENT: {
      VK_FROM_HANDLE(pvr_render_pass, pass, pGraphicsCreateInfo->renderPass);
      if (pass) {
         data->common.multiview = pass->multiview_enabled;
      } else {
         const VkPipelineRenderingCreateInfo *ri =
            vk_find_struct_const(pGraphicsCreateInfo->pNext,
                                 PIPELINE_RENDERING_CREATE_INFO);
         if (ri)
            data->common.multiview = !!ri->viewMask;
         else
            data->common.multiview = false;
      }

      nir_foreach_variable_with_modes (var, nir, nir_var_system_value) {
         if (var->data.location == SYSTEM_VALUE_VIEW_INDEX) {
            data->common.multiview = true;
            break;
         }
      }

      break;
   }

   case MESA_SHADER_COMPUTE:
      break;

   default:
      UNREACHABLE("Unsupported stage.");
   }
}

static void pvr_xfb_sort_outputs(const nir_xfb_info *const xfb_info,
                                 uint32_t *const indices)
{
   for (uint32_t i = 0; i < xfb_info->output_count; i++)
      indices[i] = i;

   for (uint32_t i = 1; i < xfb_info->output_count; i++) {
      const uint32_t key = indices[i];
      const nir_xfb_output_info *const key_out = &xfb_info->outputs[key];
      uint32_t j = i;

      while (j > 0) {
         const nir_xfb_output_info *const prev =
            &xfb_info->outputs[indices[j - 1]];

         if (prev->buffer < key_out->buffer ||
             (prev->buffer == key_out->buffer &&
              prev->offset <= key_out->offset)) {
            break;
         }

         indices[j] = indices[j - 1];
         j--;
      }

      indices[j] = key;
   }
}

static bool
pvr_xfb_output_is_contiguous(const nir_xfb_info *const xfb_info,
                             const struct pvr_xfb_varying *const run,
                             const nir_xfb_output_info *const output,
                             uint32_t out_reg_start)
{
   const uint32_t out_reg_count = util_bitcount(output->component_mask);

   /* Must target the same capture buffer. */
   if (run->xfb_buffer != output->buffer)
      return false;

   /* Must be the next vertex register. */
   if (run->register_start + run->register_count != out_reg_start)
      return false;

   /* Must be the next dword in the capture buffer. */
   if (run->xfb_offset + PVR_DW_TO_BYTES(run->register_count) != output->offset)
      return false;

   /* Must share the stride the varying was started with. */
   if (run->xfb_stride != xfb_info->buffers[run->xfb_buffer].stride)
      return false;

   /* The combined varying must still fit within the buffer stride. */
   if (run->register_count + out_reg_count > run->xfb_stride / sizeof(uint32_t))
      return false;

   return true;
}

static uint32_t
pvr_xfb_build_varyings(const struct pvr_graphics_pipeline *const gfx_pipeline,
                       const nir_xfb_info *const xfb_info,
                       const uint32_t *const indices,
                       struct pvr_xfb_varying *const varyings)
{
   const nir_xfb_output_info *const first = &xfb_info->outputs[indices[0]];
   const pco_range *const vs_varyings = gfx_pipeline->vs_data.vs.varyings;
   struct pvr_xfb_varying run;
   uint32_t varying_count = 0;

   assert(first->location < ARRAY_SIZE(gfx_pipeline->vs_data.vs.varyings));

   run = (struct pvr_xfb_varying){
      .register_start =
         vs_varyings[first->location].start + first->component_offset,
      .register_count = util_bitcount(first->component_mask),
      .xfb_buffer = first->buffer,
      .xfb_offset = first->offset,
      .xfb_stride = xfb_info->buffers[first->buffer].stride,
   };

   for (uint32_t i = 1; i < xfb_info->output_count; i++) {
      const nir_xfb_output_info *const out = &xfb_info->outputs[indices[i]];
      uint32_t out_reg_start;

      assert(out->location < ARRAY_SIZE(gfx_pipeline->vs_data.vs.varyings));

      out_reg_start = vs_varyings[out->location].start + out->component_offset;

      if (pvr_xfb_output_is_contiguous(xfb_info, &run, out, out_reg_start)) {
         run.register_count += util_bitcount(out->component_mask);
         continue;
      }

      varyings[varying_count++] = run;

      run = (struct pvr_xfb_varying){
         .register_start = out_reg_start,
         .register_count = util_bitcount(out->component_mask),
         .xfb_buffer = out->buffer,
         .xfb_offset = out->offset,
         .xfb_stride = xfb_info->buffers[out->buffer].stride,
      };
   }

   varyings[varying_count++] = run;

   return varying_count;
}

static void pvr_xfb_group_varyings(struct pvr_xfb_shader_state *xfb_state,
                                   uint32_t varying_count)
{
   uint32_t group_count = 0;

   uint32_t i = 0;
   while (i < varying_count) {
      uint32_t cur_buf = xfb_state->varyings[i].xfb_buffer;

      /* Count varyings in this buffer group. */
      uint32_t group_size = 0;
      while (i < varying_count &&
             xfb_state->varyings[i].xfb_buffer == cur_buf) {
         group_size++;
         i++;
      }

      assert(group_count < ARRAY_SIZE(xfb_state->group_varying_count));
      xfb_state->group_varying_count[group_count] = group_size;
      group_count++;
   }

   xfb_state->buffer_group_count = group_count;
}

static VkResult pvr_pipeline_xfb_shader_state_init(
   struct pvr_device *device,
   struct pvr_graphics_pipeline *const gfx_pipeline,
   const VkAllocationCallbacks *const allocator)
{
   struct pvr_xfb_shader_state *const pipeline_xfb_state =
      &gfx_pipeline->shader_state.xfb_shader_state;
   const nir_xfb_info *const xfb_info = gfx_pipeline->vs_data.vs.xfb_info;
   const uint32_t cache_line_size =
      pvr_get_slc_cache_line_size(&device->pdevice->dev_info);
   struct pvr_xfb_shader_state new_state = { 0 };
   VkResult result;

   if (xfb_info) {
      assert(xfb_info->streams_written <= PVR_XFB_MAX_STREAMS);

      if (xfb_info->output_count) {
         uint32_t *sorted_indices;

         new_state.varyings =
            vk_alloc2(&device->vk.alloc,
                      allocator,
                      xfb_info->output_count * sizeof(*new_state.varyings),
                      8U,
                      VK_SYSTEM_ALLOCATION_SCOPE_OBJECT);
         if (!new_state.varyings)
            return VK_ERROR_OUT_OF_HOST_MEMORY;

         sorted_indices =
            vk_alloc2(&device->vk.alloc,
                      allocator,
                      xfb_info->output_count * sizeof(*sorted_indices),
                      8U,
                      VK_SYSTEM_ALLOCATION_SCOPE_COMMAND);
         if (!sorted_indices) {
            result = VK_ERROR_OUT_OF_HOST_MEMORY;
            goto err_free_xfb_state;
         }

         pvr_xfb_sort_outputs(xfb_info, sorted_indices);

         new_state.varying_count = pvr_xfb_build_varyings(gfx_pipeline,
                                                          xfb_info,
                                                          sorted_indices,
                                                          new_state.varyings);

         vk_free2(&device->vk.alloc, allocator, sorted_indices);
      }

      for (uint32_t i = 0; i < ARRAY_SIZE(new_state.buffer_strides); i++) {
         if (xfb_info->buffers_written & BITFIELD_BIT(i))
            new_state.buffer_strides[i] = xfb_info->buffers[i].stride;
      }

      pvr_xfb_group_varyings(&new_state, new_state.varying_count);

      result = pvr_bo_suballoc(&device->suballoc_general,
                               sizeof(new_state.buffer_strides),
                               cache_line_size,
                               true,
                               &new_state.counter_buffer_offsets);
      if (result != VK_SUCCESS)
         goto err_free_xfb_state;
   }

   result = pvr_bo_suballoc(&device->suballoc_general,
                            sizeof(VkDrawIndirectCommand),
                            cache_line_size,
                            true,
                            &new_state.indirect_byte_count);
   if (result != VK_SUCCESS)
      goto err_free_xfb_state;

   *pipeline_xfb_state = new_state;

   return VK_SUCCESS;

err_free_xfb_state:
   pvr_bo_suballoc_free(new_state.indirect_byte_count);
   pvr_bo_suballoc_free(new_state.counter_buffer_offsets);
   vk_free2(&device->vk.alloc, allocator, new_state.varyings);

   return result;
}

static bool pvr_build_fs_passthrough(bool no_fragment_shader,
                                     const struct pvr_device_info *dev_info)
{
   bool is_arch_rogue = dev_info->ident.arch == PVR_DEVICE_ARCH_ROGUE;

   return is_arch_rogue && no_fragment_shader;
}


/*
 * apple-g4p (2026-12-02): geometry shader / tessellation emulation (src/poly, poly/pvr_poly.c), measurement only (M1
 * of re/GPU-GS-TESS-PLAN.md): every program is compiled and A8-encoded as the driver would (pco, the encoder's retry
 * with fewer temporaries) and one line logged per program:
 *    g4p polycheck: <kind> <name>: encoded | refused (<first refusal>) | crash (signal n), temps / spills / bytes
 * Each program is compiled in a forked child: poly's passes and pco assert or abort on forms nobody has lowered yet,
 * and a measurement must not take the application down. Nothing is uploaded or dispatched.
 */
static void pvr_poly_compile_report(struct pvr_device *device,
                                    const VkGraphicsPipelineCreateInfo *ci,
                                    const struct vk_graphics_pipeline_state *state,
                                    struct vk_pipeline_layout *layout,
                                    nir_shader *nir,
                                    const char *kind,
                                    const char *name)
{
   pco_ctx *pco_ctx = device->pdevice->pco_ctx;
   void *mem_ctx = ralloc_context(NULL);
   pco_data data = { 0 };
   pco_shader *s;
   unsigned retries = 0;

   ralloc_steal(mem_ctx, nir);
   pvr_early_init_shader_data(&data, nir, ci, device);
   pco_preprocess_nir(pco_ctx, nir, &data);
   pvr_preprocess_shader_data(&data, nir, ci, layout, state, NULL);
   if (layout->set_count) {
      const struct lower_ycbcr_state ycbcr_state = {
         .set_layout_count = layout->set_count,
         .set_layouts = layout->set_layouts,
      };
      NIR_PASS(_, nir, nir_pvr_lower_ycbcr_tex, lookup_ycbcr_conversion, &ycbcr_state);
   }
   /* G4P_POLYNIR=1: the program as pco takes it (and as it leaves pco_postprocess_nir) */
   if (g4p_opt(POLYNIR)) {
      fprintf(stderr, "g4p polycheck: %s %s NIR:\n", kind, name);
      nir_print_shader(nir, stderr);
   }
   pco_lower_nir(pco_ctx, nir, &data);
   pco_postprocess_nir(pco_ctx, nir, &data);
   if (g4p_opt(POLYNIR))
      nir_print_shader(nir, stderr);
   pvr_postprocess_shader_data(&data, nir, ci, layout, NULL);

   /* apple-g4p (2026-12-02): vectors spill in the emulation's compute programs too; G4P_POLY_NOVECSPILL=1: not */
   pco_apple_vecspill_cs = !g4p_opt(POLY_NOVECSPILL);
   pco_apple_refusal[0] = 0;
   s = pco_trans_nir(pco_ctx, nir, &data, mem_ctx);
   if (!s) {
      mesa_loge("g4p polycheck: %s %s: not translated", kind, name);
      ralloc_free(mem_ctx);
      return;
   }
   pco_process_ir(pco_ctx, s);
   pco_encode_ir(pco_ctx, s);
   char first[sizeof(pco_apple_refusal)];
   memcpy(first, pco_apple_refusal, sizeof(first));
   if (device->ws->features.apple_usc && pco_shader_data(s)->common.apple_stub &&
       pco_shader_data(s)->common.apple_b1_refused) {
      pco_apple_no_b1 = true; /* as the emulation's compile (bank 3's budget) */
      ralloc_free(s);
      s = pco_trans_nir(pco_ctx, nir, &data, mem_ctx);
      if (s) {
         pco_process_ir(pco_ctx, s);
         pco_encode_ir(pco_ctx, s);
      }
      if (!s) {
         pco_apple_no_b1 = false;
         mesa_loge("g4p polycheck: %s %s: not translated (bank 3)", kind, name);
         ralloc_free(mem_ctx);
         return;
      }
   }
   for (unsigned cut = 4; device->ws->features.apple_usc && pco_shader_data(s)->common.apple_stub &&
                          pco_shader_data(s)->common.apple_spill_rounds <= pvr_apple_retry_rounds() && cut <= 8 &&
                          !g4p_opt(NORETRY);
        cut += 4) {
      pco_apple_temp_cut = cut;
      pco_apple_refusal[0] = 0;
      ralloc_free(s);
      s = pco_trans_nir(pco_ctx, nir, &data, mem_ctx);
      if (s) {
         pco_process_ir(pco_ctx, s);
         pco_encode_ir(pco_ctx, s);
      }
      pco_apple_temp_cut = 0;
      retries++;
      if (!s) {
         pco_apple_no_b1 = false;
         mesa_loge("g4p polycheck: %s %s: not translated (retry)", kind, name);
         ralloc_free(mem_ctx);
         return;
      }
   }

   pco_apple_no_b1 = false;
   const pco_data *d = pco_shader_data(s);
   if (d->common.apple_stub)
      mesa_loge("g4p polycheck: %s %s: refused (%s) last (%s), temps %u, spilled %u, spill rounds %u, retries %u", kind,
                name, first[0] ? first : "?", pco_apple_refusal[0] ? pco_apple_refusal : "?", d->common.temps,
                d->common.spilled_temps, d->common.apple_spill_rounds, retries);
   else
      mesa_loge("g4p polycheck: %s %s: encoded, temps %u, spilled %u, spill rounds %u, retries %u, %u bytes", kind, name,
                d->common.temps, d->common.spilled_temps, d->common.apple_spill_rounds, retries,
                pco_shader_binary_size(s));
   pco_apple_vecspill_cs = false;
   ralloc_free(mem_ctx);
}

/* runs @fn(@arg, k) in a child; the child writes the program's kind and name to @fd first */
typedef bool (*pvr_poly_child_fn)(void *arg, unsigned k, int fd);

static void pvr_poly_fork_each(void *arg, pvr_poly_child_fn fn, const char *what)
{
   for (unsigned k = 0; k < 64; k++) {
      int fds[2];
      char buf[160] = { 0 };

      fflush(stdout);
      fflush(stderr);
      if (pipe(fds))
         return;
      pid_t pid = fork();
      if (pid < 0) {
         close(fds[0]);
         close(fds[1]);
         return;
      }
      if (!pid) {
         close(fds[0]);
         bool more = fn(arg, k, fds[1]);
         fflush(stdout);
         fflush(stderr);
         _exit(more ? 0 : 3);
      }
      close(fds[1]);
      ssize_t n = 0, r;
      while (n < (ssize_t)sizeof(buf) - 1 && (r = read(fds[0], buf + n, sizeof(buf) - 1 - n)) > 0)
         n += r;
      close(fds[0]);
      int status = 0;
      while (waitpid(pid, &status, 0) < 0 && errno == EINTR)
         ;
      if (WIFEXITED(status) && WEXITSTATUS(status) == 3)
         return; /* no program k */
      if (WIFSIGNALED(status) || (WIFEXITED(status) && WEXITSTATUS(status))) {
         mesa_loge("g4p polycheck: %s: crash (%s %d)", buf[0] ? buf : what,
                   WIFSIGNALED(status) ? "signal" : "exit", WIFSIGNALED(status) ? WTERMSIG(status) : WEXITSTATUS(status));
         if (!buf[0])
            return; /* before the program was built: the next ones would crash the same way */
      }
   }
}

static bool pvr_poly_kernel_child(void *arg, unsigned k, int fd)
{
   struct pvr_device *device = arg;
   struct vk_pipeline_layout layout = { 0 };
   const char *name;

   if (k >= pvr_poly_kernel_count())
      return false;
   struct pvr_poly_kernel_info info;
   struct pvr_poly_kernel_spec spec = { 0 };
   nir_shader *nir = pvr_poly_build_kernel(k, &spec, &name, &info);
   dprintf(fd, "kernel %s", name);
   close(fd);
   if (!nir) {
      mesa_loge("g4p polycheck: kernel %s: not built (pvr_poly.cl)", name);
      return true;
   }
   if (info.scratch_B)
      mesa_loge("g4p polycheck: kernel %s: scratch %u bytes per workgroup, base at push constant %u, %u push bytes",
                name, info.scratch_B, info.scratch_pc, info.push_B);
   pvr_poly_compile_report(device, NULL, NULL, &layout, nir, "kernel", name);
   return true;
}

/* G4P_POLYCHECK=1: compile and encode every driver kernel of the emulation, once a process (device creation) */
void PVR_PER_ARCH(poly_check_kernels)(struct pvr_device *device)
{
   static bool done;

   /* G4P_POLYPREBUILD=name[:mode,partitioning,points]: that driver kernel compiled into the prebuilt directory */
   const char *pre = g4p_opt(POLYPREBUILD);
   if (pre && pre[0] && !done) {
      char name[64];
      unsigned m, pa, pt;
      struct pvr_poly_kernel_spec spec = { 0 };
      snprintf(name, sizeof(name), "%s", pre);
      char *colon = strchr(name, ':');
      if (colon) {
         *colon = 0;
         if (sscanf(colon + 1, "%u,%u,%u", &m, &pa, &pt) == 3 && m < 2 && pa < 3)
            spec = (struct pvr_poly_kernel_spec){ .on = true, .mode = m, .partitioning = pa, .points = !!pt };
      }
      done = true;
      const struct pvr_compute_pipeline *cp = PVR_PER_ARCH(apple_poly_kernel)(device, name, &spec, NULL);
      mesa_loge("g4p polyprebuild: %s: %s", pre, cp ? "ok" : "FAILED");
      return;
   }

   if (done || !g4p_opt(POLYCHECK))
      return;
   done = true;
   pvr_poly_fork_each(device, pvr_poly_kernel_child, "kernel");
}

static void pvr_poly_layout_all_stages(const struct vk_pipeline_layout *src,
                                       struct vk_pipeline_layout *layout,
                                       struct pvr_descriptor_set_layout sets[MESA_VK_MAX_DESCRIPTOR_SETS])
{
   *layout = *src;
   for (unsigned i = 0; i < layout->set_count; i++) {
      if (!layout->set_layouts[i])
         continue;
      sets[i] = *vk_to_pvr_descriptor_set_layout(layout->set_layouts[i]);
      sets[i].stage_flags = ~0u;
      layout->set_layouts[i] = &sets[i].vk;
   }
   for (unsigned i = 0; i < layout->push_range_count; i++)
      layout->push_ranges[i].stageFlags = VK_SHADER_STAGE_ALL;
}

/*
 * apple-g4p (2026-12-02, M3 of re/GPU-GS-TESS-PLAN.md): G4P_POLYGS=1 creates geometry pipelines (no tessellation)
 * for real: the VS as compute and the GS main program become compute programs of the pipeline
 * (pvr_apple_poly_pipeline, dispatched before the render by pvr_arch_cmd_buffer.c pvr_apple_poly_draw), poly's rast
 * VS replaces the vertex shader and the FS reads gl_PrimitiveID from the slot the rast VS writes it to.
 */
static void pvr_poly_pipeline_destroy(struct pvr_device *device,
                                      const VkAllocationCallbacks *allocator,
                                      struct pvr_graphics_pipeline *gfx_pipeline)
{
   struct pvr_apple_poly_pipeline *p = gfx_pipeline->apple_poly;

   if (!p)
      return;
   struct pvr_compute_pipeline *cps[] = { p->vs, p->gs, p->gs_count, p->tcs, p->tes };
   for (unsigned i = 0; i < ARRAY_SIZE(cps); i++) {
      if (!cps[i])
         continue;
      pvr_pds_descriptor_program_destroy(device, allocator, &cps[i]->descriptor_state);
      pvr_bo_suballoc_free(cps[i]->shader_state.shader_bo);
      pvr_pipeline_destroy_shader_data(&cps[i]->cs_data, false);
      vk_free2(&device->vk.alloc, allocator, cps[i]);
   }
   vk_free2(&device->vk.alloc, allocator, p);
   gfx_pipeline->apple_poly = NULL;
}

/* a compute variant (VS as compute, GS main) compiled, A8-encoded (with the encoder's retry) and uploaded */
/* a compiled (or prebuilt) emulation compute program: uploaded, its PDS program made */
static VkResult pvr_poly_compute_create(struct pvr_device *device,
                                        const VkAllocationCallbacks *allocator,
                                        struct vk_pipeline_layout *layout,
                                        struct pvr_graphics_pipeline *gfx_pipeline,
                                        const char *kind,
                                        const pco_data *data,
                                        const void *bin,
                                        unsigned bin_size,
                                        struct pvr_compute_pipeline **out)
{
   const uint32_t cache_line_size = pvr_get_slc_cache_line_size(&device->pdevice->dev_info);
   VkResult result;

   struct pvr_compute_pipeline *cp =
      vk_zalloc2(&device->vk.alloc, allocator, sizeof(*cp), 8, VK_SYSTEM_ALLOCATION_SCOPE_OBJECT);
   if (!cp)
      return vk_error(device, VK_ERROR_OUT_OF_HOST_MEMORY);
   /* not an API object: the graphics pipeline's layout (not referenced), destroyed with it */
   cp->base.type = PVR_PIPELINE_TYPE_COMPUTE;
   cp->base.layout = gfx_pipeline ? gfx_pipeline->base.layout : layout;
   memcpy(&cp->cs_data, data, sizeof(*data));
   cp->cs_data.common.apple_wg_ids = NULL; /* compile-time only */

   if (device->ws->features.apple_usc && cp->cs_data.common.apple_stub && !gfx_pipeline) {
      /* a driver kernel (pvr_arch_apple_poly_kernel): not usable */
      pvr_pipeline_destroy_shader_data(&cp->cs_data, false);
      vk_free2(&device->vk.alloc, allocator, cp);
      return VK_ERROR_INITIALIZATION_FAILED;
   }
   if (device->ws->features.apple_usc && cp->cs_data.common.apple_stub) {
      gfx_pipeline->apple_stub = true;
      if (g4p_opt(WSIDBG) || g4p_opt(POLYDBG))
         mesa_loge("g4p poly: pipeline %p %s is the stand-in (draws skipped)", (void *)gfx_pipeline, kind);
   }

   result = pvr_gpu_upload_usc(device, bin, bin_size, cache_line_size, &cp->shader_state.shader_bo);
   if (result == VK_SUCCESS) {
      result = pvr_pds_descriptor_program_create_and_upload(device, allocator, layout, MESA_SHADER_COMPUTE,
                                                            &cp->cs_data, &cp->descriptor_state, NULL);
      if (result != VK_SUCCESS)
         pvr_bo_suballoc_free(cp->shader_state.shader_bo);
   }
   if (result != VK_SUCCESS) {
      pvr_pipeline_destroy_shader_data(&cp->cs_data, false);
      vk_free2(&device->vk.alloc, allocator, cp);
      return result;
   }
   if (g4p_opt(POLYDBG))
      mesa_loge("g4p poly: pipeline %p %s: %u bytes, temps %u, shareds %u, spilled %u%s", (void *)gfx_pipeline, kind,
                bin_size, cp->cs_data.common.temps, cp->cs_data.common.shareds, cp->cs_data.common.spilled_temps,
                cp->cs_data.common.apple_stub ? ", refused" : "");
   *out = cp;
   return VK_SUCCESS;
}

/* pvr_poly_compile_compute's result copied here when set (a driver kernel to store, pvr_poly_prebuilt_store) */
struct pvr_poly_compiled {
   pco_data data;
   void *bin;
   unsigned bin_size;
   struct pvr_poly_kernel_info info; /* prebuilt kernels: the argument layout */
};
static __thread struct pvr_poly_compiled *pvr_poly_capture;

static VkResult pvr_poly_compile_compute(struct pvr_device *device,
                                         const VkAllocationCallbacks *allocator,
                                         const VkGraphicsPipelineCreateInfo *ci,
                                         struct vk_pipeline_layout *layout,
                                         struct pvr_graphics_pipeline *gfx_pipeline,
                                         nir_shader *nir,
                                         const char *kind,
                                         struct pvr_compute_pipeline **out)
{
   pco_ctx *pco_ctx = device->pdevice->pco_ctx;
   void *mem_ctx = ralloc_context(NULL);
   pco_data data = { 0 };
   VkResult result;

   ralloc_steal(mem_ctx, nir);
   pvr_early_init_shader_data(&data, nir, ci, device);
   /* the emulation's grids are patched in linear (pvr_apple_grid_patch: KERNEL3 only) */
   pco_apple_no_wg3d = true;
   pco_preprocess_nir(pco_ctx, nir, &data);
   pco_apple_no_wg3d = false;
   pvr_preprocess_shader_data(&data, nir, ci, layout, NULL, NULL);
   if (layout->set_count) {
      const struct lower_ycbcr_state ycbcr_state = {
         .set_layout_count = layout->set_count,
         .set_layouts = layout->set_layouts,
      };
      NIR_PASS(_, nir, nir_pvr_lower_ycbcr_tex, lookup_ycbcr_conversion, &ycbcr_state);
   }
   if (g4p_opt(POLYNIR)) {
      fprintf(stderr, "g4p poly: pipeline %p %s NIR:\n", (void *)gfx_pipeline, kind);
      nir_print_shader(nir, stderr);
   }
   pco_lower_nir(pco_ctx, nir, &data);
   pco_postprocess_nir(pco_ctx, nir, &data);
   pvr_postprocess_shader_data(&data, nir, ci, layout, NULL);
   if (g4p_opt(POLYNIR)) {
      fprintf(stderr, "g4p poly: pipeline %p %s NIR after pco:\n", (void *)gfx_pipeline, kind);
      nir_print_shader(nir, stderr);
   }

   /* vectors spill in the emulation's compute programs (as G4P_POLYCHECK measures them); G4P_POLY_NOVECSPILL=1: not */
   pco_apple_vecspill_cs = !g4p_opt(POLY_NOVECSPILL);
   pco_shader *cs = pco_trans_nir(pco_ctx, nir, &data, mem_ctx);
   if (cs) {
      pco_process_ir(pco_ctx, cs);
      pco_encode_ir(pco_ctx, cs);
   }
   /* 2026-12-21: bank 1 refused it: compiled again for bank 3's budget, the cuts below with it (as compute pipelines) */
   if (cs && device->ws->features.apple_usc && pco_shader_data(cs)->common.apple_stub &&
       pco_shader_data(cs)->common.apple_b1_refused) {
      pco_apple_no_b1 = true;
      ralloc_free(cs);
      cs = pco_trans_nir(pco_ctx, nir, &data, mem_ctx);
      if (cs) {
         pco_process_ir(pco_ctx, cs);
         pco_encode_ir(pco_ctx, cs);
      }
   }
   for (unsigned cut = 4; cs && device->ws->features.apple_usc && pco_shader_data(cs)->common.apple_stub &&
                          pco_shader_data(cs)->common.apple_spill_rounds <= pvr_apple_retry_rounds() && cut <= 8 &&
                          !g4p_opt(NORETRY);
        cut += 4) {
      pco_apple_temp_cut = cut;
      ralloc_free(cs);
      cs = pco_trans_nir(pco_ctx, nir, &data, mem_ctx);
      if (cs) {
         pco_process_ir(pco_ctx, cs);
         pco_encode_ir(pco_ctx, cs);
      }
      pco_apple_temp_cut = 0;
   }
   pco_apple_no_b1 = false;
   pco_apple_vecspill_cs = false;
   if (!cs) {
      ralloc_free(mem_ctx);
      return VK_ERROR_INITIALIZATION_FAILED;
   }
   if (pvr_apple_stub_refused(device, cs)) {
      ralloc_free(mem_ctx);
      return VK_ERROR_INITIALIZATION_FAILED;
   }
   if (pvr_poly_capture) {
      pvr_poly_capture->data = *pco_shader_data(cs);
      pvr_poly_capture->bin_size = pco_shader_binary_size(cs);
      pvr_poly_capture->bin = malloc(pvr_poly_capture->bin_size);
      if (pvr_poly_capture->bin)
         memcpy(pvr_poly_capture->bin, pco_shader_binary_data(cs), pvr_poly_capture->bin_size);
   }
   if (gfx_pipeline)
      pvr_capture_code(pvr_poly_code_id(kind), pco_shader_data(cs), pco_shader_binary_data(cs),
                       pco_shader_binary_size(cs));
   result = pvr_poly_compute_create(device, allocator, layout, gfx_pipeline, kind, pco_shader_data(cs),
                                    pco_shader_binary_data(cs), pco_shader_binary_size(cs), out);
   ralloc_free(mem_ctx);
   return result;
}

/* the layout of the driver kernels: no descriptor sets, arguments in push constants */
static struct vk_pipeline_layout pvr_apple_poly_kernel_layout;

/*
 * apple-g4p (2026-12-04): prebuilt driver kernels. A compiled kernel (its pco_data and A8 code) is a file named by its
 * key in a directory, by default pvr_poly_kernels/ next to the driver (G4P_POLYKERNELS=dir: another one). The key
 * hashes the sources the kernel is made from (PVR_POLY_COMPILER_HASH, made at build time: its OpenCL, poly, NIR,
 * SPIR-V, pco, this file), its name and variant and the layout of pco_data: a kernel made from other sources is never
 * loaded. A kernel not found is compiled and stored there
 * (if writable), so it is compiled once; tools/shim/poly-prebuild.sh fills the directory on the laptop beforehand
 * (the tessellators take minutes on the phone). G4P_POLYKERNELS=0: neither loaded nor stored.
 */
#define PVR_POLY_PREBUILT_MAGIC 0x4b503447u /* "G4PK" */
#define PVR_POLY_PREBUILT_VERSION 2u

struct pvr_poly_prebuilt_header {
   uint32_t magic, version, data_size, bin_size;
   uint32_t push_B, scratch_B, scratch_pc; /* struct pvr_poly_kernel_info */
   uint32_t pad;
};

static const char *pvr_poly_prebuilt_dir(void)
{
   static char dir[4096];
   static bool init;

   if (!init) {
      init = true;
      const char *env = g4p_opt(POLYKERNELS);
      Dl_info info;
      if (env && !strcmp(env, "0")) {
         dir[0] = 0;
      } else if (env && env[0]) {
         snprintf(dir, sizeof(dir), "%s", env);
      } else if (dladdr((void *)pvr_poly_prebuilt_dir, &info) && info.dli_fname) {
         const char *slash = strrchr(info.dli_fname, '/');
         if (slash)
            snprintf(dir, sizeof(dir), "%.*s/pvr_poly_kernels", (int)(slash - info.dli_fname), info.dli_fname);
      }
   }
   return dir[0] ? dir : NULL;
}

static int pvr_poly_strcmp(const void *a, const void *b)
{
   return strcmp(*(const char *const *)a, *(const char *const *)b);
}

static void pvr_poly_prebuilt_key(const char *name, unsigned spec, char hex[BLAKE3_HEX_LEN])
{
   struct mesa_blake3 ctx;
   blake3_hash h;
   const uint32_t layout[2] = { PVR_POLY_PREBUILT_VERSION, sizeof(pco_data) };

   _mesa_blake3_init(&ctx);
   _mesa_blake3_update(&ctx, PVR_POLY_COMPILER_HASH, strlen(PVR_POLY_COMPILER_HASH));
   _mesa_blake3_update(&ctx, layout, sizeof(layout));
   _mesa_blake3_update(&ctx, name, strlen(name) + 1);
   _mesa_blake3_update(&ctx, &spec, sizeof(spec));
   /*
    * the compiler's debug / experiment switches change the code: every G4P_* / PCO_* variable set is part of the key
    * (an experiment never loads, or leaves behind, the default build's kernels), but those that do not reach a driver
    * kernel's compile
    */
   static const char *const benign[] = {
      "G4P_POLYDBG", "G4P_POLYKERNELS", "G4P_POLYPREBUILD", "G4P_POLYTESS", "G4P_NOPOLYTESS", "G4P_POLYCHECK", "G4P_POLYDUMP", "G4P_POLYNIR", "G4P_POLYNIRDUMP", "G4P_WSIDBG", "G4P_RENDERLOG", "G4P_NOTDONELOG",
      "G4P_BOTRACE", "G4P_SYNCDBG", "G4P_DEBUG", "G4P_CODEDUMP", "G4P_VSATOM", "G4P_FSATOM", "G4P_NOPOLYGS",
      "G4P_TESSDUMP", "G4P_REFUSEPIPE", "G4P_REFUSEABORT", "G4P_TESSSKIP", "G4P_TESSBATCH", "G4P_SPILLGROUPS", "G4P_CSTEMPSMIN", "G4P_MULTIVP", "G4P_INT64", "G4P_INT16", "G4P_F16", "G4P_F64", "G4P_NOF64", "G4P_NOINT64", "G4P_TESPASSALL", "G4P_TESSHEAPMB", "G4P_TESSGSOWNMB",
   };
   extern char **environ;
   const char *vars[256];
   unsigned nvars = 0;
   for (char **e = environ; e && *e && nvars < ARRAY_SIZE(vars); e++) {
      if (strncmp(*e, "G4P_", 4) && strncmp(*e, "PCO_", 4))
         continue;
      const size_t n = strcspn(*e, "=");
      bool skip = false;
      for (unsigned i = 0; i < ARRAY_SIZE(benign) && !skip; i++)
         skip = strlen(benign[i]) == n && !strncmp(*e, benign[i], n);
      if (!skip)
         vars[nvars++] = *e;
   }
   qsort(vars, nvars, sizeof(vars[0]), pvr_poly_strcmp);
   for (unsigned i = 0; i < nvars; i++)
      _mesa_blake3_update(&ctx, vars[i], strlen(vars[i]) + 1);
   _mesa_blake3_final(&ctx, h);
   _mesa_blake3_format(hex, h);
}

/* the prebuilt kernel @hex, NULL if none (or not of this layout) */
static bool pvr_poly_prebuilt_load(const char *hex, struct pvr_poly_compiled *c)
{
   const char *dir = pvr_poly_prebuilt_dir();
   char path[4096 + BLAKE3_HEX_LEN + 8];
   struct pvr_poly_prebuilt_header hdr;
   bool ok = false;

   if (!dir)
      return false;
   snprintf(path, sizeof(path), "%s/%s.bin", dir, hex);
   FILE *f = fopen(path, "rb");
   if (!f)
      return false;
   if (fread(&hdr, sizeof(hdr), 1, f) == 1 && hdr.magic == PVR_POLY_PREBUILT_MAGIC &&
       hdr.version == PVR_POLY_PREBUILT_VERSION && hdr.data_size == sizeof(pco_data) && hdr.bin_size &&
       hdr.bin_size < (64u << 20)) {
      c->bin = malloc(hdr.bin_size);
      c->bin_size = hdr.bin_size;
      c->info.push_B = hdr.push_B;
      c->info.scratch_B = hdr.scratch_B;
      c->info.scratch_pc = hdr.scratch_pc;
      ok = c->bin && fread(&c->data, sizeof(c->data), 1, f) == 1 && fread(c->bin, hdr.bin_size, 1, f) == 1;
      if (!ok) {
         free(c->bin);
         c->bin = NULL;
      }
   }
   fclose(f);
   return ok;
}

static void pvr_poly_prebuilt_store(const char *hex, const struct pvr_poly_compiled *c)
{
   const char *dir = pvr_poly_prebuilt_dir();
   char path[4096 + BLAKE3_HEX_LEN + 8], tmp[sizeof(path) + 16];
   const struct pvr_poly_prebuilt_header hdr = {
      PVR_POLY_PREBUILT_MAGIC,
      PVR_POLY_PREBUILT_VERSION,
      sizeof(pco_data),
      c->bin_size,
      c->info.push_B,
      c->info.scratch_B,
      c->info.scratch_pc,
      0,
   };
   pco_data data = c->data;

   if (!dir || !c->bin)
      return;
   data.common.apple_wg_ids = NULL;
   mkdir(dir, 0755);
   snprintf(path, sizeof(path), "%s/%s.bin", dir, hex);
   snprintf(tmp, sizeof(tmp), "%s.%d", path, (int)getpid());
   FILE *f = fopen(tmp, "wb");
   if (!f)
      return;
   const bool ok = fwrite(&hdr, sizeof(hdr), 1, f) == 1 && fwrite(&data, sizeof(data), 1, f) == 1 &&
                   fwrite(c->bin, c->bin_size, 1, f) == 1;
   if (fclose(f) == 0 && ok && rename(tmp, path) == 0)
      return;
   unlink(tmp);
}

const struct pvr_compute_pipeline *PVR_PER_ARCH(apple_poly_kernel)(struct pvr_device *device, const char *name,
                                                                   const struct pvr_poly_kernel_spec *spec,
                                                                   struct pvr_poly_kernel_info *info)
{
   unsigned k = 0;
   for (; k < pvr_poly_kernel_count() && strcmp(pvr_poly_kernel_name(k), name); k++)
      ;
   if (k >= pvr_poly_kernel_count() || k >= ARRAY_SIZE(device->apple_poly_kernels))
      return NULL;
   const unsigned s = pvr_poly_kernel_spec_index(spec);
   STATIC_ASSERT(ARRAY_SIZE(device->apple_poly_kernels[0]) == PVR_POLY_KERNEL_SPECS);

   simple_mtx_lock(&device->apple_poly_kernel_mtx);
   if (!device->apple_poly_kernels[k][s] && !device->apple_poly_kernel_failed[k][s]) {
      const char *built_name;
      struct pvr_poly_kernel_info ki = { 0 };
      struct pvr_poly_compiled c = { 0 };
      char hex[BLAKE3_HEX_LEN];
      VkResult result = VK_ERROR_INITIALIZATION_FAILED;
      const int64_t t0 = os_time_get_nano();

      pvr_poly_prebuilt_key(name, s, hex);
      if (pvr_poly_prebuilt_load(hex, &c)) {
         ki = c.info;
         result = pvr_poly_compute_create(device, NULL, &pvr_apple_poly_kernel_layout, NULL, name, &c.data, c.bin,
                                          c.bin_size, &device->apple_poly_kernels[k][s]);
         if (g4p_opt(POLYDBG))
            mesa_loge("g4p poly: kernel %s (variant %u) prebuilt %s: %u bytes", name, s, hex, c.bin_size);
      } else {
         nir_shader *nir = pvr_poly_build_kernel(k, spec, &built_name, &ki);
         if (nir) {
            c.info = ki;
            pvr_poly_capture = &c;
            result = pvr_poly_compile_compute(device, NULL, NULL, &pvr_apple_poly_kernel_layout, NULL, nir, name,
                                              &device->apple_poly_kernels[k][s]);
            pvr_poly_capture = NULL;
            if (result == VK_SUCCESS)
               pvr_poly_prebuilt_store(hex, &c);
            if (g4p_opt(POLYDBG) || os_time_get_nano() - t0 > 2000000000ll)
               mesa_loge("g4p poly: kernel %s (variant %u) compiled in %.1f s%s", name, s,
                         (os_time_get_nano() - t0) / 1e9,
                         pvr_poly_prebuilt_dir() ? "" : " (G4P_POLYKERNELS=0: not stored)");
         }
      }
      free(c.bin);
      device->apple_poly_kernel_info[k][s].push_B = ki.push_B;
      device->apple_poly_kernel_info[k][s].scratch_B = ki.scratch_B;
      device->apple_poly_kernel_info[k][s].scratch_pc = ki.scratch_pc;
      if (result != VK_SUCCESS) {
         device->apple_poly_kernel_failed[k][s] = true;
         mesa_loge("apple-g4p: poly kernel %s (variant %u) not usable on the A8", name, s);
      }
   }
   simple_mtx_unlock(&device->apple_poly_kernel_mtx);
   if (info && device->apple_poly_kernels[k][s]) {
      /* the argument layout (push bytes, scratch), from the kernel's build */
      info->push_B = device->apple_poly_kernel_info[k][s].push_B;
      info->scratch_B = device->apple_poly_kernel_info[k][s].scratch_B;
      info->scratch_pc = device->apple_poly_kernel_info[k][s].scratch_pc;
      /* the workgroup ID base is the layout's last word (pvr_poly_build_kernel) */
      info->group_base_pc = info->push_B - 4;
   }
   return device->apple_poly_kernels[k][s];
}

void PVR_PER_ARCH(apple_poly_kernels_finish)(struct pvr_device *device)
{
   for (unsigned k = 0; k < ARRAY_SIZE(device->apple_poly_kernels); k++) {
      for (unsigned s = 0; s < PVR_POLY_KERNEL_SPECS; s++) {
         struct pvr_compute_pipeline *cp = device->apple_poly_kernels[k][s];
         if (!cp)
            continue;
         pvr_pds_descriptor_program_destroy(device, NULL, &cp->descriptor_state);
         pvr_bo_suballoc_free(cp->shader_state.shader_bo);
         pvr_pipeline_destroy_shader_data(&cp->cs_data, false);
         vk_free2(&device->vk.alloc, NULL, cp);
         device->apple_poly_kernels[k][s] = NULL;
      }
   }
}

/*
 * The variants of a VS + GS pipeline: the compute ones compiled into gfx_pipeline->apple_poly, the rast VS in
 * @nir_shaders' vertex slot (the GS slot emptied), the FS's gl_PrimitiveID moved to the rast VS's slot.
 */
static VkResult pvr_poly_pipeline_build(struct pvr_device *device,
                                        const VkAllocationCallbacks *allocator,
                                        const VkGraphicsPipelineCreateInfo *ci,
                                        struct vk_pipeline_layout *layout,
                                        const struct vk_graphics_pipeline_state *state,
                                        struct pvr_graphics_pipeline *gfx_pipeline,
                                        nir_shader *nir_shaders[MESA_SHADER_STAGES],
                                        void *mem_ctx)
{
   nir_shader *stages[MESA_SHADER_STAGES] = {
      [MESA_SHADER_VERTEX] = nir_shaders[MESA_SHADER_VERTEX],
      [MESA_SHADER_TESS_CTRL] = nir_shaders[MESA_SHADER_TESS_CTRL],
      [MESA_SHADER_TESS_EVAL] = nir_shaders[MESA_SHADER_TESS_EVAL],
      [MESA_SHADER_GEOMETRY] = nir_shaders[MESA_SHADER_GEOMETRY],
   };
   struct pvr_poly_variant v[PVR_POLY_MAX_VARIANTS];
   struct pvr_poly_build_info info = { 0 };
   nir_shader *vs = NULL, *gs = NULL, *count = NULL, *rast = NULL, *tcs = NULL, *tes = NULL;
   VkResult result;

   if (BITSET_TEST(state->dynamic, MESA_VK_DYNAMIC_VI)) {
      mesa_loge("g4p poly: dynamic vertex input state is not emulated yet (M3)");
      return VK_ERROR_FEATURE_NOT_PRESENT;
   }

   const unsigned n = pvr_poly_build_variants(stages, state, v, &info);
   for (unsigned k = 0; k < n; k++) {
      ralloc_steal(mem_ctx, v[k].nir);
      if (!strcmp(v[k].kind, "vs-compute"))
         vs = v[k].nir;
      else if (!strcmp(v[k].kind, "gs-main"))
         gs = v[k].nir;
      else if (!strcmp(v[k].kind, "gs-rast-vs") || !strcmp(v[k].kind, "tes-vs"))
         rast = v[k].nir;
      else if (!strcmp(v[k].kind, "tcs"))
         tcs = v[k].nir;
      else if (!strcmp(v[k].kind, "tes-compute"))
         tes = v[k].nir;
      else if (!strcmp(v[k].kind, "gs-count"))
         count = v[k].nir;
   }
   if (info.has_tess) {
      if (!vs || !tcs || !rast || (info.tess_gs && (!tes || !info.has_gs))) {
         mesa_loge("g4p poly: pipeline %p: tessellation variants missing (vs %d tcs %d tes %d)", (void *)gfx_pipeline,
                   !!vs, !!tcs, !!rast);
         return VK_ERROR_FEATURE_NOT_PRESENT;
      }
   } else if (!vs || !gs || !rast || !info.has_gs) {
      mesa_loge("g4p poly: pipeline %p: variants missing (vs %d gs %d rast %d)", (void *)gfx_pipeline, !!vs, !!gs,
                !!rast);
      return VK_ERROR_FEATURE_NOT_PRESENT;
   }

   struct pvr_apple_poly_pipeline *p =
      vk_zalloc2(&device->vk.alloc, allocator, sizeof(*p), 8, VK_SYSTEM_ALLOCATION_SCOPE_OBJECT);
   if (!p)
      return vk_error(device, VK_ERROR_OUT_OF_HOST_MEMORY);
   gfx_pipeline->apple_poly = p;
   p->gs_mode = info.gs.mode;
   p->gs_shape = info.gs.shape;
   p->gs_max_indices = info.gs.max_indices;
   p->gs_atomic_results = info.gs_atomic_results;
   memcpy(p->gs_topology, info.gs.topology, sizeof(p->gs_topology));
   p->vs_outputs = info.vs_outputs;
   memcpy(p->vbo_slot, info.vbo_slot, sizeof(p->vbo_slot));
   p->vbo_slots = info.vbo_slots;
   p->rast_layered = info.rast_layered;
   p->rast_viewport = info.rast_viewport;
   p->xfb = info.gs.xfb;
   p->xfb_static_prims = info.gs.xfb ? info.xfb_static_prims : -1;
   p->gs_count_words = info.gs.xfb ? info.gs.count_words : 0;
   p->xfb_vpp = info.xfb_vpp;
   p->xfb_buffers = info.xfb_buffers;
   memcpy(p->xfb_stride, info.xfb_stride, sizeof(p->xfb_stride));

   p->tess = info.has_tess;
   p->tcs_out_patch_size = info.tcs_out_patch_size;
   p->tcs_stride_B = info.tcs_stride_B;
   p->tcs_patch_constants = info.tcs_patch_constants;
   p->tcs_per_vertex_outputs = info.tcs_per_vertex_outputs;
   p->tess_primitive = info.tess_primitive;
   p->tess_spacing = info.tess_spacing;
   p->tess_ccw = info.tess_ccw;
   p->tess_points = info.tess_points;
   p->tess_gs = info.tess_gs;
   p->tes_outputs = info.tes_outputs;

   result = pvr_poly_compile_compute(device, allocator, ci, layout, gfx_pipeline, vs, "vs-compute", &p->vs);
   if (result != VK_SUCCESS)
      return result;
   if (info.has_tess) {
      result = pvr_poly_compile_compute(device, allocator, ci, layout, gfx_pipeline, tcs, "tcs", &p->tcs);
      if (result != VK_SUCCESS)
         return result;
   }
   if (info.tess_gs) {
      result = pvr_poly_compile_compute(device, allocator, ci, layout, gfx_pipeline, tes, "tes-compute", &p->tes);
      if (result != VK_SUCCESS)
         return result;
   }
   if ((!info.has_tess || info.tess_gs) && !info.gs_main_empty) {
      result = pvr_poly_compile_compute(device, allocator, ci, layout, gfx_pipeline, gs, "gs-main", &p->gs);
      if (result != VK_SUCCESS)
         return result;
   }

   /* 2026-12-25: the captured primitives counted per input primitive (stream 0); without it nothing is captured */
   if (count && info.gs.xfb && p->xfb_static_prims < 0 && info.xfb_stream0) {
      result = pvr_poly_compile_compute(device, allocator, ci, layout, gfx_pipeline, count, "gs-count", &p->gs_count);
      if (result == VK_ERROR_OUT_OF_HOST_MEMORY || result == VK_ERROR_OUT_OF_DEVICE_MEMORY)
         return result;
      if (result != VK_SUCCESS)
         p->gs_count = NULL;
   }

   nir_shaders[MESA_SHADER_VERTEX] = rast;
   nir_shaders[MESA_SHADER_GEOMETRY] = NULL;
   nir_shaders[MESA_SHADER_TESS_CTRL] = NULL;
   nir_shaders[MESA_SHADER_TESS_EVAL] = NULL;
   if (nir_shaders[MESA_SHADER_FRAGMENT] && info.prim_id_slot != VARYING_SLOT_MAX)
      pvr_poly_lower_fs_primitive_id(nir_shaders[MESA_SHADER_FRAGMENT], info.prim_id_slot);
   if (nir_shaders[MESA_SHADER_FRAGMENT])
      pvr_poly_link_fs_layer(nir_shaders[MESA_SHADER_FRAGMENT]);
   /* G4P_POLYNIR=1: the rast VS and the FS as the graphics pipeline takes them */
   if (g4p_opt(POLYNIR)) {
      fprintf(stderr, "g4p poly: pipeline %p rast VS / FS NIR:\n", (void *)gfx_pipeline);
      nir_print_shader(rast, stderr);
      if (nir_shaders[MESA_SHADER_FRAGMENT])
         nir_print_shader(nir_shaders[MESA_SHADER_FRAGMENT], stderr);
   }

   if (g4p_opt(POLYDBG) || g4p_opt(WSIDBG))
      mesa_loge("g4p poly: pipeline %p: GS mode %u shape %u max_indices %u count_words %u%s %d%s, VS outputs %#" PRIx64
                ", %u vertex buffers, primitive ID slot %d, %u rast outputs as vec4%s",
                (void *)gfx_pipeline, info.gs.mode, info.gs.shape, info.gs.max_indices, info.gs.count_words,
                info.gs.xfb ? ", xfb, static primitives per input" : "", info.gs.xfb ? info.xfb_static_prims : 0,
                info.gs_main_empty ? ", main empty" : "",
                info.vs_outputs, info.vbo_slots, info.prim_id_slot == VARYING_SLOT_MAX ? -1 : (int)info.prim_id_slot,
                info.rast_outputs_unmatched, info.rast_layered ? ", layered (draws layer 0)" : "");
   return VK_SUCCESS;
}

/*
 * apple-g4p (2026-12-07): the FS's SPIR-V decorates a variable BuiltIn PrimitiveId (OpDecorate %x BuiltIn 7): a
 * scan of the words, before any NIR, to choose the geometry shader emulation for a VS + FS pipeline
 */
static bool pvr_apple_fs_spirv_reads_primitive_id(const VkGraphicsPipelineCreateInfo *ci)
{
   for (uint32_t i = 0; i < ci->stageCount; i++) {
      const VkPipelineShaderStageCreateInfo *st = &ci->pStages[i];
      if (st->stage != VK_SHADER_STAGE_FRAGMENT_BIT)
         continue;
      const uint32_t *w = NULL;
      size_t n = 0;
      VK_FROM_HANDLE(vk_shader_module, module, st->module);
      if (module && module->size) {
         w = (const uint32_t *)module->data;
         n = module->size / 4;
      } else {
         const VkShaderModuleCreateInfo *mci = vk_find_struct_const(st->pNext, SHADER_MODULE_CREATE_INFO);
         if (mci) {
            w = mci->pCode;
            n = mci->codeSize / 4;
         }
      }
      for (size_t k = 5; w && k < n;) {
         const unsigned op = w[k] & 0xffff, len = w[k] >> 16;
         if (!len)
            break;
         /* OpDecorate (71) target BuiltIn (11) PrimitiveId (7); OpMemberDecorate (72) target member BuiltIn 7 */
         if (op == 71 && len >= 4 && k + 3 < n && w[k + 2] == 11 && w[k + 3] == 7)
            return true;
         if (op == 72 && len >= 5 && k + 4 < n && w[k + 3] == 11 && w[k + 4] == 7)
            return true;
         k += len;
      }
   }
   return false;
}

/* Compiles and uploads shaders and PDS programs. */
/* an FS's gl_PrimitiveID input as 0 (no stage writes it) */
static bool pvr_apple_fs_primitive_id_zero(nir_builder *b, nir_intrinsic_instr *intr, UNUSED void *data)
{
   bool prim_id = intr->intrinsic == nir_intrinsic_load_primitive_id;
   if ((intr->intrinsic == nir_intrinsic_load_input || intr->intrinsic == nir_intrinsic_load_interpolated_input) &&
       nir_intrinsic_io_semantics(intr).location == VARYING_SLOT_PRIMITIVE_ID)
      prim_id = true;
   if (intr->intrinsic == nir_intrinsic_load_deref) {
      const nir_variable *var = nir_deref_instr_get_variable(nir_src_as_deref(intr->src[0]));
      prim_id = var && var->data.mode == nir_var_shader_in && var->data.location == VARYING_SLOT_PRIMITIVE_ID;
   }
   if (!prim_id)
      return false;
   b->cursor = nir_before_instr(&intr->instr);
   nir_def_replace(&intr->def, nir_imm_zero(b, intr->def.num_components, intr->def.bit_size));
   return true;
}

/* apple-g4p (2026-12-11): the last graphics compile of this thread failed for a refusal with border emulations */
static __thread bool pvr_apple_extras_refused;

/* a finished program: its data and A8 code */
struct pvr_code {
   const pco_data *data;
   const void *bin;
   uint32_t bin_size;
};

/* the programs' statistics and NIR for VK_KHR_pipeline_executable_properties */
static VkResult
pvr_graphics_pipeline_debug_info(struct pvr_device *const device,
                                 const VkGraphicsPipelineCreateInfo *pCreateInfo,
                                 const VkAllocationCallbacks *const allocator,
                                 struct pvr_graphics_pipeline *const gfx_pipeline,
                                 pco_shader *vs,
                                 pco_shader *fs,
                                 nir_shader *const *nir_shaders)
{
   if (pCreateInfo->flags & VK_PIPELINE_CREATE_CAPTURE_STATISTICS_BIT_KHR ||
       gfx_pipeline->base.pipeline_flags &
          VK_PIPELINE_CREATE_2_CAPTURE_STATISTICS_BIT_KHR) {
      struct pvr_stats stats = pco_get_pvr_stats(vs);
      gfx_pipeline->vs_stats = vk_zalloc2(&device->vk.alloc,
                                          allocator,
                                          sizeof(stats),
                                          8,
                                          VK_SYSTEM_ALLOCATION_SCOPE_OBJECT);

      if (!gfx_pipeline->vs_stats)
         return vk_error(device, VK_ERROR_OUT_OF_HOST_MEMORY);

      memcpy(gfx_pipeline->vs_stats, &stats, sizeof(stats));
   }

   if (pCreateInfo->flags &
          VK_PIPELINE_CREATE_CAPTURE_INTERNAL_REPRESENTATIONS_BIT_KHR ||
       gfx_pipeline->base.pipeline_flags &
          VK_PIPELINE_CREATE_2_CAPTURE_INTERNAL_REPRESENTATIONS_BIT_KHR) {
      gfx_pipeline->vs_nir_str =
         nir_shader_as_str(nir_shaders[MESA_SHADER_VERTEX], NULL);
   }

   if (!fs)
      return VK_SUCCESS;

   if (pCreateInfo->flags & VK_PIPELINE_CREATE_CAPTURE_STATISTICS_BIT_KHR ||
       gfx_pipeline->base.pipeline_flags &
          VK_PIPELINE_CREATE_2_CAPTURE_STATISTICS_BIT_KHR) {
      struct pvr_stats stats = pco_get_pvr_stats(fs);
      gfx_pipeline->fs_stats = vk_zalloc2(&device->vk.alloc,
                                          allocator,
                                          sizeof(stats),
                                          8,
                                          VK_SYSTEM_ALLOCATION_SCOPE_OBJECT);

      if (!gfx_pipeline->fs_stats)
         return vk_error(device, VK_ERROR_OUT_OF_HOST_MEMORY);

      memcpy(gfx_pipeline->fs_stats, &stats, sizeof(stats));
   }

   if (pCreateInfo->flags &
          VK_PIPELINE_CREATE_CAPTURE_INTERNAL_REPRESENTATIONS_BIT_KHR ||
       gfx_pipeline->base.pipeline_flags &
          VK_PIPELINE_CREATE_2_CAPTURE_INTERNAL_REPRESENTATIONS_BIT_KHR) {
      gfx_pipeline->fs_nir_str =
         nir_shader_as_str(nir_shaders[MESA_SHADER_FRAGMENT], NULL);
   }

   return VK_SUCCESS;
}

/* the finished programs to the GPU, and the PDS programs that start them: all that is left with cached code */
/*
 * apple-g4p (2027-01-02): a fragment program's uploaded state: its pco_data (copied to fs_data_out), the USC code,
 * the PDS coefficient, fragment and descriptor programs. The pipeline's, and its draw-time variants'.
 */
static VkResult pvr_fs_state_upload(struct pvr_device *const device,
                                    const VkAllocationCallbacks *const allocator,
                                    struct vk_pipeline_layout *layout,
                                    pco_data *vs_data,
                                    pco_data *fs_data_out,
                                    struct pvr_fragment_shader_state *fragment_state,
                                    const struct pvr_code *fs,
                                    const struct pvr_fs_inputs *fs_inputs,
                                    bool is_passthrough)
{
   const uint32_t cache_line_size = pvr_get_slc_cache_line_size(&device->pdevice->dev_info);
   VkResult result;

   pvr_fragment_state_save(fs_data_out, fragment_state, fs->data);
   fragment_state->is_passthrough = is_passthrough;

   pvr_graphics_pipeline_setup_fragment_coeff_program(&vs_data->vs, &fs_data_out->fs, fragment_state, fs_inputs);

   result = pvr_gpu_upload_usc(device, fs->bin, fs->bin_size, cache_line_size, &fragment_state->shader_bo);
   if (result != VK_SUCCESS)
      return result;

   result = pvr_pds_coeff_program_create_and_upload(device, allocator, fragment_state);
   if (result != VK_SUCCESS)
      goto err_free_fragment_bo;

   result = pvr_pds_fragment_program_create(device, allocator, fs->data, fragment_state);
   if (result != VK_SUCCESS)
      goto err_free_coeff_program;

   result = pvr_pds_descriptor_program_create_and_upload(device,
                                                         allocator,
                                                         layout,
                                                         MESA_SHADER_FRAGMENT,
                                                         fs_data_out,
                                                         &fragment_state->descriptor_state,
                                                         fragment_state->shader_bo);
   if (result != VK_SUCCESS)
      goto err_free_frag_program;

   /* If not, we need to MAX2() and set
    * `fragment_state->stage_state.pds_temps_count` appropriately.
    */
   assert(fragment_state->descriptor_state.pds_info.temps_required == 0);
   return VK_SUCCESS;

err_free_frag_program:
   vk_free2(&device->vk.alloc, allocator, fragment_state->pds_fragment_program_buffer);
err_free_coeff_program:
   vk_free2(&device->vk.alloc, allocator, fragment_state->pds_coeff_program_buffer);
err_free_fragment_bo:
   pvr_bo_suballoc_free(fragment_state->shader_bo);
   return result;
}

static void pvr_fs_state_destroy(struct pvr_device *const device,
                                 const VkAllocationCallbacks *const allocator,
                                 struct pvr_fragment_shader_state *fragment_state)
{
   pvr_pds_descriptor_program_destroy(device, allocator, &fragment_state->descriptor_state);
   vk_free2(&device->vk.alloc, allocator, fragment_state->pds_fragment_program_buffer);
   vk_free2(&device->vk.alloc, allocator, fragment_state->pds_coeff_program_buffer);
   pvr_bo_suballoc_free(fragment_state->shader_bo);
}

static VkResult
pvr_graphics_pipeline_upload(struct pvr_device *const device,
                             const VkGraphicsPipelineCreateInfo *pCreateInfo,
                             const VkAllocationCallbacks *const allocator,
                             struct pvr_graphics_pipeline *const gfx_pipeline,
                             const struct vk_graphics_pipeline_state *state,
                             struct vk_pipeline_layout *layout,
                             const struct pvr_code *vs,
                             const struct pvr_code *fs,
                             const struct pvr_fs_inputs *fs_inputs,
                             bool is_passthrough)
{
   const uint32_t cache_line_size =
      pvr_get_slc_cache_line_size(&device->pdevice->dev_info);
   struct pvr_vertex_shader_state *vertex_state =
      &gfx_pipeline->shader_state.vertex;
   struct pvr_fragment_shader_state *fragment_state =
      &gfx_pipeline->shader_state.fragment;
   struct pvr_pds_vertex_dma vtx_dma_descriptions[PVR_MAX_VERTEX_ATTRIB_DMAS];
   uint32_t vtx_dma_count = 0;
   VkResult result;

   pvr_vertex_state_save(gfx_pipeline, vs->data);

   pvr_graphics_pipeline_setup_vertex_dma(gfx_pipeline,
                                          pCreateInfo->pVertexInputState,
                                          state->vi,
                                          vtx_dma_descriptions,
                                          &vtx_dma_count);

   result = pvr_gpu_upload_usc(device,
                               vs->bin,
                               vs->bin_size,
                               cache_line_size,
                               &vertex_state->shader_bo);
   if (result != VK_SUCCESS)
      return result;

   result = pvr_pipeline_xfb_shader_state_init(device, gfx_pipeline, allocator);
   if (result != VK_SUCCESS)
      goto err_free_vertex_bo;

   if (fs) {
      result = pvr_fs_state_upload(device, allocator, layout, &gfx_pipeline->vs_data, &gfx_pipeline->fs_data,
                                   fragment_state, fs, fs_inputs, is_passthrough);
      if (result != VK_SUCCESS)
         goto err_free_pipeline_xfb_state;
   }

   result = pvr_pds_vertex_attrib_programs_create_and_upload(
      device,
      allocator,
      &gfx_pipeline->vs_data,
      vtx_dma_descriptions,
      vtx_dma_count,
      &vertex_state->pds_attrib_programs,
      pvr_robust_vertex_inputs(device, pCreateInfo));
   if (result != VK_SUCCESS)
      goto err_free_frag_descriptor_program;

   result = pvr_pds_descriptor_program_create_and_upload(
      device,
      allocator,
      layout,
      MESA_SHADER_VERTEX,
      &gfx_pipeline->vs_data,
      &vertex_state->descriptor_state,
      vertex_state->shader_bo);
   if (result != VK_SUCCESS)
      goto err_free_vertex_attrib_program;

   /* FIXME: When the temp_buffer_total_size is non-zero we need to allocate a
    * scratch buffer for both vertex and fragment stage.
    * Figure out the best place to do this.
    */
   /* assert(pvr_pds_descriptor_program_variables.temp_buff_total_size == 0); */
   /* TODO: Implement spilling with the above. */

   return VK_SUCCESS;

err_free_vertex_attrib_program:
   for (uint32_t i = 0; i < ARRAY_SIZE(vertex_state->pds_attrib_programs);
        i++) {
      struct pvr_pds_attrib_program *const attrib_program =
         &vertex_state->pds_attrib_programs[i];

      pvr_pds_vertex_attrib_program_destroy(device, allocator, attrib_program);
   }
err_free_frag_descriptor_program:
   if (fs)
      pvr_fs_state_destroy(device, allocator, fragment_state);
err_free_pipeline_xfb_state:
   pvr_pipeline_xfb_shader_state_fini(device, gfx_pipeline, allocator);
err_free_vertex_bo:
   pvr_bo_suballoc_free(vertex_state->shader_bo);
   return result;
}

/* a stage's pipeline flags: a library's stage has its library's VIEW_INDEX_FROM_DEVICE_INDEX (2026-12-30) */
static VkPipelineCreateFlags2KHR pvr_gpl_stage_flags(const struct pvr_graphics_pipeline *p, VkShaderStageFlagBits stage)
{
   VkPipelineCreateFlags2KHR f = p->base.pipeline_flags;
   if (p->apple_gpl_lib_stages & stage) {
      f &= ~VK_PIPELINE_CREATE_2_VIEW_INDEX_FROM_DEVICE_INDEX_BIT_KHR;
      if (p->apple_gpl_vifd_stages & stage)
         f |= VK_PIPELINE_CREATE_2_VIEW_INDEX_FROM_DEVICE_INDEX_BIT_KHR;
   }
   return f;
}

/*
 * apple-g4p (2027-01-02): a stage's translation, processing and encoding, with the A8 encoder's retries (fewer
 * temporaries, the control-flow pair borrowed, vertex inputs high, descriptor words at each use, vectors first, one
 * spill a round); *pco is the last attempt (apple_stub if still refused). Shared by the pipeline compile and its
 * draw-time fragment variants.
 */
static VkResult pvr_apple_trans_stage(struct pvr_device *device, pco_ctx *pco_ctx, nir_shader *nir, pco_data *data,
                                      mesa_shader_stage stage, void *shader_mem_ctx, pco_shader **pco)
{
   *pco = pco_trans_nir(pco_ctx,
                        nir,
                        data,
                        shader_mem_ctx);
   if (!*pco) {
      return VK_ERROR_INITIALIZATION_FAILED;
   }

   pco_apple_ra_work = 0;
   pco_process_ir(pco_ctx, *pco);
   pco_encode_ir(pco_ctx, *pco);
   /*
    * apple-g4p: a shader the A8 encoder refused (mostly short of scratch registers below r32) is compiled again with
    * fewer temporaries for the allocator: more homes, more scratch. G4P_NORETRY=1: off.
    */
   /* the third retry (12 fewer) fixed none of 545 shaders in the census */
   /*
    * 2026-12-07: 4, 6, 8 fewer (G4P_RETRYSTEP4=1: 4, 8): a fragment program 2 registers short of the control-flow
    * compare pair kept its allocation at 4 fewer (the cut only lowers a ceiling growth had not reached) and failed
    * allocation at 8 (Vulkan pipeline_library independent_sets_random *_frag: "fragment control-flow scratch")
    */
   /*
    * 2026-12-09: a program refused for the control-flow compare pair is retried however long it spilled: the
    * round limit protects compile time on compute programs that spill more on each retry, and these fragment ones
    * encode at 6 fewer (soft-fp64 float_controls fp64 rounding_rte_add / sub _frag, 103 rounds, +0.1 s on the
    * laptop)
    */
   /* any attempt refused for the control-flow compare pair (a later cut may fail allocation instead) */
   bool apple_cf_seen = pco_shader_data(*pco)->common.apple_cf_scratch_refusal;
   for (unsigned cut = 4; device->ws->features.apple_usc && pco_shader_data(*pco)->common.apple_stub &&
                          (pco_shader_data(*pco)->common.apple_spill_rounds <= pvr_apple_retry_rounds() ||
                           pco_shader_data(*pco)->common.apple_cf_scratch_refusal) &&
                          cut <= 8u && pvr_apple_retry_ok();
        cut += g4p_opt(RETRYSTEP4) ? 4 : 2) {
      pco_apple_temp_cut = cut;
      ralloc_free(*pco);
      *pco = pco_trans_nir(pco_ctx, nir, data, shader_mem_ctx);
      if (*pco) {
         pco_process_ir(pco_ctx, *pco);
         pco_encode_ir(pco_ctx, *pco);
      }
      pco_apple_temp_cut = 0;
      if (!*pco) {
         return VK_ERROR_INITIALIZATION_FAILED;
      }
      apple_cf_seen |= pco_shader_data(*pco)->common.apple_cf_scratch_refusal;
      mesa_loge("g4p: stage %d compiled again with %u fewer temporaries: %s", stage, cut,
                pco_shader_data(*pco)->common.apple_stub ? "still refused" : "encoded");
   }
   /*
    * apple-g4p (2026-12-20): a fragment program still short of the control-flow compare pair below r32 borrows one
    * (pco_apple_cf.c: saved above the homes around the compare). Verified on the A8 with graphicsfuzz
    * cov-loop-struct-array-field-set-value-self-dependency (Pass).
    */
   if (device->ws->features.apple_usc && pco_shader_data(*pco)->common.apple_stub &&
       apple_cf_seen && stage == MESA_SHADER_FRAGMENT &&
       pvr_apple_retry_ok()) {
      pco_apple_cf_borrow = true;
      ralloc_free(*pco);
      *pco = pco_trans_nir(pco_ctx, nir, data, shader_mem_ctx);
      if (*pco) {
         pco_process_ir(pco_ctx, *pco);
         pco_encode_ir(pco_ctx, *pco);
      }
      pco_apple_cf_borrow = false;
      if (!*pco) {
         return VK_ERROR_INITIALIZATION_FAILED;
      }
      mesa_loge("g4p: stage %d compiled again with the control-flow pair borrowed: %s", stage,
                pco_shader_data(*pco)->common.apple_stub ? "still refused" : "encoded");
   }
   /*
    * apple-g4p (2026-12-22): a vertex program short of low registers for its control flow: every vertex input moved
    * above r31 at the start (else only those past the twelfth), first with the whole temporary budget. GLES31
    * opaque_type_indexing.sampler.dynamically_uniform.vertex.* (9 inputs + 26 temporaries).
    */
   for (unsigned cut = 0; device->ws->features.apple_usc && pco_shader_data(*pco)->common.apple_stub &&
                          apple_cf_seen && stage == MESA_SHADER_VERTEX && cut <= 8u && pvr_apple_retry_ok();
        cut += 4) {
      pco_apple_temp_cut = cut;
      const unsigned vin_keep = pco_apple_vin_keep;
      pco_apple_vin_keep = 0;
      ralloc_free(*pco);
      *pco = pco_trans_nir(pco_ctx, nir, data, shader_mem_ctx);
      if (*pco) {
         pco_process_ir(pco_ctx, *pco);
         pco_encode_ir(pco_ctx, *pco);
      }
      pco_apple_vin_keep = vin_keep;
      pco_apple_temp_cut = 0;
      if (!*pco) {
         return VK_ERROR_INITIALIZATION_FAILED;
      }
      mesa_loge("g4p: stage %d compiled again with the vertex inputs above r31, %u fewer temporaries: %s", stage, cut,
                pco_shader_data(*pco)->common.apple_stub ? "still refused" : "encoded");
   }
   /* apple-g4p (2026-12-23): still refused: the descriptor words moved again at each use (pco_nir_apple_remat_desc),
    * the temporary budgets from the start. */
   if (device->ws->features.apple_usc && pco_shader_data(*pco)->common.apple_stub && pvr_apple_retry_ok() &&
       (stage == MESA_SHADER_FRAGMENT || stage == MESA_SHADER_VERTEX) &&
       pco_nir_apple_remat_desc(nir)) {
      /*
       * 2026-12-31: moving the descriptor words frees a handful of values; a program refused with several times
       * the 96 homes spilled gets the same allocation from the full budget again (robustness2 rgba32f.unroll
       * .storage_image.null_descriptor.3d.frag: 1556 spilled both times, 3 of its 13 s), so it starts 4 below
       * (G4P_REMATCUT0=1: from the full budget always)
       */
      const unsigned first_cut =
         pco_shader_data(*pco)->common.spilled_temps > 4u * 96u && !g4p_opt(REMATCUT0) ? 4u : 0u;
      for (unsigned cut = first_cut; cut <= 8u && pco_shader_data(*pco)->common.apple_stub; cut += 4) {
         pco_apple_temp_cut = cut;
         ralloc_free(*pco);
         *pco = pco_trans_nir(pco_ctx, nir, data, shader_mem_ctx);
         if (*pco) {
            pco_process_ir(pco_ctx, *pco);
            pco_encode_ir(pco_ctx, *pco);
         }
         pco_apple_temp_cut = 0;
         if (!*pco) {
            return VK_ERROR_INITIALIZATION_FAILED;
         }
         mesa_loge("g4p: stage %d compiled again with descriptor words at each use, %u fewer temporaries: %s", stage,
                   cut, pco_shader_data(*pco)->common.apple_stub ? "still refused" : "encoded");
      }
   }
   /* apple-g4p (2026-12-27): still refused: vectors spilled before scalars (pco_ra.c). */
   for (unsigned cut = 0; device->ws->features.apple_usc && pco_shader_data(*pco)->common.apple_stub &&
                          (stage == MESA_SHADER_FRAGMENT || stage == MESA_SHADER_VERTEX) && cut <= 8u &&
                          pvr_apple_retry_ok();
        cut += 4) {
      pco_apple_temp_cut = cut;
      pco_apple_vec_first = true;
      ralloc_free(*pco);
      *pco = pco_trans_nir(pco_ctx, nir, data, shader_mem_ctx);
      if (*pco) {
         pco_process_ir(pco_ctx, *pco);
         pco_encode_ir(pco_ctx, *pco);
      }
      pco_apple_vec_first = false;
      pco_apple_temp_cut = 0;
      if (!*pco) {
         return VK_ERROR_INITIALIZATION_FAILED;
      }
      mesa_loge("g4p: stage %d compiled again with vectors spilled first, %u fewer temporaries: %s", stage, cut,
                pco_shader_data(*pco)->common.apple_stub ? "still refused" : "encoded");
   }
   /*
    * apple-g4p (2026-12-27): still refused: one spill a round (pco_ra.c), giving up one register at a time, as more
    * registers for scratch are more homes.
    */
   for (unsigned cut = 0; device->ws->features.apple_usc && pco_shader_data(*pco)->common.apple_stub &&
                          (stage == MESA_SHADER_FRAGMENT || stage == MESA_SHADER_VERTEX) && cut <= 3u &&
                          pvr_apple_retry_ok();
        cut++) {
      pco_apple_temp_cut = cut;
      pco_apple_spill_one = true;
      ralloc_free(*pco);
      *pco = pco_trans_nir(pco_ctx, nir, data, shader_mem_ctx);
      if (*pco) {
         pco_process_ir(pco_ctx, *pco);
         pco_encode_ir(pco_ctx, *pco);
      }
      pco_apple_spill_one = false;
      pco_apple_temp_cut = 0;
      if (!*pco) {
         return VK_ERROR_INITIALIZATION_FAILED;
      }
      mesa_loge("g4p: stage %d compiled again with one spill a round, %u fewer temporaries: %s", stage, cut,
                pco_shader_data(*pco)->common.apple_stub ? "still refused" : "encoded");
   }
   return VK_SUCCESS;
}

static VkResult
pvr_graphics_pipeline_compile(struct pvr_device *const device,
                              struct vk_pipeline_cache *cache,
                              const VkGraphicsPipelineCreateInfo *pCreateInfo,
                              const VkAllocationCallbacks *const allocator,
                              struct pvr_graphics_pipeline *const gfx_pipeline,
                              const struct vk_graphics_pipeline_state *state)
{
   struct vk_pipeline_layout *layout = gfx_pipeline->base.layout;
   VkResult result;

   struct usc_mrt_setup mrt_setup = { 0 };

   pco_apple_border_emitted = 0;
   pco_apple_extras_used = 0;
   pvr_apple_extras_refused = false;
   pvr_capture_reset();

   /*
    * apple-g4p (2026-12-02): G4P_POLYGS=1: geometry pipelines (no tessellation) are created (M3, pvr_poly_pipeline_build)
    */
   /* 2026-12-04 (M6): with a GS too (the TES as compute before it) */
   const bool apple_tess = gfx_pipeline->stage_indices[MESA_SHADER_TESS_CTRL] != ~0 &&
                           gfx_pipeline->stage_indices[MESA_SHADER_TESS_EVAL] != ~0 && pvr_apple_polytess();
   /*
    * 2026-12-07: a VS + FS pipeline whose FS reads gl_PrimitiveID: the A8 TA has no primitive ID, so the geometry
    * shader emulation runs it behind a pass-through GS that writes gl_PrimitiveIDIn (pvr_poly_vs_primid_gs). The GS's
    * input primitive is the topology's class (a dynamic topology stays in it: Zink's are dynamic); no adjacency or
    * patches.
    */
   enum mesa_prim apple_primid_prim = MESA_PRIM_COUNT;
   if (gfx_pipeline->stage_indices[MESA_SHADER_GEOMETRY] == ~0 &&
       gfx_pipeline->stage_indices[MESA_SHADER_TESS_CTRL] == ~0 &&
       gfx_pipeline->stage_indices[MESA_SHADER_TESS_EVAL] == ~0 &&
       gfx_pipeline->stage_indices[MESA_SHADER_VERTEX] != ~0 &&
       gfx_pipeline->stage_indices[MESA_SHADER_FRAGMENT] != ~0 && pvr_apple_polygs() && device->ws->features.apple_usc && state->ia &&
       pvr_apple_fs_spirv_reads_primitive_id(pCreateInfo)) {
      switch (state->ia->primitive_topology) {
      case VK_PRIMITIVE_TOPOLOGY_POINT_LIST:
         apple_primid_prim = MESA_PRIM_POINTS;
         break;
      case VK_PRIMITIVE_TOPOLOGY_LINE_LIST:
      case VK_PRIMITIVE_TOPOLOGY_LINE_STRIP:
         apple_primid_prim = MESA_PRIM_LINES;
         break;
      case VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST:
      case VK_PRIMITIVE_TOPOLOGY_TRIANGLE_STRIP:
      case VK_PRIMITIVE_TOPOLOGY_TRIANGLE_FAN:
         apple_primid_prim = MESA_PRIM_TRIANGLES;
         break;
      default:
         break;
      }
   }
   const bool apple_poly = (gfx_pipeline->stage_indices[MESA_SHADER_GEOMETRY] != ~0 &&
                            gfx_pipeline->stage_indices[MESA_SHADER_TESS_CTRL] == ~0 &&
                            gfx_pipeline->stage_indices[MESA_SHADER_TESS_EVAL] == ~0 && pvr_apple_polygs()) ||
                           apple_tess || apple_primid_prim != MESA_PRIM_COUNT;
   /* the rast VS has no vertex inputs (the VS as compute fetches them); the variants see every set */
   VkPipelineVertexInputStateCreateInfo apple_no_vi = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO,
   };
   VkGraphicsPipelineCreateInfo apple_ci;
   struct vk_pipeline_layout apple_layout;
   struct pvr_descriptor_set_layout apple_sets[MESA_VK_MAX_DESCRIPTOR_SETS];
   if (apple_poly) {
      apple_ci = *pCreateInfo;
      apple_ci.pVertexInputState = &apple_no_vi;
      pCreateInfo = &apple_ci;
      pvr_poly_layout_all_stages(layout, &apple_layout, apple_sets);
      layout = &apple_layout;
   }

   if (!pCreateInfo->renderPass) {
      const struct vk_render_pass_state *rp = state->rp;
      VkFormat attachment_formats[rp->color_attachment_count];
      uint32_t mrt_attachment_map[rp->color_attachment_count];
      struct usc_mrt_setup mrt_setup_tmp = { 0 };
      uint32_t mrt_count = 0;

      for (uint32_t i = 0; i < rp->color_attachment_count; i++) {
         if (rp->color_attachment_formats[i] == VK_FORMAT_UNDEFINED) {
            mrt_attachment_map[i] = VK_ATTACHMENT_UNUSED;
            attachment_formats[mrt_count] = VK_FORMAT_UNDEFINED;
            continue;
         }

         mrt_attachment_map[i] = mrt_count;
         attachment_formats[mrt_count++] = rp->color_attachment_formats[i];
      }

      result = pvr_arch_init_usc_mrt_setup(device,
                                           mrt_count,
                                           attachment_formats,
                                           &mrt_setup_tmp);
      if (result != VK_SUCCESS)
         return result;

      result =
         pvr_arch_mrt_setup_partial_init(device,
                                         &mrt_setup,
                                         rp->color_attachment_count,
                                         mrt_setup_tmp.num_output_regs,
                                         mrt_setup_tmp.num_tile_buffers);
      if (result != VK_SUCCESS) {
         pvr_arch_destroy_mrt_setup(device, &mrt_setup_tmp);
         return result;
      }

      for (uint32_t i = 0; i < rp->color_attachment_count; i++) {
         if (mrt_attachment_map[i] != VK_ATTACHMENT_UNUSED) {
            memcpy(&mrt_setup.mrt_resources[i],
                   &mrt_setup_tmp.mrt_resources[mrt_attachment_map[i]],
                   sizeof(mrt_setup_tmp.mrt_resources[0]));
         }
      }

      pvr_arch_destroy_mrt_setup(device, &mrt_setup_tmp);
   }

   pco_ctx *pco_ctx = device->pdevice->pco_ctx;

   nir_shader *producer = NULL;
   nir_shader *consumer = NULL;
   pco_data shader_data[MESA_SHADER_STAGES] = { 0 };
   pco_data *producer_data = NULL;
   nir_shader *nir_shaders[MESA_SHADER_STAGES] = { 0 };
   pco_shader *pco_shaders[MESA_SHADER_STAGES] = { 0 };
   pco_shader **vs = &pco_shaders[MESA_SHADER_VERTEX];
   pco_shader **fs = &pco_shaders[MESA_SHADER_FRAGMENT];
   void *shader_mem_ctx = ralloc_context(NULL);

   bool build_fs_passthrough = false;

   for (mesa_shader_stage stage = 0; stage < MESA_SHADER_STAGES; ++stage) {
      size_t stage_index = gfx_pipeline->stage_indices[stage];

      /* Skip unused/inactive stages. */
      if (stage_index == ~0)
         continue;

      result =
         vk_pipeline_shader_stage_to_nir(&device->vk,
                                         pvr_gpl_stage_flags(gfx_pipeline, pCreateInfo->pStages[stage_index].stage),
                                         &pCreateInfo->pStages[stage_index],
                                         pco_spirv_options(),
                                         pco_nir_options(),
                                         shader_mem_ctx,
                                         &nir_shaders[stage]);
      if (result != VK_SUCCESS)
         goto err_free_build_context;
      pvr_lower_fp64(nir_shaders[stage]); /* apple-g4p (2026-12-06): shaderFloat64 in software */
      if (stage == MESA_SHADER_FRAGMENT && !pCreateInfo->renderPass)
         pvr_remap_fs_outputs(nir_shaders[stage], state->cal);

      if (apple_poly)
         continue;

      pvr_early_init_shader_data(&shader_data[stage],
                                 nir_shaders[stage],
                                 pCreateInfo,
                                 device);
      pco_preprocess_nir(pco_ctx, nir_shaders[stage], &shader_data[stage]);
   }

   /* apple-g4p (2026-12-02, M3): the variants first, then the rast VS and the FS as a pipeline's VS and FS */
   if (apple_poly) {
      if (apple_primid_prim != MESA_PRIM_COUNT && !nir_shaders[MESA_SHADER_GEOMETRY]) {
         nir_shaders[MESA_SHADER_GEOMETRY] = pvr_poly_vs_primid_gs(nir_shaders[MESA_SHADER_VERTEX],
                                                                   nir_shaders[MESA_SHADER_FRAGMENT], apple_primid_prim);
         if (g4p_opt(POLYDBG) || g4p_opt(WSIDBG))
            mesa_loge("g4p poly: pipeline %p: FS gl_PrimitiveID: a pass-through GS behind the VS", (void *)gfx_pipeline);
      }
      result = pvr_poly_pipeline_build(device, allocator, pCreateInfo, layout, state, gfx_pipeline, nir_shaders,
                                       shader_mem_ctx);
      if (result != VK_SUCCESS)
         goto err_free_build_context;

      for (mesa_shader_stage stage = 0; stage < MESA_SHADER_STAGES; ++stage) {
         if (!nir_shaders[stage])
            continue;
         pvr_early_init_shader_data(&shader_data[stage], nir_shaders[stage], pCreateInfo, device);
         if (g4p_opt(INDBG))
            mesa_loge("g4p indbg: stage %d before preprocess: in %#" PRIx64 " out %#" PRIx64, stage,
                      (uint64_t)nir_shaders[stage]->info.inputs_read, (uint64_t)nir_shaders[stage]->info.outputs_written);
         pco_preprocess_nir(pco_ctx, nir_shaders[stage], &shader_data[stage]);
         if (g4p_opt(INDBG))
            mesa_loge("g4p indbg: stage %d after preprocess: in %#" PRIx64 " out %#" PRIx64, stage,
                      (uint64_t)nir_shaders[stage]->info.inputs_read, (uint64_t)nir_shaders[stage]->info.outputs_written);
      }
   }

   /*
    * apple-g4p (2026-12-07): an FS's gl_PrimitiveID with no stage writing it (no geometry shader: the A8 TA's
    * primitive ID is not known) reads 0 instead of coefficients never allocated (pco asserted:
    * pipeline.monolithic.misc.implicit_primitive_id, rasterization.culling.primitive_id). TODO: a real ID by the
    * geometry shader emulation's pass-through.
    */
   if (nir_shaders[MESA_SHADER_FRAGMENT] && nir_shaders[MESA_SHADER_VERTEX] &&
       !(nir_shaders[MESA_SHADER_VERTEX]->info.outputs_written & VARYING_BIT_PRIMITIVE_ID)) {
      NIR_PASS(_, nir_shaders[MESA_SHADER_FRAGMENT], nir_lower_system_values);
      NIR_PASS(_, nir_shaders[MESA_SHADER_FRAGMENT], nir_shader_intrinsics_pass, pvr_apple_fs_primitive_id_zero,
               nir_metadata_control_flow, NULL);
      nir_shader_gather_info(nir_shaders[MESA_SHADER_FRAGMENT],
                             nir_shader_get_entrypoint(nir_shaders[MESA_SHADER_FRAGMENT]));
   }

   for (mesa_shader_stage stage = 0; stage < MESA_SHADER_STAGES; ++stage) {
      if (!nir_shaders[stage])
         continue;

      if (producer)
         pco_link_nir(pco_ctx,
                      producer,
                      nir_shaders[stage],
                      producer_data,
                      &shader_data[stage]);

      if (g4p_opt(INDBG))
         mesa_loge("g4p indbg: stage %d after link: in %#" PRIx64 " out %#" PRIx64, stage,
                   (uint64_t)nir_shaders[stage]->info.inputs_read, (uint64_t)nir_shaders[stage]->info.outputs_written);
      producer = nir_shaders[stage];
      producer_data = &shader_data[stage];
   }

   for (mesa_shader_stage stage = MESA_SHADER_STAGES; stage-- > 0;) {
      if (!nir_shaders[stage])
         continue;

      if (consumer)
         pco_rev_link_nir(pco_ctx, nir_shaders[stage], consumer);

      consumer = nir_shaders[stage];
   }

   /* Check if the fragment passthrough shader should be built. */
   build_fs_passthrough =
      pvr_build_fs_passthrough(!nir_shaders[MESA_SHADER_FRAGMENT],
                               &device->pdevice->dev_info);

   if (build_fs_passthrough) {
      nir_shader *fs_pass = pvr_usc_fs_pfo_passthrough_nir(pco_ctx);
      ralloc_steal(shader_mem_ctx, fs_pass);
      nir_shaders[MESA_SHADER_FRAGMENT] = fs_pass;
   }

   for (mesa_shader_stage stage = 0; stage < MESA_SHADER_STAGES; ++stage) {
      if (!nir_shaders[stage])
         continue;

      pvr_preprocess_shader_data(&shader_data[stage],
                                 nir_shaders[stage],
                                 pCreateInfo,
                                 layout,
                                 state,
                                 &mrt_setup);

      const struct lower_ycbcr_state ycbcr_state = {
         .set_layout_count = layout->set_count,
         .set_layouts = layout->set_layouts,
      };
      NIR_PASS(_,
               nir_shaders[stage],
               nir_pvr_lower_ycbcr_tex,
               lookup_ycbcr_conversion,
               &ycbcr_state);
      if (stage == MESA_SHADER_VERTEX && state && state->vp)
         shader_data[stage].vs.apple_neg_one_to_one = state->vp->depth_clip_negative_one_to_one;
      /* apple-g4p (9.69): a static strip / fan topology for transform feedback capture (pco_data apple_xfb_topo) */
      if (stage == MESA_SHADER_VERTEX && state && state->ia &&
          !BITSET_TEST(state->dynamic, MESA_VK_DYNAMIC_IA_PRIMITIVE_TOPOLOGY)) {
         const VkPrimitiveTopology t = state->ia->primitive_topology;
         shader_data[stage].vs.apple_xfb_topo = t == VK_PRIMITIVE_TOPOLOGY_LINE_STRIP       ? 1
                                                : t == VK_PRIMITIVE_TOPOLOGY_TRIANGLE_STRIP ? 2
                                                : t == VK_PRIMITIVE_TOPOLOGY_TRIANGLE_FAN   ? 3
                                                                                            : 0;
      }
      pco_lower_nir(pco_ctx, nir_shaders[stage], &shader_data[stage]);

      pco_postprocess_nir(pco_ctx, nir_shaders[stage], &shader_data[stage]);

      pvr_postprocess_shader_data(&shader_data[stage],
                                  nir_shaders[stage],
                                  pCreateInfo,
                                  layout,
                                  &mrt_setup);
   }

   if (!pCreateInfo->renderPass) {
      pvr_arch_destroy_mrt_setup(device, &mrt_setup);
      /* apple-g4p (2026-12-02): the error paths below free it again (a refused pipeline: double free, abort) */
      mrt_setup.mrt_resources = NULL;
   }

   for (mesa_shader_stage stage = 0; stage < MESA_SHADER_STAGES; ++stage) {
      pco_shader **pco = &pco_shaders[stage];

      /* Skip unused/inactive stages. */
      if (!nir_shaders[stage])
         continue;

      result =
         pvr_apple_trans_stage(device, pco_ctx, nir_shaders[stage], &shader_data[stage], stage, shader_mem_ctx, pco);
      if (result != VK_SUCCESS)
         goto err_free_build_context;
      /* apple-g4p: refused with emulations it can go without: the caller compiles the pipeline again without one */
      if (device->ws->features.apple_usc && pco_shader_data(*pco)->common.apple_stub &&
          (pco_apple_extras_used & ~pco_apple_extras_off)) {
         pvr_apple_extras_refused = true;
         result = VK_ERROR_INITIALIZATION_FAILED;
         goto err_free_build_context;
      }
      if (device->ws->features.apple_usc && pco_shader_data(*pco)->common.apple_stub) {
         gfx_pipeline->apple_stub = true;
         if (g4p_opt(WSIDBG))
            mesa_loge("g4p: pipeline %p stage %d is the stand-in", (void *)gfx_pipeline, stage);
      }
      if (pvr_apple_stub_refused(device, *pco)) {
         result = VK_ERROR_INITIALIZATION_FAILED;
         goto err_free_build_context;
      }
   }

   /* the code and what the rest is made from */
   struct pvr_fs_inputs fs_inputs = { 0 };
   if (*fs)
      pvr_fs_inputs_gather(nir_shaders[MESA_SHADER_FRAGMENT], &fs_inputs);

   result = pvr_graphics_pipeline_debug_info(device, pCreateInfo, allocator, gfx_pipeline, *vs, *fs, nir_shaders);
   if (result != VK_SUCCESS)
      goto err_free_build_context;

   pvr_capture_code(PVR_CODE_VS, pco_shader_data(*vs), pco_shader_binary_data(*vs), pco_shader_binary_size(*vs));
   if (*fs) {
      pvr_capture_code(PVR_CODE_FS, pco_shader_data(*fs), pco_shader_binary_data(*fs), pco_shader_binary_size(*fs));
      pvr_capture_fs_inputs(&fs_inputs, build_fs_passthrough);
   }

   result = pvr_graphics_pipeline_upload(device,
                                         pCreateInfo,
                                         allocator,
                                         gfx_pipeline,
                                         state,
                                         layout,
                                         &(struct pvr_code){
                                            .data = pco_shader_data(*vs),
                                            .bin = pco_shader_binary_data(*vs),
                                            .bin_size = pco_shader_binary_size(*vs),
                                         },
                                         *fs ? &(struct pvr_code){
                                            .data = pco_shader_data(*fs),
                                            .bin = pco_shader_binary_data(*fs),
                                            .bin_size = pco_shader_binary_size(*fs),
                                         } : NULL,
                                         &fs_inputs,
                                         build_fs_passthrough);
   if (result != VK_SUCCESS)
      goto err_free_build_context;

   ralloc_free(shader_mem_ctx);

   return VK_SUCCESS;

err_free_build_context:
   ralloc_free(shader_mem_ctx);
   if (!pCreateInfo->renderPass)
      pvr_arch_destroy_mrt_setup(device, &mrt_setup);
   pvr_poly_pipeline_destroy(device, allocator, gfx_pipeline);
   return result;
}

static void
pvr_rendering_info_setup(const VkGraphicsPipelineCreateInfo *const info,
                         struct vk_multiview_state *mv,
                         struct vk_render_pass_state *rp)
{
   const VkPipelineRenderingCreateInfo *ri =
      vk_find_struct_const(info->pNext, PIPELINE_RENDERING_CREATE_INFO);

   if (!ri) {
      /* From the Vulkan spec for VkPipelineRenderingCreateInfo:
       *
       *    "if this structure is not specified, and the pipeline does not
       * include a VkRenderPass, viewMask and colorAttachmentCount are 0, and
       *     depthAttachmentFormat and stencilAttachmentFormat are
       *     VK_FORMAT_UNDEFINED.
       */
      *mv = (struct vk_multiview_state) {
         .view_mask = 0,
      };
      *rp = (struct vk_render_pass_state){
         .attachments = 0,
         .color_attachment_count = 0,
         .depth_attachment_format = VK_FORMAT_UNDEFINED,
         .stencil_attachment_format = VK_FORMAT_UNDEFINED,
      };

      return;
   }

   mv->view_mask = ri->viewMask;
   rp->attachments = 0;

   rp->color_attachment_count = ri->colorAttachmentCount;
   for (int i = 0; i < ri->colorAttachmentCount; i++) {
      rp->color_attachment_formats[i] = ri->pColorAttachmentFormats[i];
      if (rp->color_attachment_formats[i] != VK_FORMAT_UNDEFINED)
         rp->attachments |= MESA_VK_RP_ATTACHMENT_COLOR_BIT(i);
   }

   rp->depth_attachment_format = ri->depthAttachmentFormat;
   if (ri->depthAttachmentFormat != VK_FORMAT_UNDEFINED)
      rp->attachments |= MESA_VK_RP_ATTACHMENT_DEPTH_BIT;

   rp->stencil_attachment_format = ri->stencilAttachmentFormat;
   if (ri->stencilAttachmentFormat != VK_FORMAT_UNDEFINED)
      rp->attachments |= MESA_VK_RP_ATTACHMENT_STENCIL_BIT;
}

static void
pvr_create_renderpass_state(const VkGraphicsPipelineCreateInfo *const info,
                            struct vk_multiview_state *mv,
                            struct vk_render_pass_state *rp)
{
   if (!info->renderPass)
      return pvr_rendering_info_setup(info, mv, rp);

   VK_FROM_HANDLE(pvr_render_pass, pass, info->renderPass);
   const struct pvr_render_subpass *const subpass =
      &pass->subpasses[info->subpass];
   enum vk_rp_attachment_flags attachments = 0;

   assert(info->subpass < pass->subpass_count);

   for (uint32_t i = 0; i < subpass->color_count; i++) {
      if (subpass->color_attachments[i] == VK_ATTACHMENT_UNUSED)
         continue;

      if (pass->attachments[subpass->color_attachments[i]].aspects)
         attachments |= MESA_VK_RP_ATTACHMENT_COLOR_0_BIT << i;
   }

   if (subpass->depth_stencil_attachment != VK_ATTACHMENT_UNUSED) {
      VkImageAspectFlags ds_aspects =
         pass->attachments[subpass->depth_stencil_attachment].aspects;
      if (ds_aspects & VK_IMAGE_ASPECT_DEPTH_BIT)
         attachments |= MESA_VK_RP_ATTACHMENT_DEPTH_BIT;
      if (ds_aspects & VK_IMAGE_ASPECT_STENCIL_BIT)
         attachments |= MESA_VK_RP_ATTACHMENT_STENCIL_BIT;
   }

   *rp = (struct vk_render_pass_state){
      .attachments = attachments,
   };
   *mv = (struct vk_multiview_state){
      .view_mask = subpass->view_mask,
   };
}

/* VK_INCOMPLETE: the entry can't be read */
static VkResult
pvr_graphics_pipeline_from_cache(struct pvr_device *device,
                                 const VkGraphicsPipelineCreateInfo *pCreateInfo,
                                 const VkAllocationCallbacks *allocator,
                                 struct pvr_graphics_pipeline *gfx_pipeline,
                                 const struct vk_graphics_pipeline_state *state,
                                 const void *cached,
                                 size_t size)
{
   struct vk_pipeline_layout *layout = gfx_pipeline->base.layout;
   const VkPipelineVertexInputStateCreateInfo no_vi = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO,
   };
   struct pvr_descriptor_set_layout sets[MESA_VK_MAX_DESCRIPTOR_SETS];
   struct vk_pipeline_layout all_stages;
   VkGraphicsPipelineCreateInfo ci = *pCreateInfo;
   struct pvr_code code[2] = { 0 };
   pco_data data[2];
   struct pvr_fs_inputs fs_inputs;
   struct pvr_code_header h;
   struct blob_reader r;
   VkResult result = VK_INCOMPLETE;

   blob_reader_init(&r, cached, size);
   blob_copy_bytes(&r, &h, sizeof(h));
   blob_copy_bytes(&r, &fs_inputs, sizeof(fs_inputs));
   if (r.overrun || h.magic != PVR_CODE_MAGIC || h.data_size != sizeof(pco_data))
      return VK_INCOMPLETE;

   /* as pvr_graphics_pipeline_compile() with the emulation */
   if (h.has_poly) {
      struct pvr_apple_poly_pipeline *p =
         vk_zalloc2(&device->vk.alloc, allocator, sizeof(*p), 8, VK_SYSTEM_ALLOCATION_SCOPE_OBJECT);
      if (!p)
         return vk_error(device, VK_ERROR_OUT_OF_HOST_MEMORY);
      blob_copy_bytes(&r, p, sizeof(*p));
      gfx_pipeline->apple_poly = p;
      ci.pVertexInputState = &no_vi;
      pvr_poly_layout_all_stages(layout, &all_stages, sets);
      layout = &all_stages;
   }

   for (uint32_t i = 0; i < h.record_count; i++) {
      enum pvr_code_id id;
      const void *bin;
      uint32_t bin_size;
      pco_data d;

      if (!pvr_code_read(&r, &id, &d, &bin, &bin_size))
         goto fail;

      if (id == PVR_CODE_VS || id == PVR_CODE_FS) {
         const unsigned k = id == PVR_CODE_FS;
         assert(!code[k].data);
         data[k] = d;
         code[k] = (struct pvr_code){ .data = &data[k], .bin = bin, .bin_size = bin_size };
         continue;
      }

      struct pvr_apple_poly_pipeline *p = gfx_pipeline->apple_poly;
      if (!p || !pvr_poly_code_kinds[id]) {
         pvr_pipeline_destroy_shader_data(&d, false);
         goto fail;
      }
      struct pvr_compute_pipeline **out = id == PVR_CODE_POLY_VS    ? &p->vs
                                          : id == PVR_CODE_POLY_TCS ? &p->tcs
                                          : id == PVR_CODE_POLY_TES ? &p->tes
                                          : id == PVR_CODE_POLY_GS  ? &p->gs
                                                                    : &p->gs_count;
      const VkResult r2 = pvr_poly_compute_create(device, allocator, layout, gfx_pipeline, pvr_poly_code_kinds[id], &d,
                                                  bin, bin_size, out);
      if (r2 != VK_SUCCESS) {
         result = r2;
         goto fail;
      }
   }
   if (!code[0].data)
      goto fail;

   gfx_pipeline->apple_stub = h.apple_stub;
   result = pvr_graphics_pipeline_upload(device, &ci, allocator, gfx_pipeline, state, layout, &code[0],
                                         code[1].data ? &code[1] : NULL, &fs_inputs, h.is_passthrough);
   if (result == VK_SUCCESS)
      return VK_SUCCESS;

fail:
   for (unsigned k = 0; k < 2; k++) {
      if (code[k].data)
         pvr_pipeline_destroy_shader_data(&data[k], k == 0);
   }
   pvr_poly_pipeline_destroy(device, allocator, gfx_pipeline);
   gfx_pipeline->apple_stub = false;
   return result;
}

static void pvr_gpl_merge_states(struct vk_graphics_pipeline_state *state, const VkGraphicsPipelineCreateInfo *ci);

static VkResult
pvr_graphics_pipeline_init(struct pvr_device *device,
                           struct vk_pipeline_cache *cache,
                           const VkGraphicsPipelineCreateInfo *pCreateInfo,
                           const VkAllocationCallbacks *allocator,
                           struct pvr_graphics_pipeline *gfx_pipeline)
{
   struct vk_dynamic_graphics_state *const dynamic_state =
      &gfx_pipeline->dynamic_state;
   /* cleared: hashed for the compile cache, padding too */
   struct vk_graphics_pipeline_all_state all_state;
   struct vk_graphics_pipeline_state state = { 0 };
   struct vk_multiview_state mv_state;
   struct vk_render_pass_state rp_state;
   VkResult result;

   memset(&all_state, 0, sizeof(all_state));
   memset(&mv_state, 0, sizeof(mv_state));
   memset(&rp_state, 0, sizeof(rp_state));

   /* apple-g4p (2026-12-07): this pipeline's first refusal, not one left over from an earlier shader of the thread */
   pco_apple_refusal[0] = 0;

   gfx_pipeline->base.pipeline_flags =
      vk_graphics_pipeline_create_flags(pCreateInfo);

   pvr_create_renderpass_state(pCreateInfo, &mv_state, &rp_state);

   pvr_pipeline_init(device,
                     PVR_PIPELINE_TYPE_GRAPHICS,
                     pCreateInfo->layout,
                     &gfx_pipeline->base);

   /* apple-g4p (2026-12-30): a linked pipeline: the libraries' state first, then what this create info adds */
   pvr_gpl_merge_states(&state, pCreateInfo);

   result = vk_graphics_pipeline_state_fill(&device->vk,
                                            &state,
                                            pCreateInfo,
                                            &mv_state,
                                            &rp_state,
                                            0,
                                            &all_state,
                                            NULL,
                                            0,
                                            NULL);
   if (result != VK_SUCCESS)
      goto err_pipeline_finish;

   vk_dynamic_graphics_state_init(dynamic_state);

   /* Load static state into base dynamic state holder. */
   vk_dynamic_graphics_state_fill(dynamic_state, &state);
   /* apple-g4p (2026-12-03): vk_meta's rectangles come as two triangles each (vk_meta_draw_rects(), rogue/pvr_g4p_meta.c) */
   if (dynamic_state->ia.primitive_topology == VK_PRIMITIVE_TOPOLOGY_META_RECT_LIST_MESA)
      dynamic_state->ia.primitive_topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;

   /* The value of ms.rasterization_samples is undefined when
    * rasterizer_discard_enable is set, but we need a specific value.
    * Fill that in here.
    */
   if (state.rs->rasterizer_discard_enable)
      dynamic_state->ms.rasterization_samples = VK_SAMPLE_COUNT_1_BIT;

   memset(gfx_pipeline->stage_indices, ~0, sizeof(gfx_pipeline->stage_indices));

   for (uint32_t i = 0; i < pCreateInfo->stageCount; i++) {
      VkShaderStageFlagBits vk_stage = pCreateInfo->pStages[i].stage;
      mesa_shader_stage gl_stage = vk_to_mesa_shader_stage(vk_stage);
      /* From the Vulkan 1.2.192 spec for VkPipelineShaderStageCreateInfo:
       *
       *    "stage must not be VK_SHADER_STAGE_ALL_GRAPHICS,
       *    or VK_SHADER_STAGE_ALL."
       *
       * So we don't handle that.
       *
       * We also don't handle VK_SHADER_STAGE_TESSELLATION_* and
       * VK_SHADER_STAGE_GEOMETRY_BIT stages as 'tessellationShader' and
       * 'geometryShader' are set to false in the VkPhysicalDeviceFeatures
       * structure returned by the driver.
       */
      switch (pCreateInfo->pStages[i].stage) {
      case VK_SHADER_STAGE_VERTEX_BIT:
      case VK_SHADER_STAGE_FRAGMENT_BIT:
         gfx_pipeline->stage_indices[gl_stage] = i;
         break;
      case VK_SHADER_STAGE_GEOMETRY_BIT:
      case VK_SHADER_STAGE_TESSELLATION_CONTROL_BIT:
      case VK_SHADER_STAGE_TESSELLATION_EVALUATION_BIT:
         if ((pvr_apple_polygs() && vk_stage == VK_SHADER_STAGE_GEOMETRY_BIT) ||
             (pvr_apple_polytess() && vk_stage != VK_SHADER_STAGE_GEOMETRY_BIT)) {
            gfx_pipeline->stage_indices[gl_stage] = i;
            break;
         }
         FALLTHROUGH;
      default:
         UNREACHABLE("Unsupported stage.");
      }
   }

   blake3_hash key;
   size_t cached_size = 0;
   void *cached = NULL;
   struct pvr_code_capture capture = { 0 };
   const bool cacheable =
      pvr_graphics_pipeline_key(device, pCreateInfo, &state, gfx_pipeline->base.pipeline_flags, key);

   blob_init(&capture.records);
   if (cacheable)
      cached = pvr_compile_cache_lookup(device, cache, key, &cached_size);
   if (cached && !g4p_opt(PIPECACHEVERIFY)) {
      result = pvr_graphics_pipeline_from_cache(device, pCreateInfo, allocator, gfx_pipeline, &state, cached, cached_size);
      if (result != VK_INCOMPLETE)
         goto out;
      free(cached); /* not readable: compiled as if it were not there */
      cached = NULL;
   }
   if (gfx_pipeline->base.pipeline_flags & VK_PIPELINE_CREATE_2_FAIL_ON_PIPELINE_COMPILE_REQUIRED_BIT_KHR) {
      result = VK_PIPELINE_COMPILE_REQUIRED;
      goto out;
   }
   if (cacheable)
      pvr_capture = &capture;

   /* Compiles and uploads shaders and PDS programs. */
   result = pvr_graphics_pipeline_compile(device,
                                          cache,
                                          pCreateInfo,
                                          allocator,
                                          gfx_pipeline,
                                          &state);
   /*
    * apple-g4p (2026-12-05): a tessellation pipeline (no GS) whose TES as the rast VS was refused (its outputs past
    * the registers: a vertex program cannot spill to memory) is compiled again with the TES as compute behind the
    * passthrough GS (tessellation.tess_io.max_in_out).
    */
   bool has_tes = false, has_gs = false;
   for (uint32_t i = 0; i < pCreateInfo->stageCount; i++) {
      has_tes |= pCreateInfo->pStages[i].stage == VK_SHADER_STAGE_TESSELLATION_EVALUATION_BIT;
      has_gs |= pCreateInfo->pStages[i].stage == VK_SHADER_STAGE_GEOMETRY_BIT;
   }
   if (result == VK_ERROR_INITIALIZATION_FAILED && has_tes && !has_gs && pvr_apple_polytess()) {
      pvr_poly_pipeline_destroy(device, allocator, gfx_pipeline);
      gfx_pipeline->apple_stub = false; /* the refused attempt's stand-in mark */
      pvr_poly_force_tes_passthrough = true;
      result = pvr_graphics_pipeline_compile(device, cache, pCreateInfo, allocator, gfx_pipeline, &state);
      pvr_poly_force_tes_passthrough = false;
      mesa_loge("g4p poly: tessellation pipeline compiled again with the TES as compute: %s",
                result == VK_SUCCESS ? "created" : "still refused");
   }
   /* apple-g4p: a stage refused for registers: the pipeline without its emulations, one after the other */
   while (result == VK_ERROR_INITIALIZATION_FAILED && pvr_apple_extras_refused) {
      pvr_poly_pipeline_destroy(device, allocator, gfx_pipeline);
      gfx_pipeline->apple_stub = false;
      pvr_apple_extras_refused = false;
      pvr_apple_drop_extra();
      result = pvr_graphics_pipeline_compile(device, cache, pCreateInfo, allocator, gfx_pipeline, &state);
   }
   pco_apple_extras_off = 0;
   if (cacheable && result == VK_SUCCESS)
      pvr_capture_store(device, cache, key, gfx_pipeline, cached, cached_size);

out:
   pvr_capture = NULL;
   blob_finish(&capture.records);
   free(cached);
   if (result != VK_SUCCESS)
      goto err_pipeline_finish;

   return VK_SUCCESS;

err_pipeline_finish:
   pvr_pipeline_finish(device, &gfx_pipeline->base);

   return result;
}

/*
 * apple-g4p (2026-12-30): VK_EXT_graphics_pipeline_library, compiled at link (graphicsPipelineLibraryFastLinking is
 * false). A library keeps copies of what the monolithic path reads from the create info: its stages (SPIR-V, entry,
 * specialization, the stage pNext the compile reads), its vertex input, render pass or rendering info, robustness,
 * its pipeline layout (merged for independent sets) and its graphics state (vk_graphics_pipeline_state, own memory).
 * The link puts them back into a create info of its own and builds the pipeline as a monolithic one.
 */
struct pvr_gpl_stage {
   VkPipelineShaderStageCreateInfo info; /* module VK_NULL_HANDLE, pNext = &smci */
   VkShaderModuleCreateInfo smci;
   VkPipelineShaderStageRequiredSubgroupSizeCreateInfo subgroup;
   VkPipelineRobustnessCreateInfoEXT robust;
   VkSpecializationInfo spec;
   void *mem; /* code, entry name, map entries, specialization data */
   bool vifd; /* its library was created with VIEW_INDEX_FROM_DEVICE_INDEX */
};

struct pvr_graphics_lib {
   struct pvr_pipeline base;
   VkGraphicsPipelineLibraryFlagsEXT lib_flags;
   struct vk_graphics_pipeline_state state;
   void *state_mem;
   uint32_t stage_count;
   struct pvr_gpl_stage stages[MESA_SHADER_FRAGMENT + 1];
   bool has_vi;
   VkPipelineVertexInputStateCreateInfo vi;
   VkPipelineVertexInputDivisorStateCreateInfo vi_div;
   VkVertexInputBindingDescription vi_bind[PVR_MAX_VERTEX_INPUT_BINDINGS];
   VkVertexInputAttributeDescription vi_attr[PVR_MAX_VERTEX_INPUT_BINDINGS * 2];
   VkVertexInputBindingDivisorDescription vi_divs[PVR_MAX_VERTEX_INPUT_BINDINGS];
   bool has_rp;
   VkRenderPass render_pass;
   uint32_t subpass;
   bool has_ri;
   VkPipelineRenderingCreateInfo ri;
   VkFormat ri_formats[PVR_MAX_COLOR_ATTACHMENTS];
   bool has_robust;
   VkPipelineRobustnessCreateInfoEXT robust;
};

static inline struct pvr_graphics_lib *pvr_gpl_from_handle(VkPipeline h)
{
   VK_FROM_HANDLE(pvr_pipeline, p, h);
   return p && p->type == PVR_PIPELINE_TYPE_GRAPHICS_LIB ? container_of(p, struct pvr_graphics_lib, base) : NULL;
}

static void pvr_gpl_merge_states(struct vk_graphics_pipeline_state *state, const VkGraphicsPipelineCreateInfo *ci)
{
   const VkPipelineLibraryCreateInfoKHR *li = vk_find_struct_const(ci->pNext, PIPELINE_LIBRARY_CREATE_INFO_KHR);
   for (uint32_t i = 0; li && i < li->libraryCount; i++) {
      const struct pvr_graphics_lib *lib = pvr_gpl_from_handle(li->pLibraries[i]);
      if (lib)
         vk_graphics_pipeline_state_merge(state, &lib->state);
   }
}

static void pvr_gpl_stage_free(struct pvr_device *device, const VkAllocationCallbacks *alloc, struct pvr_gpl_stage *st)
{
   vk_free2(&device->vk.alloc, alloc, st->mem);
   st->mem = NULL;
}

static VkResult pvr_gpl_stage_copy(struct pvr_device *device, const VkAllocationCallbacks *alloc,
                                   struct pvr_gpl_stage *dst, const VkPipelineShaderStageCreateInfo *src)
{
   const uint32_t *code = NULL;
   size_t code_size = 0;
   VK_FROM_HANDLE(vk_shader_module, module, src->module);
   const VkShaderModuleCreateInfo *mci = vk_find_struct_const(src->pNext, SHADER_MODULE_CREATE_INFO);
   if (module && module->size) {
      code = (const uint32_t *)module->data;
      code_size = module->size;
   } else if (mci) {
      code = mci->pCode;
      code_size = mci->codeSize;
   }
   if (!code)
      return vk_error(device, VK_ERROR_FEATURE_NOT_PRESENT); /* a module identifier: not offered */

   const VkSpecializationInfo *si = src->pSpecializationInfo;
   const size_t name_len = strlen(src->pName) + 1;
   const size_t map_size = si ? si->mapEntryCount * sizeof(VkSpecializationMapEntry) : 0;
   const size_t data_size = si ? si->dataSize : 0;
   uint8_t *m = vk_alloc2(&device->vk.alloc, alloc, code_size + map_size + data_size + name_len, 8,
                          VK_SYSTEM_ALLOCATION_SCOPE_OBJECT);
   if (!m)
      return vk_error(device, VK_ERROR_OUT_OF_HOST_MEMORY);
   memset(dst, 0, sizeof(*dst));
   dst->mem = m;
   memcpy(m, code, code_size);
   if (map_size)
      memcpy(m + code_size, si->pMapEntries, map_size);
   if (data_size)
      memcpy(m + code_size + map_size, si->pData, data_size);
   memcpy(m + code_size + map_size + data_size, src->pName, name_len);

   const void *next = NULL;
   const VkPipelineRobustnessCreateInfoEXT *rob = vk_find_struct_const(src->pNext, PIPELINE_ROBUSTNESS_CREATE_INFO_EXT);
   if (rob) {
      dst->robust = *rob;
      dst->robust.pNext = next;
      next = &dst->robust;
   }
   const VkPipelineShaderStageRequiredSubgroupSizeCreateInfo *sg =
      vk_find_struct_const(src->pNext, PIPELINE_SHADER_STAGE_REQUIRED_SUBGROUP_SIZE_CREATE_INFO);
   if (sg) {
      dst->subgroup = *sg;
      dst->subgroup.pNext = next;
      next = &dst->subgroup;
   }
   dst->smci = (VkShaderModuleCreateInfo){
      .sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
      .pNext = next,
      .codeSize = code_size,
      .pCode = (const uint32_t *)m,
   };
   if (si) {
      dst->spec = (VkSpecializationInfo){
         .mapEntryCount = si->mapEntryCount,
         .pMapEntries = (const VkSpecializationMapEntry *)(m + code_size),
         .dataSize = data_size,
         .pData = m + code_size + map_size,
      };
   }
   dst->info = (VkPipelineShaderStageCreateInfo){
      .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
      .pNext = &dst->smci,
      .flags = src->flags,
      .stage = src->stage,
      .module = VK_NULL_HANDLE,
      .pName = (const char *)(m + code_size + map_size + data_size),
      .pSpecializationInfo = si ? &dst->spec : NULL,
   };
   return VK_SUCCESS;
}

static void pvr_gpl_copy_vi(struct pvr_graphics_lib *lib, const VkPipelineVertexInputStateCreateInfo *vi)
{
   lib->has_vi = true;
   lib->vi = *vi;
   lib->vi.pNext = NULL;
   const uint32_t nb = MIN2(vi->vertexBindingDescriptionCount, ARRAY_SIZE(lib->vi_bind));
   const uint32_t na = MIN2(vi->vertexAttributeDescriptionCount, ARRAY_SIZE(lib->vi_attr));
   memcpy(lib->vi_bind, vi->pVertexBindingDescriptions, nb * sizeof(lib->vi_bind[0]));
   memcpy(lib->vi_attr, vi->pVertexAttributeDescriptions, na * sizeof(lib->vi_attr[0]));
   lib->vi.vertexBindingDescriptionCount = nb;
   lib->vi.vertexAttributeDescriptionCount = na;
   lib->vi.pVertexBindingDescriptions = lib->vi_bind;
   lib->vi.pVertexAttributeDescriptions = lib->vi_attr;
   const VkPipelineVertexInputDivisorStateCreateInfo *div =
      vk_find_struct_const(vi->pNext, PIPELINE_VERTEX_INPUT_DIVISOR_STATE_CREATE_INFO);
   if (div) {
      const uint32_t nd = MIN2(div->vertexBindingDivisorCount, ARRAY_SIZE(lib->vi_divs));
      lib->vi_div = *div;
      lib->vi_div.pNext = NULL;
      memcpy(lib->vi_divs, div->pVertexBindingDivisors, nd * sizeof(lib->vi_divs[0]));
      lib->vi_div.vertexBindingDivisorCount = nd;
      lib->vi_div.pVertexBindingDivisors = lib->vi_divs;
      lib->vi.pNext = &lib->vi_div;
   }
}

/* the attachment formats only with fragment output state: without it they are ignored (may be anything) */
static void pvr_gpl_copy_ri(struct pvr_graphics_lib *lib, const VkPipelineRenderingCreateInfo *ri, bool fo)
{
   lib->has_ri = true;
   lib->ri = *ri;
   lib->ri.pNext = NULL;
   const uint32_t n = fo ? MIN2(ri->colorAttachmentCount, ARRAY_SIZE(lib->ri_formats)) : 0;
   if (n && ri->pColorAttachmentFormats)
      memcpy(lib->ri_formats, ri->pColorAttachmentFormats, n * sizeof(VkFormat));
   lib->ri.colorAttachmentCount = n;
   lib->ri.pColorAttachmentFormats = n && ri->pColorAttachmentFormats ? lib->ri_formats : NULL;
   if (!fo) {
      lib->ri.depthAttachmentFormat = VK_FORMAT_UNDEFINED;
      lib->ri.stencilAttachmentFormat = VK_FORMAT_UNDEFINED;
   }
}

/* a layout with every set any of @layouts has (independent sets: each library holds its own) */
static struct vk_pipeline_layout *pvr_gpl_merge_layouts(struct pvr_device *device,
                                                        struct vk_pipeline_layout *const *layouts, unsigned count)
{
   struct vk_pipeline_layout *only = NULL;
   unsigned n = 0;
   for (unsigned i = 0; i < count; i++) {
      if (!layouts[i] || layouts[i] == only)
         continue;
      only = layouts[i];
      n++;
   }
   if (n <= 1)
      return only ? vk_pipeline_layout_ref(only) : NULL;

   VkDescriptorSetLayout sets[MESA_VK_MAX_DESCRIPTOR_SETS] = { 0 };
   VkPushConstantRange ranges[MESA_VK_MAX_PUSH_CONSTANT_RANGES];
   uint32_t set_count = 0, range_count = 0;
   VkPipelineLayoutCreateFlags flags = 0;
   for (unsigned i = 0; i < count; i++) {
      const struct vk_pipeline_layout *l = layouts[i];
      if (!l)
         continue;
      flags |= l->create_flags;
      for (unsigned s = 0; s < l->set_count; s++) {
         if (l->set_layouts[s] && !sets[s])
            sets[s] = vk_descriptor_set_layout_to_handle(l->set_layouts[s]);
      }
      set_count = MAX2(set_count, l->set_count);
      for (unsigned r = 0; r < l->push_range_count; r++) {
         bool seen = false;
         for (unsigned q = 0; q < range_count && !seen; q++)
            seen = !memcmp(&ranges[q], &l->push_ranges[r], sizeof(ranges[q]));
         if (!seen && range_count + 1 < ARRAY_SIZE(ranges))
            ranges[range_count++] = l->push_ranges[r];
      }
   }
   const VkPipelineLayoutCreateInfo info = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
      .flags = flags,
      .setLayoutCount = set_count,
      .pSetLayouts = sets,
      .pushConstantRangeCount = range_count,
      .pPushConstantRanges = ranges,
   };
   return vk_pipeline_layout_zalloc(&device->vk, sizeof(struct vk_pipeline_layout), &info);
}

static void pvr_graphics_lib_destroy(struct pvr_device *device, const VkAllocationCallbacks *alloc,
                                     struct pvr_graphics_lib *lib)
{
   for (uint32_t i = 0; i < lib->stage_count; i++)
      pvr_gpl_stage_free(device, alloc, &lib->stages[i]);
   vk_free2(&device->vk.alloc, alloc, lib->state_mem);
   pvr_pipeline_finish(device, &lib->base);
   vk_free2(&device->vk.alloc, alloc, lib);
}

/* a stage of this library (a later one of the same stage replaces it) */
static VkResult pvr_gpl_add_stage(struct pvr_device *device, const VkAllocationCallbacks *alloc,
                                  struct pvr_graphics_lib *lib, const VkPipelineShaderStageCreateInfo *st, bool vifd)
{
   uint32_t i = 0;
   while (i < lib->stage_count && lib->stages[i].info.stage != st->stage)
      i++;
   if (i == ARRAY_SIZE(lib->stages))
      return vk_error(device, VK_ERROR_UNKNOWN);
   struct pvr_gpl_stage tmp;
   const VkResult result = pvr_gpl_stage_copy(device, alloc, &tmp, st);
   if (result != VK_SUCCESS)
      return result;
   if (i < lib->stage_count)
      pvr_gpl_stage_free(device, alloc, &lib->stages[i]);
   else
      lib->stage_count++;
   lib->stages[i] = tmp;
   lib->stages[i].vifd = vifd;
   /* the copy points into itself */
   lib->stages[i].info.pNext = &lib->stages[i].smci;
   if (tmp.info.pSpecializationInfo)
      lib->stages[i].info.pSpecializationInfo = &lib->stages[i].spec;
   const void *next = NULL;
   if (tmp.robust.sType) {
      lib->stages[i].robust.pNext = next;
      next = &lib->stages[i].robust;
   }
   if (tmp.subgroup.sType) {
      lib->stages[i].subgroup.pNext = next;
      next = &lib->stages[i].subgroup;
   }
   lib->stages[i].smci.pNext = next;
   return VK_SUCCESS;
}

static VkResult pvr_graphics_lib_create(struct pvr_device *device, const VkGraphicsPipelineCreateInfo *ci,
                                        const VkAllocationCallbacks *alloc, VkPipeline *out)
{
   struct pvr_graphics_lib *lib =
      vk_zalloc2(&device->vk.alloc, alloc, sizeof(*lib), 8, VK_SYSTEM_ALLOCATION_SCOPE_OBJECT);
   if (!lib)
      return vk_error(device, VK_ERROR_OUT_OF_HOST_MEMORY);
   pvr_pipeline_init(device, PVR_PIPELINE_TYPE_GRAPHICS_LIB, VK_NULL_HANDLE, &lib->base);
   lib->base.pipeline_flags = vk_graphics_pipeline_create_flags(ci);

   const VkGraphicsPipelineLibraryCreateInfoEXT *gi = vk_find_struct_const(ci->pNext, GRAPHICS_PIPELINE_LIBRARY_CREATE_INFO_EXT);
   const VkPipelineLibraryCreateInfoKHR *li = vk_find_struct_const(ci->pNext, PIPELINE_LIBRARY_CREATE_INFO_KHR);
   const VkGraphicsPipelineLibraryFlagsEXT own = gi ? gi->flags : 0;
   const VkGraphicsPipelineLibraryFlagsEXT shaders = VK_GRAPHICS_PIPELINE_LIBRARY_PRE_RASTERIZATION_SHADERS_BIT_EXT |
                                                     VK_GRAPHICS_PIPELINE_LIBRARY_FRAGMENT_SHADER_BIT_EXT;
   VkResult result = VK_SUCCESS;

   struct vk_pipeline_layout *layouts[1 + 8] = { 0 };
   unsigned nl = 0;
   if (own & shaders)
      layouts[nl++] = vk_pipeline_layout_from_handle(ci->layout);

   /* the libraries this one is made of */
   for (uint32_t i = 0; li && i < li->libraryCount && result == VK_SUCCESS; i++) {
      const struct pvr_graphics_lib *sub = pvr_gpl_from_handle(li->pLibraries[i]);
      if (!sub)
         continue;
      lib->lib_flags |= sub->lib_flags;
      for (uint32_t s = 0; s < sub->stage_count && result == VK_SUCCESS; s++)
         result = pvr_gpl_add_stage(device, alloc, lib, &sub->stages[s].info, sub->stages[s].vifd);
      if (sub->has_vi)
         pvr_gpl_copy_vi(lib, &sub->vi);
      if (sub->has_rp) {
         lib->has_rp = true;
         lib->render_pass = sub->render_pass;
         lib->subpass = sub->subpass;
      }
      if (sub->has_ri && (!lib->has_ri || (sub->lib_flags & VK_GRAPHICS_PIPELINE_LIBRARY_FRAGMENT_OUTPUT_INTERFACE_BIT_EXT)))
         pvr_gpl_copy_ri(lib, &sub->ri, true); /* already sanitized */
      if (sub->has_robust && !lib->has_robust) {
         lib->has_robust = true;
         lib->robust = sub->robust;
      }
      if (nl < ARRAY_SIZE(layouts))
         layouts[nl++] = sub->base.layout;
   }
   lib->lib_flags |= own;

   /* its own parts */
   VkShaderStageFlags allowed = 0;
   if (own & VK_GRAPHICS_PIPELINE_LIBRARY_PRE_RASTERIZATION_SHADERS_BIT_EXT)
      allowed |= VK_SHADER_STAGE_ALL_GRAPHICS & ~VK_SHADER_STAGE_FRAGMENT_BIT;
   if (own & VK_GRAPHICS_PIPELINE_LIBRARY_FRAGMENT_SHADER_BIT_EXT)
      allowed |= VK_SHADER_STAGE_FRAGMENT_BIT;
   for (uint32_t i = 0; i < ci->stageCount && result == VK_SUCCESS; i++) {
      if (ci->pStages[i].stage & allowed)
         result = pvr_gpl_add_stage(device, alloc, lib, &ci->pStages[i],
                                    lib->base.pipeline_flags & VK_PIPELINE_CREATE_2_VIEW_INDEX_FROM_DEVICE_INDEX_BIT_KHR);
   }
   if ((own & VK_GRAPHICS_PIPELINE_LIBRARY_VERTEX_INPUT_INTERFACE_BIT_EXT) && ci->pVertexInputState)
      pvr_gpl_copy_vi(lib, ci->pVertexInputState);
   if (own & (shaders | VK_GRAPHICS_PIPELINE_LIBRARY_FRAGMENT_OUTPUT_INTERFACE_BIT_EXT)) {
      if (ci->renderPass) {
         lib->has_rp = true;
         lib->render_pass = ci->renderPass;
         lib->subpass = ci->subpass;
      }
      const VkPipelineRenderingCreateInfo *ri = vk_find_struct_const(ci->pNext, PIPELINE_RENDERING_CREATE_INFO);
      if (ri && !ci->renderPass && (!lib->has_ri || (own & VK_GRAPHICS_PIPELINE_LIBRARY_FRAGMENT_OUTPUT_INTERFACE_BIT_EXT)))
         pvr_gpl_copy_ri(lib, ri, own & VK_GRAPHICS_PIPELINE_LIBRARY_FRAGMENT_OUTPUT_INTERFACE_BIT_EXT);
   }
   const VkPipelineRobustnessCreateInfoEXT *rob = vk_find_struct_const(ci->pNext, PIPELINE_ROBUSTNESS_CREATE_INFO_EXT);
   if (rob) {
      lib->has_robust = true;
      lib->robust = *rob;
      lib->robust.pNext = NULL;
   }
   if (result != VK_SUCCESS)
      goto fail;

   lib->base.layout = pvr_gpl_merge_layouts(device, layouts, nl);

   /* the graphics state: the libraries', then this create info's, copied into memory of its own */
   {
      struct vk_graphics_pipeline_all_state all;
      struct vk_graphics_pipeline_state state;
      struct vk_multiview_state mv;
      struct vk_render_pass_state rp;
      memset(&all, 0, sizeof(all));
      memset(&state, 0, sizeof(state));
      memset(&mv, 0, sizeof(mv));
      memset(&rp, 0, sizeof(rp));
      /*
       * renderPass is ignored (may be anything) in a library without these parts; the rendering info's formats
       * without fragment output state (its view mask is read)
       */
      if ((own & VK_GRAPHICS_PIPELINE_LIBRARY_FRAGMENT_OUTPUT_INTERFACE_BIT_EXT) || ((own & shaders) && ci->renderPass)) {
         pvr_create_renderpass_state(ci, &mv, &rp);
      } else if (own & shaders) {
         const VkPipelineRenderingCreateInfo *ri = vk_find_struct_const(ci->pNext, PIPELINE_RENDERING_CREATE_INFO);
         mv.view_mask = ri ? ri->viewMask : 0;
      }
      pvr_gpl_merge_states(&state, ci);
      result = vk_graphics_pipeline_state_fill(&device->vk, &state, ci, &mv, &rp, 0, &all, NULL, 0, NULL);
      if (result != VK_SUCCESS)
         goto fail;
      BITSET_COPY(lib->state.dynamic, state.dynamic);
      result = vk_graphics_pipeline_state_copy(&device->vk, &lib->state, &state, alloc,
                                               VK_SYSTEM_ALLOCATION_SCOPE_OBJECT, &lib->state_mem);
      if (result != VK_SUCCESS)
         goto fail;
   }

   *out = pvr_pipeline_to_handle(&lib->base);
   return VK_SUCCESS;

fail:
   pvr_graphics_lib_destroy(device, alloc, lib);
   return result;
}

/*
 * The create info of a linked pipeline: its own, with the libraries' stages, vertex input, render pass or
 * rendering info, robustness and (merged) layout where it has none
 */
struct pvr_gpl_link {
   VkGraphicsPipelineCreateInfo ci;
   VkPipelineShaderStageCreateInfo stages[MESA_SHADER_FRAGMENT + 1 + 8];
   VkPipelineRenderingCreateInfo ri;
   VkPipelineRobustnessCreateInfoEXT robust;
   struct vk_pipeline_layout *layout; /* a reference, or NULL */
   VkShaderStageFlags lib_stages, vifd_stages;
};

static bool pvr_gpl_link_init(struct pvr_device *device, const VkGraphicsPipelineCreateInfo *ci,
                              struct pvr_gpl_link *l)
{
   const VkPipelineLibraryCreateInfoKHR *li = vk_find_struct_const(ci->pNext, PIPELINE_LIBRARY_CREATE_INFO_KHR);
   if (!li || !li->libraryCount)
      return false;

   memset(l, 0, sizeof(*l));
   l->ci = *ci;
   /* the parts the link's own create info has; what it does not have is ignored there (may be anything) */
   const VkGraphicsPipelineLibraryCreateInfoEXT *gi = vk_find_struct_const(ci->pNext, GRAPHICS_PIPELINE_LIBRARY_CREATE_INFO_EXT);
   const VkGraphicsPipelineLibraryFlagsEXT own = gi ? gi->flags : 0;
   if (!(own & VK_GRAPHICS_PIPELINE_LIBRARY_VERTEX_INPUT_INTERFACE_BIT_EXT))
      l->ci.pVertexInputState = NULL;
   if (!(own & (VK_GRAPHICS_PIPELINE_LIBRARY_PRE_RASTERIZATION_SHADERS_BIT_EXT |
                VK_GRAPHICS_PIPELINE_LIBRARY_FRAGMENT_SHADER_BIT_EXT |
                VK_GRAPHICS_PIPELINE_LIBRARY_FRAGMENT_OUTPUT_INTERFACE_BIT_EXT))) {
      l->ci.renderPass = VK_NULL_HANDLE;
      l->ci.subpass = 0;
   }
   uint32_t n = 0;
   VkShaderStageFlags allowed = 0;
   if (own & VK_GRAPHICS_PIPELINE_LIBRARY_PRE_RASTERIZATION_SHADERS_BIT_EXT)
      allowed |= VK_SHADER_STAGE_ALL_GRAPHICS & ~VK_SHADER_STAGE_FRAGMENT_BIT;
   if (own & VK_GRAPHICS_PIPELINE_LIBRARY_FRAGMENT_SHADER_BIT_EXT)
      allowed |= VK_SHADER_STAGE_FRAGMENT_BIT;
   for (uint32_t i = 0; allowed && i < ci->stageCount && n < ARRAY_SIZE(l->stages); i++) {
      if (ci->pStages[i].stage & allowed)
         l->stages[n++] = ci->pStages[i];
   }

   struct vk_pipeline_layout *layouts[1 + 8] = { vk_pipeline_layout_from_handle(ci->layout) };
   unsigned nl = 1;
   const struct pvr_graphics_lib *rp_lib = NULL, *ri_lib = NULL, *rob_lib = NULL;
   for (uint32_t i = 0; i < li->libraryCount; i++) {
      const struct pvr_graphics_lib *lib = pvr_gpl_from_handle(li->pLibraries[i]);
      if (!lib)
         continue;
      for (uint32_t s = 0; s < lib->stage_count && n < ARRAY_SIZE(l->stages); s++) {
         l->stages[n++] = lib->stages[s].info;
         l->lib_stages |= lib->stages[s].info.stage;
         if (lib->stages[s].vifd)
            l->vifd_stages |= lib->stages[s].info.stage;
      }
      if (lib->has_vi && !l->ci.pVertexInputState)
         l->ci.pVertexInputState = &lib->vi;
      if (lib->has_rp && (!rp_lib || (lib->lib_flags & VK_GRAPHICS_PIPELINE_LIBRARY_FRAGMENT_OUTPUT_INTERFACE_BIT_EXT)))
         rp_lib = lib;
      if (lib->has_ri && (!ri_lib || (lib->lib_flags & VK_GRAPHICS_PIPELINE_LIBRARY_FRAGMENT_OUTPUT_INTERFACE_BIT_EXT)))
         ri_lib = lib;
      if (lib->has_robust && !rob_lib)
         rob_lib = lib;
      if (nl < ARRAY_SIZE(layouts))
         layouts[nl++] = lib->base.layout;
   }
   l->ci.stageCount = n;
   l->ci.pStages = l->stages;
   if (!l->ci.renderPass && rp_lib) {
      l->ci.renderPass = rp_lib->render_pass;
      l->ci.subpass = rp_lib->subpass;
   }

   const void *next = ci->pNext;
   /* the library's comes first (found first) where the link's own would be ignored */
   if (!l->ci.renderPass && ri_lib &&
       (!(own & VK_GRAPHICS_PIPELINE_LIBRARY_FRAGMENT_OUTPUT_INTERFACE_BIT_EXT) ||
        !vk_find_struct_const(ci->pNext, PIPELINE_RENDERING_CREATE_INFO))) {
      l->ri = ri_lib->ri;
      l->ri.pNext = next;
      next = &l->ri;
   }
   if (rob_lib && !vk_find_struct_const(ci->pNext, PIPELINE_ROBUSTNESS_CREATE_INFO_EXT)) {
      l->robust = rob_lib->robust;
      l->robust.pNext = next;
      next = &l->robust;
   }
   l->ci.pNext = next;

   l->layout = pvr_gpl_merge_layouts(device, layouts, nl);
   l->ci.layout = vk_pipeline_layout_to_handle(l->layout);
   return true;
}

static VkResult
pvr_graphics_pipeline_create_full(struct pvr_device *device, struct vk_pipeline_cache *cache,
                                  const VkGraphicsPipelineCreateInfo *pCreateInfo,
                                  const VkAllocationCallbacks *allocator, VkPipeline *const pipeline_out,
                                  VkShaderStageFlags lib_stages, VkShaderStageFlags vifd_stages);

/* If allocator == NULL, the internal one will be used. */
static VkResult
pvr_graphics_pipeline_create(struct pvr_device *device,
                             struct vk_pipeline_cache *cache,
                             const VkGraphicsPipelineCreateInfo *pCreateInfo,
                             const VkAllocationCallbacks *allocator,
                             VkPipeline *const pipeline_out)
{
   if (vk_graphics_pipeline_create_flags(pCreateInfo) & VK_PIPELINE_CREATE_2_LIBRARY_BIT_KHR)
      return pvr_graphics_lib_create(device, pCreateInfo, allocator, pipeline_out);

   struct pvr_gpl_link link;
   if (pvr_gpl_link_init(device, pCreateInfo, &link)) {
      VkResult r = pvr_graphics_pipeline_create_full(device, cache, &link.ci, allocator, pipeline_out, link.lib_stages,
                                                     link.vifd_stages);
      if (link.layout)
         vk_pipeline_layout_unref(&device->vk, link.layout);
      return r;
   }
   return pvr_graphics_pipeline_create_full(device, cache, pCreateInfo, allocator, pipeline_out, 0, 0);
}

static VkResult
pvr_graphics_pipeline_create_full(struct pvr_device *device,
                                  struct vk_pipeline_cache *cache,
                                  const VkGraphicsPipelineCreateInfo *pCreateInfo,
                                  const VkAllocationCallbacks *allocator,
                                  VkPipeline *const pipeline_out,
                                  VkShaderStageFlags lib_stages,
                                  VkShaderStageFlags vifd_stages)
{
   struct pvr_graphics_pipeline *gfx_pipeline;
   VkResult result;

   gfx_pipeline = vk_zalloc2(&device->vk.alloc,
                             allocator,
                             sizeof(*gfx_pipeline),
                             8,
                             VK_SYSTEM_ALLOCATION_SCOPE_DEVICE);
   if (!gfx_pipeline)
      return vk_error(device, VK_ERROR_OUT_OF_HOST_MEMORY);
   gfx_pipeline->apple_gpl_lib_stages = lib_stages;
   gfx_pipeline->apple_gpl_vifd_stages = vifd_stages;

   /* Compiles and uploads shaders and PDS programs too. */
   result = pvr_graphics_pipeline_init(device,
                                       cache,
                                       pCreateInfo,
                                       allocator,
                                       gfx_pipeline);
   if (result != VK_SUCCESS) {
      vk_free2(&device->vk.alloc, allocator, gfx_pipeline);
      return result;
   }

   *pipeline_out = pvr_pipeline_to_handle(&gfx_pipeline->base);

   return VK_SUCCESS;
}

VkResult PVR_PER_ARCH(CreateGraphicsPipelines)(
   VkDevice _device,
   VkPipelineCache pipelineCache,
   uint32_t createInfoCount,
   const VkGraphicsPipelineCreateInfo *pCreateInfos,
   const VkAllocationCallbacks *pAllocator,
   VkPipeline *pPipelines)
{
   VK_FROM_HANDLE(vk_pipeline_cache, cache, pipelineCache);
   VK_FROM_HANDLE(pvr_device, device, _device);
   VkResult result = VK_SUCCESS;

   for (uint32_t i = 0; i < createInfoCount; i++) {
      const VkResult local_result =
         pvr_graphics_pipeline_create(device,
                                      cache,
                                      &pCreateInfos[i],
                                      pAllocator,
                                      &pPipelines[i]);
      if (local_result != VK_SUCCESS) {
         /* VK_PIPELINE_COMPILE_REQUIRED is no error: one is kept */
         if (result >= VK_SUCCESS)
            result = local_result;
         pPipelines[i] = VK_NULL_HANDLE;
         if (vk_graphics_pipeline_create_flags(&pCreateInfos[i]) &
             VK_PIPELINE_CREATE_2_EARLY_RETURN_ON_FAILURE_BIT_KHR) {
            for (uint32_t j = i + 1; j < createInfoCount; j++)
               pPipelines[j] = VK_NULL_HANDLE;
            break;
         }
      }
   }

   return result;
}

/*****************************************************************************
   Other functions
*****************************************************************************/

void PVR_PER_ARCH(DestroyPipeline)(VkDevice _device,
                                   VkPipeline _pipeline,
                                   const VkAllocationCallbacks *pAllocator)
{
   VK_FROM_HANDLE(pvr_pipeline, pipeline, _pipeline);
   VK_FROM_HANDLE(pvr_device, device, _device);

   if (!pipeline)
      return;

   switch (pipeline->type) {
   case PVR_PIPELINE_TYPE_GRAPHICS: {
      struct pvr_graphics_pipeline *const gfx_pipeline =
         to_pvr_graphics_pipeline(pipeline);

      pvr_graphics_pipeline_destroy(device, pAllocator, gfx_pipeline);
      break;
   }

   case PVR_PIPELINE_TYPE_COMPUTE: {
      struct pvr_compute_pipeline *const compute_pipeline =
         to_pvr_compute_pipeline(pipeline);

      pvr_compute_pipeline_destroy(device, pAllocator, compute_pipeline);
      break;
   }

   case PVR_PIPELINE_TYPE_GRAPHICS_LIB:
      pvr_graphics_lib_destroy(device, pAllocator, container_of(pipeline, struct pvr_graphics_lib, base));
      break;

   default:
      UNREACHABLE("Unknown pipeline type.");
   }
}

static uint32_t pvr_get_executable_count(struct pvr_pipeline *pipeline)
{
   uint32_t exe_count = 0;

   switch (pipeline->type) {
   case PVR_PIPELINE_TYPE_GRAPHICS: {
      struct pvr_graphics_pipeline *const gfx_pipeline =
         to_pvr_graphics_pipeline(pipeline);

      /*
       * apple-g4p (2026-12-07): two executables at most, the vertex one standing for the pre-rasterisation stages
       * (geometry / tessellation run as compute plus the rast VS: pvr_poly), the fragment one; a GS pipeline counted
       * three and asserted (pipeline.monolithic.executable_properties.graphics.vertex_stage_geometry_stage_*)
       */
      exe_count = 1;
      if (gfx_pipeline->stage_indices[MESA_SHADER_FRAGMENT] != ~0)
         exe_count++;
      break;
   }

   case PVR_PIPELINE_TYPE_COMPUTE: {
      /* Compute pipelines always only have one executable. */
      exe_count = 1;
      break;
   }

   case PVR_PIPELINE_TYPE_GRAPHICS_LIB: /* compiled at link: no executables */
      break;

   default:
      UNREACHABLE("Unknown pipeline type.");
   }

   return exe_count;
}

VkResult PVR_PER_ARCH(GetPipelineExecutableStatisticsKHR)(
   UNUSED VkDevice _device,
   const VkPipelineExecutableInfoKHR *pExecutableInfo,
   uint32_t *pStatisticCount,
   VkPipelineExecutableStatisticKHR *pStatistics)
{
   VK_FROM_HANDLE(pvr_pipeline, pipeline, pExecutableInfo->pipeline);
   VK_OUTARRAY_MAKE_TYPED(VkPipelineExecutableStatisticKHR,
                          out,
                          pStatistics,
                          pStatisticCount);

   switch (pipeline->type) {
   case PVR_PIPELINE_TYPE_GRAPHICS: {
      struct pvr_graphics_pipeline *const gfx_pipeline =
         to_pvr_graphics_pipeline(pipeline);

      if (pExecutableInfo->executableIndex == 0) {
         if (gfx_pipeline->vs_stats)
            vk_add_pvr_stats(out, gfx_pipeline->vs_stats);
      } else {
         assert(pExecutableInfo->executableIndex == 1);
         if (gfx_pipeline->fs_stats)
            vk_add_pvr_stats(out, gfx_pipeline->fs_stats);
      }
      break;
   }

   case PVR_PIPELINE_TYPE_COMPUTE: {
      struct pvr_compute_pipeline *const compute_pipeline =
         to_pvr_compute_pipeline(pipeline);

      assert(pExecutableInfo->executableIndex == 0);
      if (compute_pipeline->cs_stats)
         vk_add_pvr_stats(out, compute_pipeline->cs_stats);
      break;
   }

   case PVR_PIPELINE_TYPE_GRAPHICS_LIB: /* compiled at link: nothing to report */
      break;

   default:
      UNREACHABLE("Unknown pipeline type.");
   }

   return vk_outarray_status(&out);
}

VkResult PVR_PER_ARCH(GetPipelineExecutablePropertiesKHR)(
   VkDevice _device,
   const VkPipelineInfoKHR *pPipelineInfo,
   uint32_t *pExecutableCount,
   VkPipelineExecutablePropertiesKHR *pProperties)
{
   VK_FROM_HANDLE(pvr_device, device, _device);
   VK_FROM_HANDLE(pvr_pipeline, pipeline, pPipelineInfo->pipeline);
   ASSERTED uint32_t actualExeCount = pvr_get_executable_count(pipeline);

   /* Due to individual shaders currently being stored as individual members
    * of pvr_graphics_pipeline, if support is added for a new shader stage,
    * this code will need to be updated.
    */
   assert(actualExeCount >= 1 && actualExeCount <= 2);

   VK_OUTARRAY_MAKE_TYPED(VkPipelineExecutablePropertiesKHR,
                          out,
                          pProperties,
                          pExecutableCount);

   switch (pipeline->type) {
   case PVR_PIPELINE_TYPE_GRAPHICS: {
      struct pvr_graphics_pipeline *const gfx_pipeline =
         to_pvr_graphics_pipeline(pipeline);

      vk_outarray_append_typed (VkPipelineExecutablePropertiesKHR,
                                &out,
                                vertProps) {
         vertProps->stages |= VK_SHADER_STAGE_VERTEX_BIT;
         if (gfx_pipeline->stage_indices[MESA_SHADER_GEOMETRY] != ~0)
            vertProps->stages |= VK_SHADER_STAGE_GEOMETRY_BIT;
         if (gfx_pipeline->stage_indices[MESA_SHADER_TESS_CTRL] != ~0)
            vertProps->stages |= VK_SHADER_STAGE_TESSELLATION_CONTROL_BIT;
         if (gfx_pipeline->stage_indices[MESA_SHADER_TESS_EVAL] != ~0)
            vertProps->stages |= VK_SHADER_STAGE_TESSELLATION_EVALUATION_BIT;
         VK_COPY_STR(vertProps->name, "vertex");
         VK_COPY_STR(vertProps->description, "Vulkan Vertex Shader");
         vertProps->subgroupSize = device->pdevice->vk.properties.subgroupSize;
      }

      if (gfx_pipeline->stage_indices[MESA_SHADER_FRAGMENT] != ~0) {
         vk_outarray_append_typed (VkPipelineExecutablePropertiesKHR,
                                   &out,
                                   fragProps) {
            fragProps->stages |= VK_SHADER_STAGE_FRAGMENT_BIT;
            VK_COPY_STR(fragProps->name, "fragment");
            VK_COPY_STR(fragProps->description, "Vulkan Fragment Shader");
            fragProps->subgroupSize =
               device->pdevice->vk.properties.subgroupSize;
         }
      }

      break;
   }

   case PVR_PIPELINE_TYPE_COMPUTE: {
      vk_outarray_append_typed (VkPipelineExecutablePropertiesKHR,
                                &out,
                                compProps) {
         compProps->stages = VK_SHADER_STAGE_COMPUTE_BIT;
         VK_COPY_STR(compProps->name, "compute");
         VK_COPY_STR(compProps->description, "Vulkan Compute Shader");
         compProps->subgroupSize = device->pdevice->vk.properties.subgroupSize;
      }
      break;
   }
   case PVR_PIPELINE_TYPE_GRAPHICS_LIB: /* compiled at link: nothing to report */
      break;

   default:
      UNREACHABLE("Unknown pipeline type.");
   }

   return vk_outarray_status(&out);
}

static bool
write_ir_text(VkPipelineExecutableInternalRepresentationKHR *ir,
              const char *data)
{
   ir->isText = VK_TRUE;

   size_t data_len = strlen(data) + 1;

   if (ir->pData == NULL) {
      ir->dataSize = data_len;
      return true;
   }

   strncpy(ir->pData, data, ir->dataSize);
   if (ir->dataSize < data_len)
      return false;

   ir->dataSize = data_len;
   return true;
}

VkResult PVR_PER_ARCH(GetPipelineExecutableInternalRepresentationsKHR)(
   UNUSED VkDevice _device,
   UNUSED const VkPipelineExecutableInfoKHR *pExecutableInfo,
   uint32_t *pInternalRepresentationCount,
   VkPipelineExecutableInternalRepresentationKHR *pInternalRepresentations)
{
   VK_FROM_HANDLE(pvr_pipeline, pipeline, pExecutableInfo->pipeline);
   VK_OUTARRAY_MAKE_TYPED(VkPipelineExecutableInternalRepresentationKHR, out,
                          pInternalRepresentations,
                          pInternalRepresentationCount);
   bool incomplete_text = false;

   switch (pipeline->type) {
   case PVR_PIPELINE_TYPE_GRAPHICS: {
      struct pvr_graphics_pipeline *const gfx_pipeline =
         to_pvr_graphics_pipeline(pipeline);

      if (pExecutableInfo->executableIndex == 0) {
         if (gfx_pipeline->vs_nir_str) {
            vk_outarray_append_typed(VkPipelineExecutableInternalRepresentationKHR, &out, ir) {
               VK_COPY_STR(ir->name, "Final NIR shader IR");
               VK_COPY_STR(ir->description, "Final NIR shader IR to be ingested by the PCO backend");
               if (!write_ir_text(ir, gfx_pipeline->vs_nir_str))
                  incomplete_text = true;
            }
         }
      } else {
         assert(pExecutableInfo->executableIndex == 1);

         if (gfx_pipeline->fs_nir_str) {
            vk_outarray_append_typed(VkPipelineExecutableInternalRepresentationKHR, &out, ir) {
               VK_COPY_STR(ir->name, "Final NIR shader IR");
               VK_COPY_STR(ir->description, "Final NIR shader IR to be ingested by the PCO backend");
               if (!write_ir_text(ir, gfx_pipeline->fs_nir_str))
                  incomplete_text = true;
            }
         }
      }

      break;
   }

   case PVR_PIPELINE_TYPE_COMPUTE: {
      struct pvr_compute_pipeline *const compute_pipeline =
         to_pvr_compute_pipeline(pipeline);

      assert(pExecutableInfo->executableIndex == 0);

      if (compute_pipeline->cs_nir_str) {
         vk_outarray_append_typed(VkPipelineExecutableInternalRepresentationKHR, &out, ir) {
            VK_COPY_STR(ir->name, "Final NIR shader IR");
            VK_COPY_STR(ir->description, "Final NIR shader IR to be ingested by the PCO backend");
            if (!write_ir_text(ir, compute_pipeline->cs_nir_str))
               incomplete_text = true;
         }
      }

      break;
   }

   case PVR_PIPELINE_TYPE_GRAPHICS_LIB: /* compiled at link: nothing to report */
      break;

   default:
      UNREACHABLE("Unknown pipeline type.");
   }

   return incomplete_text ? VK_INCOMPLETE : vk_outarray_status(&out);
}
