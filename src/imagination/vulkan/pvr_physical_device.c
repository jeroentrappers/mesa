/*
 * Copyright © 2022 Imagination Technologies Ltd.
 *
 * based in part on anv driver which is:
 * Copyright © 2015 Intel Corporation
 *
 * based in part on v3dv driver which is:
 * Copyright © 2019 Raspberry Pi
 *
 * SPDX-License-Identifier: MIT
 */

#include "pvr_physical_device.h"

#include <sys/sysmacros.h>

#include "git_sha1.h"

#include "util/disk_cache.h"
#include "util/ralloc.h"
#include "util/os_misc.h"

#include "vk_util.h"
#include "vk_log.h"

#include "hwdef/pvr_hw_utils.h"
#include "hwdef/rogue_hw_utils.h"

#include "pco/pco.h"
#include "pco_uscgen_programs.h"

#include "pvr_device.h"
#include "pvr_dump_info.h"
#include "pvr_entrypoints.h"
#include "pvr_instance.h"
#include "pvr_macros.h"
#include "pvr_winsys.h"
#include "pvr_wsi.h"

#define VK_VENDOR_ID_IMAGINATION 0x1010

void pvr_physical_device_dump_info(const struct pvr_physical_device *pdevice,
                                   char *const *comp_display,
                                   char *const *comp_render)
{
   drmVersionPtr version_display = NULL, version_render;
   struct pvr_device_dump_info info = { 0 };

   if (pdevice->ws->display_fd >= 0)
      version_display = drmGetVersion(pdevice->ws->display_fd);

   version_render = drmGetVersion(pdevice->ws->render_fd);
   if (!version_render) {
      drmFreeVersion(version_display);
      return;
   }

   info.device_info = &pdevice->dev_info;
   info.device_runtime_info = &pdevice->dev_runtime_info;
   if (version_display) {
      info.drm_display.patchlevel = version_display->version_patchlevel;
      info.drm_display.major = version_display->version_major;
      info.drm_display.minor = version_display->version_minor;
      info.drm_display.name = version_display->name;
      info.drm_display.date = version_display->date;
      info.drm_display.comp = comp_display;
   }
   info.drm_render.patchlevel = version_render->version_patchlevel;
   info.drm_render.major = version_render->version_major;
   info.drm_render.minor = version_render->version_minor;
   info.drm_render.name = version_render->name;
   info.drm_render.date = version_render->date;
   info.drm_render.comp = comp_render;

   pvr_dump_physical_device_info(&info);

   drmFreeVersion(version_display);
   drmFreeVersion(version_render);
}

void pvr_physical_device_destroy(struct vk_physical_device *vk_pdevice)
{
   struct pvr_physical_device *pdevice =
      container_of(vk_pdevice, struct pvr_physical_device, vk);

   /* Be careful here. The device might not have been initialized. This can
    * happen since initialization is done in vkEnumeratePhysicalDevices() but
    * finish is done in vkDestroyInstance(). Make sure that you check for NULL
    * before freeing or that the freeing functions accept NULL pointers.
    */

   ralloc_free(pdevice->pco_ctx);

   pvr_wsi_finish(pdevice);

   pvr_physical_device_free_pipeline_cache(pdevice);

   if (pdevice->ws)
      pvr_winsys_destroy(pdevice->ws);

   vk_free(&pdevice->vk.instance->alloc, pdevice->render_path);
   vk_free(&pdevice->vk.instance->alloc, pdevice->display_path);

   vk_physical_device_finish(&pdevice->vk);

   vk_free(&pdevice->vk.instance->alloc, pdevice);
}

void pvr_physical_device_free_pipeline_cache(
   struct pvr_physical_device *const pdevice)
{
#ifdef ENABLE_SHADER_CACHE
   if (!pdevice->vk.disk_cache)
      return;

   disk_cache_destroy(pdevice->vk.disk_cache);
   pdevice->vk.disk_cache = NULL;
#else
   assert(pdevice->vk.disk_cache);
#endif /* ENABLE_SHADER_CACHE */
}

static void pvr_physical_device_get_supported_extensions(
   struct vk_device_extension_table *extensions, struct pvr_instance* instance)
{
   *extensions = (struct vk_device_extension_table){
      .KHR_bind_memory2 = true,
      .KHR_buffer_device_address = !g4p_opt(NOBDA), /* apple-g4p (2027-01-01; G4P_NOBDA=1 off) */
      .KHR_copy_commands2 = true,
      .KHR_create_renderpass2 = true,
      .KHR_dedicated_allocation = true,
      .KHR_depth_stencil_resolve = true,
      .KHR_descriptor_update_template = true,
      .KHR_device_group = true,
      .KHR_driver_properties = true,
      .KHR_dynamic_rendering = true,
      .KHR_external_fence = true,
      .KHR_external_fence_fd = true,
      .KHR_external_memory = true,
      .KHR_external_memory_fd = true,
      .KHR_external_semaphore = true,
      .KHR_external_semaphore_fd = true,
      .KHR_format_feature_flags2 = true,
      .KHR_get_memory_requirements2 = true,
      .KHR_global_priority = true,
      .KHR_image_format_list = true,
      .KHR_imageless_framebuffer = true,
      .KHR_incremental_present = PVR_USE_WSI_PLATFORM,
      .KHR_index_type_uint8 = true,
      .KHR_internally_synchronized_queues = true,
      .KHR_line_rasterization = true,
      .KHR_load_store_op_none = true,
      .KHR_maintenance1 = true,
      .KHR_maintenance2 = true,
      .KHR_maintenance3 = true,
      .KHR_maintenance4 = true,
      .KHR_maintenance5 = true,
      .KHR_maintenance6 = true,
      .KHR_maintenance7 = true,
      .KHR_maintenance8 = true,
      .KHR_map_memory2 = true,
      .KHR_multiview = true,
      .KHR_pipeline_library = true,
      .KHR_pipeline_executable_properties = true,
      .KHR_present_id = PVR_USE_WSI_PLATFORM,
      .KHR_present_id2 = PVR_USE_WSI_PLATFORM,
      .KHR_present_wait = PVR_USE_WSI_PLATFORM,
      .KHR_present_wait2 = PVR_USE_WSI_PLATFORM,
      .KHR_push_descriptor = true,
      .KHR_relaxed_block_layout = true,
      .KHR_robustness2 = true,
      .KHR_sampler_mirror_clamp_to_edge = true,
      .KHR_sampler_ycbcr_conversion = true,
      .KHR_separate_depth_stencil_layouts = true,
      .KHR_shader_draw_parameters = true,
      .KHR_shader_expect_assume = true,
      .KHR_shader_float_controls = true,
      .KHR_shader_float_controls2 = true,
      .KHR_shader_fma = true,
      .KHR_shader_integer_dot_product = true,
      .KHR_shader_non_semantic_info = true,
      .KHR_shader_relaxed_extended_instruction = true,
      .KHR_shader_subgroup_extended_types = true,
      .KHR_shader_subgroup_rotate = true,
      .KHR_shader_subgroup_uniform_control_flow = true,
      .KHR_shader_terminate_invocation = true,
      .KHR_shader_untyped_pointers = true,
      .KHR_spirv_1_4 = true,
      .KHR_storage_buffer_storage_class = true,
      .KHR_swapchain = PVR_USE_WSI_PLATFORM,
      .KHR_swapchain_maintenance1 = PVR_USE_WSI_PLATFORM,
      .KHR_swapchain_mutable_format = PVR_USE_WSI_PLATFORM,
      .KHR_synchronization2 = true,
      .KHR_timeline_semaphore = true,
      .KHR_unified_image_layouts = true,
      .KHR_uniform_buffer_standard_layout = true,
      .KHR_vertex_attribute_divisor = true,
      .KHR_vulkan_memory_model = true,
      .KHR_workgroup_memory_explicit_layout = true,
      .KHR_zero_initialize_workgroup_memory = true,
      .EXT_border_color_swizzle = true,
      .EXT_color_write_enable = true,
      .EXT_custom_border_color = true,
      .EXT_debug_marker = true,
      .EXT_depth_clamp_zero_one = true,
      .EXT_depth_clip_control = true,
      .EXT_depth_clip_enable = true,
      .EXT_device_memory_report = true,
      .EXT_display_control = PVR_USE_WSI_PLATFORM_DISPLAY,
      .EXT_extended_dynamic_state = true,
      .EXT_extended_dynamic_state2 = true,
      .EXT_depth_bias_control = true,
      .EXT_extended_dynamic_state3 = true,
      .EXT_external_memory_dma_buf = true,
      .EXT_global_priority = true,
      .EXT_global_priority_query = true,
      .EXT_graphics_pipeline_library = true, /* apple-g4p (2026-12-30): compiled at link (pvr_arch_pipeline.c) */
      .EXT_host_query_reset = true,
      .EXT_image_2d_view_of_3d = true,
      .EXT_image_drm_format_modifier = true,
      .EXT_image_robustness = true,
      .EXT_image_sliced_view_of_3d = true,
      .EXT_index_type_uint8 = true,
      .EXT_inline_uniform_block = true,
      .EXT_line_rasterization = true,
      .EXT_load_store_op_none = true,
      .EXT_map_memory_placed = true,
      .EXT_mutable_descriptor_type = true, /* apple-g4p (2026-12-30): pvr_descriptor_size MUTABLE */
      .EXT_multi_draw = true, /* apple-g4p (9.69): draw loops (pvr_arch_cmd_buffer.c) */
      .EXT_non_seamless_cube_map = true,
      .EXT_physical_device_drm = true,
      .EXT_primitive_topology_list_restart = true,
      .EXT_pipeline_creation_cache_control = true,
      .EXT_pipeline_robustness = true, /* apple-g4p (2026-12-21): Zink's GL contexts then ask for no bounds checks */
      .EXT_private_data = true,
      .EXT_provoking_vertex = true,
      .EXT_queue_family_foreign = true,
      .EXT_robustness2 = true,
      .EXT_scalar_block_layout = true,
      .EXT_separate_stencil_usage = true,
      .EXT_shader_demote_to_helper_invocation = true,
      .EXT_shader_replicated_composites = true,
      .EXT_shader_subgroup_ballot = true,
      .EXT_shader_subgroup_vote = true,
      .EXT_subgroup_size_control = true,
      .EXT_texel_buffer_alignment = true,
      .EXT_tooling_info = true,
      .EXT_transform_feedback = true,
      .EXT_vertex_attribute_divisor = true,
      .EXT_zero_initialize_device_memory = true,
#ifdef PVR_USE_WSI_PLATFORM
      .GOOGLE_display_timing =
         wsi_instance_supports_google_display_timing(&instance->vk,
                                                     &instance->drirc.options),
#endif
      .IMG_filter_linear_2d = true,
   };
}

static void pvr_physical_device_get_supported_features(
   const struct pvr_device_info *const dev_info,
   struct vk_features *const features)
{
   *features = (struct vk_features){
      /* Vulkan 1.0 */
      .robustBufferAccess = true,
      .fullDrawIndexUint32 = true,
      .imageCubeArray = true,
      .independentBlend = true,
      .geometryShader = false,
      .tessellationShader = false,
      .sampleRateShading = true,
      .dualSrcBlend = false,
      .logicOp = true,
      .multiDrawIndirect = true,
      .multiDraw = true,
      .drawIndirectFirstInstance = true,
      .depthClamp = false,
      .depthBiasClamp = true,
      .fillModeNonSolid = false,
      .depthBounds = false,
      .wideLines = true,
      .largePoints = true,
      .alphaToOne = true,
      /*
       * apple-g4p (2026-12-05): several viewports (the PPP takes 16). A GS's gl_ViewportIndex is emulated (one rast
       * draw per viewport, pvr_apple_poly_draw); the VS / TES cannot write it (no shaderOutputViewportIndex).
       */
      .multiViewport = true,
      .samplerAnisotropy = true,
      .textureCompressionETC2 = true,
      .textureCompressionASTC_LDR = !g4p_opt(NOASTC),
      .textureCompressionBC = false,
      .occlusionQueryPrecise = true,
      .pipelineStatisticsQuery = false,
      .vertexPipelineStoresAndAtomics = false, /* apple-g4p: see the A8 block in pvr_physical_device_init */
      .fragmentStoresAndAtomics = true,
      .shaderTessellationAndGeometryPointSize = false,
      .shaderImageGatherExtended = true,
      .shaderStorageImageExtendedFormats = true,
      .shaderStorageImageMultisample = false,
      .shaderStorageImageReadWithoutFormat = true,
      .shaderStorageImageWriteWithoutFormat = true,
      .shaderUniformBufferArrayDynamicIndexing = true,
      .shaderSampledImageArrayDynamicIndexing = true,
      .shaderStorageBufferArrayDynamicIndexing = true,
      .shaderStorageImageArrayDynamicIndexing = true,
      .shaderClipDistance = true,
      .shaderCullDistance = true,
      /*
       * apple-g4p (2026-12-06): double precision in software (pvr_fp64.c): tess_io with_f64 10 / 10, the feature
       * sample's fp64 cases pass, none crashed. G4P_NOF64=1: off.
       */
      .shaderFloat64 = g4p_opt(NOF64) == NULL,
      /*
       * apple-g4p (2026-12-06): 64-bit integers, lowered to 32-bit pairs (nir_lower_int64): tess_io with_i64 10 / 10,
       * the feature sample's int64 cases pass. G4P_NOINT64=1: off.
       */
      .shaderInt64 = g4p_opt(NOINT64) == NULL,
      /* apple-g4p (2026-12-06): G4P_INT16=1 (experiment): 16-bit integers, widened to 32 bits */
      .shaderInt16 = g4p_opt(INT16) != NULL || !g4p_opt(NOSMALLSTORE),
      .shaderResourceResidency = false,
      .shaderResourceMinLod = false,
      .sparseBinding = false,
      .sparseResidencyBuffer = false,
      .sparseResidencyImage2D = false,
      .sparseResidencyImage3D = false,
      .sparseResidency2Samples = false,
      .sparseResidency4Samples = false,
      .sparseResidency8Samples = false,
      .sparseResidency16Samples = false,
      .sparseResidencyAliased = false,
      .variableMultisampleRate = false,
      .inheritedQueries = false,

      /* Vulkan 1.1 */
      /*
       * apple-g4p (2027-01-01; on by default, G4P_NOSMALLSTORE=1 off): 8 / 16-bit buffer and push constant data, as words
       * (apple_mem_access_size_align: loads shifted, stores as word and / or atomics), and 8 / 16-bit integers in 32
       * bits
       */
      .storageBuffer16BitAccess = !g4p_opt(NOSMALLSTORE),
      .uniformAndStorageBuffer16BitAccess = !g4p_opt(NOSMALLSTORE),
      .storagePushConstant16 = !g4p_opt(NOSMALLSTORE),
      .storageInputOutput16 = g4p_opt(INT16) != NULL, /* apple-g4p (2026-12-06, experiment) */
      .variablePointers = false,
      .protectedMemory = false,
      .samplerYcbcrConversion = true,

      /* Vulkan 1.2 */
      .samplerMirrorClampToEdge = true,
      .drawIndirectCount = false,
      .storageBuffer8BitAccess = !g4p_opt(NOSMALLSTORE),
      .uniformAndStorageBuffer8BitAccess = !g4p_opt(NOSMALLSTORE),
      .storagePushConstant8 = !g4p_opt(NOSMALLSTORE),
      .shaderBufferInt64Atomics = false,
      .shaderSharedInt64Atomics = false,
      .shaderFloat16 = g4p_opt(F16) != NULL, /* apple-g4p (2026-12-06, experiment): computed in 32 bits */
      .shaderInt8 = !g4p_opt(NOSMALLSTORE),
      .descriptorIndexing = false,
      .shaderInputAttachmentArrayDynamicIndexing = true,
      .shaderUniformTexelBufferArrayDynamicIndexing = true,
      .shaderStorageTexelBufferArrayDynamicIndexing = true,
      .shaderUniformBufferArrayNonUniformIndexing = false,
      .shaderSampledImageArrayNonUniformIndexing = false,
      .shaderStorageBufferArrayNonUniformIndexing = false,
      .shaderStorageImageArrayNonUniformIndexing = false,
      .shaderInputAttachmentArrayNonUniformIndexing = false,
      .shaderUniformTexelBufferArrayNonUniformIndexing = false,
      .shaderStorageTexelBufferArrayNonUniformIndexing = false,
      .descriptorBindingUniformBufferUpdateAfterBind = false,
      /*
       * apple-g4p (2026-12-30): image, sampler and buffer state is DMA'd from the set's memory when the job runs
       * (pvr_arch_pipeline.c apple_img, APPLE_SMP / APPLE_SETADDR), so a set may change after it is bound. Not
       * uniform buffers: their address goes into the PDS data at record time (pvr_arch_cmd_buffer.c APPLE_UBO).
       * Partially bound: an unwritten element is DMA'd but never sampled (the dynamic index ladders pick one
       * element per lane), and an unwritten UBO address reads the set itself.
       */
      .descriptorBindingSampledImageUpdateAfterBind = true,
      .descriptorBindingStorageImageUpdateAfterBind = true,
      .descriptorBindingStorageBufferUpdateAfterBind = true,
      .descriptorBindingUniformTexelBufferUpdateAfterBind = true,
      .descriptorBindingStorageTexelBufferUpdateAfterBind = true,
      .descriptorBindingUpdateUnusedWhilePending = true,
      .descriptorBindingPartiallyBound = true,
      .descriptorBindingVariableDescriptorCount = false,
      .runtimeDescriptorArray = false,
      .samplerFilterMinmax = false,
      .vulkanMemoryModel = true,
      .vulkanMemoryModelDeviceScope = true,
      .vulkanMemoryModelAvailabilityVisibilityChains = false,
      .shaderOutputViewportIndex = false,
      .shaderOutputLayer = false,
      .subgroupBroadcastDynamicId = true,

      /* VK_EXT_depth_clamp_zero_one */
      .depthClampZeroOne = true,

      /* VK_KHR_index_type_uint8 */
      .indexTypeUint8 = true,

      /* Vulkan 1.2 / VK_KHR_imageless_framebuffer */
      .imagelessFramebuffer = true,

      /* Vulkan 1.1 / VK_KHR_multiview */
      .multiview = true,
      .multiviewGeometryShader = false,
      .multiviewTessellationShader = false,

      /* Vulkan 1.3 / VK_KHR_maintenance4 */
      .maintenance4 = true,

      /* Vulkan 1.4 / VK_KHR_maintenance5 */
      .maintenance5 = true,

      /* VK_KHR_maintenance6 */
      .maintenance6 = true,

      /* VK_KHR_maintenance7 */
      .maintenance7 = true,

      /* VK_KHR_maintenance8 */
      .maintenance8 = true,

      /* VK_EXT_mutable_descriptor_type */
      .mutableDescriptorType = true,

      /* Vulkan 1.1 / VK_KHR_shader_draw_parameters */
      .shaderDrawParameters = true,

      /* VK_KHR_shader_fma */
      .shaderFmaFloat16 = false,
      .shaderFmaFloat32 = true,
      .shaderFmaFloat64 = false,

      /* Vulkan 1.3 / VK_KHR_shader_integer_dot_product */
      .shaderIntegerDotProduct = true,

      /* Vulkan 1.2 / VK_KHR_timeline_semaphore */
      .timelineSemaphore = true,

      /* Vulkan 1.2 / VK_KHR_separate_depth_stencil_layouts */
      .separateDepthStencilLayouts = true,

      /* Vulkan 1.4 / VK_KHR_shader_float_controls2 */
      .shaderFloatControls2 = true,

      /* VK_KHR_shader_relaxed_extended_instruction */
      .shaderRelaxedExtendedInstruction = true,

      /* Vulkan 1.2 / VK_KHR_shader_subgroup_extended_types */
      .shaderSubgroupExtendedTypes = true,

      /* Vulkan 1.4 / VK_KHR_shader_subgroup_rotate */
      .shaderSubgroupRotate = true,
      .shaderSubgroupRotateClustered = true,

      /* VK_KHR_shader_subgroup_uniform_control_flow */
      .shaderSubgroupUniformControlFlow = true,

      /* Vulkan 1.3 / VK_EXT_pipeline_creation_cache_control */
      .pipelineCreationCacheControl = true,

      /* VK_EXT_pipeline_robustness */
      .pipelineRobustness = true,

      /* Vulkan 1.3 / VK_EXT_image_robustness */
      .robustImageAccess = true,

      /* Vulkan 1.1 / VK_KHR_robustness2 */
      /* apple-g4p (2026-12-29, measuring): the shader's bounds checks against the exact range (pco_nir.c) */
      /* 2026-12-31: a random 1000 of the 84123 mustpass cases: 400 Pass / 0 Fail / 4 Timeout of 404 supported */
      .robustBufferAccess2 = !g4p_opt(NOROBUST2),
      .robustImageAccess2 = !g4p_opt(NOROBUST2),
      .nullDescriptor = true,

      /* Vulkan 1.2 / VK_KHR_uniform_buffer_standard_layout */
      .uniformBufferStandardLayout = true,

      /* VK_EXT_color_write_enable */
      .colorWriteEnable = true,

      /* Vulkan 1.3 / VK_EXT_extended_dynamic_state */
      .extendedDynamicState = true,

      /* Vulkan 1.3 / VK_EXT_extended_dynamic_state2 */
      .extendedDynamicState2 = true,
      .extendedDynamicState2LogicOp = false,
      .extendedDynamicState2PatchControlPoints = false,

      /* VK_EXT_depth_bias_control: the format's representation only (the A8 scales by the exponent, as for floats) */
      .depthBiasControl = true,
      .leastRepresentableValueForceUnormRepresentation = false,
      .floatRepresentation = false,
      .depthBiasExact = false,

      /* VK_EXT_extended_dynamic_state3 */
      .extendedDynamicState3TessellationDomainOrigin = false,
      .extendedDynamicState3DepthClampEnable = false,
      .extendedDynamicState3PolygonMode = false,
      .extendedDynamicState3RasterizationSamples = true,
      .extendedDynamicState3SampleMask = true,
      .extendedDynamicState3AlphaToCoverageEnable = true,
      .extendedDynamicState3AlphaToOneEnable = true,
      .extendedDynamicState3LogicOpEnable = false,
      .extendedDynamicState3ColorBlendEnable = false,
      .extendedDynamicState3ColorBlendEquation = false,
      .extendedDynamicState3ColorWriteMask = false,
      .extendedDynamicState3RasterizationStream = false,
      .extendedDynamicState3ConservativeRasterizationMode = false,
      .extendedDynamicState3ExtraPrimitiveOverestimationSize = false,
      .extendedDynamicState3DepthClipEnable = false,
      .extendedDynamicState3SampleLocationsEnable = false,
      .extendedDynamicState3ColorBlendAdvanced = false,
      .extendedDynamicState3ProvokingVertexMode = false,
      .extendedDynamicState3LineRasterizationMode = false,
      .extendedDynamicState3LineStippleEnable = false,
      .extendedDynamicState3DepthClipNegativeOneToOne = false,
      .extendedDynamicState3ViewportWScalingEnable = false,
      .extendedDynamicState3ViewportSwizzle = false,
      .extendedDynamicState3CoverageToColorEnable = false,
      .extendedDynamicState3CoverageToColorLocation = false,
      .extendedDynamicState3CoverageModulationMode = false,
      .extendedDynamicState3CoverageModulationTableEnable = false,
      .extendedDynamicState3CoverageModulationTable = false,
      .extendedDynamicState3CoverageReductionMode = false,
      .extendedDynamicState3RepresentativeFragmentTestEnable = false,
      .extendedDynamicState3ShadingRateImageEnable = false,

      /* Vulkan 1.4 / VK_KHR_global_priority / VK_EXT_global_priority_query */
      .globalPriorityQuery = true,

      /* Vulkan 1.2 / VK_EXT_host_query_reset */
      .hostQueryReset = true,

      /* Vulkan 1.3 / VK_EXT_inline_uniform_block */
      .inlineUniformBlock = true,
      .descriptorBindingInlineUniformBlockUpdateAfterBind = true,

      /* VK_EXT_image_2d_view_of_3d */
      .image2DViewOf3D = true,
      /*
       * apple-g4p (2026-12-26): not on the A8: its 2D sample ignores the slice of a 3D (twiddled) state, and the 3D one
       * would need a branch in every 2D sample (Zink enables image2DViewOf3D, but turns this one off itself). Storage
       * views are memory accesses and take the slice.
       */
      .sampler2DViewOf3D = false,

      /* VK_EXT_image_sliced_view_of_3d */
      .imageSlicedViewOf3D = true,

      /* VK_EXT_map_memory_placed */
      .memoryMapPlaced = true,
      .memoryMapRangePlaced = false,
      .memoryUnmapReserve = true,

      /* VK_EXT_non_seamless_cube_map */
      .nonSeamlessCubeMap = true,

      /* Vulkan 1.3 / VK_EXT_private_data */
      .privateData = true,

      /* VK_EXT_provoking_vertex */
      .provokingVertexLast = true,
      .transformFeedbackPreservesProvokingVertex = false,

      /* Vulkan 1.4 / VK_KHR_push_descriptor */
      .pushDescriptor = true,

      /* Vulkan 1.2 / VK_EXT_scalar_block_layout */
      .scalarBlockLayout = true,

      /* Vulkan 1.3 / VK_EXT_texel_buffer_alignment */
      .texelBufferAlignment = true,

      /* VK_EXT_graphics_pipeline_library */
      .graphicsPipelineLibrary = true,

      /* VK_EXT_transform_feedback */
      .transformFeedback = true,

      /* Vulkan 1.2 / VK_KHR_buffer_device_address */
      .bufferDeviceAddress = !g4p_opt(NOBDA), /* apple-g4p (2027-01-01): 2x32-bit global pointers; G4P_NOBDA=1 off */
      .bufferDeviceAddressCaptureReplay = false,
      .bufferDeviceAddressMultiDevice = false,

      /* VK_KHR_shader_expect_assume */
      .shaderExpectAssume = true,

      /* VK_EXT_shader_demote_to_helper_invocation */
      .shaderDemoteToHelperInvocation = true,

      /* VK_EXT_shader_replicated_composites */
      .shaderReplicatedComposites = true,

      /* VK_KHR_shader_terminate_invocation */
      .shaderTerminateInvocation = true,

      /* VK_KHR_shader_untyped_pointers */
      .shaderUntypedPointers = true,

      /* Vulkan 1.3 / VK_EXT_subgroup_size_control */
      .subgroupSizeControl = true,
      .computeFullSubgroups = true,

      /* VK_KHR_present_id */
      .presentId = PVR_USE_WSI_PLATFORM,

      /* VK_KHR_present_wait */
      .presentWait = PVR_USE_WSI_PLATFORM,

      /* VK_KHR_present_id2 */
      .presentId2 = PVR_USE_WSI_PLATFORM,

      /* VK_KHR_present_wait2 */
      .presentWait2 = PVR_USE_WSI_PLATFORM,

      /* Vulkan 1.3 / VK_KHR_synchronization2 */
      .synchronization2 = true,

      /* Vulkan 1.4 / VK_EXT_vertex_attribute_divisor /
         VK_KHR_vertex_attribute_divisor */
      .vertexAttributeInstanceRateDivisor = true,
      .vertexAttributeInstanceRateZeroDivisor = true,

      /* VK_KHR_workgroup_memory_explicit_layout */
      .workgroupMemoryExplicitLayout = true,
      .workgroupMemoryExplicitLayoutScalarBlockLayout = true,
      .workgroupMemoryExplicitLayout8BitAccess = false,
      .workgroupMemoryExplicitLayout16BitAccess = false,

      /* Vulkan 1.3 / VK_KHR_zero_initialize_workgroup_memory */
      .shaderZeroInitializeWorkgroupMemory = true,

      /* VK_EXT_border_color_swizzle */
      .borderColorSwizzle = true,
      .borderColorSwizzleFromImage = true,

      /* VK_EXT_primitive_topology_list_restart */
      .primitiveTopologyListRestart = true,

      /* VK_EXT_custom_border_color */
      .customBorderColors = true,

      /* VK_EXT_depth_clip_control */
      .depthClipControl = true,

      /* VK_EXT_depth_clip_enable */
      .depthClipEnable = true,

      /* VK_EXT_device_memory_report */
      .deviceMemoryReport = true,

      /* VK_KHR_line_rasterization */
      .bresenhamLines = true,

      /* VK_EXT_zero_initialize_device_memory */
      .zeroInitializeDeviceMemory = true,

      /* Vulkan 1.2 / VK_KHR_dynamic_rendering */
      .dynamicRendering = true,

      /* VK_KHR_pipeline_executable_properties */
      .pipelineExecutableInfo = true,

      /* VK_EXT_swapchain_maintenance1 / VK_KHR_swapchain_maintenance1 */
      .swapchainMaintenance1 = PVR_USE_WSI_PLATFORM,

      /* KHR_unifiedImageLayouts */
      .unifiedImageLayouts = true,

      /* VK_KHR_internally_synchronized_queues */
      .internallySynchronizedQueues = true,
   };

   /* apple-g4p (2026-12-02, M3): geometry shaders created for real (pvr_poly_pipeline_build); default since 12-03 */
   if (pvr_apple_polygs())
      features->geometryShader = true;
   /* apple-g4p (2026-12-04, M6): tessellation through poly */
   if (pvr_apple_polytess())
      features->tessellationShader = true;
}

static uint32_t get_api_version(void)
{
   const uint32_t version_override = vk_get_version_override();
   if (version_override)
      return version_override;

   return VK_MAKE_API_VERSION(0, 1, 2, VK_HEADER_VERSION);
}

static unsigned
get_custom_border_color_samplers(const struct pvr_device_info *dev_info);

static bool pvr_physical_device_get_properties(
   const struct pvr_physical_device *const pdevice,
   struct vk_properties *const properties)
{
   const struct pvr_device_info *const dev_info = &pdevice->dev_info;
   const struct pvr_device_runtime_info *dev_runtime_info =
      &pdevice->dev_runtime_info;

   /* Default value based on the minimum value found in all existing cores. */
   /*
    * apple-g4p: 4x MSAA from Apple's captured words (re/MSAA-A8.md; 9.69's multisampled renders hung the GPU
    * before them), on by default since 2026-11-29 (GLES3 / GLES3.1 multisample lists +60 passes); G4P_NOMSAA=1: one
    * sample only
    */
   const uint32_t max_multisample =
      pdevice->ws->features.apple_usc && g4p_opt(NOMSAA) ? 1 : PVR_GET_FEATURE_VALUE(dev_info, max_multisample, 4);

   UNUSED const uint32_t sub_pixel_precision =
      PVR_HAS_FEATURE(dev_info, simple_internal_parameter_format) ? 4U : 8U;

   const uint32_t max_render_size = rogue_get_render_size_max(dev_info);

   /* apple-g4p: 1 and 4 samples, as the formats (pvr_formats.c; 2x is not measured) */
   const uint32_t max_sample_bits = pdevice->ws->features.apple_usc && max_multisample > 1
                                       ? (VK_SAMPLE_COUNT_1_BIT | VK_SAMPLE_COUNT_4_BIT)
                                       : ((max_multisample << 1) - 1);

   UNUSED const uint32_t max_user_vertex_components =
      pvr_get_max_user_vertex_output_components(dev_info);

   const bool usc_alu_roundingmode_rne =
      PVR_HAS_FEATURE(dev_info, usc_alu_roundingmode_rne);

   /* The workgroup invocations are limited by the case where we have a compute
    * barrier - each slot has a fixed number of invocations, the whole workgroup
    * may need to span multiple slots. As each slot will WAIT at the barrier
    * until the last invocation completes, all have to be schedulable at the
    * same time.
    *
    * Typically all Rogue cores have 16 slots. Some of the smallest cores are
    * reduced to 14.
    *
    * The compute barrier slot exhaustion scenario can be tested with:
    * dEQP-VK.memory_model.message_passing*u32.coherent.fence_fence
    *    .atomicwrite*guard*comp
    */

   /* Default value based on the minimum value found in all existing cores. */
   const uint32_t usc_slots = PVR_GET_FEATURE_VALUE(dev_info, usc_slots, 14);

   /* Default value based on the minimum value found in all existing cores. */
   const uint32_t max_instances_per_pds_task =
      PVR_GET_FEATURE_VALUE(dev_info, max_instances_per_pds_task, 32U);

   UNUSED const uint32_t max_compute_work_group_invocations =
      (usc_slots * max_instances_per_pds_task >= 512U) ? 512U : 384U;

   assert(pdevice->memory.memoryHeapCount == 1);
   const VkDeviceSize max_memory_alloc_size =
      pdevice->memory.memoryHeaps[0].size;

   const uint32_t line_sub_pixel_precision_bits =
      PVR_HAS_FEATURE(dev_info, simple_internal_parameter_format) ? 4U : 8U;

   *properties = (struct vk_properties){
      /* Vulkan 1.0 */
      .apiVersion = get_api_version(),
      .driverVersion = vk_get_driver_version(),
      .vendorID = pdevice->instance->drirc.debug.force_vk_vendor ?
                  pdevice->instance->drirc.debug.force_vk_vendor : VK_VENDOR_ID_IMAGINATION,
      .deviceID = dev_info->ident.device_id,
      .deviceType = VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU,
      /* deviceName and pipelineCacheUUID are filled below .*/

      .maxImageDimension1D = max_render_size,
      .maxImageDimension2D = max_render_size,
      .maxImageDimension3D = pvr_get_texture_extent_max_z(dev_info),
      .maxImageDimensionCube = max_render_size,
      .maxImageArrayLayers = rogue_get_render_size_max_z(dev_info),
      .maxTexelBufferElements = 64U * 1024U,
      .maxUniformBufferRange = 16U * 1024U,
      .maxStorageBufferRange = 128U * 1024U * 1024U,
      .maxPushConstantsSize = 128U,
      .maxMemoryAllocationCount = 4096U,
      .maxSamplerAllocationCount = 4000U,
      .bufferImageGranularity = 1U,
      .sparseAddressSpaceSize = 0U, /* Requires sparseBinding */
      .maxBoundDescriptorSets = PVR_MAX_DESCRIPTOR_SETS,
      .maxPerStageDescriptorSamplers = 16,
      .maxPerStageDescriptorUniformBuffers = 13,
      .maxPerStageDescriptorStorageBuffers = 16,
      .maxPerStageDescriptorSampledImages = 16,
      .maxPerStageDescriptorStorageImages = 4,
      .maxPerStageDescriptorInputAttachments = 4,
      .maxPerStageResources = 57,
      /*
       * apple-g4p (2026-12-30): six stages (tessellation and geometry are exposed), the spec's minimums
       * (info.device_properties, vulkan1p2_limits_validation); only layouts are held to these
       */
      .maxDescriptorSetSamplers = 6U * 16U,
      .maxDescriptorSetUniformBuffers = 6U * 12U,
      .maxDescriptorSetUniformBuffersDynamic = 8U,
      .maxDescriptorSetStorageBuffers = 6U * 4U,
      .maxDescriptorSetStorageBuffersDynamic = 4U,
      .maxDescriptorSetSampledImages = 6U * 16U,
      .maxDescriptorSetStorageImages = 6U * 4U,
      .maxDescriptorSetInputAttachments = 4U,

      /* Vertex Shader Limits */
      .maxVertexInputAttributes = 16U,
      .maxVertexInputBindings = 16U,
      .maxVertexInputAttributeOffset = 2048U - 1U,
      .maxVertexInputBindingStride = 2048U,
      .maxVertexOutputComponents = 64U,

      /* Tessellation Limits */
      /* Requires tessellationShader */
      .maxTessellationGenerationLevel = 0U,
      .maxTessellationPatchSize = 0U,
      .maxTessellationControlPerVertexInputComponents = 0U,
      .maxTessellationControlPerVertexOutputComponents = 0U,
      .maxTessellationControlPerPatchOutputComponents = 0U,
      .maxTessellationControlTotalOutputComponents = 0U,
      .maxTessellationEvaluationInputComponents = 0U,
      .maxTessellationEvaluationOutputComponents = 0U,

      /* Geometry Shader Limits */
      /* Requires geometryShader */
      .maxGeometryShaderInvocations = 0U,
      .maxGeometryInputComponents = 0U,
      .maxGeometryOutputComponents = 0U,
      .maxGeometryOutputVertices = 0U,
      .maxGeometryTotalOutputComponents = 0U,

      /* Fragment Shader Limits */
      .maxFragmentInputComponents = 64U,
      .maxFragmentOutputAttachments = 4U,
      .maxFragmentDualSrcAttachments = 0U, /* Requires dualSrcBlend */
      .maxFragmentCombinedOutputResources = 4U,

      /* Compute Shader Limits */
      .maxComputeSharedMemorySize = 16U * 1024U,
      .maxComputeWorkGroupCount = {
         [0] = (64U * 1024U) - 1,
         [1] = (64U * 1024U) - 1,
         [2] = (64U * 1024U) - 1,
      },
      .maxComputeWorkGroupInvocations = 128U,
      .maxComputeWorkGroupSize = {
        [0] = 128U,
        [1] = 128U,
        [2] = 64U,
      },

      /* Rasterization Limits */
      .subPixelPrecisionBits = 4U,
      .subTexelPrecisionBits = 8U,
      .mipmapPrecisionBits = 8U,

      .maxDrawIndexedIndexValue = UINT32_MAX,
      .maxDrawIndirectCount = 2U * 1024U * 1024U * 1024U,
      .maxMultiDrawCount = 2048,
      .maxSamplerLodBias = 16.0f,
      .maxSamplerAnisotropy = 16.0f, /* Requires samplerAnisotropy */
      .maxViewports = PVR_MAX_VIEWPORTS, /* Requires multiViewport */

      .maxViewportDimensions[0] = max_render_size,
      .maxViewportDimensions[1] = max_render_size,
      .viewportBoundsRange[0] = -(int32_t)(2U * max_render_size),
      .viewportBoundsRange[1] = 2U * max_render_size,

      .viewportSubPixelBits = 0U,
      .minMemoryMapAlignment = pdevice->ws->page_size,
      .minTexelBufferOffsetAlignment = PVR_TEXEL_BUFFER_OFFSET_ALIGNMENT,
      .minUniformBufferOffsetAlignment = PVR_UNIFORM_BUFFER_OFFSET_ALIGNMENT,
      .minStorageBufferOffsetAlignment = PVR_STORAGE_BUFFER_OFFSET_ALIGNMENT,

      .minTexelOffset = -8,
      .maxTexelOffset = 7U,

      /* Requires shaderImageGatherExtended */
      .minTexelGatherOffset = -8,
      .maxTexelGatherOffset = 7U,

      /* Requires sampleRateShading */
      .minInterpolationOffset = -0.5f,
      .maxInterpolationOffset = 0.5f,
      .subPixelInterpolationOffsetBits = 4U,

      .maxFramebufferWidth = max_render_size,
      .maxFramebufferHeight = max_render_size,
      .maxFramebufferLayers = 256U,

      /* Note: update nir_shader_compiler_options.max_samples when changing this. */
      .framebufferColorSampleCounts = max_sample_bits,
      .framebufferDepthSampleCounts = max_sample_bits,
      .framebufferStencilSampleCounts = max_sample_bits,
      .framebufferNoAttachmentsSampleCounts = max_sample_bits,
      .maxColorAttachments = 4U,
      .sampledImageColorSampleCounts = max_sample_bits,
      .sampledImageIntegerSampleCounts = max_sample_bits,
      .sampledImageDepthSampleCounts = max_sample_bits,
      .sampledImageStencilSampleCounts = max_sample_bits,
      .storageImageSampleCounts = VK_SAMPLE_COUNT_1_BIT, /* Requires shaderStorageImageMultisample */
      .maxSampleMaskWords = 1U,
      .timestampComputeAndGraphics = false,
      .timestampPeriod = 0.0f,

      .maxClipDistances = PVR_MAX_USER_PLANES,
      .maxCullDistances = PVR_MAX_USER_PLANES,
      .maxCombinedClipAndCullDistances = PVR_MAX_USER_PLANES,

      .discreteQueuePriorities = 2U,

      .pointSizeRange[0] = PVR_POINT_SIZE_RANGE_MIN,
      .pointSizeRange[1] = PVR_POINT_SIZE_RANGE_MAX,
      .pointSizeGranularity = PVR_POINT_SIZE_GRANULARITY,

      .lineWidthRange[0] = PVR_LINE_WIDTH_MIN,
      .lineWidthRange[1] = PVR_LINE_WIDTH_MAX,
      .lineWidthGranularity = PVR_LINE_WIDTH_GRANULARITY,

      .strictLines = false,
      .standardSampleLocations = true,
      .optimalBufferCopyOffsetAlignment = PVR_STORAGE_BUFFER_OFFSET_ALIGNMENT,
      .optimalBufferCopyRowPitchAlignment = PVR_STORAGE_BUFFER_OFFSET_ALIGNMENT,
      .nonCoherentAtomSize = 1U,

      /* Vulkan 1.1 */
      /* apple-g4p (9.69): subgroups of one invocation (pco_nir.c apple_lower_subgroups1) */
      .subgroupSize = pdevice->ws->features.apple_usc ? 1 : ROGUE_MAX_INSTANCES_PER_TASK,
      .subgroupSupportedStages = VK_SHADER_STAGE_COMPUTE_BIT,
      .subgroupSupportedOperations = VK_SUBGROUP_FEATURE_BASIC_BIT |
                                     VK_SUBGROUP_FEATURE_VOTE_BIT |
                                     VK_SUBGROUP_FEATURE_ARITHMETIC_BIT |
                                     VK_SUBGROUP_FEATURE_BALLOT_BIT |
                                     VK_SUBGROUP_FEATURE_SHUFFLE_BIT |
                                     VK_SUBGROUP_FEATURE_SHUFFLE_RELATIVE_BIT |
                                     VK_SUBGROUP_FEATURE_CLUSTERED_BIT |
                                     VK_SUBGROUP_FEATURE_ROTATE_BIT |
                                     VK_SUBGROUP_FEATURE_ROTATE_CLUSTERED_BIT,
      .subgroupQuadOperationsInAllStages = false,
      .protectedNoFault = false,

      /* Vulkan 1.2 */
      .maxUpdateAfterBindDescriptorsInAllPools = 1u << 20, /* apple-g4p: UAB limits = the plain ones */
      .shaderUniformBufferArrayNonUniformIndexingNative = false,
      .shaderSampledImageArrayNonUniformIndexingNative = false,
      .shaderStorageBufferArrayNonUniformIndexingNative = false,
      .shaderStorageImageArrayNonUniformIndexingNative = false,
      .shaderInputAttachmentArrayNonUniformIndexingNative = false,
      .robustBufferAccessUpdateAfterBind = false,
      .quadDivergentImplicitLod = false,
      .maxPerStageDescriptorUpdateAfterBindSamplers = 16,
      .maxPerStageDescriptorUpdateAfterBindUniformBuffers = 13,
      .maxPerStageDescriptorUpdateAfterBindStorageBuffers = 16,
      .maxPerStageDescriptorUpdateAfterBindSampledImages = 16,
      .maxPerStageDescriptorUpdateAfterBindStorageImages = 4,
      .maxPerStageDescriptorUpdateAfterBindInputAttachments = 4,
      .maxPerStageUpdateAfterBindResources = 57,
      .maxDescriptorSetUpdateAfterBindSamplers = 6U * 16U,
      .maxDescriptorSetUpdateAfterBindUniformBuffers = 6U * 12U,
      .maxDescriptorSetUpdateAfterBindUniformBuffersDynamic = 8U,
      .maxDescriptorSetUpdateAfterBindStorageBuffers = 6U * 4U,
      .maxDescriptorSetUpdateAfterBindStorageBuffersDynamic = 4U,
      .maxDescriptorSetUpdateAfterBindSampledImages = 6U * 16U,
      .maxDescriptorSetUpdateAfterBindStorageImages = 6U * 4U,
      .maxDescriptorSetUpdateAfterBindInputAttachments = 4U,
      .filterMinmaxSingleComponentFormats = false,
      .filterMinmaxImageComponentMapping = false,
      .framebufferIntegerColorSampleCounts = max_sample_bits,

      /* Vulkan 1.0 / VK_KHR_maintenance2 */
      .pointClippingBehavior =
         VK_POINT_CLIPPING_BEHAVIOR_USER_CLIP_PLANES_ONLY,

      /* Vulkan 1.1 / VK_KHR_maintenance3 */
      .maxPerSetDescriptors = PVR_MAX_DESCRIPTORS_PER_SET,
      .maxMemoryAllocationSize = max_memory_alloc_size,

      /* Vulkan 1.1 / VK_KHR_multiview */
      .maxMultiviewViewCount = PVR_MAX_MULTIVIEW,
      .maxMultiviewInstanceIndex = (1 << 27) - 1,

      /* Vulkan 1.2 / VK_KHR_driver_properties */
      .driverID = VK_DRIVER_ID_IMAGINATION_OPEN_SOURCE_MESA,
      .driverName = "Imagination open-source Mesa driver",
      .driverInfo = "Mesa " PACKAGE_VERSION MESA_GIT_SHA1,
      .conformanceVersion = {
         .major = 1,
         .minor = 4,
         .subminor = 3,
         .patch = 3,
      },

      /* VK_EXT_extended_dynamic_state3 */
      .dynamicPrimitiveTopologyUnrestricted = false,

      /* Vulkan 1.3 / VK_EXT_inline_uniform_block */
      .maxInlineUniformBlockSize = 256U,
      .maxPerStageDescriptorInlineUniformBlocks = 4U,
      .maxPerStageDescriptorUpdateAfterBindInlineUniformBlocks = 4U,
      .maxDescriptorSetInlineUniformBlocks = 4U,
      .maxDescriptorSetUpdateAfterBindInlineUniformBlocks = 4U,

      /* VK_EXT_map_memory_placed */
      .minPlacedMemoryMapAlignment = pdevice->ws->page_size,

      /* VK_EXT_provoking_vertex */
      .provokingVertexModePerPipeline = true,
      .transformFeedbackPreservesTriangleFanProvokingVertex = false,

      /* VK_EXT_pipeline_robustness: without robustBufferAccess / robustImageAccess, no bounds checks */
      .defaultRobustnessStorageBuffers = VK_PIPELINE_ROBUSTNESS_BUFFER_BEHAVIOR_DISABLED,
      .defaultRobustnessUniformBuffers = VK_PIPELINE_ROBUSTNESS_BUFFER_BEHAVIOR_DISABLED,
      .defaultRobustnessVertexInputs = VK_PIPELINE_ROBUSTNESS_BUFFER_BEHAVIOR_DISABLED,
      .defaultRobustnessImages = VK_PIPELINE_ROBUSTNESS_IMAGE_BEHAVIOR_DISABLED,

      /* Vulkan 1.1 / VK_KHR_robustness2 */
      .robustStorageBufferAccessSizeAlignment = PVR_STORAGE_BUFFER_OFFSET_ALIGNMENT,
      .robustUniformBufferAccessSizeAlignment = PVR_STORAGE_BUFFER_OFFSET_ALIGNMENT,

      /* Vulkan 1.2 / VK_KHR_shader_float_controls */
      .denormBehaviorIndependence =
         VK_SHADER_FLOAT_CONTROLS_INDEPENDENCE_32_BIT_ONLY,
      .roundingModeIndependence = VK_SHADER_FLOAT_CONTROLS_INDEPENDENCE_NONE,
      .shaderSignedZeroInfNanPreserveFloat16 = true,
      .shaderSignedZeroInfNanPreserveFloat32 = true,
      .shaderSignedZeroInfNanPreserveFloat64 = true,
      .shaderDenormPreserveFloat16 = true,
      .shaderDenormPreserveFloat32 = false,
      .shaderDenormPreserveFloat64 = true,
      .shaderDenormFlushToZeroFloat16 = false,
      .shaderDenormFlushToZeroFloat32 = false,
      .shaderDenormFlushToZeroFloat64 = false,
      .shaderRoundingModeRTEFloat16 = usc_alu_roundingmode_rne,
      .shaderRoundingModeRTEFloat32 = usc_alu_roundingmode_rne,
      .shaderRoundingModeRTEFloat64 = usc_alu_roundingmode_rne,
      .shaderRoundingModeRTZFloat16 = !usc_alu_roundingmode_rne,
      .shaderRoundingModeRTZFloat32 = !usc_alu_roundingmode_rne,
      .shaderRoundingModeRTZFloat64 = !usc_alu_roundingmode_rne,

      /* Vulkan 1.3 / VK_KHR_shader_integer_dot_product */
      .integerDotProduct8BitUnsignedAccelerated = false,
      .integerDotProduct8BitSignedAccelerated = false,
      .integerDotProduct8BitMixedSignednessAccelerated = false,
      .integerDotProduct4x8BitPackedUnsignedAccelerated = false,
      .integerDotProduct4x8BitPackedSignedAccelerated = false,
      .integerDotProduct4x8BitPackedMixedSignednessAccelerated = false,
      .integerDotProduct16BitUnsignedAccelerated = false,
      .integerDotProduct16BitSignedAccelerated = false,
      .integerDotProduct16BitMixedSignednessAccelerated = false,
      .integerDotProduct32BitUnsignedAccelerated = false,
      .integerDotProduct32BitSignedAccelerated = false,
      .integerDotProduct32BitMixedSignednessAccelerated = false,
      .integerDotProduct64BitUnsignedAccelerated = false,
      .integerDotProduct64BitSignedAccelerated = false,
      .integerDotProduct64BitMixedSignednessAccelerated = false,
      .integerDotProductAccumulatingSaturating8BitUnsignedAccelerated = false,
      .integerDotProductAccumulatingSaturating8BitSignedAccelerated = false,
      .integerDotProductAccumulatingSaturating8BitMixedSignednessAccelerated = false,
      .integerDotProductAccumulatingSaturating4x8BitPackedUnsignedAccelerated = false,
      .integerDotProductAccumulatingSaturating4x8BitPackedSignedAccelerated = false,
      .integerDotProductAccumulatingSaturating4x8BitPackedMixedSignednessAccelerated = false,
      .integerDotProductAccumulatingSaturating16BitUnsignedAccelerated = false,
      .integerDotProductAccumulatingSaturating16BitSignedAccelerated = false,
      .integerDotProductAccumulatingSaturating16BitMixedSignednessAccelerated = false,
      .integerDotProductAccumulatingSaturating32BitUnsignedAccelerated = false,
      .integerDotProductAccumulatingSaturating32BitSignedAccelerated = false,
      .integerDotProductAccumulatingSaturating32BitMixedSignednessAccelerated = false,
      .integerDotProductAccumulatingSaturating64BitUnsignedAccelerated = false,
      .integerDotProductAccumulatingSaturating64BitSignedAccelerated = false,
      .integerDotProductAccumulatingSaturating64BitMixedSignednessAccelerated = false,

      /* Vulkan 1.3 / VK_EXT_subgroup_size_control */
      .minSubgroupSize = pdevice->ws->features.apple_usc ? 1 : ROGUE_MAX_INSTANCES_PER_TASK,
      .maxSubgroupSize = pdevice->ws->features.apple_usc ? 1 : ROGUE_MAX_INSTANCES_PER_TASK,
      .maxComputeWorkgroupSubgroups =
         pdevice->ws->features.apple_usc ? 128U : 128U / ROGUE_MAX_INSTANCES_PER_TASK,
      .requiredSubgroupSizeStages = VK_SHADER_STAGE_COMPUTE_BIT,

      /* Vulkan 1.2 / VK_KHR_timeline_semaphore */
      .maxTimelineSemaphoreValueDifference = UINT64_MAX,

      /* Vulkan 1.3 / VK_EXT_texel_buffer_alignment */
      .storageTexelBufferOffsetAlignmentBytes = PVR_TEXEL_BUFFER_OFFSET_ALIGNMENT,
      .storageTexelBufferOffsetSingleTexelAlignment = true,
      .uniformTexelBufferOffsetAlignmentBytes = PVR_TEXEL_BUFFER_OFFSET_ALIGNMENT,
      .uniformTexelBufferOffsetSingleTexelAlignment = false,

      /* Vulkan 1.3 / VK_KHR_maintenance4 */
      .maxBufferSize = max_memory_alloc_size,

      /* Vulkan 1.4 / VK_KHR_maintenance5 */
      .earlyFragmentMultisampleCoverageAfterSampleCounting = true,
      .earlyFragmentSampleMaskTestBeforeSampleCounting = false,
      .depthStencilSwizzleOneSupport = false,
      .polygonModePointSize = false,
      .nonStrictSinglePixelWideLinesUseParallelogram = false,
      .nonStrictWideLinesUseParallelogram = true,

      /* Vulkan 1.4 / VK_EXT_vertex_attribute_divisor / VK_KHR_vertex_attribute_divisor */
      .maxVertexAttribDivisor = UINT32_MAX,
      .supportsNonZeroFirstInstance = true,

      /* VK_EXT_custom_border_color */
      .maxCustomBorderColorSamplers =
         get_custom_border_color_samplers(&pdevice->dev_info),

      /* VK_EXT_graphics_pipeline_library: libraries are compiled when linked */
      .graphicsPipelineLibraryFastLinking = false,
      .graphicsPipelineLibraryIndependentInterpolationDecoration = false,

      /* EXT_transform_feedback */
      .maxTransformFeedbackStreams = PVR_XFB_MAX_STREAMS,
      .maxTransformFeedbackBuffers = PVR_XFB_MAX_BUFFERS,
      .maxTransformFeedbackBufferSize = UINT32_MAX,
      .maxTransformFeedbackStreamDataSize = PVR_XFB_MAX_DATA_SIZE,
      .maxTransformFeedbackBufferDataSize = PVR_XFB_MAX_DATA_SIZE,
      .maxTransformFeedbackBufferDataStride = PVR_XFB_MAX_DATA_STRIDE,
      /* apple-g4p (9.69): CPU-counted {written, needed} (pvr_arch_xfb.c) */
      .transformFeedbackQueries = pdevice->ws->features.apple_usc,
      .transformFeedbackStreamsLinesTriangles = false,
      .transformFeedbackRasterizationStreamSelect = false,
      /* apple-g4p: the Rogue counter programs of vkCmdDrawIndirectByteCountEXT hang the A8 */
      .transformFeedbackDraw = !pdevice->ws->features.apple_usc,

      /* VK_EXT_physical_device_drm */
      .drmHasPrimary = pdevice->has_primary,
      .drmPrimaryMajor = (int64_t) major(pdevice->primary_devid),
      .drmPrimaryMinor = (int64_t) minor(pdevice->primary_devid),
      .drmHasRender = true,
      .drmRenderMajor = (int64_t) major(pdevice->render_devid),
      .drmRenderMinor = (int64_t) minor(pdevice->render_devid),

      /* Vulkan 1.2 / VK_KHR_depth_stencil_resolve */
      /* apple-g4p (2026-12-29): the A8's resolves run on the CPU, by mode (apple_resolve_zs_texel) */
      .supportedDepthResolveModes =
         VK_RESOLVE_MODE_SAMPLE_ZERO_BIT |
         (pdevice->ws->features.apple_usc
             ? VK_RESOLVE_MODE_AVERAGE_BIT | VK_RESOLVE_MODE_MIN_BIT | VK_RESOLVE_MODE_MAX_BIT
             : 0),
      /*
       * stencil: sample 0 only for now. A program that writes depth and discards per sample still has its stencil
       * op applied to the discarded samples (depth_stencil_resolve *_testing_stencil, every mode: re/HANDOFF-GPU.md
       * 2026-12-29); min / max (apple_resolve_zs_texel takes them) would add failures of the same cause.
       */
      .supportedStencilResolveModes = VK_RESOLVE_MODE_SAMPLE_ZERO_BIT,
      .independentResolveNone = true,
      .independentResolve = true,

      /* VK_KHR_push_descriptor */
      .maxPushDescriptors = PVR_MAX_PUSH_DESCRIPTORS,

      /* VK_KHR_line_rasterization */
      .lineSubPixelPrecisionBits = line_sub_pixel_precision_bits,

      /* VK_KHR_maintenance6 */
      .blockTexelViewCompatibleMultipleLayers = false,
      .maxCombinedImageSamplerDescriptorCount = 3, /* a three-plane YCbCr conversion */
      .fragmentShadingRateClampCombinerInputs = false,

      /* VK_KHR_maintenance7 */
      .robustFragmentShadingRateAttachmentAccess = false,
      .separateDepthStencilAttachmentAccess = false,
      .maxDescriptorSetTotalUniformBuffersDynamic = PVR_MAX_DESCRIPTOR_SET_UNIFORM_DYNAMIC_BUFFERS,
      .maxDescriptorSetTotalStorageBuffersDynamic = PVR_MAX_DESCRIPTOR_SET_STORAGE_DYNAMIC_BUFFERS,
      .maxDescriptorSetTotalBuffersDynamic = PVR_MAX_DYNAMIC_BUFFERS,
      .maxDescriptorSetUpdateAfterBindTotalUniformBuffersDynamic = PVR_MAX_DESCRIPTOR_SET_UNIFORM_DYNAMIC_BUFFERS,
      .maxDescriptorSetUpdateAfterBindTotalStorageBuffersDynamic = PVR_MAX_DESCRIPTOR_SET_STORAGE_DYNAMIC_BUFFERS,
      .maxDescriptorSetUpdateAfterBindTotalBuffersDynamic = PVR_MAX_DYNAMIC_BUFFERS,
   };

   /*
    * apple-g4p (2026-12-20): VK_EXT_host_image_copy (pvr_arch_job_transfer.c): an image's layout never changes how it
    * is stored, so every layout is a copy layout, and the one memory type serves every image
    */
   {
      static const VkImageLayout hic_layouts[] = {
         /* KHR_unified_image_layouts: every layout of the extensions advertised */
         VK_IMAGE_LAYOUT_GENERAL,
         VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
         VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
         VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL,
         VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
         VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
         VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
         VK_IMAGE_LAYOUT_PREINITIALIZED,
         VK_IMAGE_LAYOUT_DEPTH_READ_ONLY_STENCIL_ATTACHMENT_OPTIMAL,
         VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_STENCIL_READ_ONLY_OPTIMAL,
         VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL,
         VK_IMAGE_LAYOUT_DEPTH_READ_ONLY_OPTIMAL,
         VK_IMAGE_LAYOUT_STENCIL_ATTACHMENT_OPTIMAL,
         VK_IMAGE_LAYOUT_STENCIL_READ_ONLY_OPTIMAL,
         VK_IMAGE_LAYOUT_READ_ONLY_OPTIMAL,
         VK_IMAGE_LAYOUT_ATTACHMENT_OPTIMAL,
         VK_IMAGE_LAYOUT_RENDERING_LOCAL_READ,
         VK_IMAGE_LAYOUT_PRESENT_SRC_KHR,
      };
      properties->pCopySrcLayouts = (VkImageLayout *)hic_layouts;
      properties->copySrcLayoutCount = ARRAY_SIZE(hic_layouts);
      properties->pCopyDstLayouts = (VkImageLayout *)hic_layouts;
      properties->copyDstLayoutCount = ARRAY_SIZE(hic_layouts);
      properties->identicalMemoryTypeRequirements = true;
      memset(properties->optimalTilingLayoutUUID, 0, VK_UUID_SIZE);
      memcpy(properties->optimalTilingLayoutUUID, "apple-g4p-a8-tw1", 16);
   }

   /* apple-g4p (2027-01-01): nested command buffers (the winsys flattens 8 call levels: the primary's call and 6 nested, one to spare) */
   properties->maxCommandBufferNestingLevel = 6;
   /* VK_KHR_maintenance9 */
   properties->image2DViewOf3DSparse = false;
   properties->defaultVertexAttributeValue = VK_DEFAULT_VERTEX_ATTRIBUTE_VALUE_ZERO_ZERO_ZERO_ZERO_KHR;

   /* apple-g4p (2026-12-02): the Vulkan minimum limits of geometry shaders and tessellation */
   if (pvr_apple_polygs() || pvr_apple_polytess()) {
      properties->maxTessellationGenerationLevel = 64U;
      properties->maxTessellationPatchSize = 32U;
      properties->maxTessellationControlPerVertexInputComponents = 64U;
      properties->maxTessellationControlPerVertexOutputComponents = 64U;
      properties->maxTessellationControlPerPatchOutputComponents = 120U;
      properties->maxTessellationControlTotalOutputComponents = 2048U;
      properties->maxTessellationEvaluationInputComponents = 64U;
      properties->maxTessellationEvaluationOutputComponents = 64U;
      properties->maxGeometryShaderInvocations = 32U;
      properties->maxGeometryInputComponents = 64U;
      properties->maxGeometryOutputComponents = 64U;
      properties->maxGeometryOutputVertices = 256U;
      properties->maxGeometryTotalOutputComponents = 1024U;
   }

   if (strlen(pdevice->instance->drirc.debug.force_vk_devicename) > 0) {
      snprintf(properties->deviceName,
               sizeof(properties->deviceName),
               "%s",
               pdevice->instance->drirc.debug.force_vk_devicename);
   } else if (PVR_HAS_FEATURE(dev_info, gpu_multicore_support)) {
      snprintf(properties->deviceName,
               sizeof(properties->deviceName),
               "PowerVR %s %s MC%u",
               dev_info->ident.series_name,
               dev_info->ident.public_name,
               dev_runtime_info->core_count);
   } else {
      snprintf(properties->deviceName,
               sizeof(properties->deviceName),
               "PowerVR %s %s",
               dev_info->ident.series_name,
               dev_info->ident.public_name);
   }

   /* apple-g4p: marked, so Zink can apply the A8's limits (zink_screen.c: 128 colour bits a pixel) */
   if (pdevice->ws->features.apple_usc)
      strncat(properties->driverInfo, " apple-g4p",
              sizeof(properties->driverInfo) - strlen(properties->driverInfo) - 1);

   return true;
}

static bool pvr_physical_device_setup_pipeline_cache(
   struct pvr_physical_device *const pdevice)
{
#ifdef ENABLE_SHADER_CACHE
   const struct pvr_instance *instance = pdevice->instance;
   char device_id[BLAKE3_KEY_LEN * 2 + 1];
   char driver_id[BLAKE3_KEY_LEN * 2 + 1];

   _mesa_blake3_format(device_id, pdevice->device_uuid);
   _mesa_blake3_format(driver_id, instance->driver_build_sha);

   pdevice->vk.disk_cache = disk_cache_create(device_id, driver_id, 0U);
   return !!pdevice->vk.disk_cache;
#else
   return true;
#endif /* ENABLE_SHADER_CACHE */
}

static void
pvr_get_device_uuid(const struct pvr_device_info *dev_info,
                    uint8_t uuid_out[const static BLAKE3_KEY_LEN])
{
   uint64_t bvnc = pvr_get_packed_bvnc(dev_info);
   static const char *device_str = "pvr";
   blake3_hasher blake3_ctx;

   _mesa_blake3_init(&blake3_ctx);
   _mesa_blake3_update(&blake3_ctx, device_str, strlen(device_str));
   _mesa_blake3_update(&blake3_ctx, &bvnc, sizeof(bvnc));
   _mesa_blake3_final(&blake3_ctx, uuid_out);
}

static void
pvr_get_cache_uuid(const struct pvr_physical_device *const pdevice,
                   uint8_t uuid_out[const static BLAKE3_KEY_LEN])
{
   const struct pvr_instance *instance = pdevice->instance;
   static const char *cache_str = "cache";
   blake3_hasher blake3_ctx;

   _mesa_blake3_init(&blake3_ctx);
   _mesa_blake3_update(&blake3_ctx, cache_str, strlen(cache_str));
   _mesa_blake3_update(&blake3_ctx,
                     pdevice->device_uuid,
                     sizeof(pdevice->device_uuid));
   _mesa_blake3_update(&blake3_ctx,
                     instance->driver_build_sha,
                     sizeof(instance->driver_build_sha));
   _mesa_blake3_final(&blake3_ctx, uuid_out);
}

static void
pvr_physical_device_setup_uuids(struct pvr_physical_device *const pdevice)
{
   const struct pvr_instance *instance = pdevice->instance;

   pvr_get_device_uuid(&pdevice->dev_info, pdevice->device_uuid);
   pvr_get_cache_uuid(pdevice, pdevice->cache_uuid);

   memcpy(pdevice->vk.properties.driverUUID,
          instance->driver_build_sha,
          sizeof(pdevice->vk.properties.driverUUID));

   memcpy(pdevice->vk.properties.deviceUUID,
          pdevice->device_uuid,
          sizeof(pdevice->vk.properties.deviceUUID));

   memcpy(pdevice->vk.properties.pipelineCacheUUID,
          pdevice->cache_uuid,
          sizeof(pdevice->vk.properties.pipelineCacheUUID));

   memcpy(pdevice->vk.properties.shaderBinaryUUID,
          pdevice->cache_uuid,
          sizeof(pdevice->vk.properties.shaderBinaryUUID));
}

static bool pvr_device_is_conformant(const struct pvr_device_info *info)
{
   const uint64_t bvnc = pvr_get_packed_bvnc(info);
   switch (bvnc) {
   case PVR_BVNC_PACK(36, 52, 104, 182):
   case PVR_BVNC_PACK(36, 53, 104, 796):
      return true;

   default:
      break;
   }

   return false;
}

/* Minimum required by the Vulkan spec Limits (maxMemoryAllocationSize) */
#define PVR_MAX_MEMORY_ALLOCATION_SIZE (1ull << 30)

static inline uint64_t pvr_compute_heap_size(struct pvr_instance *instance)
{
   uint64_t available_ram =
      os_get_gpu_heap_size(instance->drirc.misc.heap_memory_percent, NULL);
   return MAX2(available_ram, PVR_MAX_MEMORY_ALLOCATION_SIZE);
}

static void
pvr_physical_device_setup_formats(struct pvr_physical_device *const pdevice);

static void pvr_physical_device_init_pdsc(struct pvr_physical_device *pdevice)
{
   pdevice->pdsc_features = 0;
   if (PVR_HAS_FEATURE(&pdevice->dev_info, pds_ddmadt))
      pdevice->pdsc_features |= PDSC_FEATURE_DDMADT;

   pdsc_init();
}

VkResult pvr_physical_device_init(struct pvr_physical_device *pdevice,
                                  struct pvr_instance *instance,
                                  drmDevicePtr drm_render_device,
                                  drmDevicePtr drm_display_device)
{
   struct vk_physical_device_dispatch_table dispatch_table;
   struct vk_device_extension_table supported_extensions;
   struct vk_properties supported_properties;
   struct vk_features supported_features;
   struct pvr_winsys *ws;
   struct stat primary_stat = { 0 }, render_stat = { 0 };
   char *primary_path;
   char *display_path;
   char *render_path;
   VkResult result;

   render_path = vk_strdup(&instance->vk.alloc,
                           drm_render_device->nodes[DRM_NODE_RENDER],
                           VK_SYSTEM_ALLOCATION_SCOPE_INSTANCE);
   if (!render_path) {
      result = VK_ERROR_OUT_OF_HOST_MEMORY;
      goto err_out;
   }

   /*
    * apple-g4p: the display device also backs exportable memory (only its buffers can be exported, re/GPU-BRINGUP.md
    * 9.56), so it is opened without VK_KHR_display too (Zink's GBM buffers)
    */
   const bool apple_gpu = drm_render_device->bustype == DRM_BUS_PLATFORM &&
                          drm_render_device->deviceinfo.platform &&
                          drm_render_device->deviceinfo.platform->compatible &&
                          drm_render_device->deviceinfo.platform->compatible[0] &&
                          strstr(drm_render_device->deviceinfo.platform->compatible[0], "apple");
   if ((instance->vk.enabled_extensions.KHR_display || apple_gpu) && drm_display_device) {
      display_path = vk_strdup(&instance->vk.alloc,
                               drm_display_device->nodes[DRM_NODE_PRIMARY],
                               VK_SYSTEM_ALLOCATION_SCOPE_INSTANCE);
      if (!display_path) {
         result = VK_ERROR_OUT_OF_HOST_MEMORY;
         goto err_vk_free_render_path;
      }
   } else {
      display_path = NULL;
   }

   primary_path = drm_render_device->nodes[DRM_NODE_PRIMARY];
   pdevice->has_primary = false;
   pdevice->primary_devid = 0;
   if (!stat(primary_path, &primary_stat)) {
      pdevice->has_primary = true;
      pdevice->primary_devid = primary_stat.st_rdev;
   }

   if (stat(render_path, &render_stat) != 0) {
      result = vk_errorf(instance,
                         VK_ERROR_INITIALIZATION_FAILED,
                         "failed to stat DRM render node %s",
                         render_path);
      goto err_vk_free_display_path;
   }
   pdevice->render_devid = render_stat.st_rdev;

   result =
      pvr_winsys_create(render_path, display_path, true,
                        &instance->vk.alloc, &ws);
   if (result != VK_SUCCESS)
      goto err_vk_free_display_path;

   pdevice->instance = instance;
   pdevice->render_path = render_path;
   pdevice->display_path = display_path;
   pdevice->ws = ws;

   result = ws->ops->device_info_init(ws,
                                      &pdevice->dev_info,
                                      &pdevice->dev_runtime_info);
   if (result != VK_SUCCESS)
      goto err_pvr_winsys_destroy;

   if (!pvr_device_is_conformant(&pdevice->dev_info)) {
      if (!os_get_option("PVR_I_WANT_A_BROKEN_VULKAN_DRIVER")) {
         result = vk_errorf(instance,
                            VK_ERROR_INCOMPATIBLE_DRIVER,
                            "WARNING: powervr is not a conformant Vulkan "
                            "implementation for %s. Pass "
                            "PVR_I_WANT_A_BROKEN_VULKAN_DRIVER=1 if you know "
                            "what you're doing.",
                            pdevice->dev_info.ident.public_name);
         goto err_pvr_winsys_destroy;
      }

      vk_warn_non_conformant_implementation("powervr");
   }

   /* Setup available memory heaps and types */
   pdevice->memory.memoryHeapCount = 1;
   pdevice->memory.memoryHeaps[0].size = pvr_compute_heap_size(instance);
   pdevice->memory.memoryHeaps[0].flags = VK_MEMORY_HEAP_DEVICE_LOCAL_BIT;

   pdevice->memory.memoryTypeCount = 1;
   pdevice->memory.memoryTypes[0].propertyFlags =
      VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT |
      VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
      VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
   pdevice->memory.memoryTypes[0].heapIndex = 0;

   pvr_physical_device_get_supported_extensions(&supported_extensions, instance);
   pvr_physical_device_get_supported_features(&pdevice->dev_info,
                                              &supported_features);
   if (ws->features.apple_usc)
      pvr_apple_f16_outputs = true;
   /* apple-g4p (2026-12-29): draw counts read at submission, as the indirect parameters (pvr_arch_queue.c) */
   if (ws->features.apple_usc) {
      supported_extensions.KHR_draw_indirect_count = true;
      supported_features.drawIndirectCount = true;
   }
   /*
    * apple-g4p (2026-12-26): the A8 always filters cubes across their faces: its sampler has no second word (Rogue's
    * cemedge_dontfilter) and no bit of the first turns it off (all 128 tried), so no VK_EXT_non_seamless_cube_map.
    * Zink keeps it: its fast shader keys need it, and GLES 2 does not forbid the filtering.
    */
   /*
    * apple-g4p (2027-01-01): ASTC not offered to Zink, which then decodes ASTC itself (as before): with the native
    * formats it made ASTC 3D (sliced), cube and array textures and copies the driver does not handle yet (GLES31
    * copy_image viewclass_astc / viewclass_128_bits_mixed: 125 Fail, 45 Crash, 90 GPU recoveries; with Zink's
    * decoding they pass). G4P_ZINKASTC=1: offered to Zink too (3D ASTC sources then fail: no 3D compressed images). G4P_NOASTC=1: to nobody.
    */
   pdevice->apple_no_astc = g4p_opt(NOASTC) ||
                            (instance->vk.app_info.engine_name &&
                             !strcmp(instance->vk.app_info.engine_name, "mesa zink") && !g4p_opt(ZINKASTC));
   if (pdevice->apple_no_astc)
      supported_features.textureCompressionASTC_LDR = false;
   if (ws->features.apple_usc &&
       !(instance->vk.app_info.engine_name && !strcmp(instance->vk.app_info.engine_name, "mesa zink"))) {
      supported_extensions.EXT_non_seamless_cube_map = false;
      supported_features.nonSeamlessCubeMap = false;
   }
   if (ws->features.apple_usc) {
      /*
       * apple-g4p: dynamic colour write enables are emulated with a framebuffer read (the pixel output registers),
       * not known on the A8 yet (re/GPU-BRINGUP.md 9.52)
       */
      supported_extensions.EXT_color_write_enable = false;
      supported_features.colorWriteEnable = false;
      /*
       * 2026-12-30: VK_EXT_conditional_rendering, the predicate read at submission (patched draws / dispatches) or at
       * record time (pvr_arch_cmd_buffer.c apple_cond_skip_now); inherited by secondaries through their patches
       * (pvr_apple_cond_inherit).
       */
      supported_extensions.EXT_conditional_rendering = !g4p_opt(NOCONDREND);
      supported_features.conditionalRendering = !g4p_opt(NOCONDREND);
      supported_features.inheritedConditionalRendering = !g4p_opt(NOCONDREND);
      /*
       * 2027-01-01: VK_EXT_nested_command_buffer. A secondary executed in a secondary is linked (or its sub-commands
       * copied) as into a primary; the winsys flattens the nested calls (g4p_flatten_vdm_calls, 8 levels). Not with
       * simultaneous use of the inner one (its deferred stream is copied, not linked). G4P_NONESTED=1: off.
       */
      supported_extensions.EXT_nested_command_buffer = !g4p_opt(NONESTED);
      supported_features.nestedCommandBuffer = !g4p_opt(NONESTED);
      supported_features.nestedCommandBufferRendering = !g4p_opt(NONESTED);
      supported_features.nestedCommandBufferSimultaneousUse = false;
      /*
       * 2027-01-01: VK_KHR_maintenance9: unbound vertex inputs read (0, 0, 0, 0) (pco_nir_pvfio.c lower_pvi), query
       * pools created reset, asymmetric events (the set takes only source stages anyway), no queue family ownership
       * transfers (one queue family), 64-bit bit-field operations lowered in NIR. G4P_NOMAINT9=1: off.
       */
      supported_extensions.KHR_maintenance9 = !g4p_opt(NOMAINT9);
      /* 2027-01-01: on unless G4P_NOSMALLSTORE=1 (the features in pvr_physical_device_get_supported_features) */
      supported_extensions.KHR_16bit_storage = !g4p_opt(NOSMALLSTORE);
      supported_extensions.KHR_8bit_storage = !g4p_opt(NOSMALLSTORE);
      supported_features.maintenance9 = !g4p_opt(NOMAINT9);
      /* primitives generated queries: counted on the CPU from the draw parameters (pvr_arch_cmd_buffer.c, 9.69) */
      supported_extensions.EXT_primitives_generated_query = true;
      supported_features.primitivesGeneratedQuery = true;
      supported_features.primitivesGeneratedQueryWithRasterizerDiscard = true;
      /*
       * vertex-stage stores (Apple's general store form; g4pvk TRI=S). The "hangs" of the vertex-stage reads (Vulkan
       * synchronization *_read_image_vertex: 16 render timeouts in 169 cases) were the firmware's lockup detection
       * stopping jobs of more than ~22 ms (apple-g4p lockup_detect, off since 9.69): 2 left, a multi-draw case.
       */
      supported_features.vertexPipelineStoresAndAtomics = true;
      /* 2026-11-30 test: fragment-stage stores / atomics off */
      /* 2026-12-20: VK_EXT_host_image_copy (pvr_arch_job_transfer.c); G4P_NOHIC=1: not advertised */
      supported_extensions.EXT_host_image_copy = !g4p_opt(NOHIC);
      supported_features.hostImageCopy = !g4p_opt(NOHIC);
      /*
       * apple-g4p (2026-12-22): a shader reads its own render target from the tile, in draw order (a translucent pass
       * type): GL framebuffer fetch / advanced blending through Zink. G4P_NOFBFETCH=1: off.
       */
      if (!g4p_opt(NOFBFETCH)) {
         supported_extensions.KHR_dynamic_rendering_local_read = true;
         supported_features.dynamicRenderingLocalRead = true;
         supported_extensions.EXT_rasterization_order_attachment_access = true;
         supported_features.rasterizationOrderColorAttachmentAccess = true;
      }
   }
   if (!pvr_physical_device_get_properties(pdevice, &supported_properties)) {
      result = vk_errorf(instance,
                         VK_ERROR_INITIALIZATION_FAILED,
                         "Failed to collect physical device properties");
      goto err_pvr_winsys_destroy;
   }

   vk_physical_device_dispatch_table_from_entrypoints(
      &dispatch_table,
      &pvr_physical_device_entrypoints,
      true);

   vk_physical_device_dispatch_table_from_entrypoints(
      &dispatch_table,
      &wsi_physical_device_entrypoints,
      false);

   result = vk_physical_device_init(&pdevice->vk,
                                    &instance->vk,
                                    &supported_extensions,
                                    &supported_features,
                                    &supported_properties,
                                    &dispatch_table);
   if (result != VK_SUCCESS)
      goto err_pvr_winsys_destroy;

   pvr_physical_device_setup_formats(pdevice);

   pvr_physical_device_setup_uuids(pdevice);

   if (!pvr_physical_device_setup_pipeline_cache(pdevice)) {
      result = vk_errorf(NULL,
                         VK_ERROR_INITIALIZATION_FAILED,
                         "Failed to get driver build sha.");
      goto err_vk_physical_device_finish;
   }

   pdevice->vk.supported_sync_types = ws->sync_types;

   pvr_physical_device_init_pdsc(pdevice);

   pdevice->pco_ctx =
      pco_ctx_create(&pdevice->dev_info, &pdevice->dev_runtime_info, NULL);
   if (!pdevice->pco_ctx) {
      result = vk_errorf(instance,
                         VK_ERROR_INITIALIZATION_FAILED,
                         "Failed to initialize PCO compiler context");
      goto err_free_pipeline_cache;
   }
   if (ws->features.apple_usc)
      pco_ctx_set_apple_usc(pdevice->pco_ctx, true);
   pco_ctx_setup_usclib(pdevice->pco_ctx,
                        pco_usclib_0_nir,
                        sizeof(pco_usclib_0_nir));

   result = pvr_wsi_init(pdevice);
   if (result != VK_SUCCESS) {
      vk_error(instance, result);
      goto err_free_pco_ctx;
   }

   return VK_SUCCESS;

err_free_pco_ctx:
   ralloc_free(pdevice->pco_ctx);

err_free_pipeline_cache:
   pvr_physical_device_free_pipeline_cache(pdevice);

err_vk_physical_device_finish:
   vk_physical_device_finish(&pdevice->vk);

err_pvr_winsys_destroy:
   pvr_winsys_destroy(ws);

err_vk_free_display_path:
   vk_free(&instance->vk.alloc, display_path);

err_vk_free_render_path:
   vk_free(&instance->vk.alloc, render_path);

err_out:
   return result;
}

const static VkQueueFamilyProperties pvr_queue_family_properties = {
   .queueFlags = VK_QUEUE_COMPUTE_BIT | VK_QUEUE_GRAPHICS_BIT |
                 VK_QUEUE_TRANSFER_BIT,
   .queueCount = PVR_MAX_QUEUES,
   .timestampValidBits = 0,
   .minImageTransferGranularity = { 1, 1, 1 },
};

void pvr_GetPhysicalDeviceQueueFamilyProperties2(
   VkPhysicalDevice physicalDevice,
   uint32_t *pQueueFamilyPropertyCount,
   VkQueueFamilyProperties2 *pQueueFamilyProperties)
{
   VK_FROM_HANDLE(pvr_physical_device, pdevice, physicalDevice);
   VK_OUTARRAY_MAKE_TYPED(VkQueueFamilyProperties2,
                          out,
                          pQueueFamilyProperties,
                          pQueueFamilyPropertyCount);
   /*
    * apple-g4p (2026-12-29): two families alike (the A8 runs every job on the same engines, one after the other): a
    * second family for cross-family ownership transfers and concurrent sharing (synchronization2 multi_queue
    * *use_all*, "Concurrent requires more than 1 queue family")
    */
   /*
    * 2027-01-01: and a compute + transfer family and a transfer-only one (the CTS runs its exclusive compute / transfer
    * queue variants on them: "Exclusive compute queue not supported", *_transfer_queue); the same engines, the flags
    * only say what the application may record for them. G4P_NOXQUEUES=1: the two alike only.
    */
   const uint32_t families = !pdevice->ws->features.apple_usc ? 1 : g4p_opt(NOXQUEUES) ? 2 : 4;

   for (uint32_t f = 0; f < families; f++)
   vk_outarray_append_typed (VkQueueFamilyProperties2, &out, p) {
      p->queueFamilyProperties = pvr_queue_family_properties;
      if (f == 2)
         p->queueFamilyProperties.queueFlags = VK_QUEUE_COMPUTE_BIT | VK_QUEUE_TRANSFER_BIT;
      else if (f == 3)
         p->queueFamilyProperties.queueFlags = VK_QUEUE_TRANSFER_BIT;

      vk_foreach_struct (sType, ext, p->pNext) {
         switch (sType) {
         case VK_STRUCTURE_TYPE_QUEUE_FAMILY_GLOBAL_PRIORITY_PROPERTIES: {
            VkQueueFamilyGlobalPriorityProperties
               *pvr_queue_global_family_properties =
                  (VkQueueFamilyGlobalPriorityProperties *)ext;
            uint32_t priority_index = 0;

            pvr_queue_global_family_properties->priorities[priority_index++] =
               VK_QUEUE_GLOBAL_PRIORITY_LOW;
            pvr_queue_global_family_properties->priorities[priority_index++] =
               VK_QUEUE_GLOBAL_PRIORITY_MEDIUM;
            pvr_queue_global_family_properties->priorityCount = priority_index;
            break;
         }
         case VK_STRUCTURE_TYPE_QUEUE_FAMILY_OWNERSHIP_TRANSFER_PROPERTIES_KHR: {
            /* apple-g4p (2027-01-01, maintenance9): one memory, one image layout for every family */
            ((VkQueueFamilyOwnershipTransferPropertiesKHR *)ext)->optimalImageTransferToQueueFamilies =
               BITFIELD_MASK(families);
            break;
         }
         default:
            vk_debug_ignored_stype(sType);
            break;
         }
      }
   }
}

void pvr_GetPhysicalDeviceMemoryProperties2(
   VkPhysicalDevice physicalDevice,
   VkPhysicalDeviceMemoryProperties2 *pMemoryProperties)
{
   VK_FROM_HANDLE(pvr_physical_device, pdevice, physicalDevice);

   pMemoryProperties->memoryProperties = pdevice->memory;

   vk_foreach_struct (sType, ext, pMemoryProperties->pNext) {
      vk_debug_ignored_stype(sType);
   }
}

#define PER_ARCH_FUNCS(arch)                                                  \
   VkResult pvr_##arch##_create_device(                                       \
      struct pvr_physical_device *physical_device,                            \
      const VkDeviceCreateInfo *pCreateInfo,                                  \
      const VkAllocationCallbacks *pAllocator,                                \
      VkDevice *pDevice);                                                     \
                                                                              \
   void pvr_##arch##_destroy_device(struct pvr_device *device,                \
                                    const VkAllocationCallbacks *pAllocator); \
                                                                              \
   struct pvr_format_table pvr_##arch##_get_format_table(void)

PER_ARCH_FUNCS(rogue);

VkResult pvr_CreateDevice(VkPhysicalDevice physicalDevice,
                          const VkDeviceCreateInfo *pCreateInfo,
                          const VkAllocationCallbacks *pAllocator,
                          VkDevice *pDevice)
{
   VK_FROM_HANDLE(pvr_physical_device, pdevice, physicalDevice);

   enum pvr_device_arch arch = pdevice->dev_info.ident.arch;
   VkResult result = VK_ERROR_INITIALIZATION_FAILED;
   PVR_ARCH_DISPATCH_RET(create_device,
                         arch,
                         result,
                         pdevice,
                         pCreateInfo,
                         pAllocator,
                         pDevice);

   if (g4p_opt(SYNCDBG))
      mesa_loge("g4p sync: device created %p (%d)", (void *)*pDevice, result);
   return result;
}

void pvr_DestroyDevice(VkDevice _device,
                       const VkAllocationCallbacks *pAllocator)
{
   VK_FROM_HANDLE(pvr_device, device, _device);
   /* vkDestroyDevice(VK_NULL_HANDLE) is valid and does nothing (robustness2 does it after a failed device) */
   if (!device)
      return;
   if (g4p_opt(SYNCDBG))
      mesa_loge("g4p sync: device destroyed %p", (void *)device);

   enum pvr_device_arch arch = device->pdevice->dev_info.ident.arch;
   PVR_ARCH_DISPATCH(destroy_device, arch, device, pAllocator);
}

static void
pvr_physical_device_setup_formats(struct pvr_physical_device *const pdevice)
{
   enum pvr_device_arch arch = pdevice->dev_info.ident.arch;
   PVR_ARCH_DISPATCH_RET(get_format_table, arch, pdevice->formats);
}

/* Leave this at the very end, to avoid leakage of HW-defs here */
#define PVR_BUILD_ARCH_ROGUE
#include "pvr_border.h"
#include "common/pvr_apple_options.h"

static unsigned
get_custom_border_color_samplers(const struct pvr_device_info *dev_info)
{
   assert(dev_info->ident.arch == PVR_DEVICE_ARCH_ROGUE);
   return PVR_BORDER_COLOR_TABLE_NR_CUSTOM_ENTRIES;
}
