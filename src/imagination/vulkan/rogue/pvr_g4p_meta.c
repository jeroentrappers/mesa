/* SPDX-License-Identifier: MIT */
/*
 * apple-g4p (2026-12-03): A8 transfers on the GPU through the common Vulkan runtime's vk_meta (G4P_GPUXFER=1).
 *
 * Every A8 transfer sub-command runs on the CPU at submit (pvr_arch_job_transfer.c apple_cpu_transfer), per texel
 * through util_format and the twiddle address function; linear 4-byte cases already run as compute word copies
 * (pvr_blit.c apple_copy_layers etc.). Here the rest become GPU work, in the shape of Orchard's A9 backend
 * (mesa-orchard pvr_arch_g5p_meta.c, MIT) and Asahi's hk_cmd_meta.c:
 *   - blits: vk_meta_blit_image2(), a render of one rectangle sampling the source (explicit LOD 0, a 2D-array view);
 *   - image -> image copies and buffer -> image copies: vk_meta's graphics copies (txf / global loads, rendered);
 *   - image -> buffer copies: vk_meta's compute copy (txf, global stores);
 *   - colour image clears: vk_meta_clear_color_image(), a render whose load op clears.
 * One region (one layer) at a time, 2D single-sample colour images the A8 samples / renders in that format (format
 * features of the image's tiling). Copies use a UINT view of the texel size (bit exact).
 *
 * The A8's renders store whole 32x32 tiles and vk_meta's renders do not load the target (DONT_CARE), so by default
 * the destination rectangle must start on a tile boundary and end on one or at the level's edge (every pixel of
 * every tile it touches is drawn); G4P_GPUXFER_ANYRECT=1 drops that rule (to find out on the device whether the
 * PBE clip words keep a render to its render area). Levels smaller than one tile stay on the CPU (cheaper there
 * than a render job, and no tile past the level).
 *
 * Ordering: vk_meta's renders / dispatches are graphics / compute sub-commands; with G4P_GPUXFER=1 the transfer
 * stages of barriers, events and semaphores include those job types (pvr_pipeline.h pvr_stage_mask()).
 * The application's graphics / compute state is saved around each meta operation and put back after.
 */

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "compiler/nir/nir_builder.h"
#include "util/u_math.h"
#include "vk_format.h"
#include "vk_command_pool.h"
#include "vk_meta.h"
#include "vk_util.h"

#include "pvr_buffer.h"
#include "pvr_cmd_buffer.h"
#include "pvr_descriptor_set.h"
#include "pvr_device.h"
#include "pvr_entrypoints.h"
#include "pvr_g4p_meta.h"
#include "pvr_image.h"
#include "pvr_physical_device.h"
#include "common/pvr_apple_options.h"

#define G4P_META_TILE 32

static bool g4p_meta_log_on(void)
{
   static int on = -1;
   if (on < 0)
      on = g4p_opt(GPUXFER_LOG) != NULL;
   return on;
}

#define g4p_meta_log(...)                                                                                       \
   do {                                                                                                         \
      if (g4p_meta_log_on())                                                                                    \
         mesa_loge("g4p gpuxfer: " __VA_ARGS__);                                                                \
   } while (0)

static VkResult g4p_meta_bind_map_buffer(struct vk_command_buffer *vk_cmd, struct vk_meta_device *meta,
                                         VkBuffer _buffer, void **map_out)
{
   struct pvr_cmd_buffer *cmd_buffer = container_of(vk_cmd, struct pvr_cmd_buffer, vk);
   VK_FROM_HANDLE(pvr_buffer, buffer, _buffer);
   struct pvr_suballoc_bo *bo;

   VkResult result =
      pvr_arch_cmd_buffer_alloc_mem(cmd_buffer, cmd_buffer->device->heaps.general_heap, buffer->vk.size, &bo);
   if (result != VK_SUCCESS)
      return result;
   buffer->dev_addr = bo->dev_addr;
   buffer->vk.device_address = bo->dev_addr.addr;
   *map_out = pvr_bo_suballoc_get_map_addr(bo);
   return VK_SUCCESS;
}

VkResult pvr_g4p_meta_init(struct pvr_device *device)
{
   struct vk_meta_device *meta = &device->g4p_meta;

   if (!device->ws->features.apple_usc || !pvr_g4p_gpuxfer())
      return VK_SUCCESS;

   VkResult result = vk_meta_device_init(&device->vk, meta);
   if (result != VK_SUCCESS)
      return result;
   /* one layer per render (the regions are split per layer here): no layered rendering, no geometry shader */
   meta->use_layered_rendering = false;
   meta->use_gs_for_layer = false;
   meta->use_stencil_export = false;
   /* vk_meta adds its rectangle vertex shader only to rect-list pipelines (drawn as triangle lists, pvr_arch_pipeline.c) */
   meta->use_rect_list_pipeline = true;
   /* integer blits clamp to the destination's range in the shader (the A8 packs integer outputs in the shader) */
   meta->sw_clamp_int_blits = true;
   meta->cmd_bind_map_buffer = g4p_meta_bind_map_buffer;
   meta->max_bind_map_buffer_size_B = 64 * 1024;
   for (unsigned i = 0; i < VK_META_BUFFER_CHUNK_SIZE_COUNT; i++)
      meta->buffer_access.optimal_wg_size[i] = 64;
   simple_mtx_init(&device->g4p_meta_mtx, mtx_plain);
   util_dynarray_init(&device->g4p_meta_variants, NULL);
   device->g4p_meta_probe_pool = VK_NULL_HANDLE;
   device->g4p_meta_ready = true;
   return VK_SUCCESS;
}

void pvr_g4p_meta_finish(struct pvr_device *device)
{
   if (device->g4p_meta_ready) {
      if (device->g4p_meta_probe_pool != VK_NULL_HANDLE)
         device->vk.dispatch_table.DestroyCommandPool(pvr_device_to_handle(device), device->g4p_meta_probe_pool, NULL);
      util_dynarray_fini(&device->g4p_meta_variants);
      simple_mtx_destroy(&device->g4p_meta_mtx);
      vk_meta_device_finish(&device->vk, &device->g4p_meta);
   }
   device->g4p_meta_ready = false;
}

/* The application's state a meta operation replaces (hk_meta_save, Orchard's g5p_meta_save) */
struct g4p_meta_save {
   const struct pvr_graphics_pipeline *gfx_pipeline;
   const struct pvr_compute_pipeline *compute_pipeline;
   struct pvr_vertex_binding vb0;
   struct pvr_descriptor_set *gfx_set0, *compute_set0;
   bool has_gfx_push_set, has_compute_push_set;
   /* the push sets' fixed part (a push set has no dynamic buffers: nothing after instantiate_set) */
   uint8_t gfx_push_set[sizeof(struct pvr_push_descriptor_set)];
   uint8_t compute_push_set[sizeof(struct pvr_push_descriptor_set)];
   struct pvr_push_constants push_consts[PVR_STAGE_ALLOCATION_COUNT];
   struct vk_dynamic_graphics_state dynamic;
   /*
    * outside a render: as the application's last render left it. vk_meta's dynamic rendering leaves its
    * dr_info / hw_render in it (CmdEndRendering does not reset it), and a later vkCmdBeginRenderPass then took the
    * meta render's load ops (pvr_arch_pass_info_get_hw_render(): dr_info first; NULL clear values, a crash)
    */
   struct pvr_render_pass_info render_pass_info;
};

static void g4p_meta_begin(struct pvr_cmd_buffer *cmd_buffer, struct g4p_meta_save *save)
{
   struct pvr_cmd_buffer_state *state = &cmd_buffer->state;

   save->gfx_pipeline = state->gfx_pipeline;
   save->compute_pipeline = state->compute_pipeline;
   save->vb0 = state->vertex_bindings[0];
   save->gfx_set0 = state->gfx_desc_state.sets[0];
   save->compute_set0 = state->compute_desc_state.sets[0];
   save->has_gfx_push_set = state->gfx_desc_state.push_set != NULL;
   if (save->has_gfx_push_set)
      memcpy(save->gfx_push_set, state->gfx_desc_state.push_set, sizeof(save->gfx_push_set));
   save->has_compute_push_set = state->compute_desc_state.push_set != NULL;
   if (save->has_compute_push_set)
      memcpy(save->compute_push_set, state->compute_desc_state.push_set, sizeof(save->compute_push_set));
   memcpy(save->push_consts, state->push_consts, sizeof(save->push_consts));
   save->dynamic = cmd_buffer->vk.dynamic_graphics_state;
   save->render_pass_info = state->render_pass_info;
}

static void g4p_meta_end(struct pvr_cmd_buffer *cmd_buffer, struct g4p_meta_save *save)
{
   struct pvr_cmd_buffer_state *state = &cmd_buffer->state;
   struct vk_dynamic_graphics_state *dyn = &cmd_buffer->vk.dynamic_graphics_state;

   state->gfx_pipeline = save->gfx_pipeline;
   state->dirty.gfx_pipeline_binding = true;
   state->compute_pipeline = save->compute_pipeline;
   state->dirty.compute_pipeline_binding = true;
   state->vertex_bindings[0] = save->vb0;
   state->dirty.vertex_bindings = true;

   state->gfx_desc_state.sets[0] = save->gfx_set0;
   state->gfx_desc_state.dirty_sets |= BITFIELD_BIT(0);
   if (save->has_gfx_push_set && state->gfx_desc_state.push_set) {
      memcpy(state->gfx_desc_state.push_set, save->gfx_push_set, sizeof(save->gfx_push_set));
      state->gfx_desc_state.push_set_dirty = true;
   }
   state->dirty.gfx_desc_dirty = true;

   state->compute_desc_state.sets[0] = save->compute_set0;
   state->compute_desc_state.dirty_sets |= BITFIELD_BIT(0);
   if (save->has_compute_push_set && state->compute_desc_state.push_set) {
      memcpy(state->compute_desc_state.push_set, save->compute_push_set, sizeof(save->compute_push_set));
      state->compute_desc_state.push_set_dirty = true;
   }
   state->dirty.compute_desc_dirty = true;

   memcpy(state->push_consts, save->push_consts, sizeof(save->push_consts));
   /* uploaded again before the next draw / dispatch (the meta operation's were the last ones); none: nothing to upload */
   for (unsigned s = 0; s < PVR_STAGE_ALLOCATION_COUNT; s++)
      state->push_consts[s].dirty = state->push_consts[s].bytes_updated > 0;
   *dyn = save->dynamic;
   memcpy(dyn->dirty, dyn->set, sizeof(dyn->set));
   /*
    * but not its attachment / clear value arrays: allocations the command buffer reuses (vkCmdEndRenderPass keeps
    * them), which the meta render's vkCmdBeginRendering freed (the saved pointers dangle: a double free)
    */
   struct pvr_render_pass_info *rp = &state->render_pass_info;
   struct pvr_image_view **attachments = rp->attachments;
   VkClearValue *clear_values = rp->clear_values;
   const uint32_t attachment_count = rp->attachment_count, clear_value_count = rp->clear_value_count;
   *rp = save->render_pass_info;
   rp->attachments = attachments;
   rp->attachment_count = attachment_count;
   rp->clear_values = clear_values;
   rp->clear_value_count = clear_value_count;
}

/* the format features of `format` in `image`'s tiling */
static VkFormatFeatureFlags2 g4p_meta_features(struct pvr_device *device, const struct pvr_image *image,
                                               VkFormat format)
{
   VkFormatProperties3 p3 = { .sType = VK_STRUCTURE_TYPE_FORMAT_PROPERTIES_3 };
   VkFormatProperties2 p2 = { .sType = VK_STRUCTURE_TYPE_FORMAT_PROPERTIES_2, .pNext = &p3 };

   pvr_GetPhysicalDeviceFormatProperties2(pvr_physical_device_to_handle(device->pdevice), format, &p2);
   return image->vk.tiling == VK_IMAGE_TILING_LINEAR ? p3.linearTilingFeatures : p3.optimalTilingFeatures;
}

/* the UINT format of a texel size (copies: bit exact) */
static VkFormat g4p_meta_uint_format(uint32_t bpp)
{
   switch (bpp) {
   case 1: return VK_FORMAT_R8_UINT;
   case 2: return VK_FORMAT_R16_UINT;
   case 4: return VK_FORMAT_R32_UINT;
   case 8: return VK_FORMAT_R32G32_UINT;
   case 16: return VK_FORMAT_R32G32B32A32_UINT;
   default: return VK_FORMAT_UNDEFINED;
   }
}

/* G4P_GPUXFER_SKIP=blit,copy,b2i,i2b,clear: those operations stay on the CPU (bisecting) */
static bool g4p_meta_skip(const char *op)
{
   const char *skip = g4p_opt(GPUXFER_SKIP);
   return skip && strstr(skip, op);
}

/* the state a meta operation needs from the command buffer; NULL or the reason it stays on the CPU */
static const char *g4p_meta_cmd_refusal(const struct pvr_cmd_buffer *cmd_buffer)
{
   if (!cmd_buffer->device->g4p_meta_ready)
      return "meta not initialised";
   if (cmd_buffer->vk.level != VK_COMMAND_BUFFER_LEVEL_PRIMARY)
      return "secondary command buffer";
   /* a meta draw would be counted by an active occlusion query, or skipped by conditional rendering */
   if (cmd_buffer->state.vis_test_enabled)
      return "occlusion query active";
   if (cmd_buffer->state.cond_render_buffer_addr)
      return "conditional rendering active";
   if (cmd_buffer->state.current_sub_cmd && cmd_buffer->state.current_sub_cmd->type == PVR_SUB_CMD_TYPE_GRAPHICS)
      return "inside a render";
   return NULL;
}

/* the structure an image needs to be read or written by a meta operation; NULL or the reason */
static const char *g4p_meta_image_refusal(const struct pvr_image *image)
{
   if (image->vk.image_type != VK_IMAGE_TYPE_2D)
      return "not a 2D image";
   if (image->vk.samples != VK_SAMPLE_COUNT_1_BIT)
      return "multisampled";
   if (image->plane_count != 1 || vk_format_is_compressed(image->vk.format) ||
       vk_format_is_depth_or_stencil(image->vk.format) || !vk_format_is_color(image->vk.format))
      return "not a single-plane uncompressed colour format";
   if (image->apple_wide)
      return "wide (32-bit slot) storage image";
   if (image->memlayout != PVR_MEMLAYOUT_TWIDDLED && image->memlayout != PVR_MEMLAYOUT_LINEAR)
      return "memory layout";
   if (image->planes[0].level_major)
      return "level-major array";
   /* phone (2026-12-03): 96-bit texels (R32G32B32: no A8 target; mipmap blits and clears failed) */
   if (!util_is_power_of_two_nonzero(vk_format_get_blocksize(image->vk.format)))
      return "texel size not a power of two";
   return NULL;
}

/*
 * A render into level `level`, layer `layer` of `dst` over [x0, x1) x [y0, y1): NULL when the A8 can take it, or
 * the reason. The subresource base must be 64-byte aligned (PBE), the level at least one tile, and (unless
 * G4P_GPUXFER_ANYRECT=1) the rectangle whole tiles or reaching the level's edge.
 */
static const char *g4p_meta_dst_rect_refusal(const struct pvr_image *dst, uint32_t level, uint32_t layer, int32_t x0,
                                             int32_t y0, int32_t x1, int32_t y1)
{
   const struct pvr_image_plane *plane = &dst->planes[0];
   const uint32_t w = u_minify(dst->vk.extent.width, level), h = u_minify(dst->vk.extent.height, level);
   const uint64_t addr = dst->dev_addr.addr + plane->offset + pvr_image_subresource_offset(dst, plane, level, layer);

   if (addr % 64)
      return "destination subresource not 64-byte aligned";
   /*
    * phone (2026-12-03): renders into array images failed or crashed (clear_color_image multiple_layers /
    * remaining_array_layers, 6-layer generate_mipmaps): a destination with more than one layer stays on the CPU
    * (G4P_GPUXFER_ARRAYS=1: rendered)
    */
   if (dst->vk.array_layers > 1 && !g4p_opt(GPUXFER_ARRAYS))
      return "destination is an array image (G4P_GPUXFER_ARRAYS=1 allows)";
   if (w < G4P_META_TILE || h < G4P_META_TILE)
      return "destination level smaller than a tile";
   if (x0 < 0 || y0 < 0 || x1 <= x0 || y1 <= y0 || (uint32_t)x1 > w || (uint32_t)y1 > h)
      return "empty or out-of-level destination rectangle";
   if (!g4p_opt(GPUXFER_ANYRECT) &&
       (x0 % G4P_META_TILE || y0 % G4P_META_TILE || ((uint32_t)x1 != w && x1 % G4P_META_TILE) ||
        ((uint32_t)y1 != h && y1 % G4P_META_TILE)))
      return "destination rectangle not whole tiles (G4P_GPUXFER_ANYRECT=1 allows)";
   return NULL;
}

/*
 * The meta shader variants the A8 encoder takes. A refused program is the stand-in, whose draws / dispatches are
 * skipped at record time (pvr_arch_cmd_buffer.c, counted in pvr_g4p_stub_skips): a transfer drawn as nothing. So the
 * first use of a variant (operation, formats, filter) records it once into a scratch command buffer of the device's
 * own (never submitted; its pipelines are compiled and cached by vk_meta) and a variant with a skipped draw /
 * dispatch, or a failed recording, stays on the CPU from then on. Zink had hit such variants (blits / copies under
 * nullDescriptor: fixed in pco_nir.c, the probe is the net for the rest).
 */
struct g4p_variant {
   uint32_t op, a, b, c;
   bool ok;
};

/* 1: known good, 0: refused, -1: unknown (then *probe_out is a scratch command buffer, g4p_meta_mtx held) */
static int g4p_meta_probe_begin(struct pvr_cmd_buffer *cmd_buffer, const struct g4p_variant *v,
                                struct pvr_cmd_buffer **probe_out, unsigned *skips_out)
{
   struct pvr_device *device = cmd_buffer->device;
   const struct vk_device_dispatch_table *disp = &device->vk.dispatch_table;
   VkDevice dev = pvr_device_to_handle(device);

   simple_mtx_lock(&device->g4p_meta_mtx);
   util_dynarray_foreach (&device->g4p_meta_variants, struct g4p_variant, e) {
      if (e->op == v->op && e->a == v->a && e->b == v->b && e->c == v->c) {
         const int ok = e->ok;
         simple_mtx_unlock(&device->g4p_meta_mtx);
         return ok;
      }
   }
   if (device->g4p_meta_probe_pool == VK_NULL_HANDLE) {
      const VkCommandPoolCreateInfo pool_info = {
         .sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
         .flags = VK_COMMAND_POOL_CREATE_TRANSIENT_BIT,
         .queueFamilyIndex = cmd_buffer->vk.pool->queue_family_index,
      };
      if (disp->CreateCommandPool(dev, &pool_info, NULL, &device->g4p_meta_probe_pool) != VK_SUCCESS) {
         device->g4p_meta_probe_pool = VK_NULL_HANDLE;
         simple_mtx_unlock(&device->g4p_meta_mtx);
         return 0;
      }
   }
   const VkCommandBufferAllocateInfo alloc_info = {
      .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
      .commandPool = device->g4p_meta_probe_pool,
      .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY,
      .commandBufferCount = 1,
   };
   const VkCommandBufferBeginInfo begin_info = {
      .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
      .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
   };
   VkCommandBuffer probe;
   if (disp->AllocateCommandBuffers(dev, &alloc_info, &probe) != VK_SUCCESS) {
      simple_mtx_unlock(&device->g4p_meta_mtx);
      return 0;
   }
   if (disp->BeginCommandBuffer(probe, &begin_info) != VK_SUCCESS) {
      disp->FreeCommandBuffers(dev, device->g4p_meta_probe_pool, 1, &probe);
      simple_mtx_unlock(&device->g4p_meta_mtx);
      return 0;
   }
   *probe_out = pvr_cmd_buffer_from_handle(probe);
   *skips_out = pvr_g4p_stub_skips;
   return -1;
}

static bool g4p_meta_probe_end(struct pvr_device *device, const struct g4p_variant *v, struct pvr_cmd_buffer *probe,
                               unsigned skips)
{
   const struct vk_device_dispatch_table *disp = &device->vk.dispatch_table;
   VkCommandBuffer probe_h = pvr_cmd_buffer_to_handle(probe);
   struct g4p_variant e = *v;

   e.ok = pvr_g4p_stub_skips == skips && probe->vk.record_result == VK_SUCCESS;
   disp->FreeCommandBuffers(pvr_device_to_handle(device), device->g4p_meta_probe_pool, 1, &probe_h);
   util_dynarray_append(&device->g4p_meta_variants, e);
   simple_mtx_unlock(&device->g4p_meta_mtx);
   g4p_meta_log("variant %u (%u, %u, %u) probed: %s", e.op, e.a, e.b, e.c,
                e.ok ? "encoded" : "refused by the A8 encoder, the CPU path from now on");
   return e.ok;
}

/*
 * whether the variant `v` runs on the A8 (its first use records `op` into a probe command buffer: `op` names the
 * command buffer `cmd_buffer`, shadowed there by the probe)
 */
#define G4P_META_PROBE(cmd_buffer, v, op)                                                                          ({                                                                                                                 struct pvr_cmd_buffer *probe_ = NULL;                                                                           unsigned skips_ = 0;                                                                                            int ok_ = g4p_meta_probe_begin(cmd_buffer, v, &probe_, &skips_);                                                if (ok_ < 0) {                                                                                                     {                                                                                                                  struct pvr_cmd_buffer *const cmd_buffer = probe_;                                                               op;                                                                                                          }                                                                                                               ok_ = g4p_meta_probe_end((cmd_buffer)->device, v, probe_, skips_);                                           }                                                                                                               ok_ > 0;                                                                                                     })

/* run `op` (a vk_meta call) with the application's state saved; GPU work sub-commands of its own */
#define G4P_META_RUN(cmd_buffer, op)                                                                            \
   do {                                                                                                         \
      struct g4p_meta_save *save_ = malloc(sizeof(*save_));                                                     \
      if (!save_) {                                                                                             \
         vk_command_buffer_set_error(&(cmd_buffer)->vk, VK_ERROR_OUT_OF_HOST_MEMORY);                           \
         break;                                                                                                 \
      }                                                                                                         \
      if (pvr_arch_cmd_buffer_end_sub_cmd(cmd_buffer) != VK_SUCCESS) {                                          \
         free(save_);                                                                                           \
         break;                                                                                                 \
      }                                                                                                         \
      g4p_meta_begin(cmd_buffer, save_);                                                                        \
      op;                                                                                                       \
      g4p_meta_end(cmd_buffer, save_);                                                                          \
      free(save_);                                                                                              \
   } while (0)

bool pvr_g4p_meta_blit(struct pvr_cmd_buffer *cmd_buffer, const VkBlitImageInfo2 *info, const VkImageBlit2 *r)
{
   VK_FROM_HANDLE(pvr_image, src, info->srcImage);
   VK_FROM_HANDLE(pvr_image, dst, info->dstImage);
   struct pvr_device *device = cmd_buffer->device;
   const char *why;

   if (!pvr_g4p_gpuxfer() || g4p_meta_skip("blit"))
      return false;
   if ((why = g4p_meta_cmd_refusal(cmd_buffer)) || (why = g4p_meta_image_refusal(src)) ||
       (why = g4p_meta_image_refusal(dst)))
      goto cpu;
   if (r->srcSubresource.aspectMask != VK_IMAGE_ASPECT_COLOR_BIT ||
       r->dstSubresource.aspectMask != VK_IMAGE_ASPECT_COLOR_BIT) {
      why = "not the colour aspect";
      goto cpu;
   }
   const VkFormatFeatureFlags2 sf = g4p_meta_features(device, src, src->vk.format);
   const VkFormatFeatureFlags2 df = g4p_meta_features(device, dst, dst->vk.format);
   if (!(sf & VK_FORMAT_FEATURE_2_SAMPLED_IMAGE_BIT) ||
       (info->filter == VK_FILTER_LINEAR && !(sf & VK_FORMAT_FEATURE_2_SAMPLED_IMAGE_FILTER_LINEAR_BIT))) {
      why = "source format not sampled (with this filter) on the A8";
      goto cpu;
   }
   if (!(df & VK_FORMAT_FEATURE_2_COLOR_ATTACHMENT_BIT)) {
      why = "destination format not renderable on the A8";
      goto cpu;
   }
   /* integer <-> float blits are invalid; integer to integer of another signedness clamps (sw_clamp_int_blits) */
   if (vk_format_is_int(src->vk.format) != vk_format_is_int(dst->vk.format) ||
       (vk_format_is_int(src->vk.format) && vk_format_is_sint(src->vk.format) != vk_format_is_sint(dst->vk.format))) {
      why = "integer signedness change";
      goto cpu;
   }
   /*
    * phone (2026-12-03): integer sources read row 0 of the source for every row (vk_meta's 2D-array view: the
    * address-override sample at an explicit level, then pco's integer fixup; floats and user shaders are right):
    * GLES3 / 3.1 integer read-backs (glReadPixels RGBA_INTEGER blits into RGBA32UI / SI), 230 cases. G4P_GPUXFER_INTBLIT=1:
    * on the GPU anyway (debugging)
    */
   if (vk_format_is_int(src->vk.format) && !g4p_opt(GPUXFER_INTBLIT)) {
      why = "integer source (rows read wrong on the A8 through the meta blit)";
      goto cpu;
   }
   if (r->srcOffsets[0].z != 0 || r->srcOffsets[1].z != 1 || r->dstOffsets[0].z != 0 || r->dstOffsets[1].z != 1) {
      why = "z range";
      goto cpu;
   }
   const uint32_t layers = vk_image_subresource_layer_count(&src->vk, &r->srcSubresource);
   if (layers != vk_image_subresource_layer_count(&dst->vk, &r->dstSubresource)) {
      why = "layer counts differ";
      goto cpu;
   }
   const int32_t x0 = MIN2(r->dstOffsets[0].x, r->dstOffsets[1].x), x1 = MAX2(r->dstOffsets[0].x, r->dstOffsets[1].x);
   const int32_t y0 = MIN2(r->dstOffsets[0].y, r->dstOffsets[1].y), y1 = MAX2(r->dstOffsets[0].y, r->dstOffsets[1].y);
   for (uint32_t l = 0; l < layers; l++) {
      if ((why = g4p_meta_dst_rect_refusal(dst, r->dstSubresource.mipLevel, r->dstSubresource.baseArrayLayer + l, x0,
                                           y0, x1, y1)))
         goto cpu;
   }

   const struct g4p_variant v = { .op = 1, .a = (uint32_t)src->vk.format, .b = (uint32_t)dst->vk.format, .c = (uint32_t)info->filter };
   if (!G4P_META_PROBE(cmd_buffer, &v, ({
                   for (uint32_t l = 0; l < layers; l++) {
                      VkImageBlit2 one = *r;
                      one.srcSubresource.baseArrayLayer += l;
                      one.dstSubresource.baseArrayLayer += l;
                      one.srcSubresource.layerCount = one.dstSubresource.layerCount = 1;
                      VkBlitImageInfo2 bi = *info;
                      bi.pNext = NULL;
                      bi.regionCount = 1;
                      bi.pRegions = &one;
                      vk_meta_blit_image2(&cmd_buffer->vk, &device->g4p_meta, &bi);
                   }
                }))) {
      why = "meta shader variant refused by the A8 encoder (probed)";
      goto cpu;
   }
   g4p_meta_log("blit GPU: formats %d -> %d, %dx%d -> %dx%d, level %u -> %u, %u layer(s), filter %d", src->vk.format,
                dst->vk.format, r->srcOffsets[1].x - r->srcOffsets[0].x, r->srcOffsets[1].y - r->srcOffsets[0].y,
                r->dstOffsets[1].x - r->dstOffsets[0].x, r->dstOffsets[1].y - r->dstOffsets[0].y,
                r->srcSubresource.mipLevel, r->dstSubresource.mipLevel, layers, info->filter);
   G4P_META_RUN(cmd_buffer, ({
                   for (uint32_t l = 0; l < layers; l++) {
                      VkImageBlit2 one = *r;
                      one.srcSubresource.baseArrayLayer += l;
                      one.dstSubresource.baseArrayLayer += l;
                      one.srcSubresource.layerCount = one.dstSubresource.layerCount = 1;
                      VkBlitImageInfo2 bi = *info;
                      bi.pNext = NULL;
                      bi.regionCount = 1;
                      bi.pRegions = &one;
                      vk_meta_blit_image2(&cmd_buffer->vk, &device->g4p_meta, &bi);
                   }
                }));
   return true;

cpu:
   g4p_meta_log("blit CPU: %s (formats %d -> %d, tiling %d -> %d)", why, src->vk.format, dst->vk.format,
                src->vk.tiling, dst->vk.tiling);
   return false;
}

/* the UINT view properties of a copy side; NULL or the reason it cannot be one */
static const char *g4p_meta_copy_props(struct pvr_device *device, const struct pvr_image *image, bool render,
                                       struct vk_meta_copy_image_properties *props)
{
   const VkFormat f = g4p_meta_uint_format(vk_format_get_blocksize(image->vk.format));

   if (f == VK_FORMAT_UNDEFINED)
      return "texel size";
   const VkFormatFeatureFlags2 ff = g4p_meta_features(device, image, f);
   if (render ? !(ff & VK_FORMAT_FEATURE_2_COLOR_ATTACHMENT_BIT) : !(ff & VK_FORMAT_FEATURE_2_SAMPLED_IMAGE_BIT))
      return render ? "UINT view not renderable on the A8" : "UINT view not sampled on the A8";
   memset(props, 0, sizeof(*props));
   props->color.view_format = f;
   props->tile_size = (VkExtent3D){ 8, 8, 1 };
   return NULL;
}

bool pvr_g4p_meta_copy_image(struct pvr_cmd_buffer *cmd_buffer, const VkCopyImageInfo2 *info, const VkImageCopy2 *r)
{
   VK_FROM_HANDLE(pvr_image, src, info->srcImage);
   VK_FROM_HANDLE(pvr_image, dst, info->dstImage);
   struct pvr_device *device = cmd_buffer->device;
   struct vk_meta_copy_image_properties sp, dp;
   const char *why;

   if (!pvr_g4p_gpuxfer() || g4p_meta_skip("copy"))
      return false;
   if ((why = g4p_meta_cmd_refusal(cmd_buffer)) || (why = g4p_meta_image_refusal(src)) ||
       (why = g4p_meta_image_refusal(dst)))
      goto cpu;
   if (r->srcSubresource.aspectMask != VK_IMAGE_ASPECT_COLOR_BIT ||
       r->dstSubresource.aspectMask != VK_IMAGE_ASPECT_COLOR_BIT) {
      why = "not the colour aspect";
      goto cpu;
   }
   if (vk_format_get_blocksize(src->vk.format) != vk_format_get_blocksize(dst->vk.format)) {
      why = "texel sizes differ";
      goto cpu;
   }
   if ((why = g4p_meta_copy_props(device, src, false, &sp)) || (why = g4p_meta_copy_props(device, dst, true, &dp)))
      goto cpu;
   if (r->extent.depth != 1 || r->srcOffset.z || r->dstOffset.z) {
      why = "depth";
      goto cpu;
   }
   const uint32_t layers = vk_image_subresource_layer_count(&src->vk, &r->srcSubresource);
   for (uint32_t l = 0; l < layers; l++) {
      if ((why = g4p_meta_dst_rect_refusal(dst, r->dstSubresource.mipLevel, r->dstSubresource.baseArrayLayer + l,
                                           r->dstOffset.x, r->dstOffset.y, r->dstOffset.x + (int32_t)r->extent.width,
                                           r->dstOffset.y + (int32_t)r->extent.height)))
         goto cpu;
   }

   const struct g4p_variant v = { .op = 2, .a = (uint32_t)sp.color.view_format, .b = (uint32_t)dp.color.view_format, .c = (uint32_t)0 };
   if (!G4P_META_PROBE(cmd_buffer, &v, ({
                   for (uint32_t l = 0; l < layers; l++) {
                      VkImageCopy2 one = *r;
                      one.srcSubresource.baseArrayLayer += l;
                      one.dstSubresource.baseArrayLayer += l;
                      one.srcSubresource.layerCount = one.dstSubresource.layerCount = 1;
                      VkCopyImageInfo2 ci = *info;
                      ci.pNext = NULL;
                      ci.regionCount = 1;
                      ci.pRegions = &one;
                      vk_meta_copy_image(&cmd_buffer->vk, &device->g4p_meta, &ci, &sp, &dp,
                                         VK_PIPELINE_BIND_POINT_GRAPHICS);
                   }
                }))) {
      why = "meta shader variant refused by the A8 encoder (probed)";
      goto cpu;
   }
   g4p_meta_log("copy image GPU: formats %d -> %d (view %d), %ux%u, level %u -> %u, %u layer(s)", src->vk.format,
                dst->vk.format, dp.color.view_format, r->extent.width, r->extent.height, r->srcSubresource.mipLevel,
                r->dstSubresource.mipLevel, layers);
   G4P_META_RUN(cmd_buffer, ({
                   for (uint32_t l = 0; l < layers; l++) {
                      VkImageCopy2 one = *r;
                      one.srcSubresource.baseArrayLayer += l;
                      one.dstSubresource.baseArrayLayer += l;
                      one.srcSubresource.layerCount = one.dstSubresource.layerCount = 1;
                      VkCopyImageInfo2 ci = *info;
                      ci.pNext = NULL;
                      ci.regionCount = 1;
                      ci.pRegions = &one;
                      vk_meta_copy_image(&cmd_buffer->vk, &device->g4p_meta, &ci, &sp, &dp,
                                         VK_PIPELINE_BIND_POINT_GRAPHICS);
                   }
                }));
   return true;

cpu:
   g4p_meta_log("copy image CPU: %s (formats %d -> %d, tiling %d -> %d)", why, src->vk.format, dst->vk.format,
                src->vk.tiling, dst->vk.tiling);
   return false;
}

/* the buffer side of a buffer <-> image copy: its device address in vk_buffer (vk_meta reads that one) */
static void g4p_meta_buffer_address(struct pvr_buffer *buffer)
{
   buffer->vk.device_address = buffer->dev_addr.addr;
}

static const char *g4p_meta_buffer_image_refusal(const struct pvr_image *img, const VkBufferImageCopy2 *r)
{
   if (r->imageSubresource.aspectMask != VK_IMAGE_ASPECT_COLOR_BIT)
      return "not the colour aspect";
   if (r->imageExtent.depth != 1 || r->imageOffset.z)
      return "depth";
   if (!r->imageExtent.width || !r->imageExtent.height)
      return "empty";
   /* the buffer side is read / written with global loads / stores of 32-bit words (the A8 encoder's forms) */
   if (vk_format_get_blocksize(img->vk.format) < 4)
      return "texel smaller than 4 bytes";
   return NULL;
}

bool pvr_g4p_meta_copy_buffer_to_image(struct pvr_cmd_buffer *cmd_buffer, const VkCopyBufferToImageInfo2 *info,
                                       const VkBufferImageCopy2 *r)
{
   VK_FROM_HANDLE(pvr_buffer, buf, info->srcBuffer);
   VK_FROM_HANDLE(pvr_image, img, info->dstImage);
   struct pvr_device *device = cmd_buffer->device;
   struct vk_meta_copy_image_properties ip;
   const char *why;

   if (!pvr_g4p_gpuxfer() || g4p_meta_skip("b2i"))
      return false;
   if ((why = g4p_meta_cmd_refusal(cmd_buffer)) || (why = g4p_meta_image_refusal(img)) ||
       (why = g4p_meta_buffer_image_refusal(img, r)) || (why = g4p_meta_copy_props(device, img, true, &ip)))
      goto cpu;
   /*
    * phone (2026-12-03): uploads of 64 / 128-bit texels (RGBA32F, RG32F, RGBA16F) lost the device now and then in
    * long runs ("render did not finish": GLES3.1 copy_image.mixed, 8..16 of 358 cases, none alone); with them on the
    * CPU 358 / 358 pass, and 32-bit uploads never failed. G4P_GPUXFER_WIDEB2I=1: on the GPU anyway (debugging)
    */
   if (vk_format_get_blocksize(img->vk.format) > 4 && !g4p_opt(GPUXFER_WIDEB2I)) {
      why = "texel wider than 32 bits (device lost on the A8 in long runs)";
      goto cpu;
   }
   const uint32_t layers = vk_image_subresource_layer_count(&img->vk, &r->imageSubresource);
   for (uint32_t l = 0; l < layers; l++) {
      if ((why = g4p_meta_dst_rect_refusal(img, r->imageSubresource.mipLevel, r->imageSubresource.baseArrayLayer + l,
                                           r->imageOffset.x, r->imageOffset.y,
                                           r->imageOffset.x + (int32_t)r->imageExtent.width,
                                           r->imageOffset.y + (int32_t)r->imageExtent.height)))
         goto cpu;
   }

   g4p_meta_buffer_address(buf);
   const struct g4p_variant v = { .op = 3, .a = (uint32_t)ip.color.view_format, .b = (uint32_t)0, .c = (uint32_t)0 };
   if (!G4P_META_PROBE(cmd_buffer, &v, ({
                   const uint32_t row = r->bufferRowLength ? r->bufferRowLength : r->imageExtent.width;
                   const uint32_t rows = r->bufferImageHeight ? r->bufferImageHeight : r->imageExtent.height;
                   const uint64_t layer_bytes = (uint64_t)row * rows * vk_format_get_blocksize(img->vk.format);
                   for (uint32_t l = 0; l < layers; l++) {
                      VkBufferImageCopy2 one = *r;
                      one.bufferOffset += l * layer_bytes;
                      one.imageSubresource.baseArrayLayer += l;
                      one.imageSubresource.layerCount = 1;
                      VkCopyBufferToImageInfo2 bi = *info;
                      bi.pNext = NULL;
                      bi.regionCount = 1;
                      bi.pRegions = &one;
                      vk_meta_copy_buffer_to_image(&cmd_buffer->vk, &device->g4p_meta, &bi, &ip,
                                                   VK_PIPELINE_BIND_POINT_GRAPHICS);
                   }
                }))) {
      why = "meta shader variant refused by the A8 encoder (probed)";
      goto cpu;
   }
   g4p_meta_log("buffer -> image GPU: format %d (view %d), %ux%u, level %u, %u layer(s)", img->vk.format,
                ip.color.view_format, r->imageExtent.width, r->imageExtent.height, r->imageSubresource.mipLevel,
                layers);
   G4P_META_RUN(cmd_buffer, ({
                   const uint32_t row = r->bufferRowLength ? r->bufferRowLength : r->imageExtent.width;
                   const uint32_t rows = r->bufferImageHeight ? r->bufferImageHeight : r->imageExtent.height;
                   const uint64_t layer_bytes = (uint64_t)row * rows * vk_format_get_blocksize(img->vk.format);
                   for (uint32_t l = 0; l < layers; l++) {
                      VkBufferImageCopy2 one = *r;
                      one.bufferOffset += l * layer_bytes;
                      one.imageSubresource.baseArrayLayer += l;
                      one.imageSubresource.layerCount = 1;
                      VkCopyBufferToImageInfo2 bi = *info;
                      bi.pNext = NULL;
                      bi.regionCount = 1;
                      bi.pRegions = &one;
                      vk_meta_copy_buffer_to_image(&cmd_buffer->vk, &device->g4p_meta, &bi, &ip,
                                                   VK_PIPELINE_BIND_POINT_GRAPHICS);
                   }
                }));
   return true;

cpu:
   g4p_meta_log("buffer -> image CPU: %s (format %d, tiling %d)", why, img->vk.format, img->vk.tiling);
   return false;
}

/*
 * Image -> buffer: an A8 compute copy of its own instead of vk_meta's (whose bounds test is an if: the A8's compute
 * frame then needs its mask register below r32, and with the sample's 16-register operand the program reached r36:
 * refused, the dispatch skipped). Workgroups of 32 (whole tasks: no padding mask) in a 1D grid, a power of two of
 * them a row (workgroup = row << gpr_log2 | column group); no if: a lane past the rectangle's last column reads and
 * writes that column again (the same texel to the same address). One
 * invocation per texel: txf of a UINT view of the texel size, global stores of its 1 / 2 / 4 words.
 */
struct g4p_i2b_push {
   uint32_t addr_lo, addr_hi; /* the buffer address of the rectangle's first texel */
   uint32_t row_stride;       /* bytes */
   uint32_t x0, y0;           /* the rectangle in the level */
   uint32_t last_x;           /* its width - 1 */
   uint32_t gpr_log2;         /* log2 of the workgroups a row (a power of two) */
};

struct g4p_i2b_key {
   enum vk_meta_object_key_type key_type;
   uint32_t words; /* 32-bit words a texel */
};

#define G4P_I2B_WG 32

static nir_shader *g4p_i2b_shader(uint32_t words)
{
   nir_builder build =
      nir_builder_init_simple_shader(MESA_SHADER_COMPUTE, NULL, "vk-meta-g4p-image-to-buffer-%uw", words);
   nir_builder *b = &build;

   b->shader->info.workgroup_size[0] = G4P_I2B_WG;
   b->shader->info.workgroup_size[1] = 1;
   b->shader->info.workgroup_size[2] = 1;

   const struct glsl_type *tex_type = glsl_sampler_type(GLSL_SAMPLER_DIM_2D, false, false, GLSL_TYPE_UINT);
   nir_variable *tex = nir_variable_create(b->shader, nir_var_uniform, tex_type, "src");
   tex->data.descriptor_set = 0;
   tex->data.binding = 0;

#define I2B_PC(field) \
   nir_load_push_constant(b, 1, 32, nir_imm_int(b, offsetof(struct g4p_i2b_push, field)), .range = sizeof(struct g4p_i2b_push))
   /* a 1D grid, as the A8's own compute copies (pvr_arch_cmd_buffer.c apple_rect_prog: workgroup ID = row) */
   nir_def *wg = nir_channel(b, nir_load_workgroup_id(b), 0);
   nir_def *gpr_log2 = I2B_PC(gpr_log2);
   nir_def *y = nir_ushr(b, wg, gpr_log2);
   nir_def *cgroup = nir_iand(b, wg, nir_iadd_imm(b, nir_ishl(b, nir_imm_int(b, 1), gpr_log2), -1));
   nir_def *lane = nir_channel(b, nir_load_local_invocation_id(b), 0);
   nir_def *x = nir_umin(b, nir_iadd(b, nir_imul_imm(b, cgroup, G4P_I2B_WG), lane), I2B_PC(last_x));
   nir_def *coord = nir_vec2(b, nir_iadd(b, x, I2B_PC(x0)), nir_iadd(b, y, I2B_PC(y0)));
   nir_def *texel = nir_txf(b, coord, .lod = nir_imm_int(b, 0), .texture_deref = nir_build_deref_var(b, tex));
   texel = nir_trim_vector(b, texel, words);

   nir_def *off = nir_iadd(b, nir_imul(b, y, I2B_PC(row_stride)), nir_imul_imm(b, x, 4 * words));
   nir_def *lo = nir_iadd(b, I2B_PC(addr_lo), off);
   nir_def *hi = nir_iadd(b, I2B_PC(addr_hi), nir_b2i32(b, nir_ult(b, lo, off)));
   nir_store_global_2x32(b, texel, nir_vec2(b, lo, hi), .write_mask = nir_component_mask(words), .align_mul = 4);
#undef I2B_PC
   return b->shader;
}

static VkResult g4p_i2b_pipeline(struct pvr_device *device, uint32_t words, VkPipelineLayout *layout_out,
                                 VkPipeline *pipeline_out)
{
   struct vk_meta_device *meta = &device->g4p_meta;
   const struct g4p_i2b_key key = { .key_type = VK_META_OBJECT_KEY_DRIVER_OFFSET + 1, .words = words };
   const VkDescriptorSetLayoutBinding binding = {
      .binding = 0,
      .descriptorType = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,
      .descriptorCount = 1,
      .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT,
   };
   const VkDescriptorSetLayoutCreateInfo set_layout = {
      .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
      .flags = VK_DESCRIPTOR_SET_LAYOUT_CREATE_PUSH_DESCRIPTOR_BIT_KHR,
      .bindingCount = 1,
      .pBindings = &binding,
   };
   const VkPushConstantRange push_range = {
      .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT,
      .size = sizeof(struct g4p_i2b_push),
   };
   const enum vk_meta_object_key_type layout_key = VK_META_OBJECT_KEY_DRIVER_OFFSET + 1;

   VkResult result = vk_meta_get_pipeline_layout(&device->vk, meta, &set_layout, &push_range, &layout_key,
                                                 sizeof(layout_key), layout_out);
   if (result != VK_SUCCESS)
      return result;

   *pipeline_out = vk_meta_lookup_pipeline(meta, &key, sizeof(key));
   if (*pipeline_out != VK_NULL_HANDLE)
      return VK_SUCCESS;

   const VkPipelineShaderStageNirCreateInfoMESA nir_info = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_NIR_CREATE_INFO_MESA,
      .nir = g4p_i2b_shader(words),
   };
   const VkComputePipelineCreateInfo info = {
      .sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
      .stage = {
         .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
         .pNext = &nir_info,
         .stage = VK_SHADER_STAGE_COMPUTE_BIT,
         .pName = "main",
      },
      .layout = *layout_out,
   };
   result = vk_meta_create_compute_pipeline(&device->vk, meta, &info, &key, sizeof(key), pipeline_out);
   ralloc_free(nir_info.nir);
   return result;
}

/* one layer of an image -> buffer region */
static void g4p_i2b_record(struct pvr_cmd_buffer *cmd_buffer, struct pvr_image *img, struct pvr_buffer *buf,
                           const VkBufferImageCopy2 *r, uint32_t layer, uint64_t buffer_offset, VkFormat view_format)
{
   struct pvr_device *device = cmd_buffer->device;
   const struct vk_device_dispatch_table *disp = &device->vk.dispatch_table;
   VkCommandBuffer cmd = pvr_cmd_buffer_to_handle(cmd_buffer);
   const uint32_t bpp = vk_format_get_blocksize(img->vk.format);
   VkPipelineLayout layout;
   VkPipeline pipeline;
   VkImageView view;

   VkResult result = g4p_i2b_pipeline(device, bpp / 4, &layout, &pipeline);
   if (result != VK_SUCCESS) {
      vk_command_buffer_set_error(&cmd_buffer->vk, result);
      return;
   }
   const VkImageViewUsageCreateInfo usage = {
      .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_USAGE_CREATE_INFO,
      .usage = VK_IMAGE_USAGE_SAMPLED_BIT,
   };
   const VkImageViewCreateInfo view_info = {
      .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
      .pNext = &usage,
      .flags = VK_IMAGE_VIEW_CREATE_DRIVER_INTERNAL_BIT_MESA,
      .image = pvr_image_to_handle(img),
      .viewType = VK_IMAGE_VIEW_TYPE_2D,
      .format = view_format,
      .subresourceRange = {
         .aspectMask = VK_IMAGE_ASPECT_COLOR_BIT,
         .baseMipLevel = r->imageSubresource.mipLevel,
         .levelCount = 1,
         .baseArrayLayer = layer,
         .layerCount = 1,
      },
   };
   result = vk_meta_create_image_view(&cmd_buffer->vk, &device->g4p_meta, &view_info, &view);
   if (result != VK_SUCCESS) {
      vk_command_buffer_set_error(&cmd_buffer->vk, result);
      return;
   }

   const uint32_t row = r->bufferRowLength ? r->bufferRowLength : r->imageExtent.width;
   const uint64_t addr = buf->dev_addr.addr + buffer_offset;
   const struct g4p_i2b_push push = {
      .addr_lo = (uint32_t)addr,
      .addr_hi = (uint32_t)(addr >> 32),
      .row_stride = row * bpp,
      .x0 = (uint32_t)r->imageOffset.x,
      .y0 = (uint32_t)r->imageOffset.y,
      .last_x = r->imageExtent.width - 1,
      .gpr_log2 = util_logbase2_ceil(DIV_ROUND_UP(r->imageExtent.width, G4P_I2B_WG)),
   };
   const VkDescriptorImageInfo image_info = { .imageView = view, .imageLayout = VK_IMAGE_LAYOUT_GENERAL };
   const VkWriteDescriptorSet write = {
      .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
      .dstBinding = 0,
      .descriptorCount = 1,
      .descriptorType = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,
      .pImageInfo = &image_info,
   };

   disp->CmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline);
   disp->CmdPushDescriptorSetKHR(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, layout, 0, 1, &write);
   disp->CmdPushConstants(cmd, layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(push), &push);
   disp->CmdDispatch(cmd, r->imageExtent.height << push.gpr_log2, 1, 1);
}

bool pvr_g4p_meta_copy_image_to_buffer(struct pvr_cmd_buffer *cmd_buffer, const VkCopyImageToBufferInfo2 *info,
                                       const VkBufferImageCopy2 *r)
{
   VK_FROM_HANDLE(pvr_buffer, buf, info->dstBuffer);
   VK_FROM_HANDLE(pvr_image, img, info->srcImage);
   struct pvr_device *device = cmd_buffer->device;
   struct vk_meta_copy_image_properties ip;
   const char *why;

   if (!pvr_g4p_gpuxfer() || g4p_meta_skip("i2b"))
      return false;
   /*
    * apple-g4p (2026-12-03): G4P_GPUXFER_NOI2B=1: readback on the CPU. The first version's 2D grid of 32-wide
    * workgroups faulted on the phone (each job ran to its winsys deadline: glReadPixels 1024^2 2.7 MB/s); the 1D grid
    * below passes (vk-xfer-all as the CPU path, glReadPixels 1024^2 165 MB/s against 137 on the CPU)
    */
   if (g4p_opt(GPUXFER_NOI2B)) {
      g4p_meta_log("image -> buffer CPU: G4P_GPUXFER_NOI2B=1");
      return false;
   }
   if ((why = g4p_meta_cmd_refusal(cmd_buffer)) || (why = g4p_meta_image_refusal(img)) ||
       (why = g4p_meta_buffer_image_refusal(img, r)) || (why = g4p_meta_copy_props(device, img, false, &ip)))
      goto cpu;
   if (((uint64_t)r->imageExtent.height << util_logbase2_ceil(DIV_ROUND_UP(r->imageExtent.width, G4P_I2B_WG))) > 65535) {
      why = "more than 65535 workgroups";
      goto cpu;
   }

   const uint32_t layers = vk_image_subresource_layer_count(&img->vk, &r->imageSubresource);
   const struct g4p_variant v = { .op = 4, .a = (uint32_t)ip.color.view_format, .b = (uint32_t)0, .c = (uint32_t)0 };
   if (!G4P_META_PROBE(cmd_buffer, &v, ({
                   const uint32_t row = r->bufferRowLength ? r->bufferRowLength : r->imageExtent.width;
                   const uint32_t rows = r->bufferImageHeight ? r->bufferImageHeight : r->imageExtent.height;
                   const uint64_t layer_bytes = (uint64_t)row * rows * vk_format_get_blocksize(img->vk.format);
                   for (uint32_t l = 0; l < layers; l++)
                      g4p_i2b_record(cmd_buffer, img, buf, r, r->imageSubresource.baseArrayLayer + l,
                                     r->bufferOffset + l * layer_bytes, ip.color.view_format);
                }))) {
      why = "meta shader variant refused by the A8 encoder (probed)";
      goto cpu;
   }
   g4p_meta_log("image -> buffer GPU: format %d (view %d), %ux%u, level %u, %u layer(s)", img->vk.format,
                ip.color.view_format, r->imageExtent.width, r->imageExtent.height, r->imageSubresource.mipLevel,
                layers);
   G4P_META_RUN(cmd_buffer, ({
                   const uint32_t row = r->bufferRowLength ? r->bufferRowLength : r->imageExtent.width;
                   const uint32_t rows = r->bufferImageHeight ? r->bufferImageHeight : r->imageExtent.height;
                   const uint64_t layer_bytes = (uint64_t)row * rows * vk_format_get_blocksize(img->vk.format);
                   for (uint32_t l = 0; l < layers; l++)
                      g4p_i2b_record(cmd_buffer, img, buf, r, r->imageSubresource.baseArrayLayer + l,
                                     r->bufferOffset + l * layer_bytes, ip.color.view_format);
                }));
   return true;

cpu:
   g4p_meta_log("image -> buffer CPU: %s (format %d, tiling %d)", why, img->vk.format, img->vk.tiling);
   return false;
}

bool pvr_g4p_meta_clear_color(struct pvr_cmd_buffer *cmd_buffer, struct pvr_image *image, VkImageLayout layout,
                              const VkClearColorValue *color, const VkImageSubresourceRange *range)
{
   struct pvr_device *device = cmd_buffer->device;
   const char *why;

   if (!pvr_g4p_gpuxfer() || g4p_meta_skip("clear"))
      return false;
   if ((why = g4p_meta_cmd_refusal(cmd_buffer)) || (why = g4p_meta_image_refusal(image)))
      goto cpu;
   if (range->aspectMask != VK_IMAGE_ASPECT_COLOR_BIT) {
      why = "not the colour aspect";
      goto cpu;
   }
   if (!(g4p_meta_features(device, image, image->vk.format) & VK_FORMAT_FEATURE_2_COLOR_ATTACHMENT_BIT)) {
      why = "format not renderable on the A8";
      goto cpu;
   }
   const uint32_t levels = vk_image_subresource_level_count(&image->vk, range);
   const uint32_t layers = vk_image_subresource_layer_count(&image->vk, range);
   for (uint32_t m = 0; m < levels; m++) {
      const uint32_t level = range->baseMipLevel + m;
      for (uint32_t l = 0; l < layers; l++) {
         if ((why = g4p_meta_dst_rect_refusal(image, level, range->baseArrayLayer + l, 0, 0,
                                              (int32_t)u_minify(image->vk.extent.width, level),
                                              (int32_t)u_minify(image->vk.extent.height, level))))
            goto cpu;
      }
   }

   const struct g4p_variant v = { .op = 5, .a = (uint32_t)image->vk.format, .b = (uint32_t)0, .c = (uint32_t)0 };
   if (!G4P_META_PROBE(cmd_buffer, &v, ({
                   for (uint32_t m = 0; m < levels; m++) {
                      for (uint32_t l = 0; l < layers; l++) {
                         const VkImageSubresourceRange one = {
                            .aspectMask = VK_IMAGE_ASPECT_COLOR_BIT,
                            .baseMipLevel = range->baseMipLevel + m,
                            .levelCount = 1,
                            .baseArrayLayer = range->baseArrayLayer + l,
                            .layerCount = 1,
                         };
                         vk_meta_clear_color_image(&cmd_buffer->vk, &device->g4p_meta, &image->vk, layout,
                                                   image->vk.format, color, 1, &one);
                      }
                   }
                }))) {
      why = "meta shader variant refused by the A8 encoder (probed)";
      goto cpu;
   }
   g4p_meta_log("clear GPU: format %d, %u level(s) from %u, %u layer(s)", image->vk.format, levels,
                range->baseMipLevel, layers);
   G4P_META_RUN(cmd_buffer, ({
                   for (uint32_t m = 0; m < levels; m++) {
                      for (uint32_t l = 0; l < layers; l++) {
                         const VkImageSubresourceRange one = {
                            .aspectMask = VK_IMAGE_ASPECT_COLOR_BIT,
                            .baseMipLevel = range->baseMipLevel + m,
                            .levelCount = 1,
                            .baseArrayLayer = range->baseArrayLayer + l,
                            .layerCount = 1,
                         };
                         vk_meta_clear_color_image(&cmd_buffer->vk, &device->g4p_meta, &image->vk, layout,
                                                   image->vk.format, color, 1, &one);
                      }
                   }
                }));
   return true;

cpu:
   g4p_meta_log("clear CPU: %s (format %d, tiling %d)", why, image->vk.format, image->vk.tiling);
   return false;
}
