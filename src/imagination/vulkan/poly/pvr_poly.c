/*
 * Copyright © 2026 Jeroen Trappers
 * SPDX-License-Identifier: MIT
 */

/*
 * apple-g4p (2026-12-02): geometry shaders and tessellation as compute (src/poly, as panvk and honeykrisp do), the
 * NIR side (M0 / M1 of re/GPU-GS-TESS-PLAN.md):
 *  - the driver kernels: pvr_poly.cl's functions (vtn_bindgen2 builder helpers, pvr_poly_cl.h) each wrapped in a
 *    compute shader whose arguments are push constants from 0, 64-bit ones 8-byte aligned;
 *  - the variants of a pipeline's VS / TCS / TES / GS: poly's lowering, the system values from a per-draw push
 *    constant block (pvr_poly.h) and a minimal shader-side vertex fetch for the VS as compute.
 * pvr_arch_pipeline.c compiles and A8-encodes them (G4P_POLYCHECK=1, G4P_POLYPIPE=1); nothing dispatches them yet.
 */

#include "poly/pvr_poly.h"

#include "nir/nir_builder.h"
#include "pco/pco.h"
#include "poly/cl/libpoly.h"
#include "poly/geometry.h"
#include "poly/nir/poly_nir.h"
#include "pvr_poly_cl.h"
#include "util/macros.h"
#include "vk_graphics_state.h"

/*
 * Driver kernels
 */

struct pvr_poly_kernel {
   const char *name;
   unsigned num_args;
   uint8_t arg_bits[12];
   void (*build)(nir_builder *b, nir_def **a);
};

static void build_gs_setup_indirect(nir_builder *b, nir_def **a)
{
   pvr_poly_gs_setup_indirect(b, a[0], a[1], a[2], a[3], a[4], a[5], a[6], a[7], a[8], a[9], a[10], a[11]);
}

static void build_unroll_restart(nir_builder *b, nir_def **a)
{
   pvr_poly_unroll_restart(b, a[0], a[1], a[2], a[3], a[4], a[5], a[6], a[7], a[8]);
}

static void build_increment_ia(nir_builder *b, nir_def **a)
{
   pvr_poly_increment_ia(b, a[0], a[1], a[2], a[3], a[4], a[5], a[6], a[7]);
}

static void build_prefix_sum_geom(nir_builder *b, nir_def **a)
{
   pvr_poly_prefix_sum_geom(b, a[0]);
}

static void build_prefix_sum_tess(nir_builder *b, nir_def **a)
{
   pvr_poly_prefix_sum_tess(b, a[0], a[1], a[2], a[3]);
}

static void build_tess_setup_indirect(nir_builder *b, nir_def **a)
{
   pvr_poly_tess_setup_indirect(b, a[0], a[1], a[2], a[3], a[4], a[5], a[6], a[7], a[8]);
}

static void build_tess_isoline(nir_builder *b, nir_def **a)
{
   pvr_poly_tess_isoline(b, a[0], a[1]);
}

#ifdef PVR_POLY_TESS_TRI_QUAD
static void build_tess_tri(nir_builder *b, nir_def **a)
{
   pvr_poly_tess_tri(b, a[0], a[1]);
}

static void build_tess_quad(nir_builder *b, nir_def **a)
{
   pvr_poly_tess_quad(b, a[0], a[1]);
}
#else
/* not built (pvr_poly.cl): G4P_POLYCHECK logs them as such */
#define build_tess_tri NULL
#define build_tess_quad NULL
#endif

/* argument bit sizes in pvr_poly.cl's order */
static const struct pvr_poly_kernel pvr_poly_kernels[] = {
   { "gs_setup_indirect", 12, { 64, 64, 64, 64, 32, 32, 64, 64, 32, 32, 32, 32 }, build_gs_setup_indirect },
   { "unroll_restart", 9, { 64, 64, 64, 64, 32, 32, 32, 32, 32 }, build_unroll_restart },
   { "increment_ia", 8, { 64, 64, 64, 64, 64, 64, 32, 32 }, build_increment_ia },
   { "prefix_sum_geom", 1, { 64 }, build_prefix_sum_geom },
   { "prefix_sum_tess", 4, { 64, 64, 64, 32 }, build_prefix_sum_tess },
   { "tess_setup_indirect", 9, { 64, 64, 64, 64, 64, 32, 32, 64, 64 }, build_tess_setup_indirect },
   { "tess_isoline", 2, { 64, 32 }, build_tess_isoline },
   { "tess_tri", 2, { 64, 32 }, build_tess_tri },
   { "tess_quad", 2, { 64, 32 }, build_tess_quad },
};

unsigned pvr_poly_kernel_count(void)
{
   return ARRAY_SIZE(pvr_poly_kernels);
}

static nir_def *pvr_poly_load_pc(nir_builder *b, unsigned bit_size, unsigned offset)
{
   nir_def *v = nir_load_push_constant(b, bit_size / 32, 32, nir_imm_int(b, offset), .base = 0,
                                       .range = offset + bit_size / 8);
   return bit_size == 64 ? nir_pack_64_2x32(b, v) : v;
}

static bool pvr_poly_lower_sysvals(nir_builder *b, nir_intrinsic_instr *intr, void *data);

/* a compute shader of one invocation per workgroup around kernel @index (an application-like shader for pco) */
nir_shader *pvr_poly_build_kernel(unsigned index, const char **name)
{
   const struct pvr_poly_kernel *k = &pvr_poly_kernels[index];

   *name = k->name;
   if (!k->build)
      return NULL;
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE, pco_nir_options(), "pvr_poly_%s", k->name);
   nir_def *args[12];
   unsigned offset = 0;

   b.shader->info.internal = false;
   b.shader->info.workgroup_size[0] = 1;
   b.shader->info.workgroup_size[1] = 1;
   b.shader->info.workgroup_size[2] = 1;

   for (unsigned i = 0; i < k->num_args; i++) {
      offset = ALIGN_POT(offset, k->arg_bits[i] / 8);
      args[i] = pvr_poly_load_pc(&b, k->arg_bits[i], offset);
      offset += k->arg_bits[i] / 8;
   }

   k->build(&b, args);
   bool compute = true;
   NIR_PASS(_, b.shader, nir_shader_intrinsics_pass, pvr_poly_lower_sysvals, nir_metadata_control_flow, &compute);
   pvr_poly_lower_memory(b.shader);
   return b.shader;
}

/*
 * Pipeline variants
 */

/* as pco_nir.c */
static unsigned pvr_poly_type_size(const struct glsl_type *type, UNUSED bool bindless)
{
   return glsl_count_attribute_slots(type, false);
}

/* I/O variables to intrinsics, as poly's passes take them (io semantics); the variables go */
static void pvr_poly_lower_io(nir_shader *nir)
{
   nir_function_impl *impl = nir_shader_get_entrypoint(nir);

   NIR_PASS(_, nir, nir_lower_global_vars_to_local);
   NIR_PASS(_, nir, nir_lower_vars_to_ssa);
   /* system value variables to intrinsics now: poly's passes rewrite the intrinsics (vertex / instance IDs) */
   NIR_PASS(_, nir, nir_lower_system_values);
   nir_shader_gather_info(nir, impl);

   if (nir->info.stage != MESA_SHADER_TESS_CTRL)
      NIR_PASS(_, nir, nir_lower_io_vars_to_temporaries, impl, nir_var_shader_out);

   NIR_PASS(_, nir, nir_lower_global_vars_to_local);
   NIR_PASS(_, nir, nir_split_var_copies);
   NIR_PASS(_, nir, nir_lower_var_copies);
   NIR_PASS(_, nir, nir_lower_vars_to_ssa);
   NIR_PASS(_, nir, nir_opt_copy_prop);
   NIR_PASS(_, nir, nir_opt_dce);

   if (nir->info.stage == MESA_SHADER_VERTEX || nir->info.stage == MESA_SHADER_GEOMETRY)
      NIR_PASS(_, nir, nir_lower_indirect_derefs_to_if_else_trees, nir_var_shader_in | nir_var_shader_out,
               UINT32_MAX);

   if (nir->info.stage == MESA_SHADER_VERTEX) {
      nir_foreach_shader_in_variable (var, nir)
         var->data.driver_location = var->data.location - VERT_ATTRIB_GENERIC0;
   } else {
      nir_assign_io_var_locations(nir, nir_var_shader_in);
   }
   nir_assign_io_var_locations(nir, nir_var_shader_out);

   NIR_PASS(_, nir, nir_lower_io, nir_var_shader_in | nir_var_shader_out, pvr_poly_type_size,
            nir_lower_io_lower_64bit_to_32);
   NIR_PASS(_, nir, nir_opt_constant_folding);
   NIR_PASS(_, nir, nir_opt_dce);

   nir_foreach_variable_with_modes_safe (var, nir, nir_var_shader_in | nir_var_shader_out)
      exec_node_remove(&var->node);

   nir_shader_gather_info(nir, impl);
}

struct pvr_poly_vbo_state {
   const struct vk_vertex_input_state *vi;
   uint8_t slot[PVR_MAX_VERTEX_INPUT_BINDINGS]; /* binding -> PVR_POLY_PC_VBO slot + 1 */
   unsigned slots;
};

/*
 * A minimal shader-side vertex fetch for the VS as compute: each attribute's 32-bit components from its binding's
 * address (push constants) + vertex (or instance) index x stride + offset, as stored; no format conversion yet (M2:
 * as agx_nir_lower_vbo / pan_nir_lower_vs_inputs). The indices are the API's (poly_nir_lower_sw_vs then applies the
 * index buffer).
 */
static bool pvr_poly_lower_vs_input(nir_builder *b, nir_intrinsic_instr *intr, void *data)
{
   struct pvr_poly_vbo_state *s = data;

   if (intr->intrinsic != nir_intrinsic_load_input)
      return false;

   const unsigned loc = nir_intrinsic_io_semantics(intr).location - VERT_ATTRIB_GENERIC0;
   unsigned binding = loc, offset = 0, stride = 16;
   bool per_instance = false;

   if (s->vi && (s->vi->attributes_valid & BITFIELD_BIT(loc))) {
      binding = s->vi->attributes[loc].binding;
      offset = s->vi->attributes[loc].offset;
      stride = s->vi->bindings[binding].stride;
      per_instance = s->vi->bindings[binding].input_rate == VK_VERTEX_INPUT_RATE_INSTANCE;
   }
   binding = MIN2(binding, PVR_MAX_VERTEX_INPUT_BINDINGS - 1);
   if (!s->slot[binding])
      s->slot[binding] = ++s->slots;

   b->cursor = nir_before_instr(&intr->instr);
   nir_def *base = pvr_poly_load_pc(b, 64, PVR_POLY_PC_VBO + 8 * (s->slot[binding] - 1));
   /* apple-g4p (2026-12-02, M3): instance-rate attributes by the instance index (+ firstInstance) */
   nir_def *idx = per_instance ? nir_iadd(b, nir_load_instance_id(b), nir_load_base_instance(b)) : nir_load_vertex_id(b);
   nir_def *byte = nir_iadd_imm(b, nir_imul_imm(b, idx, stride),
                                offset + 4 * nir_intrinsic_component(intr));
   nir_def *addr = nir_iadd(b, base, nir_u2u64(b, byte));
   nir_def *v = nir_load_global(b, intr->def.num_components, 32, addr, .align_mul = 4);
   nir_def_replace(&intr->def, nir_u2uN(b, v, intr->def.bit_size));
   return true;
}

/* gl_VertexIndex - first vertex (pco's options lower the vertex ID to it) as poly_nir_lower_sw_vs sees it */
static bool pvr_poly_lower_vertex_id_zero_base(nir_builder *b, nir_intrinsic_instr *intr, UNUSED void *data)
{
   if (intr->intrinsic != nir_intrinsic_load_vertex_id_zero_base)
      return false;
   b->cursor = nir_before_instr(&intr->instr);
   nir_def_replace(&intr->def, nir_isub(b, nir_load_vertex_id(b), nir_load_first_vertex(b)));
   return true;
}

/* the IDs poly_nir_lower_vs_before_gs indexes the outputs with: the invocation (vertex, instance), as panvk */
static bool pvr_poly_lower_compute_vs_ids(nir_builder *b, nir_intrinsic_instr *intr, UNUSED void *data)
{
   unsigned c;

   if (intr->intrinsic == nir_intrinsic_load_vertex_id_zero_base)
      c = 0;
   else if (intr->intrinsic == nir_intrinsic_load_instance_id)
      c = 1;
   else
      return false;
   b->cursor = nir_before_instr(&intr->instr);
   nir_def_replace(&intr->def, nir_channel(b, nir_load_global_invocation_id(b, 32), c));
   return true;
}

/* poly's system values from the per-draw push constant block (pvr_poly.h) */
static bool pvr_poly_lower_sysvals(nir_builder *b, nir_intrinsic_instr *intr, void *data)
{
   const bool compute = *(const bool *)data;
   nir_def *r;

   b->cursor = nir_before_instr(&intr->instr);
   switch (intr->intrinsic) {
   case nir_intrinsic_load_vertex_param_buffer_poly:
      r = pvr_poly_load_pc(b, 64, PVR_POLY_PC_VERTEX_PARAMS);
      break;
   case nir_intrinsic_load_geometry_param_buffer_poly:
      r = pvr_poly_load_pc(b, 64, PVR_POLY_PC_GEOMETRY_PARAMS);
      break;
   case nir_intrinsic_load_tess_param_buffer_poly:
      r = pvr_poly_load_pc(b, 64, PVR_POLY_PC_TESS_PARAMS);
      break;
   case nir_intrinsic_load_ro_sink_address_poly:
      r = pvr_poly_load_pc(b, 64, PVR_POLY_PC_RO_SINK);
      break;
   case nir_intrinsic_load_stat_query_address_poly:
      r = pvr_poly_load_pc(b, 64, PVR_POLY_PC_STAT_QUERY);
      break;
   case nir_intrinsic_load_input_topology_poly:
      r = pvr_poly_load_pc(b, 32, PVR_POLY_PC_TOPOLOGY);
      break;
   case nir_intrinsic_load_rasterization_stream:
      r = pvr_poly_load_pc(b, 32, PVR_POLY_PC_RAST_STREAM);
      break;
   case nir_intrinsic_load_provoking_last:
      r = nir_ine_imm(b, pvr_poly_load_pc(b, 32, PVR_POLY_PC_PROVOKING_LAST), 0);
      if (intr->def.bit_size != 1)
         r = nir_b2iN(b, r, intr->def.bit_size);
      break;
   case nir_intrinsic_ro_to_rw_poly:
      r = intr->src[0].ssa;
      break;
   case nir_intrinsic_load_num_subgroups:
      /*
       * subgroups of one invocation (pco_nir.c apple_lower_subgroups1): the workgroup's invocations. pco's own
       * lowering reads the workgroup size after it lowered that (pvr_alloc_cs_sysvals asserted: unroll_restart)
       */
      if (!compute)
         return false;
      r = nir_imm_intN_t(b, b->shader->info.workgroup_size[0] * b->shader->info.workgroup_size[1] *
                               b->shader->info.workgroup_size[2], intr->def.bit_size);
      break;
   case nir_intrinsic_load_first_vertex:
   case nir_intrinsic_load_base_vertex:
      if (!compute)
         return false;
      r = pvr_poly_load_pc(b, 32, PVR_POLY_PC_FIRST_VERTEX);
      break;
   case nir_intrinsic_load_base_instance:
      if (!compute)
         return false;
      r = pvr_poly_load_pc(b, 32, PVR_POLY_PC_BASE_INSTANCE);
      break;
   case nir_intrinsic_load_draw_id:
      if (!compute)
         return false;
      r = pvr_poly_load_pc(b, 32, PVR_POLY_PC_DRAW_ID);
      break;
   default:
      return false;
   }

   nir_def_replace(&intr->def, r);
   return true;
}

/*
 * Memory accesses at 64-bit addresses (poly's and pvr_poly.cl's helpers come lowered: vtn_bindgen2, 62bit_generic)
 * to the 2x32 forms pco takes (as its own nir_lower_explicit_io makes them, nir_address_format_2x32bit_global);
 * 64-bit values as pairs of 32-bit components.
 */
static bool pvr_poly_lower_global(nir_builder *b, nir_intrinsic_instr *intr, UNUSED void *data)
{
   b->cursor = nir_before_instr(&intr->instr);

   switch (intr->intrinsic) {
   case nir_intrinsic_load_global:
   case nir_intrinsic_load_global_constant: {
      nir_def *addr = nir_unpack_64_2x32(b, intr->src[0].ssa);
      const unsigned nc = intr->def.num_components, bits = intr->def.bit_size;
      if (bits < 32) {
         /* 8 / 16-bit (index buffers): the dword around it, shifted (pco's global loads are 32-bit) */
         assert(nc == 1);
         nir_def *a64 = intr->src[0].ssa;
         nir_def *sh = nir_imul_imm(b, nir_iand_imm(b, nir_u2u32(b, a64), 3), 8);
         nir_def *w = nir_load_global_2x32(b, 1, 32, nir_unpack_64_2x32(b, nir_iand_imm(b, a64, ~3ull)),
                                           .access = nir_intrinsic_access(intr), .align_mul = 4);
         nir_def_replace(&intr->def, nir_u2uN(b, nir_ushr(b, w, sh), bits));
         return true;
      }
      const bool wide = bits == 64;
      nir_def *v = nir_load_global_2x32(b, wide ? 2 * nc : nc, wide ? 32 : bits, addr,
                                        .access = nir_intrinsic_access(intr),
                                        .align_mul = nir_intrinsic_align_mul(intr),
                                        .align_offset = nir_intrinsic_align_offset(intr));
      if (wide) {
         nir_def *c[NIR_MAX_VEC_COMPONENTS];
         for (unsigned i = 0; i < nc; i++)
            c[i] = nir_pack_64_2x32_split(b, nir_channel(b, v, 2 * i), nir_channel(b, v, 2 * i + 1));
         v = nir_vec(b, c, nc);
      }
      nir_def_replace(&intr->def, v);
      return true;
   }
   case nir_intrinsic_store_global: {
      nir_def *val = intr->src[0].ssa;
      nir_def *addr = nir_unpack_64_2x32(b, intr->src[1].ssa);
      unsigned wm = nir_intrinsic_write_mask(intr);
      if (val->bit_size < 32) {
         /* 8 / 16-bit: read-modify-write of the dword (not atomic: the kernels run one invocation) */
         assert(val->num_components == 1);
         nir_def *a64 = intr->src[1].ssa;
         nir_def *a = nir_unpack_64_2x32(b, nir_iand_imm(b, a64, ~3ull));
         nir_def *sh = nir_imul_imm(b, nir_iand_imm(b, nir_u2u32(b, a64), 3), 8);
         nir_def *mask = nir_ishl(b, nir_imm_int(b, (int)BITFIELD_MASK(val->bit_size)), sh);
         nir_def *w = nir_load_global_2x32(b, 1, 32, a, .align_mul = 4);
         w = nir_ior(b, nir_iand(b, w, nir_inot(b, mask)), nir_ishl(b, nir_u2u32(b, val), sh));
         nir_store_global_2x32(b, w, a, .write_mask = 1, .align_mul = 4);
         nir_instr_remove(&intr->instr);
         return true;
      }
      if (val->bit_size == 64) {
         nir_def *c[NIR_MAX_VEC_COMPONENTS];
         unsigned wm2 = 0;
         for (unsigned i = 0; i < val->num_components; i++) {
            nir_def *h = nir_unpack_64_2x32(b, nir_channel(b, val, i));
            c[2 * i] = nir_channel(b, h, 0);
            c[2 * i + 1] = nir_channel(b, h, 1);
            if (wm & BITFIELD_BIT(i))
               wm2 |= 3u << (2 * i);
         }
         val = nir_vec(b, c, 2 * val->num_components);
         wm = wm2;
      }
      nir_store_global_2x32(b, val, addr, .write_mask = wm, .access = nir_intrinsic_access(intr),
                            .align_mul = nir_intrinsic_align_mul(intr),
                            .align_offset = nir_intrinsic_align_offset(intr));
      nir_instr_remove(&intr->instr);
      return true;
   }
   case nir_intrinsic_global_atomic: {
      nir_def *addr = nir_unpack_64_2x32(b, intr->src[0].ssa);
      nir_def *r = nir_global_atomic_2x32(b, intr->def.bit_size, addr, intr->src[1].ssa,
                                          .atomic_op = nir_intrinsic_atomic_op(intr));
      nir_def_replace(&intr->def, r);
      return true;
   }
   case nir_intrinsic_global_atomic_swap: {
      nir_def *addr = nir_unpack_64_2x32(b, intr->src[0].ssa);
      nir_def *r = nir_global_atomic_swap_2x32(b, intr->def.bit_size, addr, intr->src[1].ssa, intr->src[2].ssa,
                                               .atomic_op = nir_intrinsic_atomic_op(intr));
      nir_def_replace(&intr->def, r);
      return true;
   }
   default:
      return false;
   }
}

void pvr_poly_lower_memory(nir_shader *nir)
{
   NIR_PASS(_, nir, nir_shader_intrinsics_pass, pvr_poly_lower_global, nir_metadata_control_flow, NULL);
}

static void pvr_poly_finish(nir_shader *nir)
{
   bool compute = nir->info.stage == MESA_SHADER_COMPUTE;

   NIR_PASS(_, nir, poly_nir_lower_sysvals);
   NIR_PASS(_, nir, nir_lower_global_vars_to_local);
   NIR_PASS(_, nir, nir_shader_intrinsics_pass, pvr_poly_lower_sysvals, nir_metadata_control_flow, &compute);
   pvr_poly_lower_memory(nir);
   nir->xfb_info = NULL;
   nir->info.internal = false;
   nir_shader_gather_info(nir, nir_shader_get_entrypoint(nir));
}

/* as panvk_nir_make_compute_shader: workgroups of @wg invocations */
static void pvr_poly_make_compute(nir_shader *nir, unsigned wg)
{
   nir->info.stage = MESA_SHADER_COMPUTE;
   nir->info.workgroup_size[0] = wg;
   nir->info.workgroup_size[1] = 1;
   nir->info.workgroup_size[2] = 1;
   memset(&nir->info.cs, 0, sizeof(nir->info.cs));
   nir->xfb_info = NULL;

   nir_foreach_variable_with_modes_safe (var, nir, nir_var_shader_in | nir_var_shader_out)
      exec_node_remove(&var->node);
}

/*
 * apple-g4p (2026-12-02): gl_PrimitiveID between the rasterised vertex stage (the GS rast VS, the TES as VS) and the
 * FS. pvr gives vertex outputs and fragment inputs a slot only in VAR0..VAR31 (pvr_alloc_vs_varyings /
 * pvr_alloc_fs_varyings; nir_lower_sysvals_to_varyings makes the FS's gl_PrimitiveID a VARYING_SLOT_PRIMITIVE_ID
 * input), so both sides move it to the first VAR slot the pre-rasterisation stage leaves free, flat: the slot is
 * computed from the GS's (TES's) outputs_written on both sides.
 */
gl_varying_slot pvr_poly_primitive_id_slot(uint64_t outputs_written)
{
   uint32_t used = (uint32_t)(outputs_written >> VARYING_SLOT_VAR0);

   return used == ~0u ? VARYING_SLOT_MAX : VARYING_SLOT_VAR0 + ffs(~used) - 1;
}

static bool pvr_poly_move_primitive_id_io(nir_builder *b, nir_intrinsic_instr *intr, void *data)
{
   const gl_varying_slot *slot = data;

   if (intr->intrinsic != nir_intrinsic_store_output && intr->intrinsic != nir_intrinsic_load_input &&
       intr->intrinsic != nir_intrinsic_load_interpolated_input)
      return false;
   nir_io_semantics sem = nir_intrinsic_io_semantics(intr);
   if (sem.location != VARYING_SLOT_PRIMITIVE_ID)
      return false;
   sem.location = *slot;
   nir_intrinsic_set_io_semantics(intr, sem);
   return true;
}

/* the rasterised vertex stage's VARYING_SLOT_PRIMITIVE_ID output (io intrinsics and variable) to @slot, flat */
static void pvr_poly_move_primitive_id_output(nir_shader *nir, gl_varying_slot slot)
{
   if (!(nir->info.outputs_written & VARYING_BIT_PRIMITIVE_ID) || slot == VARYING_SLOT_MAX)
      return;
   nir_foreach_shader_out_variable (var, nir) {
      if (var->data.location == VARYING_SLOT_PRIMITIVE_ID) {
         var->data.location = slot;
         var->data.interpolation = INTERP_MODE_FLAT;
      }
   }
   NIR_PASS(_, nir, nir_shader_intrinsics_pass, pvr_poly_move_primitive_id_io, nir_metadata_all, &slot);
   nir_shader_gather_info(nir, nir_shader_get_entrypoint(nir));
}

/*
 * The FS side (variables, before pco_preprocess_nir): gl_PrimitiveID (an input variable or the system value) as a
 * flat input at @slot = pvr_poly_primitive_id_slot(outputs_written of the GS, or of the TES without a GS).
 */
static bool pvr_poly_fs_primitive_id_sysval(nir_builder *b, nir_intrinsic_instr *intr, void *data)
{
   if (intr->intrinsic != nir_intrinsic_load_primitive_id)
      return false;
   b->cursor = nir_before_instr(&intr->instr);
   nir_def_replace(&intr->def, nir_load_var(b, data));
   return true;
}

void pvr_poly_lower_fs_primitive_id(nir_shader *fs, gl_varying_slot slot)
{
   nir_variable *var = nir_find_variable_with_location(fs, nir_var_shader_in, VARYING_SLOT_PRIMITIVE_ID);

   if (slot == VARYING_SLOT_MAX)
      return;
   /*
    * apple-g4p (2026-12-02, M3): SPIR-V's gl_PrimitiveID comes as a system value variable, before any
    * nir_shader_gather_info (dEQP-VK.geometry.builtin_variable.in_block.primitive_id asserted in pco)
    */
   nir_shader_gather_info(fs, nir_shader_get_entrypoint(fs));
   const bool sysval_var = nir_find_variable_with_location(fs, nir_var_system_value, SYSTEM_VALUE_PRIMITIVE_ID);
   if (!var && !sysval_var && !BITSET_TEST(fs->info.system_values_read, SYSTEM_VALUE_PRIMITIVE_ID))
      return;
   if (!var)
      var = nir_create_variable_with_location(fs, nir_var_shader_in, VARYING_SLOT_PRIMITIVE_ID, glsl_uint_type());
   var->data.location = slot;
   var->data.interpolation = INTERP_MODE_FLAT;
   NIR_PASS(_, fs, nir_lower_system_values);
   NIR_PASS(_, fs, nir_shader_intrinsics_pass, pvr_poly_fs_primitive_id_sysval, nir_metadata_control_flow, var);
   nir_shader_gather_info(fs, nir_shader_get_entrypoint(fs));
}

/*
 * apple-g4p (2026-12-02, M3): the rast VS's outputs (store_output intrinsics, poly's form) back to stores of output
 * variables, the form the graphics pipeline takes a vertex shader in (pco_link_nir links varyings by variable,
 * pvr_alloc_vs_varyings allocates them by variable): the GS's own output variables where a plain scalar / vector one
 * covers the store, else a vec4 of the store's type at the slot (counted in @unmatched); gl_PrimitiveID (moved to
 * a VAR slot) a flat uint.
 */
struct pvr_poly_rast_vars {
   nir_variable *gs_vars[64];
   nir_variable *clones[64];
   unsigned n;
   nir_variable *made[VARYING_SLOT_MAX];
   gl_varying_slot prim_id_slot;
   unsigned unmatched;
};

/* the rast VS's output variable for a store at @loc, component @comp */
static nir_variable *pvr_poly_rast_var(nir_shader *nir, struct pvr_poly_rast_vars *rv, gl_varying_slot loc,
                                       unsigned comp, nir_alu_type type)
{
   for (unsigned i = 0; i < rv->n && loc != rv->prim_id_slot; i++) {
      const nir_variable *v = rv->gs_vars[i];
      if (v->data.location != (int)loc || !glsl_type_is_vector_or_scalar(v->type) || v->data.compact)
         continue;
      if (comp < v->data.location_frac || comp >= v->data.location_frac + glsl_get_components(v->type))
         continue;
      if (!rv->clones[i]) {
         rv->clones[i] = nir_variable_clone(v, nir);
         nir_shader_add_variable(nir, rv->clones[i]);
      }
      return rv->clones[i];
   }
   if (!rv->made[loc]) {
      const bool prim_id = loc == rv->prim_id_slot;
      /* scalar system outputs keep their scalar type (nir_lower_point_size wants a one-component gl_PointSize) */
      const bool sys_int = loc == VARYING_SLOT_LAYER || loc == VARYING_SLOT_VIEWPORT || loc == VARYING_SLOT_VIEW_INDEX;
      const bool scalar = prim_id || sys_int || loc == VARYING_SLOT_PSIZ;
      const nir_alu_type bt = nir_alu_type_get_base_type(type);
      const enum glsl_base_type gt = loc == VARYING_SLOT_PSIZ          ? GLSL_TYPE_FLOAT
                                     : sys_int                         ? GLSL_TYPE_INT
                                     : prim_id || bt == nir_type_uint ? GLSL_TYPE_UINT
                                     : bt == nir_type_int             ? GLSL_TYPE_INT
                                                                      : GLSL_TYPE_FLOAT;
      nir_variable *v = nir_variable_create(nir, nir_var_shader_out, glsl_vector_type(gt, scalar ? 1 : 4),
                                            prim_id ? "poly_primitive_id" : "poly_out");
      v->data.location = loc;
      if (gt != GLSL_TYPE_FLOAT)
         v->data.interpolation = INTERP_MODE_FLAT;
      rv->made[loc] = v;
      if (!prim_id && !scalar && loc != VARYING_SLOT_POS)
         rv->unmatched++;
   }
   return rv->made[loc];
}

static bool pvr_poly_rast_store_to_var(nir_builder *b, nir_intrinsic_instr *intr, void *data)
{
   struct pvr_poly_rast_vars *rv = data;

   if (intr->intrinsic != nir_intrinsic_store_output)
      return false;
   const nir_io_semantics sem = nir_intrinsic_io_semantics(intr);
   const unsigned comp = nir_intrinsic_component(intr);
   const gl_varying_slot loc = sem.location + nir_src_as_uint(intr->src[1]);
   nir_variable *var = pvr_poly_rast_var(b->shader, rv, loc, comp, nir_intrinsic_src_type(intr));
   const unsigned vcomps = glsl_get_components(var->type);
   const unsigned shift = comp - var->data.location_frac;
   const unsigned wm = (nir_intrinsic_write_mask(intr) << shift) & BITFIELD_MASK(vcomps);
   nir_def *val = intr->src[0].ssa;
   nir_def *c[NIR_MAX_VEC_COMPONENTS];

   b->cursor = nir_before_instr(&intr->instr);
   nir_def *undef = nir_undef(b, 1, val->bit_size);
   for (unsigned i = 0; i < vcomps; i++)
      c[i] = i >= shift && i - shift < val->num_components ? nir_channel(b, val, i - shift) : undef;
   if (wm) {
      nir_def *v = vcomps == 1 ? c[0] : nir_vec(b, c, vcomps);
      if (glsl_get_base_type(var->type) == GLSL_TYPE_BOOL)
         v = nir_ine_imm(b, v, 0);
      nir_store_deref(b, nir_build_deref_var(b, var), v, wm);
   }
   nir_instr_remove(&intr->instr);
   return true;
}

static bool pvr_poly_impl_empty(nir_shader *nir)
{
   nir_foreach_block (block, nir_shader_get_entrypoint(nir)) {
      if (!exec_list_is_empty(&block->instr_list))
         return false;
   }
   return true;
}

unsigned pvr_poly_build_variants(nir_shader *stages[MESA_SHADER_STAGES],
                                 const struct vk_graphics_pipeline_state *state,
                                 struct pvr_poly_variant out[PVR_POLY_MAX_VARIANTS],
                                 struct pvr_poly_build_info *info)
{
   nir_shader *vs = stages[MESA_SHADER_VERTEX];
   nir_shader *tcs = stages[MESA_SHADER_TESS_CTRL];
   nir_shader *tes = stages[MESA_SHADER_TESS_EVAL];
   nir_shader *gs = stages[MESA_SHADER_GEOMETRY];
   unsigned n = 0;

   /* the VS as compute (before a TCS or a GS): vertex fetch, input assembly, outputs to memory */
   if (vs && (tcs || gs)) {
      struct pvr_poly_vbo_state vbo = { .vi = state ? state->vi : NULL };

      pvr_poly_lower_io(vs);
      NIR_PASS(_, vs, nir_shader_intrinsics_pass, pvr_poly_lower_vs_input, nir_metadata_control_flow, &vbo);
      NIR_PASS(_, vs, nir_shader_intrinsics_pass, pvr_poly_lower_vertex_id_zero_base, nir_metadata_control_flow,
               NULL);
      NIR_PASS(_, vs, nir_opt_cse);
      NIR_PASS(_, vs, poly_nir_lower_sw_vs);
      nir_shader_gather_info(vs, nir_shader_get_entrypoint(vs));
      if (info) {
         /* the mask poly_nir_lower_vs_before_gs lays the output buffer out by (poly_vertex_params.outputs) */
         info->vs_outputs = vs->info.outputs_written;
         memcpy(info->vbo_slot, vbo.slot, sizeof(info->vbo_slot));
         info->vbo_slots = vbo.slots;
      }
      NIR_PASS(_, vs, poly_nir_lower_vs_before_gs);
      NIR_PASS(_, vs, nir_shader_intrinsics_pass, pvr_poly_lower_compute_vs_ids, nir_metadata_control_flow, NULL);
      pvr_poly_make_compute(vs, 1);
      pvr_poly_finish(vs);
      out[n++] = (struct pvr_poly_variant){ "vs-compute", vs };
   }

   if (tcs) {
      const unsigned wg = MAX2(tcs->info.tess.tcs_vertices_out, 1);

      pvr_poly_lower_io(tcs);
      NIR_PASS(_, tcs, poly_nir_lower_tcs, true);
      pvr_poly_make_compute(tcs, wg);
      pvr_poly_finish(tcs);
      out[n++] = (struct pvr_poly_variant){ "tcs", tcs };
   }

   if (tes) {
      pvr_poly_lower_io(tes);
      if (gs) {
         NIR_PASS(_, tes, poly_nir_lower_tes, false);
         NIR_PASS(_, tes, poly_nir_lower_vs_before_gs);
         pvr_poly_make_compute(tes, 1);
         pvr_poly_finish(tes);
         out[n++] = (struct pvr_poly_variant){ "tes-compute", tes };
      } else {
         NIR_PASS(_, tes, poly_nir_lower_tes, true);
         pvr_poly_move_primitive_id_output(tes, pvr_poly_primitive_id_slot(tes->info.outputs_written));
         pvr_poly_finish(tes);
         out[n++] = (struct pvr_poly_variant){ "tes-vs", tes };
      }
   }

   if (gs) {
      nir_shader *count = NULL, *rast = NULL, *pre = NULL;
      struct poly_gs_info gs_info = { 0 };
      /* copies of the GS's output variables (pvr_poly_lower_io turns the originals into temporaries) */
      struct pvr_poly_rast_vars *rv = info ? rzalloc(gs, struct pvr_poly_rast_vars) : NULL;

      if (rv) {
         nir_foreach_shader_out_variable (var, gs) {
            if (rv->n < ARRAY_SIZE(rv->gs_vars))
               rv->gs_vars[rv->n++] = nir_variable_clone(var, gs);
         }
      }

      pvr_poly_lower_io(gs);
      NIR_PASS(_, gs, poly_nir_lower_gs, &count, &rast, &pre, &gs_info);

      pvr_poly_make_compute(gs, 1);
      pvr_poly_finish(gs);
      out[n++] = (struct pvr_poly_variant){ "gs-main", gs };
      if (info) {
         info->gs = gs_info;
         info->has_gs = true;
         info->gs_main_empty = pvr_poly_impl_empty(gs);
         info->prim_id_slot = VARYING_SLOT_MAX;
      }

      if (count) {
         pvr_poly_make_compute(count, 1);
         pvr_poly_finish(count);
         out[n++] = (struct pvr_poly_variant){ "gs-count", count };
      }
      if (pre) {
         pvr_poly_finish(pre);
         out[n++] = (struct pvr_poly_variant){ "gs-pre", pre };
      }
      if (rast) {
         const gl_varying_slot slot = pvr_poly_primitive_id_slot(rast->info.outputs_written);
         const bool writes_prim_id = (rast->info.outputs_written & VARYING_BIT_PRIMITIVE_ID) && slot != VARYING_SLOT_MAX;

         pvr_poly_move_primitive_id_output(rast, slot);
         NIR_PASS(_, rast, nir_recompute_io_bases, nir_var_shader_out);
         pvr_poly_finish(rast);
         if (rv) {
            /* M3: the rast VS as the pipeline's vertex shader (pvr_arch_pipeline.c, G4P_POLYGS=1) */
            rv->prim_id_slot = writes_prim_id ? slot : VARYING_SLOT_MAX;
            NIR_PASS(_, rast, nir_shader_intrinsics_pass, pvr_poly_rast_store_to_var, nir_metadata_control_flow, rv);
            nir_shader_gather_info(rast, nir_shader_get_entrypoint(rast));
            info->prim_id_slot = rv->prim_id_slot;
            info->rast_outputs_unmatched = rv->unmatched;
         }
         out[n++] = (struct pvr_poly_variant){ "gs-rast-vs", rast };
      }
   }

   return n;
}
