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
#include "poly/prim.h"
#include "poly/tessellator.h"
#include "poly/nir/poly_nir.h"
#include "pvr_poly_cl.h"
#include "pvr_poly_tess_spv.h"
#include "compiler/glsl_types.h"
#include "compiler/spirv/nir_spirv.h"
#include "util/macros.h"
#include "vk_format.h"
#include "vk_graphics_state.h"
#include "vk_util.h"
#include "nir/nir_format_convert.h"
#include "util/format/u_format.h"
#include "common/pvr_apple_options.h"

/*
 * Driver kernels
 */

struct pvr_poly_kernel {
   const char *name;
   unsigned num_args;
   uint8_t arg_bits[12];
   void (*build)(nir_builder *b, nir_def **a);
   /* or: a function of pvr_poly_tess.cl, from SPIR-V at run time with its private arrays as scratch */
   const char *spirv_fn;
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

/* argument bit sizes in pvr_poly.cl's order */
static const struct pvr_poly_kernel pvr_poly_kernels[] = {
   { "gs_setup_indirect", 12, { 64, 64, 64, 64, 32, 32, 64, 64, 32, 32, 32, 32 }, build_gs_setup_indirect },
   { "unroll_restart", 9, { 64, 64, 64, 64, 32, 32, 32, 32, 32 }, build_unroll_restart },
   { "increment_ia", 8, { 64, 64, 64, 64, 64, 64, 32, 32 }, build_increment_ia },
   { "prefix_sum_geom", 1, { 64 }, build_prefix_sum_geom },
   { "prefix_sum_tess", 4, { 64, 64, 64, 32 }, build_prefix_sum_tess },
   { "tess_setup_indirect", 9, { 64, 64, 64, 64, 64, 32, 32, 64, 64 }, build_tess_setup_indirect },
   { "tess_isoline", 2, { 64, 32 }, build_tess_isoline },
   { "tess_tri", 2, { 64, 32 }, NULL, "pvr_poly_tess_tri" },
   { "tess_quad", 2, { 64, 32 }, NULL, "pvr_poly_tess_quad" },
};

unsigned pvr_poly_kernel_count(void)
{
   return ARRAY_SIZE(pvr_poly_kernels);
}

const char *pvr_poly_kernel_name(unsigned index)
{
   return pvr_poly_kernels[index].name;
}

static nir_def *pvr_poly_load_pc(nir_builder *b, unsigned bit_size, unsigned offset)
{
   nir_def *v = nir_load_push_constant(b, bit_size / 32, 32, nir_imm_int(b, offset), .base = 0,
                                       .range = offset + bit_size / 8);
   return bit_size == 64 ? nir_pack_64_2x32(b, v) : v;
}

static bool pvr_poly_lower_sysvals(nir_builder *b, nir_intrinsic_instr *intr, void *data);

/*
 * apple-g4p (2026-12-02): pvr_poly_tess.cl's SPIR-V as a NIR library (after src/asahi/clc/asahi_clc.c compile()): as
 * vtn_bindgen2, but private (function_temp) variables stay variables, to become scratch in the kernel
 * (pvr_poly_lower_scratch) instead of if / else trees (nir_lower_scratch_to_var).
 */
static const struct spirv_to_nir_options pvr_poly_spirv_options = {
   .environment = NIR_SPIRV_OPENCL,
   .shared_addr_format = nir_address_format_62bit_generic,
   .global_addr_format = nir_address_format_62bit_generic,
   .temp_addr_format = nir_address_format_62bit_generic,
   .constant_addr_format = nir_address_format_64bit_global,
   .create_library = true,
};

static void pvr_poly_optimize(nir_shader *nir, bool to_ssa)
{
   bool progress;

   do {
      progress = false;
      NIR_PASS(progress, nir, nir_split_var_copies);
      NIR_PASS(progress, nir, nir_lower_var_copies);
      if (to_ssa)
         NIR_PASS(progress, nir, nir_lower_vars_to_ssa);
      NIR_PASS(progress, nir, nir_opt_copy_prop);
      NIR_PASS(progress, nir, nir_opt_remove_phis);
      NIR_PASS(progress, nir, nir_lower_all_phis_to_scalar);
      NIR_PASS(progress, nir, nir_opt_dce);
      NIR_PASS(progress, nir, nir_opt_dead_cf);
      NIR_PASS(progress, nir, nir_opt_cse);
      nir_opt_peephole_select_options peephole_select_options = { .limit = 64, .expensive_alu_ok = true };
      NIR_PASS(progress, nir, nir_opt_peephole_select, &peephole_select_options);
      NIR_PASS(progress, nir, nir_opt_phi_precision);
      NIR_PASS(progress, nir, nir_opt_algebraic);
      NIR_PASS(progress, nir, nir_opt_constant_folding);
      NIR_PASS(progress, nir, nir_opt_deref);
      NIR_PASS(progress, nir, nir_opt_copy_prop_vars);
      NIR_PASS(progress, nir, nir_opt_undef);
      NIR_PASS(progress, nir, nir_opt_shrink_vectors, true);
      NIR_PASS(progress, nir, nir_opt_loop_unroll);
   } while (progress);
}

static nir_shader *pvr_poly_tess_library(void)
{
   nir_shader *nir = spirv_to_nir(pvr_poly_tess_spv, ARRAY_SIZE(pvr_poly_tess_spv), NULL, MESA_SHADER_KERNEL,
                                  "library", &pvr_poly_spirv_options, pco_nir_options());
   if (!nir)
      return NULL;

   nir_fixup_is_exported(nir);
   NIR_PASS(_, nir, nir_lower_system_values);
   NIR_PASS(_, nir, nir_lower_calls_to_builtins);
   nir_lower_compute_system_values_options cs = { .global_id_is_32bit = true };
   NIR_PASS(_, nir, nir_lower_compute_system_values, &cs);

   /* local constant initializers right before inlining, so that they initialize at the top of their function */
   NIR_PASS(_, nir, nir_lower_variable_initializers, nir_var_function_temp);
   NIR_PASS(_, nir, nir_lower_returns);
   NIR_PASS(_, nir, nir_inline_functions);
   nir_remove_non_exported(nir);
   NIR_PASS(_, nir, nir_opt_copy_prop);
   NIR_PASS(_, nir, nir_opt_deref);
   nir_lower_constant_to_temp(nir);
   NIR_PASS(_, nir, nir_lower_variable_initializers, ~0);
   NIR_PASS(_, nir, nir_lower_vec3_to_vec4,
            nir_var_shader_temp | nir_var_function_temp | nir_var_mem_shared | nir_var_mem_global |
               nir_var_mem_constant);
   NIR_PASS(_, nir, nir_lower_vars_to_explicit_types,
            nir_var_uniform | nir_var_shader_temp | nir_var_function_temp | nir_var_mem_shared | nir_var_mem_global,
            glsl_get_cl_type_size_align);
   NIR_PASS(_, nir, nir_split_var_copies);
   NIR_PASS(_, nir, nir_split_struct_vars, nir_var_function_temp);
   NIR_PASS(_, nir, nir_lower_var_copies);
   pvr_poly_optimize(nir, false);
   NIR_PASS(_, nir, nir_remove_dead_variables, nir_var_all, NULL);
   NIR_PASS(_, nir, nir_lower_vars_to_explicit_types,
            nir_var_shader_temp | nir_var_function_temp | nir_var_mem_shared | nir_var_mem_global |
               nir_var_mem_constant,
            glsl_get_cl_type_size_align);
   NIR_PASS(_, nir, nir_lower_memcpy);
   NIR_PASS(_, nir, nir_lower_explicit_io, nir_var_mem_constant, nir_address_format_64bit_global);
   NIR_PASS(_, nir, nir_lower_explicit_io, nir_var_uniform, nir_address_format_32bit_offset_as_64bit);
   /* derefs stay until the kernel is linked (function parameters); variables to SSA there */
   NIR_PASS(_, nir, nir_lower_convert_alu_types, NULL);
   NIR_PASS(_, nir, nir_opt_if, 0);
   pvr_poly_optimize(nir, false);
   return nir;
}

struct pvr_poly_scratch {
   unsigned size_B; /* per invocation */
   unsigned pc;     /* push constant offset of the 64-bit base */
   nir_def *addr;   /* the invocation's slot, (low, high) */
};

/*
 * Scratch in a global buffer: one slot of size_B per invocation, the invocation's slot is its workgroup's
 * (workgroups of one invocation, the dispatch's x dimension only: the tessellator grids are (patches, 1, 1)). The
 * buffer must not cross a 4 GiB boundary: offsets add to the low word only (64-bit adds with carry for every access
 * left tess_tri unallocatable).
 */
static nir_def *pvr_poly_scratch_addr(nir_builder *b, struct pvr_poly_scratch *s, nir_def *offset)
{
   return nir_vec2(b, nir_iadd(b, nir_channel(b, s->addr, 0), offset), nir_channel(b, s->addr, 1));
}

static bool pvr_poly_lower_scratch_access(nir_builder *b, nir_intrinsic_instr *intr, void *data)
{
   struct pvr_poly_scratch *s = data;

   b->cursor = nir_before_instr(&intr->instr);
   if (intr->intrinsic == nir_intrinsic_load_scratch) {
      const unsigned nc = intr->def.num_components, bits = intr->def.bit_size;
      nir_def *offset = intr->src[0].ssa;
      nir_def *v;

      if (bits < 32) {
         /*
          * each component from its dword, shifted and masked: the narrowing conversion alone is not enough, pco
          * does 8 / 16-bit arithmetic in 32-bit registers (a bool array's element read as true when a later byte
          * of its dword was set: the quad tessellator's insideTessFactorOdd[V], 2026-12-04)
          */
         nir_def *c[NIR_MAX_VEC_COMPONENTS];
         for (unsigned i = 0; i < nc; i++) {
            nir_def *o = nir_iadd_imm(b, offset, i * bits / 8);
            nir_def *w = nir_load_global_2x32(b, 1, 32, pvr_poly_scratch_addr(b, s, nir_iand_imm(b, o, ~3u)),
                                              .align_mul = 4);
            c[i] = nir_u2uN(b,
                            nir_iand_imm(b, nir_ushr(b, w, nir_imul_imm(b, nir_iand_imm(b, o, 3), 8)),
                                         BITFIELD_MASK(bits)),
                            bits);
         }
         v = nir_vec(b, c, nc);
      } else {
         const bool wide = bits == 64;
         v = nir_load_global_2x32(b, wide ? 2 * nc : nc, 32, pvr_poly_scratch_addr(b, s, offset),
                                  .align_mul = nir_intrinsic_align_mul(intr),
                                  .align_offset = nir_intrinsic_align_offset(intr));
         if (wide) {
            nir_def *c[NIR_MAX_VEC_COMPONENTS];
            for (unsigned i = 0; i < nc; i++)
               c[i] = nir_pack_64_2x32_split(b, nir_channel(b, v, 2 * i), nir_channel(b, v, 2 * i + 1));
            v = nir_vec(b, c, nc);
         }
      }
      nir_def_replace(&intr->def, v);
      return true;
   }
   if (intr->intrinsic == nir_intrinsic_store_scratch) {
      nir_def *val = intr->src[0].ssa;
      nir_def *offset = intr->src[1].ssa;
      unsigned wm = nir_intrinsic_write_mask(intr);

      if (val->bit_size < 32) {
         /* read-modify-write of each component's dword (one invocation per slot: not atomic) */
         for (unsigned i = 0; i < val->num_components; i++) {
            if (!(wm & BITFIELD_BIT(i)))
               continue;
            nir_def *o = nir_iadd_imm(b, offset, i * val->bit_size / 8);
            nir_def *a = pvr_poly_scratch_addr(b, s, nir_iand_imm(b, o, ~3u));
            nir_def *sh = nir_imul_imm(b, nir_iand_imm(b, o, 3), 8);
            nir_def *mask = nir_ishl(b, nir_imm_int(b, (int)BITFIELD_MASK(val->bit_size)), sh);
            nir_def *w = nir_load_global_2x32(b, 1, 32, a, .align_mul = 4);
            w = nir_ior(b, nir_iand(b, w, nir_inot(b, mask)), nir_ishl(b, nir_u2u32(b, nir_channel(b, val, i)), sh));
            nir_store_global_2x32(b, w, a, .write_mask = 1, .align_mul = 4);
         }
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
      nir_store_global_2x32(b, val, pvr_poly_scratch_addr(b, s, offset), .write_mask = wm,
                            .align_mul = nir_intrinsic_align_mul(intr),
                            .align_offset = nir_intrinsic_align_offset(intr));
      nir_instr_remove(&intr->instr);
      return true;
   }
   return false;
}

/* the private variables of a linked kernel to global memory, through scratch offsets */
static void pvr_poly_lower_scratch(nir_shader *nir, struct pvr_poly_scratch *s)
{
   NIR_PASS(_, nir, nir_lower_vars_to_explicit_types, nir_var_function_temp | nir_var_shader_temp,
            glsl_get_cl_type_size_align);
   /* 64-bit derefs (pvr_poly_spirv_options.temp_addr_format), 32-bit scratch offsets */
   NIR_PASS(_, nir, nir_lower_explicit_io, nir_var_function_temp | nir_var_shader_temp,
            nir_address_format_32bit_offset_as_64bit);
   s->size_B = ALIGN_POT(nir->scratch_size, 16);
   nir->scratch_size = 0;
   if (!s->size_B)
      return;

   nir_function_impl *impl = nir_shader_get_entrypoint(nir);
   nir_builder b = nir_builder_at(nir_before_impl(impl));
   nir_def *base = nir_load_push_constant(&b, 2, 32, nir_imm_int(&b, s->pc), .base = 0, .range = s->pc + 8);
   nir_def *slot = nir_channel(&b, nir_load_workgroup_id(&b), 0);
   s->addr = nir_vec2(&b, nir_iadd(&b, nir_channel(&b, base, 0), nir_imul_imm(&b, slot, s->size_B)),
                      nir_channel(&b, base, 1));
   NIR_PASS(_, nir, nir_shader_intrinsics_pass, pvr_poly_lower_scratch_access, nir_metadata_control_flow, s);
}

struct pvr_poly_spec_state {
   nir_def *params; /* the poly_tess_params address (argument 0) */
   const struct pvr_poly_kernel_spec *spec;
};

/* a 32-bit load at params + a constant offset: that field's specialised value */
static bool pvr_poly_specialise_load(nir_builder *b, nir_intrinsic_instr *intr, void *data)
{
   const struct pvr_poly_spec_state *st = data;

   if (intr->intrinsic != nir_intrinsic_load_global_constant && intr->intrinsic != nir_intrinsic_load_global)
      return false;
   if (intr->def.num_components != 1 || intr->def.bit_size != 32)
      return false;
   nir_def *addr = intr->src[0].ssa;
   nir_alu_instr *add = nir_def_is_alu(addr) ? nir_def_as_alu(addr) : NULL;
   uint64_t offset;
   if (addr == st->params) {
      offset = 0;
   } else if (add && add->op == nir_op_iadd && add->src[0].src.ssa == st->params &&
              nir_src_is_const(add->src[1].src)) {
      offset = nir_src_as_uint(add->src[1].src);
   } else if (add && add->op == nir_op_iadd && add->src[1].src.ssa == st->params &&
              nir_src_is_const(add->src[0].src)) {
      offset = nir_src_as_uint(add->src[0].src);
   } else {
      return false;
   }

   uint32_t value;
   if (offset == offsetof(struct poly_tess_params, partitioning))
      value = st->spec->partitioning;
   else if (offset == offsetof(struct poly_tess_params, points_mode))
      value = st->spec->points;
   else
      return false;
   b->cursor = nir_before_instr(&intr->instr);
   nir_def_replace(&intr->def, nir_imm_int(b, value));
   return true;
}

/* the specialised fields as constants, the dead variants' code removed */
static void pvr_poly_specialise(nir_shader *nir, nir_def *params, const struct pvr_poly_kernel_spec *spec)
{
   struct pvr_poly_spec_state st = { params, spec };
   bool progress = false;

   if (!spec || !spec->on)
      return;
   NIR_PASS(_, nir, nir_opt_copy_prop);
   NIR_PASS(_, nir, nir_opt_constant_folding);
   NIR_PASS(progress, nir, nir_shader_intrinsics_pass, pvr_poly_specialise_load, nir_metadata_control_flow, &st);
   if (g4p_opt(POLYDBG))
      mesa_loge("g4p poly: kernel %s: mode %u partitioning %u points %u%s", nir->info.name, spec->mode,
                spec->partitioning, spec->points, progress ? "" : " (no field reads found)");
   NIR_PASS(_, nir, nir_opt_constant_folding);
   NIR_PASS(_, nir, nir_opt_dead_cf);
   NIR_PASS(_, nir, nir_opt_dce);
}

/* kernel @k from pvr_poly_tess.cl: a call of its function with @args, the library linked in and inlined */
static bool pvr_poly_build_spirv(nir_builder *b, const struct pvr_poly_kernel *k, nir_def **args,
                                 struct pvr_poly_scratch *scratch, const struct pvr_poly_kernel_spec *spec)
{
   nir_shader *lib = pvr_poly_tess_library();
   if (!lib)
      return false;
   nir_function *libfunc = nir_shader_get_function_for_name(lib, k->spirv_fn);
   if (!libfunc || libfunc->num_params != k->num_args) {
      ralloc_free(lib);
      return false;
   }
   nir_function *func = nir_function_clone(b->shader, libfunc);
   func->is_entrypoint = false;
   nir_build_call(b, func, k->num_args, args);

   nir_shader *nir = b->shader;
   nir_link_shader_functions(nir, lib);
   NIR_PASS(_, nir, nir_inline_functions);
   nir_remove_non_entrypoints(nir);
   ralloc_free(lib);
   pvr_poly_specialise(nir, args[0], spec);
   /*
    * the tessellators' loops stay loops (G4P_POLYUNROLL=1: unrolled): unrolled, the quad tessellator's edge loops
    * repeat the stitching code (2026-12-04, writing pass, integer: 379 -> 330 spills, 463 -> 433 KB, 48 -> 31 s)
    */
   if (!g4p_opt(POLYUNROLL)) {
      nir_foreach_function_impl (impl, nir) {
         nir_foreach_block (block, impl) {
            nir_cf_node *parent = block->cf_node.parent;
            if (parent && parent->type == nir_cf_node_loop)
               nir_cf_node_as_loop(parent)->control = nir_loop_control_dont_unroll;
         }
      }
   }
   NIR_PASS(_, nir, nir_opt_deref);
   NIR_PASS(_, nir, nir_lower_vars_to_ssa);
   NIR_PASS(_, nir, nir_remove_dead_derefs);
   NIR_PASS(_, nir, nir_remove_dead_variables, nir_var_function_temp | nir_var_shader_temp, NULL);
   /* what nir_lower_vars_to_ssa leaves goes to memory before optimizing (no stores forwarded into long-lived values) */
   pvr_poly_lower_scratch(nir, scratch);
   pvr_poly_optimize(nir, true);
   NIR_PASS(_, nir, nir_lower_explicit_io, nir_var_mem_shared | nir_var_mem_global, nir_address_format_62bit_generic);
   NIR_PASS(_, nir, nir_opt_copy_prop);
   NIR_PASS(_, nir, nir_opt_constant_folding);
   NIR_PASS(_, nir, nir_opt_algebraic);
   NIR_PASS(_, nir, nir_opt_cse);
   NIR_PASS(_, nir, nir_opt_dce);
   return true;
}

/* a compute shader of one invocation per workgroup around kernel @index (an application-like shader for pco) */
nir_shader *pvr_poly_build_kernel(unsigned index, const struct pvr_poly_kernel_spec *spec, const char **name,
                                  struct pvr_poly_kernel_info *info)
{
   const struct pvr_poly_kernel *k = &pvr_poly_kernels[index];
   const bool tess = !strncmp(k->name, "tess_", 5) && strcmp(k->name, "tess_setup_indirect");

   if (!tess)
      spec = NULL;

   *name = k->name;
   if (info)
      memset(info, 0, sizeof(*info));
   if (!k->build && !k->spirv_fn)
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
   /* a specialised tessellator's pass (argument 1) is a constant; it stays in the argument layout */
   if (spec && spec->on)
      args[1] = nir_imm_int(&b, spec->mode);

   if (k->build) {
      k->build(&b, args);
      pvr_poly_specialise(b.shader, args[0], spec);
   } else {
      /* the scratch base after the arguments */
      struct pvr_poly_scratch scratch = { .pc = ALIGN_POT(offset, 8) };
      if (!pvr_poly_build_spirv(&b, k, args, &scratch, spec)) {
         ralloc_free(b.shader);
         return NULL;
      }
      if (scratch.size_B)
         offset = scratch.pc + 8;
      if (info) {
         info->scratch_B = scratch.size_B;
         info->scratch_pc = scratch.size_B ? scratch.pc : 0;
      }
   }
   /*
    * 2026-12-05: a workgroup ID base from a push constant after the others (always the layout's last word), so a
    * kernel's workgroups can be dispatched in batches (pvr_apple_poly_kernel_dispatch: a kernel with memory homes)
    */
   {
      offset = ALIGN_POT(offset, 4);
      const unsigned base_pc = offset;
      offset += 4;
      nir_function_impl *impl = nir_shader_get_entrypoint(b.shader);
      nir_foreach_block (blk, impl) {
         nir_foreach_instr_safe (instr, blk) {
            if (instr->type != nir_instr_type_intrinsic)
               continue;
            nir_intrinsic_instr *in = nir_instr_as_intrinsic(instr);
            if (in->intrinsic != nir_intrinsic_load_workgroup_id)
               continue;
            nir_builder bb = nir_builder_at(nir_after_instr(instr));
            nir_def *base = pvr_poly_load_pc(&bb, 32, base_pc);
            nir_def *x = nir_iadd(&bb, nir_channel(&bb, &in->def, 0), base);
            nir_def *v = nir_vector_insert_imm(&bb, &in->def, x, 0);
            nir_def_rewrite_uses_after(&in->def, v);
         }
      }
      if (info)
         info->group_base_pc = base_pc;
   }
   if (info)
      info->push_B = offset;
   bool compute = true;
   NIR_PASS(_, b.shader, nir_shader_intrinsics_pass, pvr_poly_lower_sysvals, nir_metadata_control_flow, &compute);
   pvr_poly_lower_memory(b.shader);
   if (g4p_opt(POLYNIRDUMP))
      nir_print_shader(b.shader, stderr);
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
/*
 * 2026-12-05: pco has the instance ID include the base instance (instance_id_includes_base_index: the VDM's), so
 * gl_InstanceIndex is a bare load_instance_id; the VS as compute gets the dispatch's instance ID, without it. The
 * application's reads get the base added here, before poly's passes add their own (raw) instance ID reads for the
 * output buffer's layout (tessellation.misc_draw.non_zero_vertex_instance: gl_InstanceIndex 0 instead of 1)
 */
static bool pvr_poly_add_base_instance(nir_builder *b, nir_intrinsic_instr *intr, UNUSED void *data)
{
   if (intr->intrinsic != nir_intrinsic_load_instance_id)
      return false;
   b->cursor = nir_after_instr(&intr->instr);
   nir_def *sum = nir_iadd(b, &intr->def, nir_load_base_instance(b));
   nir_def_rewrite_uses_after(&intr->def, sum);
   return true;
}

/*
 * apple-g4p (2026-12-27): an indirect element of a compact array (gl_ClipDistance[i], gl_TessLevelOuter[i]: four
 * elements a slot). nir_lower_io turns the index into a slot offset at component 0, so element 1 was read from and
 * written to the next slot (clipping.user_defined.*_dynamic_index.vert_tess*). Loads read every element (at most 8)
 * and select, stores branch per element. Only the element index: nir_lower_indirect_derefs_to_if_else_trees expands
 * the vertex index with it (32 x 8 cases).
 */
static bool pvr_poly_lower_compact_indirect(nir_builder *b, nir_intrinsic_instr *intr, UNUSED void *data)
{
   const bool store = intr->intrinsic == nir_intrinsic_store_deref;
   if (!store && intr->intrinsic != nir_intrinsic_load_deref)
      return false;

   nir_deref_instr *deref = nir_src_as_deref(intr->src[0]);
   if (!nir_deref_mode_is_one_of(deref, nir_var_shader_in | nir_var_shader_out) ||
       deref->deref_type != nir_deref_type_array || nir_src_is_const(deref->arr.index))
      return false;

   nir_variable *var = nir_deref_instr_get_variable(deref);
   if (!var || !var->data.compact || !glsl_type_is_scalar(deref->type))
      return false;

   nir_deref_instr *parent = nir_deref_instr_parent(deref);
   nir_def *index = deref->arr.index.ssa;
   const unsigned length = glsl_get_length(parent->type);

   b->cursor = nir_before_instr(&intr->instr);
   if (store) {
      for (unsigned i = 0; i < length; i++) {
         nir_push_if(b, nir_ieq_imm(b, index, i));
         nir_store_deref(b, nir_build_deref_array_imm(b, parent, i), intr->src[1].ssa, 1);
         nir_pop_if(b, NULL);
      }
   } else {
      nir_def *val = nir_load_deref(b, nir_build_deref_array_imm(b, parent, 0));
      for (unsigned i = 1; i < length; i++) {
         nir_def *elem = nir_load_deref(b, nir_build_deref_array_imm(b, parent, i));
         val = nir_bcsel(b, nir_ieq_imm(b, index, i), elem, val);
      }
      nir_def_rewrite_uses(&intr->def, val);
   }
   nir_instr_remove(&intr->instr);
   return true;
}

static void pvr_poly_lower_io(nir_shader *nir)
{
   nir_function_impl *impl = nir_shader_get_entrypoint(nir);

   NIR_PASS(_, nir, nir_lower_global_vars_to_local);
   NIR_PASS(_, nir, nir_lower_vars_to_ssa);
   /* system value variables to intrinsics now: poly's passes rewrite the intrinsics (vertex / instance IDs) */
   NIR_PASS(_, nir, nir_lower_system_values);
   if (nir->info.stage == MESA_SHADER_VERTEX && nir->options->instance_id_includes_base_index)
      NIR_PASS(_, nir, nir_shader_intrinsics_pass, pvr_poly_add_base_instance, nir_metadata_control_flow, NULL);
   nir_shader_gather_info(nir, impl);

   if (nir->info.stage != MESA_SHADER_TESS_CTRL)
      NIR_PASS(_, nir, nir_lower_io_vars_to_temporaries, impl, nir_var_shader_out);

   NIR_PASS(_, nir, nir_lower_global_vars_to_local);
   NIR_PASS(_, nir, nir_split_var_copies);
   NIR_PASS(_, nir, nir_lower_var_copies);
   NIR_PASS(_, nir, nir_lower_vars_to_ssa);
   NIR_PASS(_, nir, nir_opt_copy_prop);
   NIR_PASS(_, nir, nir_opt_dce);
   NIR_PASS(_, nir, nir_shader_intrinsics_pass, pvr_poly_lower_compact_indirect, nir_metadata_none, NULL);

   /*
    * apple-g4p (2026-12-02, M4): not the GS's inputs: poly reads them from memory at a computed address
    * (poly_load_per_vertex_input), an indirect vertex index included; as if-else trees, every gl_in[i] of a loop
    * repeated its input assembly and address arithmetic per possible index (the triangle fan rast VS)
    */
   if (nir->info.stage == MESA_SHADER_VERTEX)
      NIR_PASS(_, nir, nir_lower_indirect_derefs_to_if_else_trees, nir_var_shader_in | nir_var_shader_out,
               UINT32_MAX);
   else if (nir->info.stage == MESA_SHADER_GEOMETRY)
      NIR_PASS(_, nir, nir_lower_indirect_derefs_to_if_else_trees, nir_var_shader_out, UINT32_MAX);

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
 * address (push constants) + vertex (or instance) index x stride + offset, as stored; the stride is the draw's
 * (push constants as well: dynamic state, as Zink uses, leaves the pipeline's at 0), converted from the attribute's
 * format as the vertex fetch hardware would (nir_format_unpack_rgba: normalised / integer / half channels, missing
 * components (0, 0, 0, 1)); formats that are not plain stay raw 32-bit words. The indices are the API's
 * (poly_nir_lower_sw_vs then applies the index buffer).
 */
static nir_def *pvr_poly_fetch_format(nir_builder *b, nir_def *addr, enum pipe_format fmt)
{
   const struct util_format_description *desc = util_format_description(fmt);
   nir_def *packed;

   if (desc->block.bits < 32) {
      /* 8 / 16 / 24-bit formats, any byte alignment: the dwords of its first and last byte (often the same one: the
       * next may be past the buffer's memory), shifted down; one channel is aligned to its size: one dword */
      nir_def *lo32 = nir_unpack_64_2x32_split_x(b, addr);
      nir_def *sh = nir_imul_imm(b, nir_iand_imm(b, lo32, 3), 8);
      nir_def *base = nir_iand_imm(b, addr, ~3ull);
      nir_def *w = nir_load_global(b, 1, 32, base, .align_mul = 4);
      if (desc->nr_channels == 1) {
         packed = nir_ushr(b, w, sh);
      } else {
         nir_def *last = nir_iand_imm(b, nir_iadd_imm(b, addr, desc->block.bits / 8 - 1), ~3ull);
         nir_def *w1 = nir_load_global(b, 1, 32, last, .align_mul = 4);
         packed = nir_unpack_64_2x32_split_x(b, nir_ushr(b, nir_pack_64_2x32_split(b, w, w1), sh));
      }
   } else {
      packed = nir_load_global(b, desc->block.bits / 32, 32, addr, .align_mul = 4);
   }
   return nir_format_unpack_rgba(b, packed, fmt);
}

static bool pvr_poly_lower_vs_input(nir_builder *b, nir_intrinsic_instr *intr, void *data)
{
   struct pvr_poly_vbo_state *s = data;

   if (intr->intrinsic != nir_intrinsic_load_input)
      return false;

   const unsigned loc = nir_intrinsic_io_semantics(intr).location - VERT_ATTRIB_GENERIC0;
   unsigned binding = loc, offset = 0, stride = 16;
   bool per_instance = false;
   enum pipe_format fmt = PIPE_FORMAT_NONE;

   if (s->vi && (s->vi->attributes_valid & BITFIELD_BIT(loc))) {
      binding = s->vi->attributes[loc].binding;
      offset = s->vi->attributes[loc].offset;
      stride = s->vi->bindings[binding].stride;
      per_instance = s->vi->bindings[binding].input_rate == VK_VERTEX_INPUT_RATE_INSTANCE;
      fmt = vk_format_to_pipe_format(s->vi->attributes[loc].format);
   }
   binding = MIN2(binding, PVR_MAX_VERTEX_INPUT_BINDINGS - 1);
   if (!s->slot[binding])
      s->slot[binding] = ++s->slots;

   b->cursor = nir_before_instr(&intr->instr);
   nir_def *lo = pvr_poly_load_pc(b, 32, PVR_POLY_PC_VBO + 8 * (s->slot[binding] - 1));
   nir_def *hi = pvr_poly_load_pc(b, 32, PVR_POLY_PC_VBO + 8 * (s->slot[binding] - 1) + 4);
   /* apple-g4p (2026-12-02, M3): instance-rate attributes by the instance index (+ firstInstance) */
   nir_def *idx = per_instance ? nir_iadd(b, nir_load_instance_id(b), nir_load_base_instance(b)) : nir_load_vertex_id(b);
   (void)stride; /* the draw's stride, not the pipeline's (0 when dynamic) */
   nir_def *stride_pc = nir_ushr_imm(b, hi, 8);
   nir_def *size = pvr_poly_load_pc(b, 32, PVR_POLY_PC_VBO_SIZE + 4 * (s->slot[binding] - 1));
   const unsigned comp = nir_intrinsic_component(intr);
   const unsigned nc = intr->def.num_components;
   const bool plain = fmt != PIPE_FORMAT_NONE && !g4p_opt(POLY_RAWVBO) &&
                      (util_format_description(fmt)->layout == UTIL_FORMAT_LAYOUT_PLAIN ||
                       fmt == PIPE_FORMAT_R11G11B10_FLOAT || fmt == PIPE_FORMAT_R9G9B9E5_FLOAT) &&
                      comp + nc <= 4;
   nir_def *v;

   /* an attribute not wholly in the binding (or of an unbound one, size 0) is read from the zero sink */
   const unsigned attr_B = plain ? util_format_get_blocksize(fmt) : 4 * nc;
   nir_def *byte = nir_iadd_imm(b, nir_imul(b, idx, stride_pc), offset + (plain ? 0 : 4 * comp));
   nir_def *inside = nir_ult(b, byte, nir_usub_sat(b, size, nir_imm_int(b, attr_B - 1)));
   nir_def *base = nir_bcsel(b, inside, nir_pack_64_2x32_split(b, lo, nir_iand_imm(b, hi, 0xff)),
                             pvr_poly_load_pc(b, 64, PVR_POLY_PC_RO_SINK));
   nir_def *addr = nir_iadd(b, base, nir_u2u64(b, nir_bcsel(b, inside, byte, nir_imm_int(b, 0))));
   if (plain) {
      nir_def *rgba = pvr_poly_fetch_format(b, addr, fmt);
      v = nir_channels(b, rgba, BITFIELD_RANGE(comp, nc));
   } else {
      v = nir_load_global(b, nc, 32, addr, .align_mul = 4);
   }
   if (intr->def.bit_size == 16 && nir_alu_type_get_base_type(nir_intrinsic_dest_type(intr)) == nir_type_float)
      v = nir_f2f16(b, v);
   else
      v = nir_u2uN(b, v, intr->def.bit_size);
   nir_def_replace(&intr->def, v);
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
         /*
          * 8 / 16-bit (index buffers; 16-bit varyings, 2026-12-06: vectors): each component from the dword around
          * it, shifted (pco's global loads are 32-bit)
          */
         nir_def *c[NIR_MAX_VEC_COMPONENTS];
         for (unsigned i = 0; i < nc; i++) {
            nir_def *a64 = nir_iadd_imm(b, intr->src[0].ssa, i * bits / 8);
            nir_def *sh = nir_imul_imm(b, nir_iand_imm(b, nir_u2u32(b, a64), 3), 8);
            nir_def *w = nir_load_global_2x32(b, 1, 32, nir_unpack_64_2x32(b, nir_iand_imm(b, a64, ~3ull)),
                                              .access = nir_intrinsic_access(intr), .align_mul = 4);
            c[i] = nir_u2uN(b, nir_ushr(b, w, sh), bits);
         }
         nir_def_replace(&intr->def, nir_vec(b, c, nc));
         return true;
      }
      const bool wide = bits == 64;
      /* apple-g4p (2026-12-02, M4): constant loads stay reorderable, so CSE merges poly's repeated input reads */
      const enum gl_access_qualifier acc =
         nir_intrinsic_access(intr) |
         (intr->intrinsic == nir_intrinsic_load_global_constant ? ACCESS_CAN_REORDER | ACCESS_NON_WRITEABLE : 0);
      nir_def *v = nir_load_global_2x32(b, wide ? 2 * nc : nc, wide ? 32 : bits, addr,
                                        .access = acc,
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
         /*
          * 8 / 16-bit: read-modify-write of each written component's dword (not atomic: the kernels run one
          * invocation; a variant's invocations write disjoint vertices)
          */
         for (unsigned i = 0; i < val->num_components; i++) {
            if (!(wm & BITFIELD_BIT(i)))
               continue;
            nir_def *a64 = nir_iadd_imm(b, intr->src[1].ssa, i * val->bit_size / 8);
            nir_def *a = nir_unpack_64_2x32(b, nir_iand_imm(b, a64, ~3ull));
            nir_def *sh = nir_imul_imm(b, nir_iand_imm(b, nir_u2u32(b, a64), 3), 8);
            nir_def *mask = nir_ishl(b, nir_imm_int(b, (int)BITFIELD_MASK(val->bit_size)), sh);
            nir_def *w = nir_load_global_2x32(b, 1, 32, a, .align_mul = 4);
            w = nir_ior(b, nir_iand(b, w, nir_inot(b, mask)), nir_ishl(b, nir_u2u32(b, nir_channel(b, val, i)), sh));
            nir_store_global_2x32(b, w, a, .write_mask = 1, .align_mul = 4);
         }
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

/*
 * apple-g4p (2026-12-02, M4): what the pipeline knows of a draw as constants in the GS variants, the draw passing the
 * same values: the input topology and the provoking vertex when not dynamic, the VS output mask (poly_vertex_params
 * .outputs, a VS before the GS). poly reads all three at run time: its input assembly selects the vertex IDs of every
 * topology of the class and each input read takes a popcount of the mask (no bit_count on the A8: a dozen ALU ops per
 * read). The rast VS of a triangle fan GS (dEQP-VK.geometry.input.basic_primitive.triangle_fan) spilled 393 temps past
 * the 96 homes above r31. Both the intrinsics and the parameter buffer loads poly's lower_id leaves in the rast VS
 * (the buffer + the field's offset) fold.
 */
struct pvr_poly_static_state {
   int topology; /* mesa_prim, -1: dynamic */
   int provoking_last; /* -1: dynamic */
   bool vs_outputs_known;
   uint64_t vs_outputs;
};

/* a load of the @param buffer (poly's load_*_param_buffer_poly) at byte @offset */
static bool pvr_poly_is_param_load(nir_intrinsic_instr *intr, nir_intrinsic_op param, unsigned offset, unsigned bits)
{
   if (intr->intrinsic != nir_intrinsic_load_global_constant && intr->intrinsic != nir_intrinsic_load_global)
      return false;
   if (intr->def.num_components != 1 || intr->def.bit_size != bits)
      return false;
   nir_instr *ai = nir_def_instr(intr->src[0].ssa);
   if (ai->type != nir_instr_type_alu || nir_instr_as_alu(ai)->op != nir_op_iadd)
      return false;
   nir_alu_instr *add = nir_instr_as_alu(ai);
   for (unsigned s = 0; s < 2; s++) {
      nir_instr *base = nir_def_instr(add->src[s].src.ssa);
      if (base->type != nir_instr_type_intrinsic || nir_instr_as_intrinsic(base)->intrinsic != param)
         continue;
      if (!nir_src_is_const(add->src[!s].src) || add->src[!s].swizzle[0] != 0)
         continue;
      return nir_src_as_uint(add->src[!s].src) == offset;
   }
   return false;
}

static bool pvr_poly_fold_static(nir_builder *b, nir_intrinsic_instr *intr, void *data)
{
   const struct pvr_poly_static_state *s = data;
   nir_def *r;

   b->cursor = nir_before_instr(&intr->instr);
   if (s->topology >= 0 &&
       (intr->intrinsic == nir_intrinsic_load_input_topology_poly ||
        pvr_poly_is_param_load(intr, nir_intrinsic_load_geometry_param_buffer_poly,
                               offsetof(struct poly_geometry_params, input_topology), 32))) {
      r = nir_imm_intN_t(b, s->topology, intr->def.bit_size);
   } else if (s->provoking_last >= 0 && intr->intrinsic == nir_intrinsic_load_provoking_last) {
      r = intr->def.bit_size == 1 ? nir_imm_bool(b, s->provoking_last)
                                  : nir_imm_intN_t(b, s->provoking_last, intr->def.bit_size);
   } else if (s->vs_outputs_known &&
              pvr_poly_is_param_load(intr, nir_intrinsic_load_vertex_param_buffer_poly,
                                     offsetof(struct poly_vertex_params, outputs), 64)) {
      r = nir_imm_int64(b, s->vs_outputs);
   } else {
      return false;
   }
   nir_def_replace(&intr->def, r);
   return true;
}

static void pvr_poly_fold_static_state(nir_shader *nir, const struct pvr_poly_static_state *s)
{
   bool progress = false;

   if (s->topology < 0 && s->provoking_last < 0 && !s->vs_outputs_known)
      return;
   NIR_PASS(progress, nir, nir_shader_intrinsics_pass, pvr_poly_fold_static, nir_metadata_control_flow, (void *)s);
   if (progress) {
      NIR_PASS(_, nir, nir_opt_constant_folding);
      NIR_PASS(_, nir, nir_opt_dead_cf);
      NIR_PASS(_, nir, nir_opt_dce);
   }
}

/*
 * apple-g4p (2026-12-02, M4): GS invocations in the rast VS. poly runs them as a loop of the GS body
 * (lower_gs_instancing) and the rast VS repeats it per output vertex; on the A8 a vertex program has no memory to
 * spill to and its loop state (the selected outputs, the vertex counters, the loop's induction phis) took the homes
 * above r31 past r127 (dEQP-VK.geometry.layered.*.invocation_per_layer, 107 temps spilled for 12 invocations).
 * Unrolled, the counters are constants and the control flow goes: the top-level loops with an exact trip count of the
 * invocation count are marked for pco's nir_opt_loop_unroll when the unrolled size stays under a cap.
 */
#define PVR_POLY_UNROLL_CAP 6144

static bool pvr_poly_is_user_atomic(const nir_intrinsic_instr *intr)
{
   switch (intr->intrinsic) {
   case nir_intrinsic_ssbo_atomic:
   case nir_intrinsic_ssbo_atomic_swap:
   case nir_intrinsic_image_atomic:
   case nir_intrinsic_image_atomic_swap:
   case nir_intrinsic_image_deref_atomic:
   case nir_intrinsic_image_deref_atomic_swap:
   case nir_intrinsic_bindless_image_atomic:
   case nir_intrinsic_bindless_image_atomic_swap:
      return true;
   case nir_intrinsic_deref_atomic:
   case nir_intrinsic_deref_atomic_swap: {
      nir_deref_instr *d = nir_src_as_deref(intr->src[0]);
      return d && nir_deref_mode_may_be(d, nir_var_mem_ssbo | nir_var_mem_global | nir_var_image);
   }
   default:
      return false;
   }
}

/*
 * apple-g4p (2026-12-19): the GS's atomics run in gs-main only (pvr_poly_strip_user_writes below), but the rast VS
 * recomputes the outputs and needs their results (GLES3.1 / Vulkan opaque_type_indexing.atomic_counter.*_geometry:
 * the outputs were undefined). Before poly's lowering, each atomic whose result is used stores it to a slot and the
 * uses take the slot's value: gs-main keeps the atomic and the store, the rast VS (and the count program) lose both
 * (a global store, stripped as the GS's own) and read what gs-main wrote. The slot: the GS invocation (instance x
 * primitives per instance + primitive, both lowered alike in every variant) x the slots per invocation + a counter
 * of the atomics executed so far (loops, instancing: the same sequence in every variant), clamped to the buffer
 * (struct pvr_poly_atomic_results after poly_geometry_params). Returns the slots per invocation (0: no such atomic).
 */
static unsigned pvr_poly_pass_atomic_results(nir_shader *nir)
{
   nir_function_impl *impl = nir_shader_get_entrypoint(nir);
   unsigned n = 0;
   bool loops = false;

   nir_foreach_block (block, impl) {
      if (nir_block_get_following_loop(block))
         loops = true;
      nir_foreach_instr (instr, block) {
         if (instr->type != nir_instr_type_intrinsic)
            continue;
         nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
         if (pvr_poly_is_user_atomic(intr) && nir_def_is_unused(&intr->def) == false &&
             intr->def.bit_size == 32 && intr->def.num_components == 1)
            n++;
      }
   }
   if (!n || g4p_opt(GSATOMUNDEF))
      return 0;
   const unsigned per = MIN2(n * (loops ? 8 : 1) * MAX2(nir->info.gs.invocations, 1u), 256u);

   nir_builder b = nir_builder_at(nir_before_impl(impl));
   nir_variable *cnt = nir_local_variable_create(impl, glsl_uint_type(), "g4p_atomic_count");
   nir_store_var(&b, cnt, nir_imm_int(&b, 0), 1);

   nir_foreach_block_safe (block, impl) {
      nir_foreach_instr_safe (instr, block) {
         if (instr->type != nir_instr_type_intrinsic)
            continue;
         nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
         if (!pvr_poly_is_user_atomic(intr) || nir_def_is_unused(&intr->def) || intr->def.bit_size != 32 ||
             intr->def.num_components != 1)
            continue;
         b.cursor = nir_after_instr(instr);
         nir_def *idx = nir_load_var(&b, cnt);
         nir_store_var(&b, cnt, nir_iadd_imm(&b, idx, 1), 1);
         nir_def *gpb = nir_load_geometry_param_buffer_poly(&b);
         nir_def *ext = nir_iadd_imm(&b, gpb, PVR_POLY_ATOMIC_RESULTS_OFFSET);
         nir_def *slots = nir_load_global_constant(&b, 1, 64, ext, .align_mul = 8);
         nir_def *count = nir_load_global_constant(&b, 1, 32, nir_iadd_imm(&b, ext, 8), .align_mul = 4);
         nir_def *per_inv = nir_load_global_constant(&b, 1, 32, nir_iadd_imm(&b, ext, 12), .align_mul = 4);
         nir_def *grid0 = nir_load_global_constant(
            &b, 1, 32, nir_iadd_imm(&b, gpb, offsetof(struct poly_geometry_params, grid)), .align_mul = 4);
         nir_def *inv = nir_iadd(&b, nir_imul(&b, nir_load_instance_id(&b), grid0), nir_load_primitive_id(&b));
         nir_def *slot = nir_iadd(&b, nir_imul(&b, inv, per_inv),
                                  nir_umin(&b, idx, nir_iadd_imm(&b, per_inv, -1)));
         slot = nir_umin(&b, slot, nir_iadd_imm(&b, count, -1));
         nir_def *addr = nir_iadd(&b, slots, nir_u2u64(&b, nir_imul_imm(&b, slot, 4)));
         /* a 2x32 address: global derefs are lowered with nir_address_format_2x32bit_global (pco) */
         nir_deref_instr *d =
            nir_build_deref_cast(&b, nir_unpack_64_2x32(&b, addr), nir_var_mem_global, glsl_uint_type(), 4);
         nir_store_deref(&b, d, &intr->def, 1);
         nir_def *val = nir_load_deref(&b, d);
         nir_def_rewrite_uses_after(&intr->def, val);
      }
   }
   nir_progress(true, impl, nir_metadata_none);
   return per;
}

/*
 * apple-g4p (2026-12-04): the GS's own memory writes (SSBO / image stores and atomics, still in their ssbo / image /
 * deref forms here) out of poly's derived programs. poly_nir_lower_gs strips side effects from the rast VS and the
 * count program only in their global / image forms (AGX lowers SSBOs before it), so ours stayed: the rast VS ran
 * the GS's atomics once per output vertex, the count program once more per primitive (and a vertex atomic is not
 * encodable on the A8: tessellation.invariance's GS refused). Only gs-main keeps them, once per GS invocation. An
 * atomic's value there is meaningless: its uses become undefined.
 */
static bool pvr_poly_strip_user_writes_instr(nir_builder *b, nir_intrinsic_instr *intr, void *data)
{
   bool atomic = false;

   switch (intr->intrinsic) {
   case nir_intrinsic_ssbo_atomic:
   case nir_intrinsic_ssbo_atomic_swap:
   case nir_intrinsic_image_atomic:
   case nir_intrinsic_image_atomic_swap:
   case nir_intrinsic_image_deref_atomic:
   case nir_intrinsic_image_deref_atomic_swap:
   case nir_intrinsic_bindless_image_atomic:
   case nir_intrinsic_bindless_image_atomic_swap:
      atomic = true;
      break;
   case nir_intrinsic_store_ssbo:
   case nir_intrinsic_image_store:
   case nir_intrinsic_image_deref_store:
   case nir_intrinsic_bindless_image_store:
      break;
   case nir_intrinsic_deref_atomic:
   case nir_intrinsic_deref_atomic_swap:
   case nir_intrinsic_store_deref: {
      nir_deref_instr *d = nir_src_as_deref(intr->src[0]);
      if (!d || !nir_deref_mode_may_be(d, nir_var_mem_ssbo | nir_var_mem_global | nir_var_image))
         return false;
      atomic = intr->intrinsic != nir_intrinsic_store_deref;
      break;
   }
   default:
      return false;
   }

   if (atomic) {
      b->cursor = nir_before_instr(&intr->instr);
      nir_def_replace(&intr->def, nir_undef(b, intr->def.num_components, intr->def.bit_size));
   } else {
      nir_instr_remove(&intr->instr);
   }
   return true;
}

static void pvr_poly_strip_user_writes(nir_shader *nir)
{
   bool progress = false;
   NIR_PASS(progress, nir, nir_shader_intrinsics_pass, pvr_poly_strip_user_writes_instr, nir_metadata_control_flow,
            NULL);
   if (progress) {
      NIR_PASS(_, nir, nir_opt_dce);
      NIR_PASS(_, nir, nir_opt_dead_cf);
   }
}

static void pvr_poly_mark_invocation_loops(nir_shader *nir, unsigned invocations)
{
   nir_function_impl *impl = nir_shader_get_entrypoint(nir);

   if (invocations <= 1)
      return;
   NIR_PASS(_, nir, nir_lower_vars_to_ssa);
   NIR_PASS(_, nir, nir_opt_copy_prop);
   NIR_PASS(_, nir, nir_opt_constant_folding);
   NIR_PASS(_, nir, nir_opt_dce);
   nir_metadata_require(impl, nir_metadata_loop_analysis, nir_var_all, false);
   foreach_list_typed (nir_cf_node, node, node, &impl->body) {
      if (node->type != nir_cf_node_loop)
         continue;
      nir_loop *loop = nir_cf_node_as_loop(node);
      const nir_loop_info *li = loop->info;
      if (!li || !li->exact_trip_count_known || li->max_trip_count != invocations ||
          (uint64_t)li->instr_cost * invocations > PVR_POLY_UNROLL_CAP)
         continue;
      loop->control = nir_loop_control_unroll;
   }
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

static bool pvr_poly_fs_layer_sysval(nir_builder *b, nir_intrinsic_instr *intr, void *data)
{
   if (intr->intrinsic != nir_intrinsic_load_layer_id)
      return false;
   b->cursor = nir_before_instr(&intr->instr);
   nir_def *v = nir_load_var(b, data);
   nir_def_replace(&intr->def, intr->def.bit_size == 32 ? v : nir_u2uN(b, v, intr->def.bit_size));
   return true;
}

/* the FS's gl_Layer as the render's layer (PVR_POLY_PC_LAYER of the FS's push constants) */
static bool pvr_poly_fs_layer_pc(nir_builder *b, nir_intrinsic_instr *intr, void *data)
{
   if (intr->intrinsic != nir_intrinsic_load_layer_id)
      return false;
   b->cursor = nir_before_instr(&intr->instr);
   nir_def *v = pvr_poly_load_pc(b, 32, PVR_POLY_PC_LAYER);
   nir_def_replace(&intr->def, intr->def.bit_size == 32 ? v : nir_u2uN(b, v, intr->def.bit_size));
   return true;
}

/*
 * apple-g4p (2026-12-03): the FS's gl_Layer. The A8 has no render target arrays (pco's RENDER_TGT_ID special register
 * has no A8 form; pco_nir.c folds load_layer_id to 0), so a layered GS draws one layer a render (layered replay,
 * PVR_POLY_PC_LAYER). The rast VS (output variables, after pvr_poly_rast_store_to_var) stores its gl_Layer value
 * a second time to a free VAR slot as a flat int, and the FS (variables, before pco_preprocess_nir) reads that
 * input instead of the system value: linked and allocated as any flat varying (pvr_alloc_vs/fs_varyings). A rast VS
 * without a gl_Layer store leaves the FS's 0 (the spec's value then). Returns the slot, VARYING_SLOT_MAX if none.
 */
static bool pvr_poly_reads_layer_id(nir_shader *fs)
{
   nir_foreach_block (block, nir_shader_get_entrypoint(fs)) {
      nir_foreach_instr (instr, block) {
         if (instr->type == nir_instr_type_intrinsic &&
             nir_instr_as_intrinsic(instr)->intrinsic == nir_intrinsic_load_layer_id)
            return true;
      }
   }
   return false;
}

gl_varying_slot pvr_poly_link_fs_layer(nir_shader *rast, nir_shader *fs)
{
   /* a scan, not nir_shader_gather_info: an FS without gl_Layer is left exactly as it was */
   if (!nir_find_variable_with_location(fs, nir_var_system_value, SYSTEM_VALUE_LAYER_ID) &&
       !BITSET_TEST(fs->info.system_values_read, SYSTEM_VALUE_LAYER_ID) && !pvr_poly_reads_layer_id(fs))
      return VARYING_SLOT_MAX;
   const bool dbg = g4p_opt(LAYERDBG) != NULL;
   /*
    * 2026-12-07: the FS reads the render's layer from its own push constants (PVR_POLY_PC_LAYER, rewritten before
    * each replayed render as the rast VS's): a layered GS draws one layer a render, so the FS's gl_Layer is that
    * render's. The flat int varying (G4P_FSLAYERVAR=1, below) read wrong values in a pattern of 4x4 pixel blocks
    * (st_pbo's layered uploads: wrong where y > x within a block or block row > block column, from the upload's
    * origin), although the rast VS stored the exact layer; not root-caused (the flat int transport of this pipeline:
    * a high / low float pair, apple_split_int_flat). Costs the FS the push constants up to PVR_POLY_PC_LAYER in
    * shared registers.
    */
   if (!g4p_opt(FSLAYERVAR)) {
      NIR_PASS(_, fs, nir_lower_system_values);
      NIR_PASS(_, fs, nir_shader_intrinsics_pass, pvr_poly_fs_layer_pc, nir_metadata_control_flow, NULL);
      nir_shader_gather_info(fs, nir_shader_get_entrypoint(fs));
      return VARYING_SLOT_MAX;
   }

   nir_function_impl *impl = nir_shader_get_entrypoint(rast);
   nir_intrinsic_instr *store = NULL;
   nir_foreach_block (block, impl) {
      nir_foreach_instr (instr, block) {
         if (instr->type != nir_instr_type_intrinsic)
            continue;
         nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
         if (intr->intrinsic != nir_intrinsic_store_deref)
            continue;
         nir_variable *var = nir_deref_instr_get_variable(nir_src_as_deref(intr->src[0]));
         if (!var || var->data.mode != nir_var_shader_out || var->data.location != VARYING_SLOT_LAYER)
            continue;
         if (store || intr->src[1].ssa->num_components != 1 || !(nir_intrinsic_write_mask(intr) & 1)) {
            if (dbg)
               mesa_loge("g4p layers: FS gl_Layer not linked: rast VS layer store %s, %u components, mask %x",
                         store ? "not the only one" : "first", intr->src[1].ssa->num_components,
                         nir_intrinsic_write_mask(intr));
            return VARYING_SLOT_MAX; /* not poly's single scalar store: the FS keeps 0 */
         }
         store = intr;
      }
   }
   if (!store) {
      if (dbg)
         mesa_loge("g4p layers: FS gl_Layer not linked: no rast VS layer store");
      return VARYING_SLOT_MAX;
   }

   const gl_varying_slot slot = pvr_poly_primitive_id_slot(rast->info.outputs_written | fs->info.inputs_read);
   if (slot == VARYING_SLOT_MAX) {
      if (dbg)
         mesa_loge("g4p layers: FS gl_Layer not linked: no free varying slot");
      return VARYING_SLOT_MAX;
   }
   if (dbg)
      mesa_loge("g4p layers: FS gl_Layer linked at varying slot %u", slot);

   nir_variable *out = nir_variable_create(rast, nir_var_shader_out, glsl_int_type(), "poly_layer");
   out->data.location = slot;
   out->data.interpolation = INTERP_MODE_FLAT;
   nir_builder b = nir_builder_at(nir_after_instr(&store->instr));
   nir_def *val = store->src[1].ssa;
   nir_store_var(&b, out, val->bit_size == 32 ? val : nir_u2u32(&b, val), 1);
   nir_shader_gather_info(rast, impl);

   nir_variable *in = nir_create_variable_with_location(fs, nir_var_shader_in, slot, glsl_int_type());
   in->data.interpolation = INTERP_MODE_FLAT;
   NIR_PASS(_, fs, nir_lower_system_values);
   NIR_PASS(_, fs, nir_shader_intrinsics_pass, pvr_poly_fs_layer_sysval, nir_metadata_control_flow, in);
   nir_shader_gather_info(fs, nir_shader_get_entrypoint(fs));
   return slot;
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
      if (v->data.location != (int)loc || !glsl_type_is_vector_or_scalar(v->type) || v->data.compact ||
          glsl_type_is_64bit(v->type)) /* the stores are its 32-bit halves: poly_out */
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

/* a slot whose variables leave component @comp out: nothing reads it (a pass-through GS copies whole slots) */
static bool pvr_poly_rast_comp_unused(const struct pvr_poly_rast_vars *rv, gl_varying_slot loc, unsigned comp)
{
   bool declared = false;

   if (loc == rv->prim_id_slot)
      return false;
   for (unsigned i = 0; i < rv->n; i++) {
      const nir_variable *v = rv->gs_vars[i];
      if (v->data.location != (int)loc || !glsl_type_is_vector_or_scalar(v->type) || v->data.compact ||
          glsl_type_is_64bit(v->type)) /* the stores are its 32-bit halves: poly_out */
         continue;
      if (comp >= v->data.location_frac && comp < v->data.location_frac + glsl_get_components(v->type))
         return false;
      declared = true;
   }
   return declared;
}

static bool pvr_poly_rast_store_to_var(nir_builder *b, nir_intrinsic_instr *intr, void *data)
{
   struct pvr_poly_rast_vars *rv = data;

   if (intr->intrinsic != nir_intrinsic_store_output)
      return false;
   const nir_io_semantics sem = nir_intrinsic_io_semantics(intr);
   const unsigned comp = nir_intrinsic_component(intr);
   const gl_varying_slot loc = sem.location + nir_src_as_uint(intr->src[1]);
   nir_def *val = intr->src[0].ssa;
   unsigned todo = nir_intrinsic_write_mask(intr) & BITFIELD_MASK(val->num_components);

   b->cursor = nir_before_instr(&intr->instr);
   nir_def *undef = nir_undef(b, 1, val->bit_size);
   /*
    * 2026-12-23: a slot can hold several variables (Zink splits a packed varying into scalars, .x .y .z): the store
    * goes to each one it covers. Only the first component's was written (tessellation.user_defined_io: images black)
    */
   while (todo) {
      const unsigned first = ffs(todo) - 1;
      if (pvr_poly_rast_comp_unused(rv, loc, comp + first)) {
         todo &= ~BITFIELD_BIT(first);
         continue;
      }
      nir_variable *var = pvr_poly_rast_var(b->shader, rv, loc, comp + first, nir_intrinsic_src_type(intr));
      const unsigned vcomps = glsl_get_components(var->type), frac = var->data.location_frac;
      nir_def *c[NIR_MAX_VEC_COMPONENTS];
      unsigned wm = 0;

      for (unsigned i = 0; i < vcomps; i++) {
         const int src = (int)(frac + i) - (int)comp;
         const bool has = src >= 0 && src < val->num_components && (todo & BITFIELD_BIT(src));
         c[i] = has ? nir_channel(b, val, src) : undef;
         if (has) {
            wm |= BITFIELD_BIT(i);
            todo &= ~BITFIELD_BIT(src);
         }
      }
      todo &= ~BITFIELD_BIT(first); /* a system output's scalar takes no more than its component */
      if (!wm)
         continue;
      nir_def *v = vcomps == 1 ? c[0] : nir_vec(b, c, vcomps);
      if (glsl_get_base_type(var->type) == GLSL_TYPE_BOOL)
         v = nir_ine_imm(b, v, 0);
      nir_store_deref(b, nir_build_deref_var(b, var), v, wm);
   }
   nir_instr_remove(&intr->instr);
   return true;
}

/*
 * apple-g4p (2026-12-02, M4): layered GS output. The A8 has no render target arrays (no gs_rta_support): a render
 * draws one layer. A rast VS writing gl_Layer moves the vertices of primitives for other layers out of the clip volume
 * (x = -2w: every vertex outside the same plane, the primitive is rejected), the layer drawn being PVR_POLY_PC_LAYER
 * (0 until a render per layer exists: layer 0 then holds its own primitives only, not every layer's). gl_Layer is a
 * per-primitive value written alike for each vertex of a primitive (the provoking one's counts), so each vertex's own
 * value decides. The stores are poly's unconditional ones at the end of the program (store_output intrinsics).
 */
static bool pvr_poly_cull_other(nir_shader *nir, gl_varying_slot slot, unsigned pc, bool remove_store)
{
   nir_function_impl *impl = nir_shader_get_entrypoint(nir);
   nir_intrinsic_instr *layer = NULL, *pos[4] = { NULL };
   unsigned npos = 0;

   nir_foreach_block (block, impl) {
      nir_foreach_instr (instr, block) {
         if (instr->type != nir_instr_type_intrinsic)
            continue;
         nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
         if (intr->intrinsic != nir_intrinsic_store_output || !nir_src_is_const(intr->src[1]))
            continue;
         const gl_varying_slot loc = nir_intrinsic_io_semantics(intr).location + nir_src_as_uint(intr->src[1]);
         if (loc == slot) {
            if (layer)
               return false; /* more than one store: not poly's form */
            layer = intr;
         } else if (loc == VARYING_SLOT_POS) {
            if (npos == ARRAY_SIZE(pos))
               return false;
            pos[npos++] = intr;
         }
      }
   }
   if (!layer || !npos || layer->src[0].ssa->num_components != 1 || nir_intrinsic_component(layer) != 0)
      return false;
   for (unsigned i = 0; i < npos; i++) {
      if (pos[i]->instr.block != layer->instr.block || pos[i]->src[0].ssa->bit_size != 32)
         return false;
   }

   nir_builder b = nir_builder_create(impl);
   b.cursor = nir_after_instr(&layer->instr);
   nir_def *same = nir_ieq(&b, layer->src[0].ssa, pvr_poly_load_pc(&b, 32, pc));
   for (unsigned i = 0; i < npos; i++) {
      nir_intrinsic_instr *st = pos[i];
      const unsigned comp0 = nir_intrinsic_component(st);
      nir_def *v = st->src[0].ssa;
      nir_def *c[4];

      /* after the layer's store, so both values are there */
      nir_instr_move(b.cursor, &st->instr);
      b.cursor = nir_before_instr(&st->instr);
      for (unsigned k = 0; k < v->num_components; k++) {
         const unsigned comp = comp0 + k;
         nir_def *out = comp == 0 ? nir_imm_float(&b, -2.0f) : comp == 3 ? nir_imm_float(&b, 1.0f)
                                                                        : nir_imm_float(&b, 0.0f);
         c[k] = nir_bcsel(&b, same, nir_channel(&b, v, k), out);
      }
      nir_src_rewrite(&st->src[0], nir_vec(&b, c, v->num_components));
      b.cursor = nir_after_instr(&st->instr);
   }
   /* the A8's TA takes no viewport target from the vertex: the value only selects the primitives drawn */
   if (remove_store)
      nir_instr_remove(&layer->instr);
   nir_progress(true, impl, nir_metadata_control_flow);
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

/*
 * apple-g4p (2026-12-04, M6): a passthrough GS (poly_nir_passthrough_gs, as honeykrisp binds one for transform
 * feedback) behind a TES that writes memory: the TES then runs as compute (tes-compute, the tessellation + GS path),
 * where atomics and stores work, instead of as the rast VS (vertex-stage atomics are not encodable on the A8; the
 * TES of tessellation.invariance.one_minus_tess_coord_component counts with one). The TES may run more than once per
 * tessellated vertex, which Vulkan allows.
 */
static nir_shader *pvr_poly_passthrough_gs_for(nir_shader *tes, const nir_shader *tcs)
{
   nir_shader_gather_info(tes, nir_shader_get_entrypoint(tes));
   const struct shader_info *a = &tes->info, *c = tcs ? &tcs->info : &tes->info;
   const enum tess_primitive_mode mode =
      a->tess._primitive_mode != TESS_PRIMITIVE_UNSPECIFIED ? a->tess._primitive_mode : c->tess._primitive_mode;
   /* 2026-12-23: the TES's transform feedback becomes the pass-through GS's (the TES as the rast VS captures nothing) */
   const unsigned xfb_outputs = tes->xfb_info ? tes->xfb_info->output_count : 0;
   const size_t key_size = MAX2(poly_passthrough_gs_key_size(xfb_outputs), sizeof(struct poly_passthrough_gs_key));
   struct poly_passthrough_gs_key *key = rzalloc_size(tes, key_size);
   if (xfb_outputs) {
      memcpy(&key->xfb_info, tes->xfb_info, nir_xfb_info_size(xfb_outputs));
      static_assert(sizeof(key->xfb_stride) == sizeof(tes->info.xfb_stride), "strides");
      memcpy(key->xfb_stride, tes->info.xfb_stride, sizeof(key->xfb_stride));
   }

   key->prim = a->tess.point_mode || c->tess.point_mode ? MESA_PRIM_POINTS
               : mode == TESS_PRIMITIVE_ISOLINES        ? MESA_PRIM_LINES
                                                        : MESA_PRIM_TRIANGLES;
   key->outputs = tes->info.outputs_written;
   key->clip_distance_array_size = tes->info.clip_distance_array_size;
   key->cull_distance_array_size = tes->info.cull_distance_array_size;
   for (unsigned i = 0; i < NUM_TOTAL_VARYING_SLOTS; i++) {
      const unsigned n = i == VARYING_SLOT_TESS_LEVEL_OUTER || i == VARYING_SLOT_TESS_LEVEL_INNER ||
                               i == VARYING_SLOT_BOUNDING_BOX1
                            ? 4
                            : nir_slot_num_components(i, MESA_SHADER_VERTEX);
      key->output_components[i] = n ? n : 4;
      key->output_types[i] = nir_type_uint32;
   }
   /* the TES variables' types per slot (their clones go on the GS below: a store's type must match its variable's) */
   nir_foreach_shader_out_variable (var, tes) {
      const struct glsl_type *t = glsl_without_array(var->type);
      if (var->data.location < 0 || glsl_get_bit_size(t) != 32)
         continue;
      const nir_alu_type at = nir_get_nir_type_for_glsl_base_type(glsl_get_base_type(t));
      const unsigned slots = glsl_count_attribute_slots(var->type, false);
      for (unsigned k = 0; k < slots && var->data.location + k < NUM_TOTAL_VARYING_SLOTS; k++)
         key->output_types[var->data.location + k] = at;
   }

   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_GEOMETRY, tes->options, "passthrough gs");
   poly_nir_passthrough_gs(&b, key);
   b.shader->info.next_stage = MESA_SHADER_FRAGMENT;
   /*
    * the TES's output variables (types, locations, interpolation) on the GS: the rast VS's outputs are made from the
    * GS's variables (pvr_poly_rast_vars); without them the FS's inputs matched nothing and read 0
    * (tessellation.user_defined_io: every image black)
    */
   nir_foreach_shader_out_variable (var, tes)
      nir_shader_add_variable(b.shader, nir_variable_clone(var, b.shader));
   return b.shader;
}

/* a pass-through GS's gl_PrimitiveID input as the GS's own gl_PrimitiveIDIn */
static bool pvr_poly_primid_in(nir_builder *b, nir_intrinsic_instr *intr, void *data)
{
   if (intr->intrinsic != nir_intrinsic_load_per_vertex_input ||
       nir_intrinsic_io_semantics(intr).location != *(const gl_varying_slot *)data)
      return false;
   b->cursor = nir_before_instr(&intr->instr);
   nir_def *id = nir_load_primitive_id(b);
   nir_def *c[NIR_MAX_VEC_COMPONENTS];
   for (unsigned i = 0; i < intr->def.num_components; i++)
      c[i] = i ? nir_imm_int(b, 0) : id;
   nir_def_replace(&intr->def, nir_vec(b, c, intr->def.num_components));
   return true;
}

/*
 * apple-g4p (2026-12-07): the pass-through GS behind a VS whose pipeline's FS reads gl_PrimitiveID (no GS in the
 * pipeline, the A8 TA has no primitive ID): the VS's outputs copied, gl_PrimitiveIDIn written to a free user slot
 * as a flat uint, and the FS's gl_PrimitiveID moved to that slot (the emulation's own gl_PrimitiveID output, slot
 * moved by pvr_poly_rast_vars, was dropped before the FS: nothing drawn). NULL if no slot is free.
 * @prim: the input primitive (points, lines or triangles: strips and fans are decomposed by the emulation).
 */
nir_shader *pvr_poly_vs_primid_gs(nir_shader *vs, nir_shader *fs, enum mesa_prim prim)
{
   nir_shader_gather_info(fs, nir_shader_get_entrypoint(fs));
   /* a free user slot (as a GS's own flat varying, which links and iterates like any: tools/glperf/gsflatprobe) */
   const gl_varying_slot slot = pvr_poly_primitive_id_slot(vs->info.outputs_written | fs->info.inputs_read);
   if (slot == VARYING_SLOT_MAX)
      return NULL;
   nir_shader_gather_info(vs, nir_shader_get_entrypoint(vs));
   const size_t key_size = poly_passthrough_gs_key_size(0);
   struct poly_passthrough_gs_key *key = rzalloc_size(vs, key_size);

   key->prim = prim;
   key->outputs = (vs->info.outputs_written & ~VARYING_BIT_PRIMITIVE_ID) | BITFIELD64_BIT(slot);
   key->clip_distance_array_size = vs->info.clip_distance_array_size;
   key->cull_distance_array_size = vs->info.cull_distance_array_size;
   for (unsigned i = 0; i < NUM_TOTAL_VARYING_SLOTS; i++) {
      /* the tessellation levels / bounding box (nir_slot_num_components asserts there outside the TCS) */
      const unsigned n = i == VARYING_SLOT_TESS_LEVEL_OUTER || i == VARYING_SLOT_TESS_LEVEL_INNER ||
                               i == VARYING_SLOT_BOUNDING_BOX0 || i == VARYING_SLOT_BOUNDING_BOX1
                            ? 4
                            : nir_slot_num_components(i, MESA_SHADER_VERTEX);
      key->output_components[i] = n ? n : 4;
      key->output_types[i] = nir_type_uint32;
   }
   key->output_components[slot] = 1;
   nir_foreach_shader_out_variable (var, vs) {
      const struct glsl_type *t = glsl_without_array(var->type);
      if (var->data.location < 0 || glsl_get_bit_size(t) != 32)
         continue;
      const nir_alu_type at = nir_get_nir_type_for_glsl_base_type(glsl_get_base_type(t));
      const unsigned slots = glsl_count_attribute_slots(var->type, false);
      for (unsigned k = 0; k < slots && var->data.location + k < NUM_TOTAL_VARYING_SLOTS; k++)
         key->output_types[var->data.location + k] = at;
   }

   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_GEOMETRY, vs->options, "passthrough gs (primitive id)");
   poly_nir_passthrough_gs(&b, key);
   b.shader->info.next_stage = MESA_SHADER_FRAGMENT;
   gl_varying_slot sl = slot;
   nir_shader_intrinsics_pass(b.shader, pvr_poly_primid_in, nir_metadata_control_flow, &sl);
   b.shader->info.inputs_read &= ~BITFIELD64_BIT(slot);
   BITSET_SET(b.shader->info.system_values_read, SYSTEM_VALUE_PRIMITIVE_ID);
   nir_foreach_shader_out_variable (var, vs)
      nir_shader_add_variable(b.shader, nir_variable_clone(var, b.shader));
   nir_variable *pid = nir_variable_create(b.shader, nir_var_shader_out, glsl_uint_type(), "poly_primitive_id");
   pid->data.location = slot;
   pid->data.interpolation = INTERP_MODE_FLAT;
   /* the FS's gl_PrimitiveID reads that slot */
   pvr_poly_lower_fs_primitive_id(fs, slot);
   return b.shader;
}

__thread bool pvr_poly_force_tes_passthrough;

unsigned pvr_poly_build_variants(nir_shader *stages[MESA_SHADER_STAGES],
                                 const struct vk_graphics_pipeline_state *state,
                                 struct pvr_poly_variant out[PVR_POLY_MAX_VARIANTS],
                                 struct pvr_poly_build_info *info)
{
   nir_shader *vs = stages[MESA_SHADER_VERTEX];
   nir_shader *tcs = stages[MESA_SHADER_TESS_CTRL];
   nir_shader *tes = stages[MESA_SHADER_TESS_EVAL];
   nir_shader *gs = stages[MESA_SHADER_GEOMETRY];
   /* 2026-12-07: pvr_poly_vs_primid_gs's GS is one too (store_output form: its variables only describe) */
   bool gs_passthrough = gs && gs->info.name && !strncmp(gs->info.name, "passthrough gs", 14);
   unsigned n = 0;
   /*
    * 2026-12-05: Vulkan lets the TCS declare the tessellation modes instead of the TES; poly's TES lowering reads
    * them from the TES (gl_TessCoord.z for triangles, points): the TCS's where the TES leaves them unspecified
    * (tessellation.tesscoord.*_execution_mode_in_tesc)
    */
   if (tcs && tes) {
      struct shader_info *t = &tes->info;
      const struct shader_info *c = &tcs->info;
      if (t->tess._primitive_mode == TESS_PRIMITIVE_UNSPECIFIED)
         t->tess._primitive_mode = c->tess._primitive_mode;
      if (t->tess.spacing == TESS_SPACING_UNSPECIFIED)
         t->tess.spacing = c->tess.spacing;
      t->tess.ccw |= c->tess.ccw;
      t->tess.point_mode |= c->tess.point_mode;
   }
   struct pvr_poly_static_state st = { -1, -1, false, 0 };

   if (tes && !gs) {
      nir_shader_gather_info(tes, nir_shader_get_entrypoint(tes));
      /* G4P_TESPASSALL=1 (test): the passthrough GS behind every TES */
      if (tes->info.writes_memory || tes->xfb_info || pvr_poly_force_tes_passthrough || g4p_opt(TESPASSALL)) {
         gs = pvr_poly_passthrough_gs_for(tes, tcs);
         gs_passthrough = true;
         if (g4p_opt(POLYDBG) || g4p_opt(WSIDBG))
            mesa_loge("g4p poly: the TES writes memory or captures: a passthrough GS behind it (TES as compute)");
      }
   }

   if (state && state->ia && !BITSET_TEST(state->dynamic, MESA_VK_DYNAMIC_IA_PRIMITIVE_TOPOLOGY)) {
      st.topology = vk_topology_to_mesa(state->ia->primitive_topology);
      /*
       * 2026-12-27: an indexed draw with primitive restart is drawn as a list (pvr_apple_poly_unroll_restart): the
       * topology is the draw's then (geometry.*.primitive_id_in_restarted: the list was assembled as a line strip)
       */
      if ((state->ia->primitive_restart_enable ||
           BITSET_TEST(state->dynamic, MESA_VK_DYNAMIC_IA_PRIMITIVE_RESTART_ENABLE)) &&
          u_decomposed_prim((enum mesa_prim)st.topology) != (enum mesa_prim)st.topology)
         st.topology = -1;
   }
   if (state && state->rs && !BITSET_TEST(state->dynamic, MESA_VK_DYNAMIC_RS_PROVOKING_VERTEX))
      st.provoking_last = state->rs->provoking_vertex == VK_PROVOKING_VERTEX_MODE_LAST_VERTEX_EXT;
   /* after tessellation the GS's input is the tessellator's output primitive, not the draw's patch list */
   if (tes && gs) {
      const struct shader_info *a = &tes->info, *c = tcs ? &tcs->info : &tes->info;
      const enum tess_primitive_mode mode =
         a->tess._primitive_mode != TESS_PRIMITIVE_UNSPECIFIED ? a->tess._primitive_mode : c->tess._primitive_mode;
      st.topology = a->tess.point_mode || c->tess.point_mode ? MESA_PRIM_POINTS
                    : mode == TESS_PRIMITIVE_ISOLINES        ? MESA_PRIM_LINES
                                                             : MESA_PRIM_TRIANGLES;
   }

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
      if (gs && !tes) {
         st.vs_outputs_known = true;
         st.vs_outputs = vs->info.outputs_written;
      }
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

      if (info && tes) {
         nir_shader_gather_info(tcs, nir_shader_get_entrypoint(tcs));
         info->has_tess = true;
         info->tess_gs = gs != NULL;
         info->tcs_out_patch_size = wg;
         info->tcs_stride_B = poly_tcs_output_stride(tcs);
         info->tcs_patch_constants = util_last_bit(tcs->info.patch_outputs_written);
         info->tcs_per_vertex_outputs = poly_tcs_per_vertex_outputs(tcs);
         const struct shader_info *a = &tes->info, *c = &tcs->info;
         info->tess_primitive = a->tess._primitive_mode != TESS_PRIMITIVE_UNSPECIFIED ? a->tess._primitive_mode
                                                                                       : c->tess._primitive_mode;
         info->tess_spacing = a->tess.spacing != TESS_SPACING_UNSPECIFIED ? a->tess.spacing : c->tess.spacing;
         info->tess_ccw = a->tess.ccw || c->tess.ccw;
         info->tess_points = a->tess.point_mode || c->tess.point_mode;
      }
      pvr_poly_lower_io(tcs);
      NIR_PASS(_, tcs, poly_nir_lower_tcs, true);
      pvr_poly_make_compute(tcs, wg);
      pvr_poly_finish(tcs);
      out[n++] = (struct pvr_poly_variant){ "tcs", tcs };
   }

   if (tes) {
      /* copies of the TES's output variables, for the TES as the rast VS (no GS) */
      struct pvr_poly_rast_vars *trv = info && !gs ? rzalloc(tes, struct pvr_poly_rast_vars) : NULL;
      if (trv) {
         nir_foreach_shader_out_variable (var, tes) {
            if (trv->n < ARRAY_SIZE(trv->gs_vars))
               trv->gs_vars[trv->n++] = nir_variable_clone(var, tes);
         }
      }
      pvr_poly_lower_io(tes);
      if (gs) {
         /* poly writes gl_PrimitiveID (the patch) for the GS only when it knows a GS follows */
         tes->info.next_stage = MESA_SHADER_GEOMETRY;
         NIR_PASS(_, tes, poly_nir_lower_tes, false);
         /* the mask poly_nir_lower_vs_before_gs lays the GS's input buffer out by (as the VS's before a GS) */
         nir_shader_gather_info(tes, nir_shader_get_entrypoint(tes));
         if (info)
            info->tes_outputs = tes->info.outputs_written;
         NIR_PASS(_, tes, poly_nir_lower_vs_before_gs);
         NIR_PASS(_, tes, nir_shader_intrinsics_pass, pvr_poly_lower_compute_vs_ids, nir_metadata_control_flow, NULL);
         pvr_poly_make_compute(tes, 1);
         pvr_poly_finish(tes);
         out[n++] = (struct pvr_poly_variant){ "tes-compute", tes };
      } else {
         NIR_PASS(_, tes, poly_nir_lower_tes, true);
         const gl_varying_slot slot = pvr_poly_primitive_id_slot(tes->info.outputs_written);
         const bool writes_prim_id = (tes->info.outputs_written & VARYING_BIT_PRIMITIVE_ID) && slot != VARYING_SLOT_MAX;
         pvr_poly_move_primitive_id_output(tes, slot);
         NIR_PASS(_, tes, nir_recompute_io_bases, nir_var_shader_out);
         pvr_poly_finish(tes);
         /* M6: the TES as the pipeline's vertex shader: its outputs back to variables, as the GS's rast VS */
         if (trv) {
            trv->prim_id_slot = writes_prim_id ? slot : VARYING_SLOT_MAX;
            NIR_PASS(_, tes, nir_shader_intrinsics_pass, pvr_poly_rast_store_to_var, nir_metadata_control_flow, trv);
            nir_shader_gather_info(tes, nir_shader_get_entrypoint(tes));
            info->prim_id_slot = trv->prim_id_slot;
            info->rast_outputs_unmatched = trv->unmatched;
         }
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
      /*
       * 2026-12-05: the passthrough GS writes its outputs with store_output; the TES's variables on it only describe
       * the rast VS's outputs (rv above). Left on the shader, output lowering copied them (never written: undefined)
       * over the stored values at every vertex: the rast VS's position and varyings were undefined
       * (tessellation.user_defined_io, primitive_discard: nothing drawn)
       */
      if (gs_passthrough) {
         nir_foreach_shader_out_variable_safe (var, gs)
            exec_node_remove(&var->node);
      }

      const unsigned invocations = gs->info.gs.invocations;

      /*
       * apple-g4p (2026-12-03): GS transform feedback is counted on the CPU (as the vertex shader's): stream 0's
       * primitives per input primitive, from a copy simplified as poly_nir_lower_gs does before it counts
       */
      if (info) {
         info->xfb_static_prims = -1;
         if (gs->xfb_info) {
            nir_shader *c = nir_shader_clone(NULL, gs);
            bool progress;
            int prims = -1;
            do {
               progress = false;
               NIR_PASS(progress, c, nir_lower_var_copies);
               NIR_PASS(progress, c, nir_lower_variable_initializers, nir_var_shader_temp);
               NIR_PASS(progress, c, nir_lower_vars_to_ssa);
               NIR_PASS(progress, c, nir_opt_copy_prop);
               NIR_PASS(progress, c, nir_opt_constant_folding);
               NIR_PASS(progress, c, nir_opt_algebraic);
               NIR_PASS(progress, c, nir_opt_cse);
               NIR_PASS(progress, c, nir_opt_dead_cf);
               NIR_PASS(progress, c, nir_opt_dce);
               NIR_PASS(progress, c, nir_opt_loop_unroll);
            } while (progress);
            /*
             * straight-line emits only (after unrolling; 2026-12-25: ifs and loops without any are fine): walk the emits
             * and EndPrimitives in order; a strip of k vertices is max(0, k - (n - 1)) primitives (points: k), the
             * shader's end closes the last one
             */
            nir_function_impl *ci = nir_shader_get_entrypoint(c);
            const unsigned n = mesa_vertices_per_prim(gs->info.gs.output_primitive);
            bool nested = false;
            nir_foreach_block (blk, ci) {
               nir_foreach_instr (instr, blk) {
                  if (instr->type != nir_instr_type_intrinsic || blk->cf_node.parent == &ci->cf_node)
                     continue;
                  const nir_intrinsic_op op = nir_instr_as_intrinsic(instr)->intrinsic;
                  nested |= op == nir_intrinsic_emit_vertex || op == nir_intrinsic_end_primitive;
               }
            }
            if (!nested) {
               int k = 0;
               prims = 0;
               nir_foreach_block (blk, ci) {
                  nir_foreach_instr (instr, blk) {
                     if (instr->type != nir_instr_type_intrinsic)
                        continue;
                     nir_intrinsic_instr *in = nir_instr_as_intrinsic(instr);
                     if (in->intrinsic == nir_intrinsic_emit_vertex && !nir_intrinsic_stream_id(in))
                        k++;
                     else if (in->intrinsic == nir_intrinsic_end_primitive && !nir_intrinsic_stream_id(in)) {
                        prims += k >= (int)n ? k - ((int)n - 1) : 0;
                        k = 0;
                     }
                  }
               }
               prims += k >= (int)n ? k - ((int)n - 1) : 0;
            }
            ralloc_free(c);
            if (g4p_opt(POLYDBG))
               mesa_loge("g4p poly: GS xfb: %d primitives per invocation (invocations %u, streams %#x)", prims,
                         invocations, gs->info.gs.active_stream_mask);
            /* one stream (all emits counted together); every invocation emits the same */
            info->xfb_stream0 = !(gs->info.gs.active_stream_mask & ~1u);
            info->xfb_static_prims = info->xfb_stream0 && prims >= 0 ? prims * (int)invocations : -1;
            info->xfb_vpp = mesa_vertices_per_prim(gs->info.gs.output_primitive);
            info->xfb_buffers = gs->xfb_info->buffers_written;
            for (unsigned i = 0; i < 4; i++)
               info->xfb_stride[i] = gs->xfb_info->buffers[i].stride;
         }
      }

      pvr_poly_lower_io(gs);
      const unsigned gs_atomic_results = pvr_poly_pass_atomic_results(gs);
      /* 2026-12-26: gl_PrimitiveIDIn is then the patch the TES stored, not the tessellated primitive's number */
      if (tes)
         gs->info.prev_stage = MESA_SHADER_TESS_EVAL;
      NIR_PASS(_, gs, poly_nir_lower_gs, &count, &rast, &pre, &gs_info);

      pvr_poly_make_compute(gs, 1);
      pvr_poly_fold_static_state(gs, &st);
      pvr_poly_finish(gs);
      out[n++] = (struct pvr_poly_variant){ "gs-main", gs };
      if (info) {
         info->gs = gs_info;
         info->has_gs = true;
         info->gs_atomic_results = gs_atomic_results;
         info->gs_main_empty = pvr_poly_impl_empty(gs);
         info->prim_id_slot = VARYING_SLOT_MAX;
      }

      if (count) {
         if (!g4p_opt(GSKEEPWRITES))
            pvr_poly_strip_user_writes(count);
         pvr_poly_make_compute(count, 1);
         pvr_poly_fold_static_state(count, &st);
         pvr_poly_finish(count);
         out[n++] = (struct pvr_poly_variant){ "gs-count", count };
      }
      if (pre) {
         pvr_poly_fold_static_state(pre, &st);
         pvr_poly_finish(pre);
         out[n++] = (struct pvr_poly_variant){ "gs-pre", pre };
      }
      if (rast) {
         const gl_varying_slot slot = pvr_poly_primitive_id_slot(rast->info.outputs_written);
         const bool writes_prim_id = (rast->info.outputs_written & VARYING_BIT_PRIMITIVE_ID) && slot != VARYING_SLOT_MAX;

         if (!g4p_opt(GSKEEPWRITES))
            pvr_poly_strip_user_writes(rast);
         pvr_poly_move_primitive_id_output(rast, slot);
         NIR_PASS(_, rast, nir_recompute_io_bases, nir_var_shader_out);
         pvr_poly_fold_static_state(rast, &st);
         pvr_poly_finish(rast);
         pvr_poly_mark_invocation_loops(rast, invocations);
         {
            /*
             * 2026-12-26: the layer's own store goes too, as the viewport's below: with it only the draw's last
             * triangle came out (renderpasses multisample_resolve layers_3 / _6: layers past 0 empty). The FS has
             * the layer from its push constants; only the varying form (G4P_FSLAYERVAR=1) copies the store.
             * G4P_LAYERSTORE=1: kept (old).
             */
            const bool layered = pvr_poly_cull_other(rast, VARYING_SLOT_LAYER, PVR_POLY_PC_LAYER,
                                                     !g4p_opt(LAYERSTORE) && !g4p_opt(FSLAYERVAR));
            const bool viewport = pvr_poly_cull_other(rast, VARYING_SLOT_VIEWPORT, PVR_POLY_PC_VIEWPORT, true);
            if (info) {
               info->rast_layered = layered;
               info->rast_viewport = viewport;
            }
         }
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
