/*
 * Copyright © 2026 Jeroen Trappers
 * SPDX-License-Identifier: MIT
 */

/*
 * apple-g4p (2026-12-06): software double precision for shaderFloat64 (the A8 has no FP64): Mesa's float64.glsl
 * library (as anv's fp64 emulation, anv_util.c) as NIR, once a process, and nir_lower_doubles in full-software mode.
 */

#include "pvr_fp64.h"
#include "common/pvr_apple_options.h"

#include "pco/pco.h"

#include "compiler/spirv/nir_spirv.h"
#include "spirv_info.h"
#include "nir/nir.h"
#include "nir/nir_builder.h"
#include "util/simple_mtx.h"
#include "pvr_float64_spv.h"

/* every op in software: the library's functions, and the ops it has none for (rcp, rsq, div, ...) expanded */
#define PVR_FP64_OPTIONS                                                                                                \
   (nir_lower_drcp | nir_lower_dsqrt | nir_lower_drsq | nir_lower_dtrunc | nir_lower_dfloor | nir_lower_dceil |         \
    nir_lower_dfract | nir_lower_dround_even | nir_lower_dmod | nir_lower_dsub | nir_lower_ddiv | nir_lower_dsign |      \
    nir_lower_dminmax | nir_lower_dsat | nir_lower_fp64_full_software)

static simple_mtx_t pvr_fp64_mtx = SIMPLE_MTX_INITIALIZER;
static nir_shader *pvr_fp64_nir;

static nir_shader *pvr_fp64_library(const nir_shader_compiler_options *options)
{
   simple_mtx_lock(&pvr_fp64_mtx);
   if (!pvr_fp64_nir) {
      const struct spirv_capabilities caps = {
         .Addresses = true,
         .Float64 = true,
         .Int8 = true,
         .Int16 = true,
         .Int64 = true,
         .Shader = true,
      };
      const struct spirv_to_nir_options spirv_options = {
         .capabilities = &caps,
         .environment = NIR_SPIRV_VULKAN,
         .create_library = true,
      };
      nir_shader *nir = spirv_to_nir(pvr_float64_spv_source, sizeof(pvr_float64_spv_source) / 4, NULL,
                                     MESA_SHADER_VERTEX, "main", &spirv_options, options);
      if (nir) {
         NIR_PASS(_, nir, nir_lower_variable_initializers, nir_var_function_temp);
         NIR_PASS(_, nir, nir_lower_returns);
         NIR_PASS(_, nir, nir_inline_functions);
         nir_sweep(nir);
         pvr_fp64_nir = nir;
      }
   }
   simple_mtx_unlock(&pvr_fp64_mtx);
   return pvr_fp64_nir;
}

static bool pvr_fp64_alu_filter(const nir_instr *instr, const void *data)
{
   if (instr->type != nir_instr_type_alu)
      return false;
   const nir_alu_instr *alu = nir_instr_as_alu(instr);
   if (alu->def.bit_size == 64)
      return true;
   for (unsigned i = 0; i < nir_op_infos[alu->op].num_inputs; i++) {
      if (nir_src_bit_size(alu->src[i].src) == 64)
         return true;
   }
   return false;
}

static bool pvr_fp64_split_ffma(nir_builder *b, nir_alu_instr *alu, UNUSED void *data)
{
   if ((alu->op != nir_op_ffma && alu->op != nir_op_ffma_weak) || alu->def.bit_size != 64)
      return false;
   b->cursor = nir_before_instr(&alu->instr);
   nir_def *m = nir_fmul(b, nir_ssa_for_alu_src(b, alu, 0), nir_ssa_for_alu_src(b, alu, 1));
   nir_def_replace(&alu->def, nir_fadd(b, m, nir_ssa_for_alu_src(b, alu, 2)));
   return true;
}

/*
 * 2026-12-30: a 64-bit multiply by +-2.0 in integer operations (exact in IEEE arithmetic: the exponent + 1; zero and
 * denormals the magnitude shifted left, which carries into the normal range; the largest exponent to inf; inf / NaN
 * unchanged) instead of __fmul64. The GS of interface_matching vert_geom_frag float64 doubles its inputs: six
 * __fmul64 in the rast VS went past the vertex program's 96 homes. G4P_NOFP64MUL2=1: off.
 */
static bool pvr_fp64_mul2(nir_builder *b, nir_alu_instr *alu, void *data)
{
   if (alu->op != nir_op_fmul || alu->def.bit_size != 64 || alu->def.num_components != 1)
      return false;
   unsigned k;
   double c = 0.0;
   for (k = 0; k < 2; k++) {
      if (nir_src_is_const(alu->src[k].src)) {
         c = nir_src_comp_as_float(alu->src[k].src, alu->src[k].swizzle[0]);
         if (c == 2.0 || c == -2.0)
            break;
      }
   }
   if (k == 2)
      return false;
   b->cursor = nir_before_instr(&alu->instr);
   nir_def *x = nir_mov_alu(b, alu->src[1 - k], 1);
   nir_def *lo = nir_unpack_64_2x32_split_x(b, x), *hi = nir_unpack_64_2x32_split_y(b, x);
   if (c < 0.0)
      hi = nir_ixor(b, hi, nir_imm_int(b, (int)0x80000000u));
   nir_def *sign = nir_iand_imm(b, hi, 0x80000000u);
   nir_def *e = nir_iand_imm(b, nir_ushr_imm(b, hi, 20), 0x7ff);
   /* zero / denormal: the 63-bit magnitude << 1 */
   nir_def *dhi = nir_ior(b, sign, nir_ior(b, nir_ishl_imm(b, nir_iand_imm(b, hi, 0x7fffffffu), 1), nir_ushr_imm(b, lo, 31)));
   nir_def *dlo = nir_ishl_imm(b, lo, 1);
   /* normal: exponent + 1; 0x7fe: inf */
   nir_def *nhi = nir_bcsel(b, nir_ieq_imm(b, e, 0x7fe), nir_ior_imm(b, sign, 0x7ff00000u), nir_iadd_imm(b, hi, 0x00100000));
   nir_def *nlo = nir_bcsel(b, nir_ieq_imm(b, e, 0x7fe), nir_imm_int(b, 0), lo);
   nir_def *is_den = nir_ieq_imm(b, e, 0), *is_spec = nir_ieq_imm(b, e, 0x7ff);
   nir_def *rhi = nir_bcsel(b, is_spec, hi, nir_bcsel(b, is_den, dhi, nhi));
   nir_def *rlo = nir_bcsel(b, is_spec, lo, nir_bcsel(b, is_den, dlo, nlo));
   nir_def_replace(&alu->def, nir_pack_64_2x32_split(b, rlo, rhi));
   return true;
}

/*
 * apple-g4p (2027-01-01): conversions between 16-bit floats and doubles through 32 bits: the library's converters take
 * and give 32-bit floats (a float16_t argument was bound through a pointer cast, left as a variable, and its deref
 * reached pco; 16bit_storage uniform_float_16_to_64 / _64_to_16). 64 -> 16 rounds twice.
 */
static bool pvr_fp64_conv16(nir_builder *b, nir_alu_instr *alu, UNUSED void *data)
{
   const unsigned sb = nir_src_bit_size(alu->src[0].src);
   if (alu->op == nir_op_f2f64 && sb == 16) {
      b->cursor = nir_before_instr(&alu->instr);
      nir_def_replace(&alu->def, nir_f2f64(b, nir_f2f32(b, nir_ssa_for_alu_src(b, alu, 0))));
      return true;
   }
   if ((alu->op == nir_op_f2f16 || alu->op == nir_op_f2f16_rtne || alu->op == nir_op_f2f16_rtz) && sb == 64) {
      b->cursor = nir_before_instr(&alu->instr);
      nir_def *f = alu->op == nir_op_f2f16_rtz ? nir_build_alu1(b, nir_op_f2f32, nir_ssa_for_alu_src(b, alu, 0))
                                                : nir_f2f32(b, nir_ssa_for_alu_src(b, alu, 0));
      nir_def_replace(&alu->def, nir_build_alu1(b, alu->op, f));
      return true;
   }
   return false;
}

bool pvr_lower_fp64(nir_shader *nir)
{
   pco_lower_fp64_hook = pvr_lower_fp64;
   nir_shader_gather_info(nir, nir_shader_get_entrypoint(nir));
   if (!(nir->info.bit_sizes_float & 64))
      return false;
   nir_shader *lib = pvr_fp64_library(nir->options);
   if (!lib)
      return false;
   NIR_PASS(_, nir, nir_shader_alu_pass, pvr_fp64_conv16, nir_metadata_control_flow, NULL);
   /* nir_lower_doubles takes scalar 64-bit ALU (as anv's, which scalarises first) */
   NIR_PASS(_, nir, nir_lower_alu_to_scalar, pvr_fp64_alu_filter, NULL);
   /*
    * 64-bit ffma / ffma_weak as fmul + fadd first: left to later passes they were split after the lowering, and
    * those 64-bit fmul / fadd reached pco (precision_double.cross)
    */
   NIR_PASS(_, nir, nir_shader_alu_pass, pvr_fp64_split_ffma, nir_metadata_control_flow, NULL);
   if (!g4p_opt(NOFP64MUL2))
      NIR_PASS(_, nir, nir_shader_alu_pass, pvr_fp64_mul2, nir_metadata_control_flow, NULL);
   NIR_PASS(_, nir, nir_lower_doubles, lib, PVR_FP64_OPTIONS);
   bool conv = false;
   NIR_PASS(conv, nir, nir_lower_int64_float_conversions);
   if (conv) {
      NIR_PASS(_, nir, nir_opt_algebraic);
      NIR_PASS(_, nir, nir_lower_doubles, lib, PVR_FP64_OPTIONS);
   }
   /*
    * apple-g4p (2027-01-01): the inlined library functions' parameters are function-temp variables: to SSA here, the
    * late call of this hook (pco_nir.c, after the optimisation loop) has no pass for them (a float16_t parameter's
    * deref_var reached trans_instr: 16bit_storage uniform_float_16_to_64)
    */
   NIR_PASS(_, nir, nir_lower_vars_to_ssa);
   NIR_PASS(_, nir, nir_remove_dead_variables, nir_var_function_temp, NULL);
   return true;
}
