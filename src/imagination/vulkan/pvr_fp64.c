/*
 * Copyright © 2026 Jeroen Trappers
 * SPDX-License-Identifier: MIT
 */

/*
 * apple-g4p (2026-12-06): software double precision for shaderFloat64 (the A8 has no FP64): Mesa's float64.glsl
 * library (as anv's fp64 emulation, anv_util.c) as NIR, once a process, and nir_lower_doubles in full-software mode.
 */

#include "pvr_fp64.h"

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

bool pvr_lower_fp64(nir_shader *nir)
{
   pco_lower_fp64_hook = pvr_lower_fp64;
   nir_shader_gather_info(nir, nir_shader_get_entrypoint(nir));
   if (!(nir->info.bit_sizes_float & 64))
      return false;
   nir_shader *lib = pvr_fp64_library(nir->options);
   if (!lib)
      return false;
   /* nir_lower_doubles takes scalar 64-bit ALU (as anv's, which scalarises first) */
   NIR_PASS(_, nir, nir_lower_alu_to_scalar, pvr_fp64_alu_filter, NULL);
   /*
    * 64-bit ffma / ffma_weak as fmul + fadd first: left to later passes they were split after the lowering, and
    * those 64-bit fmul / fadd reached pco (precision_double.cross)
    */
   NIR_PASS(_, nir, nir_shader_alu_pass, pvr_fp64_split_ffma, nir_metadata_control_flow, NULL);
   NIR_PASS(_, nir, nir_lower_doubles, lib, PVR_FP64_OPTIONS);
   bool conv = false;
   NIR_PASS(conv, nir, nir_lower_int64_float_conversions);
   if (conv) {
      NIR_PASS(_, nir, nir_opt_algebraic);
      NIR_PASS(_, nir, nir_lower_doubles, lib, PVR_FP64_OPTIONS);
   }
   return true;
}
