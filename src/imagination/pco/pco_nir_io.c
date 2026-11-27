/*
 * Copyright © 2025 Imagination Technologies Ltd.
 *
 * SPDX-License-Identifier: MIT
 */

/**
 * \file pco_nir_io.c
 *
 * \brief PCO NIR I/O lowering pass.
 */

#include <stdio.h>
#include <stdlib.h>
#include "nir.h"
#include "nir_builder.h"
#include "pco.h"
#include "pco_builder.h"
#include "pco_internal.h"
#include "util/macros.h"

#include <assert.h>
#include <stdbool.h>
#include <stdio.h>

static inline bool is_inline_ubo(unsigned desc_set,
                                 unsigned binding,
                                 const pco_common_data *common)
{
   const pco_descriptor_set_data *desc_set_data = &common->desc_sets[desc_set];
   assert(desc_set_data->bindings && binding < desc_set_data->binding_count);

   const pco_binding_data *binding_data = &desc_set_data->bindings[binding];
   return binding_data->is_inline_ubo;
}

/**
 * \brief Lowers an I/O instruction.
 *
 * \param[in] b NIR builder.
 * \param[in] intr NIR intrinsic instruction.
 * \param[in] cb_data User callback data.
 * \return True if progress was made.
 */
/* a constant, through movs / vecs and iadds of constants (the lowered descriptor's offset is an immediate 0) */
static bool apple_const_scalar(nir_scalar sc, unsigned *v, unsigned depth)
{
   sc = nir_scalar_chase_movs(sc);
   if (nir_scalar_is_const(sc)) {
      *v = nir_scalar_as_uint(sc);
      return true;
   }
   if (depth > 4 || !nir_scalar_is_alu(sc) || nir_scalar_alu_op(sc) != nir_op_iadd)
      return false;
   unsigned a, b;
   if (!apple_const_scalar(nir_scalar_chase_alu_src(sc, 0), &a, depth + 1) ||
       !apple_const_scalar(nir_scalar_chase_alu_src(sc, 1), &b, depth + 1))
      return false;
   *v = a + b;
   return true;
}

static bool apple_const_offset(nir_src *src, unsigned *v)
{
   return apple_const_scalar(nir_get_scalar(src->ssa, 0), v, 0);
}

static bool
lower_io(nir_builder *b, nir_intrinsic_instr *intr, void *cb_data)
{
   b->cursor = nir_before_instr(&intr->instr);

   switch (intr->intrinsic) {
   case nir_intrinsic_load_push_constant:
   case nir_intrinsic_load_shared:
   case nir_intrinsic_shared_atomic:
   case nir_intrinsic_shared_atomic_swap:
   case nir_intrinsic_store_shared:
      break;

   case nir_intrinsic_load_ubo: {
      const pco_common_data *common = cb_data;
      unsigned desc_set;
      unsigned binding;

      nir_scalar scalar = nir_scalar_resolved(intr->src[0].ssa, 0);
      uint32_t packed_desc = nir_scalar_as_uint(scalar);

      pco_unpack_desc(packed_desc, &desc_set, &binding);

      if (!is_inline_ubo(desc_set, binding, common))
         return false;

      break;
   }

   default:
      return false;
   }

   nir_src *offset_src = nir_get_io_offset_src(intr);

   assert(!nir_intrinsic_has_base(intr) || !nir_intrinsic_base(intr));


   /* Byte offset to DWORD offset. */
   nir_src_rewrite(offset_src, nir_ushr_imm(b, offset_src->ssa, 2));

   return true;
}

/**
 * \brief I/O lowering pass.
 *
 * \param[in,out] shader NIR shader.
 * \return True if the pass made progress.
 */
/*
 * apple-g4p (9.60): the uniform buffers of an A8 fragment (and vertex) shader that are read at constant offsets of
 * constant elements (and fit), their size in dwords recorded for a PDS DMA into the shareds. 9.69: fragment
 * programs up to 256 dwords (GLES3 ubo.*_fragment blocks of 1152 bytes: their loads would read 0), vertex programs
 * 128 (they can load). The hardware bound is 256 shareds per program in all (measured, pco_apple.c
 * enc_shared_move()): a program whose buffers end past sh255 is refused there. G4P_FSUBOMAX / G4P_VSUBOMAX=n.
 */
#define APPLE_FS_UBO_MAX_DW apple_ubo_max_dw(b->shader->info.stage)
static unsigned apple_ubo_max_dw(mesa_shader_stage stage)
{
   const bool fs = stage == MESA_SHADER_FRAGMENT;
   const char *e = getenv(fs ? "G4P_FSUBOMAX" : "G4P_VSUBOMAX");
   return e ? (unsigned)atoi(e) : fs ? 256 : 128;
}
static bool apple_ubo_scan(nir_builder *b, nir_intrinsic_instr *intr, void *cb_data)
{
   pco_common_data *common = cb_data;
   if (intr->intrinsic != nir_intrinsic_load_ubo)
      return false;
   nir_scalar scalar = nir_scalar_resolved(intr->src[0].ssa, 0);
   if (!nir_scalar_is_const(scalar))
      return false;
   unsigned desc_set, binding;
   pco_unpack_desc(nir_scalar_as_uint(scalar), &desc_set, &binding);
   if (desc_set >= PVR_MAX_DESCRIPTOR_SETS || binding >= common->desc_sets[desc_set].binding_count ||
       is_inline_ubo(desc_set, binding, common))
      return false;
   pco_binding_data *bd = &common->desc_sets[desc_set].bindings[binding];
   nir_scalar elem = nir_scalar_resolved(intr->src[0].ssa, 1);
   const unsigned bytes = intr->def.num_components * intr->def.bit_size / 8;
   if (bd->apple_ubo_dw == ~0u)
      return false;
   unsigned off = 0;
   /* 9.69: constant elements of an arrayed binding too (a block array: GLES3 ubo.instance_array_*), each its own DMA */
   const unsigned e = nir_scalar_is_const(elem) ? nir_scalar_as_uint(elem) : ~0u;
   if (e >= (getenv("G4P_NOUBOELEM") ? 1u : 8u) || !apple_const_offset(&intr->src[1], &off) ||
       intr->def.bit_size != 32 || (off & 3) || off + bytes > 4 * APPLE_FS_UBO_MAX_DW) {
      bd->apple_ubo_dw = ~0u;
      return false;
   }
   bd->apple_ubo_dw = MAX2(bd->apple_ubo_dw, (off + bytes) / 4);
   bd->apple_ubo_elems = MAX2(bd->apple_ubo_elems, e + 1);
   if (bd->apple_ubo_dw * bd->apple_ubo_elems > APPLE_FS_UBO_MAX_DW)
      bd->apple_ubo_dw = ~0u;
   return false;
}

/*
 * apple-g4p (9.69): a fragment uniform-buffer load at a dynamic offset (uniform arrays indexed in a loop or by a
 * uniform: GLES3 shaders.indexing.uniform_array.*_dynamic_*_fragment, ubo.random) reads nothing on the A8 (fragment
 * programs cannot load from memory). When its range allows few offsets (range / align_mul <= 32), it becomes a
 * select over the constant-offset loads of every offset it can take, which then come from the shareds.
 * G4P_NODYNUBO=1: left as a load.
 */
static bool apple_ubo_dyn_select(nir_builder *b, nir_intrinsic_instr *intr, void *cb_data)
{
   if (intr->intrinsic != nir_intrinsic_load_ubo || nir_src_is_const(intr->src[1]))
      return false;
   unsigned off = 0;
   if (apple_const_offset(&intr->src[1], &off))
      return false;
   nir_scalar desc = nir_scalar_resolved(intr->src[0].ssa, 0), elem = nir_scalar_resolved(intr->src[0].ssa, 1);
   if (!nir_scalar_is_const(desc) || !nir_scalar_is_const(elem))
      return false;
   const unsigned base = nir_intrinsic_range_base(intr), range = nir_intrinsic_range(intr);
   const unsigned am = nir_intrinsic_align_mul(intr), ao = nir_intrinsic_align_offset(intr) % MAX2(am, 1);
   const unsigned bytes = intr->def.num_components * intr->def.bit_size / 8;
   if (range == ~0u || !range || am < 4 || range < bytes || intr->def.bit_size != 32)
      return false;
   unsigned first = base - base % am + ao;
   if (first < base)
      first += am;
   const unsigned last = base + range - bytes;
   if (first > last || (last - first) / am + 1 > 32)
      return false;
   b->cursor = nir_before_instr(&intr->instr);
   nir_def *o = intr->src[1].ssa, *res = NULL;
   for (unsigned c = first; c <= last; c += am) {
      nir_def *v = nir_load_ubo(b, intr->def.num_components, intr->def.bit_size, intr->src[0].ssa, nir_imm_int(b, c),
                                .access = nir_intrinsic_access(intr), .align_mul = am, .align_offset = c % am,
                                .range_base = c, .range = bytes);
      res = res ? nir_bcsel(b, nir_ieq_imm(b, o, c), v, res) : v;
   }
   nir_def_replace(&intr->def, res);
   return true;
}

bool pco_nir_lower_io(nir_shader *shader, pco_data *data)
{
   pco_common_data *common = &data->common;
   bool progress = false;

   if (common->apple_fs_ubo && shader->info.stage == MESA_SHADER_FRAGMENT && !getenv("G4P_NODYNUBO"))
      progress |= nir_shader_intrinsics_pass(shader, apple_ubo_dyn_select, nir_metadata_control_flow, NULL);

   if (common->apple_fs_ubo) {
      nir_shader_intrinsics_pass(shader, apple_ubo_scan, nir_metadata_all, common);
      for (unsigned s = 0; s < PVR_MAX_DESCRIPTOR_SETS; s++)
         for (unsigned k = 0; k < common->desc_sets[s].binding_count; k++)
            if (common->desc_sets[s].bindings[k].apple_ubo_dw == ~0u)
               common->desc_sets[s].bindings[k].apple_ubo_dw = 0;
            else if (!common->desc_sets[s].bindings[k].apple_ubo_elems)
               common->desc_sets[s].bindings[k].apple_ubo_elems = 1;
   }

   progress |= nir_shader_intrinsics_pass(shader,
                                          lower_io,
                                          nir_metadata_control_flow,
                                          common);

   return progress;
}

static bool lower_shared_io_to_global(nir_builder *b,
                                      nir_intrinsic_instr *intr,
                                      void *cb_data)
{
   switch (intr->intrinsic) {
   case nir_intrinsic_load_shared:
   case nir_intrinsic_store_shared:
   case nir_intrinsic_shared_atomic:
   case nir_intrinsic_shared_atomic_swap:
      break;

   default:
      return false;
   }

   struct shader_info *info = &b->shader->info;
   unsigned local_size = info->workgroup_size[0] *
                         info->workgroup_size[1] *
                         info->workgroup_size[2];

   unsigned usc_slots = *((unsigned *)cb_data);
   assert(usc_slots);

   b->cursor = nir_before_instr(&intr->instr);

   /* If each wg fits inside a slot, then we run one wg per _slot_, so:
    *
    * wg_idx = (cluster_num * slots_per_cluster) + slot_num
    *
    * otherwise if > 1 slot is required, we run one wg per _cluster_:
    *
    * wg_idx = cluster_num
    */
   nir_def *wg_idx = nir_load_cluster_num_pco(b);
   if (local_size <= ROGUE_MAX_INSTANCES_PER_TASK) {
      wg_idx = nir_imul_imm(b, wg_idx, usc_slots);
      wg_idx = nir_iadd(b, wg_idx, nir_load_slot_num_pco(b));
   }

   nir_src *offset_src = nir_get_io_offset_src(intr);
   nir_def *shmem_buf_offset = nir_imul_imm(b, wg_idx, info->shared_size);
   nir_def *offset = nir_iadd(b, offset_src->ssa, shmem_buf_offset);

   nir_def *shared_base_ptr = nir_load_shared_base_ptr(b, 2, 32);
   nir_def *shared_base_ptr_lo = nir_channel(b, shared_base_ptr, 0);
   nir_def *shared_base_ptr_hi = nir_channel(b, shared_base_ptr, 1);
   nir_def *addr =
      nir_uadd64_32(b, shared_base_ptr_lo, shared_base_ptr_hi, offset);

   switch (intr->intrinsic) {
   case nir_intrinsic_load_shared: {
      nir_def *repl =
         nir_load_global_2x32(b,
                              intr->def.num_components,
                              intr->def.bit_size,
                              addr,
                              .align_mul = nir_intrinsic_align_mul(intr),
                              .align_offset = nir_intrinsic_align_offset(intr));

      nir_def_replace(&intr->def, repl);
      nir_instr_free(&intr->instr);
      break;
   }

   case nir_intrinsic_store_shared: {
      nir_def *value = intr->src[0].ssa;
      nir_store_global_2x32(b,
                            value,
                            addr,
                            .write_mask = nir_intrinsic_write_mask(intr),
                            .align_mul = nir_intrinsic_align_mul(intr),
                            .align_offset = nir_intrinsic_align_offset(intr));

      nir_instr_remove(&intr->instr);
      break;
   }

   case nir_intrinsic_shared_atomic: {
      nir_def *data = intr->src[1].ssa;
      nir_def *repl =
         nir_global_atomic_2x32(b,
                                intr->def.bit_size,
                                addr,
                                data,
                                .atomic_op = nir_intrinsic_atomic_op(intr),
                                .access = nir_intrinsic_access(intr));

      nir_def_replace(&intr->def, repl);
      nir_instr_free(&intr->instr);
      break;
   }

   case nir_intrinsic_shared_atomic_swap: {
      nir_def *data = intr->src[1].ssa;
      nir_def *data2 = intr->src[2].ssa;
      nir_def *repl =
         nir_global_atomic_swap_2x32(b,
                                     intr->def.bit_size,
                                     addr,
                                     data,
                                     data2,
                                     .atomic_op = nir_intrinsic_atomic_op(intr),
                                     .access = nir_intrinsic_access(intr));

      nir_def_replace(&intr->def, repl);
      nir_instr_free(&intr->instr);
      break;
   }

   default:
      UNREACHABLE("Unexpected intrinsic.");
   }

   return true;
}

bool pco_nir_lower_shared_io_to_global(nir_shader *shader, unsigned usc_slots)
{
   return nir_shader_intrinsics_pass(shader,
                                     lower_shared_io_to_global,
                                     nir_metadata_control_flow,
                                     &usc_slots);
}

/**
 * \brief Propagages coherent/volatile access qualifiers on deref intrinsics to
 *        the intrinsics respective nir_variable.
 *
 * \param[in] b NIR builder.
 * \param[in] intr NIR intrinsic instruction.
 * \param[in] cb_data User callback data.
 * \return True if progress was made.
 */
static bool prop_intr_access_to_vars(nir_builder *b,
                                     nir_intrinsic_instr *intr,
                                     void *cb_data)
{
   switch (intr->intrinsic) {
   case nir_intrinsic_load_deref:
   case nir_intrinsic_store_deref:
   case nir_intrinsic_deref_atomic:
   case nir_intrinsic_deref_atomic_swap:
      break;

   default:
      return false;
   }

   assert(nir_intrinsic_has_access(intr));

   struct util_dynarray *intrs = cb_data;

   nir_variable *var =
      nir_get_binding_variable(b->shader, nir_chase_binding(intr->src[0]));
   if (!var)
      return false;

   enum gl_access_qualifier intr_access = nir_intrinsic_access(intr);

   util_dynarray_append(intrs, intr);

   bool progress = false;

   if (intr_access & ACCESS_COHERENT) {
      var->data.access |= ACCESS_COHERENT;
      progress = true;
   }

   if (intr_access & ACCESS_VOLATILE) {
      var->data.access |= ACCESS_VOLATILE;
      progress = true;
   }

   return progress;
}

/**
 * \brief Access qualifier propagating pass.
 *
 * \param[in,out] shader NIR shader.
 * \param[in,out] data Shader data.
 * \return True if the pass made progress.
 */
bool pco_nir_prop_access(nir_shader *shader)
{
   struct util_dynarray intrs = UTIL_DYNARRAY_INIT;

   bool progress = false;

   progress |= nir_shader_intrinsics_pass(shader,
                                          prop_intr_access_to_vars,
                                          nir_metadata_none,
                                          &intrs);

   /* Propagate coherent access qualifier from nir_variable's to their
    * respective deref intrinsics. Avoid propagating any other access
    * qualifiers that could have other effects.
    */
   util_dynarray_foreach (&intrs, nir_intrinsic_instr *, pintr) {
      nir_intrinsic_instr *intr = *pintr;

      nir_variable *var =
         nir_get_binding_variable(shader, nir_chase_binding(intr->src[0]));

      nir_intrinsic_set_access(intr,
                               nir_intrinsic_access(intr) | var->data.access);
      progress = true;
   }

   util_dynarray_fini(&intrs);

   return progress;
}
