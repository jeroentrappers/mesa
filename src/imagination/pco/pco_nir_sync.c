/*
 * Copyright © 2025 Imagination Technologies Ltd.
 *
 * SPDX-License-Identifier: MIT
 */

/**
 * \file pco_nir_sync.c
 *
 * \brief PCO NIR sync-related passes.
 */

#include "hwdef/rogue_hw_defs.h"
#include "nir.h"
#include "nir_builder.h"
#include "nir_builtin_builder.h"
#include "pco.h"
#include "pco_builder.h"
#include "pco_internal.h"
#include "pco_usclib.h"
#include "util/log.h"
#include "util/macros.h"

#include <assert.h>
#include <stdbool.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "common/pvr_apple_options.h"

/** Context struct for barrier lowering. */
struct pco_barrier_ctx {
   bool *uses_usclib;
   unsigned cnt_seq_offset;
   bool apple;
   bool keep_acquire; /* apple-g4p: memory barriers kept for apple_sink_buffer_loads */
   bool apple_hw; /* Apple's barrier form (encoder, pco_apple.c enc_tgbarrier) */
};

/*
 * apple-g4p (2026-12-01): a workgroup barrier for workgroups over one task, without pco's mutexes (the A8 has no
 * MUTEX form; its threadgroup memory has load-linked / store-conditional, which the encoder uses for shared atomics).
 * The structure of Apple's own barrier (iOS capture c30-a3-barrier-*, brkosebay's A9 g5p_barrier.h, MIT): an
 * arrival counter updated by an LL / SC loop, the last arrival bumps a generation, the others spin on the
 * generation. Apple keeps its counter in a separate memory (`1516` words, not decoded); ours are pco's two
 * reserved threadgroup words (counter, sequence), counting invocations:
 *    seq = shared[sequence]                       (read before arriving)
 *    old = atomicAdd(shared[counter], 1)          (the encoder's LL / SC loop; tagged by default, below)
 *    if (old == wg_size - 1) { shared[counter] = 0; shared[sequence] = seq + 1; }
 *    while (shared[sequence] == seq) ;
 * The last arrival's stores come before the spin in program order, so lanes of its task leave at once.
 * G4P_TGBARNOTAG=1: the untagged counter (relies on the PDS zeroing it, as Rogue does).
 * Opt-in, G4P_TGBARRIER=spin (=1 before 2026-12-02; =1 is now Apple's form, enc_tgbarrier): it hung the GPU on the phone (2026-12-01, image_load_store qualifiers coherent, tag or not);
 * default: pco's mutex barrier (refused by the A8 encoder, the stand-in) as before.
 */
static void apple_barrier(nir_builder *b, unsigned wg_size, unsigned counter_offset, unsigned sequence_offset)
{
   /*
    * cs-v7: G4P_TGBARSPINMAX=n bounds the arrival loop and the wait at n rounds each (a probe of this barrier that
    * cannot hang: past the bound the program goes on, its results wrong); 0 / unset: unbounded as before
    */
   const unsigned cap = g4p_opt(TGBARSPINMAX) ? (unsigned)strtoul(g4p_opt(TGBARSPINMAX), NULL, 0) : 0;
   const enum gl_access_qualifier acc = ACCESS_COHERENT | ACCESS_VOLATILE;
   nir_def *cnt = nir_imm_int(b, counter_offset), *seqo = nir_imm_int(b, sequence_offset);
   nir_def *seq = nir_load_shared(b, 1, 32, seqo, .align_mul = 4, .access = acc);
   if (g4p_opt(TGBARNOTAG)) {
      nir_def *old = nir_shared_atomic(b, 32, cnt, nir_imm_int(b, 1), .atomic_op = nir_atomic_op_iadd);
      nir_push_if(b, nir_ieq_imm(b, old, wg_size - 1));
      {
         nir_store_shared(b, nir_imm_int(b, 0), cnt, .write_mask = 0x1, .align_mul = 4, .access = acc);
         nir_store_shared(b, nir_iadd_imm(b, seq, 1), seqo, .write_mask = 0x1, .align_mul = 4, .access = acc);
      }
      nir_pop_if(b, NULL);
   } else {
      /*
       * The counter word tagged with the workgroup (bits 16..31: 0x8000 | linear group ID & 0x7fff; bits 0..15: the
       * arrivals): a word without this group's tag (threadgroup memory left by another program, not zeroed) counts
       * as 0, so stale contents cannot keep the count from reaching the group size (a hang). The arrival is a
       * compare-exchange loop (the encoder's LL / SC compare-exchange), the last arrival writes the tag alone.
       */
      nir_def *gid = nir_channel(b, nir_load_workgroup_id(b), 0);
      nir_def *tag = nir_ior_imm(b, nir_ishl_imm(b, nir_iand_imm(b, gid, 0x7fff), 16), 0x80000000u);
      nir_variable *casit = cap ? nir_local_variable_create(b->impl, glsl_uint_type(), "apple_bar_cas") : NULL;
      if (cap)
         nir_store_var(b, casit, nir_imm_int(b, 0), 0x1);
      nir_push_loop(b);
      {
         if (cap) { /* cs-v7: bounded (G4P_TGBARSPINMAX): a probe run cannot hang */
            nir_def *k = nir_load_var(b, casit);
            nir_break_if(b, nir_uge_imm(b, k, cap));
            nir_store_var(b, casit, nir_iadd_imm(b, k, 1), 0x1);
         }
         nir_def *w = nir_load_shared(b, 1, 32, cnt, .align_mul = 4, .access = acc);
         nir_def *base = nir_bcsel(b, nir_ieq(b, nir_iand_imm(b, w, 0xffff0000u), tag), w, tag);
         nir_def *r = nir_shared_atomic_swap(b, 32, cnt, w, nir_iadd_imm(b, base, 1),
                                             .atomic_op = nir_atomic_op_cmpxchg);
         nir_push_if(b, nir_ieq(b, r, w));
         {
            nir_push_if(b, nir_ieq_imm(b, nir_iand_imm(b, base, 0xffff), wg_size - 1));
            {
               nir_store_shared(b, tag, cnt, .write_mask = 0x1, .align_mul = 4, .access = acc);
               nir_store_shared(b, nir_iadd_imm(b, seq, 1), seqo, .write_mask = 0x1, .align_mul = 4, .access = acc);
            }
            nir_pop_if(b, NULL);
            nir_jump(b, nir_jump_break);
         }
         nir_pop_if(b, NULL);
      }
      nir_pop_loop(b, NULL);
   }
   nir_variable *spinit = cap ? nir_local_variable_create(b->impl, glsl_uint_type(), "apple_bar_spin") : NULL;
   if (cap)
      nir_store_var(b, spinit, nir_imm_int(b, 0), 0x1);
   nir_push_loop(b);
   {
      if (cap) {
         nir_def *k = nir_load_var(b, spinit);
         nir_break_if(b, nir_uge_imm(b, k, cap));
         nir_store_var(b, spinit, nir_iadd_imm(b, k, 1), 0x1);
      }
      nir_def *now = nir_load_shared(b, 1, 32, seqo, .align_mul = 4, .access = acc);
      nir_break_if(b, nir_ine(b, now, seq));
   }
   nir_pop_loop(b, NULL);
}

/**
 * \brief Lowers a barrier instruction.
 *
 * \param[in] b NIR builder.
 * \param[in] intr NIR intrinsic instruction.
 * \param[in] cb_data User callback data.
 * \return True if progress was made.
 */
static bool
lower_barrier(nir_builder *b, nir_intrinsic_instr *intr, void *cb_data)
{
   if (intr->intrinsic != nir_intrinsic_barrier)
      return false;

   struct shader_info *info = &b->shader->info;

   mesa_scope exec_scope = nir_intrinsic_execution_scope(intr);

   unsigned wg_size = info->workgroup_size[0] * info->workgroup_size[1] *
                      info->workgroup_size[2];

   if (wg_size <= ROGUE_MAX_INSTANCES_PER_TASK || exec_scope == SCOPE_NONE ||
       exec_scope == SCOPE_SUBGROUP) {
      /*
       * apple-g4p (2026-12-26): an acquire barrier seen outside the task stays, as a memory barrier only, until the loads are
       * sunk (pco_nir.c apple_sink_buffer_loads, which then drops it): without it a shared-memory flag was read after
       * the buffer data it guards (memory_model.message_passing *.guard_nonlocal.workgroup.comp), or one buffer
       * after another.
       * G4P_NOKEEPACQ=1: dropped here (old).
       */
      if (((struct pco_barrier_ctx *)cb_data)->keep_acquire &&
          (wg_size > ROGUE_MAX_INSTANCES_PER_TASK || nir_intrinsic_memory_scope(intr) > SCOPE_WORKGROUP) &&
          (nir_intrinsic_memory_semantics(intr) & NIR_MEMORY_ACQUIRE)) {
         nir_intrinsic_set_execution_scope(intr, SCOPE_NONE);
         return true;
      }
      nir_instr_remove(&intr->instr);
      return true;
   }

   struct pco_barrier_ctx *ctx = cb_data;
   if (ctx->cnt_seq_offset == ~0 && !ctx->apple_hw) {
      ctx->cnt_seq_offset = info->shared_size;
      /* Reserve 2x 32-bit coeffs for the barrier and sequence counters. */
      info->shared_size += 2 * sizeof(uint32_t);
      /*
       * cs-v7: not for the A8 spin barrier (ctx->apple): its counter is tagged and needs no clearing, and a clearing
       * loop (pco_nir.c apple_zero_shared_begin) racing with another task's arrival could lose it
       */
      if (!ctx->apple || g4p_opt(TGBARSPINZERO))
         info->zero_initialize_shared_memory = true;
   }

   unsigned counter_offset = ctx->cnt_seq_offset;
   unsigned sequence_offset = counter_offset + sizeof(uint32_t);

   if (ctx->apple_hw) {
      /*
       * apple-g4p (2026-12-02): Apple's barrier as one marker the A8 encoder expands (pco_apple.c enc_tgbarrier):
       * a mutex op of the barrier id, which the A8 has no other use for. Nothing of the shared memory is reserved.
       */
      b->cursor = nir_before_instr(&intr->instr);
      nir_mutex_pco(b, PCO_MUTEX_ID_BARRIER, PCO_MUTEX_OP_LOCK);
      nir_instr_remove(&intr->instr);
      return true;
   }

   if (ctx->apple) {
      b->cursor = nir_before_instr(&intr->instr);
      apple_barrier(b, wg_size, counter_offset, sequence_offset);
      nir_instr_remove(&intr->instr);
      return true;
   }

   *ctx->uses_usclib = true;

   unsigned num_slots = DIV_ROUND_UP(wg_size, ROGUE_MAX_INSTANCES_PER_TASK);

   b->cursor = nir_before_instr(&intr->instr);
   usclib_barrier(b,
                  nir_imm_int(b, num_slots),
                  nir_imm_int(b, counter_offset),
                  nir_imm_int(b, sequence_offset));
   nir_instr_remove(&intr->instr);
   return true;
}

/**
 * \brief Barrier lowering pass.
 *
 * \param[in,out] shader NIR shader.
 * \return True if the pass made progress.
 */
bool pco_nir_lower_barriers(nir_shader *shader, pco_data *data, bool apple)
{
   struct pco_barrier_ctx ctx = {
      .uses_usclib = &data->common.uses.usclib,
      .cnt_seq_offset = ~0,
   };
   /*
    * apple-g4p (2026-12-02): Apple's barrier (common-store barrier word, sleep / wake); G4P_TGBARRIER=spin: the
    * shared-memory spin barrier of cs.diff v1 (hung the phone); =0: pco's mutex barrier (refused), the default before
    * 2026-12-18. Default since 2026-12-18 (iOS capture cdm-20261218: one workgroup of n per task group, KERNEL8
    * (n - 1) << 18): GLES3.1 shared_var.work_group_size 3 -> 21 / 21 on the phone.
    */
   const char *tgb = g4p_opt(TGBARRIER);
   const bool tgb_off = g4p_tgbarrier_off();
   const bool tgb_spin = tgb && !strcmp(tgb, "spin");
   ctx.apple_hw = apple && !tgb_off && !tgb_spin && shader->info.stage == MESA_SHADER_COMPUTE;
   ctx.apple = apple && tgb_spin;
   ctx.keep_acquire = apple && !g4p_opt(NOKEEPACQ);
   /*
    * 2026-12-02 (cs-v4): the barrier word is threadgroup memory, not a separate store: the phone probe (cs-v3
    * bartrace*) read and wrote the shader's own t[0] through `1516 .. 4000` and t[2] through `.. 4004` (16-bit units,
    * as 1514 / 1515). Apple keeps its threadgroup buffers above a reserved area (their base is a uniform, U2 in the
    * c30 kernels) and the kick's 64-bit zero DOUTW lands in that area. Ours put t[0] there: the user store set the
    * count (bar64: t[0] = 1 = T) and the second task slept for ever. The words are reserved here, before the shared
    * variables get their offsets (nir_lower_vars_to_explicit_types, pco_lower_nir), so they come first. Programs whose
    * shared memory is laid out already keep the refusal.
    */
   if (ctx.apple_hw && shader->info.shared_size) {
      mesa_logw("pco/apple: barrier: shared memory laid out before the barrier lowering (%u bytes): not encoded",
                shader->info.shared_size);
      ctx.apple_hw = false;
   }
   if (ctx.apple_hw) {
      bool uses_wgid = false;
      nir_foreach_function_impl (impl, shader) {
         nir_foreach_block (block, impl) {
            nir_foreach_instr (instr, block) {
               if (instr->type == nir_instr_type_intrinsic &&
                   (nir_instr_as_intrinsic(instr)->intrinsic == nir_intrinsic_load_workgroup_id ||
                    nir_instr_as_intrinsic(instr)->intrinsic == nir_intrinsic_load_num_workgroups))
                  uses_wgid = true;
            }
         }
      }
      const unsigned wg = shader->info.workgroup_size[0] * shader->info.workgroup_size[1] *
                          shader->info.workgroup_size[2];
      data->cs.apple_tgbar_tasks = DIV_ROUND_UP(wg, ROGUE_MAX_INSTANCES_PER_TASK);
      /* G4P_TGBARKICK=1 / 2: that form whatever the shader reads (1 with workgroup IDs: they read the zeroed word) */
      const int force = g4p_opt(TGBARKICK) ? atoi(g4p_opt(TGBARKICK)) : 0;
      data->cs.apple_tgbar_kick = force == 1 || force == 2 ? force : uses_wgid ? 2 : 1;
   }

   bool progress = nir_shader_intrinsics_pass(shader,
                                              lower_barrier,
                                              nir_metadata_none,
                                              &ctx);

   data->common.uses.barriers |= progress;
   if (progress && ctx.apple && g4p_opt(TGBARSPINMAX))
      NIR_PASS(_, shader, nir_lower_vars_to_ssa); /* the bound counters (apple_barrier) */
   if (ctx.apple_hw && (!progress || data->cs.apple_tgbar_tasks <= 1))
      data->cs.apple_tgbar_kick = 0; /* no barrier past one task left: the usual kick */
   /*
    * the reserved words (cs-v4): kick form 1 zeroes dwords 0..1 (the barrier word is dword 0), form 2 writes the
    * workgroup ID into dword 0 and zeroes dwords 2..3 (the barrier word is dword 2). G4P_TGBARNORESV=1: none (cs-v3)
    */
   if (data->cs.apple_wg3d && data->cs.apple_tgbar_kick) /* apple_wg3d_ok missed a barrier: the kicks would clash */
      mesa_loge("pco/apple: a barrier kick with the 3-D group ID (common dwords 0..3 both)");
   if (ctx.apple_hw && data->cs.apple_tgbar_kick && !g4p_opt(TGBARNORESV))
      shader->info.shared_size += data->cs.apple_tgbar_kick == 2 ? 16 : 8;

   return progress;
}

struct apple_atomic_ctx {
   bool *uses_usclib;
   bool apple;
};

/*
 * apple-g4p (2026-12-22): the A8 device compare-and-swap as Apple's (iOS mem.atomic_cas): inside the device mutex
 * `000e` .. `040e` (pco_apple.c, the ATOMIC_EMU mutex), a loop over the task's 32 lanes, each in turn loading the
 * word and storing only on a match (a failed compare writing the old value back would undo another task's store).
 * Built here rather than from usclib so it stays a loop: unrolled, the 32 bodies (~10 KB with image addressing) ran
 * under the mutex past the ~8 KB instruction cache and 20480 one-lane tasks (image comp_swap) timed out.
 * glperf probe cas_once / cas_inc64: 16 winners of 4096 / 32 of 64 increments without the mutex, 1 / 64 with it.
 */
static nir_def *apple_cas_lane_loop(nir_builder *b, nir_def *buffer, nir_def *offset, nir_def *addr, nir_def *cmp,
                                   nir_def *data)
{
   const bool lock = !g4p_opt(NOCASLOCK);
   nir_variable *old = nir_local_variable_create(b->impl, glsl_uint_type(), "apple_cas_old");
   nir_variable *it = nir_local_variable_create(b->impl, glsl_uint_type(), "apple_cas_lane");
   nir_store_var(b, old, nir_imm_int(b, 0), 0x1);
   nir_store_var(b, it, nir_imm_int(b, 0), 0x1);
   nir_def *lane = nir_load_instance_num_pco(b);
   if (lock)
      nir_mutex_pco(b, .mutex_id_pco = PCO_MUTEX_ID_ATOMIC_EMU, .mutex_op_pco = PCO_MUTEX_OP_LOCK);
   nir_loop *loop = nir_push_loop(b);
   loop->control = nir_loop_control_dont_unroll;
   {
      nir_def *i = nir_load_var(b, it);
      nir_break_if(b, nir_uge_imm(b, i, ROGUE_MAX_INSTANCES_PER_TASK));
      nir_push_if(b, nir_ieq(b, i, lane));
      {
         nir_def *pre = buffer ? nir_load_ssbo(b, 1, 32, buffer, offset, .access = ACCESS_COHERENT, .align_mul = 4)
                               : nir_dma_ld_pco(b, 1, addr);
         nir_store_var(b, old, pre, 0x1);
         nir_push_if(b, nir_ieq(b, pre, cmp));
         {
            if (buffer)
               nir_store_ssbo(b, data, buffer, offset, .write_mask = 0x1, .access = ACCESS_COHERENT, .align_mul = 4);
            else
               nir_dma_st_pco(b, nir_vec3(b, nir_channel(b, addr, 0), nir_channel(b, addr, 1), data), .flags = 0);
         }
         nir_pop_if(b, NULL);
      }
      nir_pop_if(b, NULL);
      nir_store_var(b, it, nir_iadd_imm(b, i, 1), 0x1);
   }
   nir_pop_loop(b, loop);
   if (lock)
      nir_mutex_pco(b, .mutex_id_pco = PCO_MUTEX_ID_ATOMIC_EMU, .mutex_op_pco = PCO_MUTEX_OP_RELEASE);
   return nir_load_var(b, old);
}

static bool
lower_usclib_atomic(nir_builder *b, nir_intrinsic_instr *intr, void *cb_data)
{
   if (intr->intrinsic != nir_intrinsic_ssbo_atomic_swap &&
       intr->intrinsic != nir_intrinsic_global_atomic_swap_pco)
      return false;

   const struct apple_atomic_ctx *actx = cb_data;
   bool *uses_usclib = actx->uses_usclib;
   /*
    * apple-g4p (2026-12-19): the A8's lane loop (usclib sync.cl); G4P_CASMUTEX=1: pco's mutex form (old). 2026-12-22:
    * inside Apple's device mutex `000e` .. `040e` (pco_apple.c: the ATOMIC_EMU mutex), as its own CAS: without it the
    * tasks raced (glperf probe cas_once: 16 winners of 4096, cas_inc64: 32 of 64 increments; with it 1 and 64).
    * G4P_NOCASLOCK=1: without.
    */
   const bool nolock = actx->apple && !g4p_opt(CASMUTEX);

   b->cursor = nir_before_instr(&intr->instr);

   if (intr->intrinsic == nir_intrinsic_ssbo_atomic_swap) {
      nir_def *buffer = intr->src[0].ssa;
      nir_def *offset = intr->src[1].ssa;
      nir_def *value = intr->src[2].ssa;
      nir_def *value_swap = intr->src[3].ssa;

      ASSERTED enum gl_access_qualifier access = nir_intrinsic_access(intr);
      ASSERTED unsigned num_components = intr->def.num_components;
      ASSERTED unsigned bit_size = intr->def.bit_size;
      assert(access & ACCESS_COHERENT);
      assert(num_components == 1 && bit_size == 32);

      nir_def *emulated;
      if (nolock) {
         emulated = apple_cas_lane_loop(b, buffer, offset, NULL, value, value_swap);
      } else {
         *uses_usclib = true;
         emulated = usclib_emu_ssbo_atomic_comp_swap(b, buffer, offset, value, value_swap);
      }
      nir_def_rewrite_uses(&intr->def, emulated);
      nir_instr_remove(&intr->instr);
      return true;
   }

   nir_def *addr_data = intr->src[0].ssa;
   nir_def *addr = nir_channels(b, addr_data, BITFIELD_RANGE(0, 2));
   nir_def *value = nir_channel(b, addr_data, 2);
   nir_def *value_swap = nir_channel(b, addr_data, 3);

   ASSERTED unsigned num_components = intr->def.num_components;
   ASSERTED unsigned bit_size = intr->def.bit_size;
   assert(num_components == 1 && bit_size == 32);

   nir_def *emulated;
   if (nolock) {
      emulated = apple_cas_lane_loop(b, NULL, NULL, addr, value, value_swap);
   } else {
      *uses_usclib = true;
      emulated = usclib_emu_global_atomic_comp_swap(b, addr, value, value_swap);
   }
   nir_def_rewrite_uses(&intr->def, emulated);
   nir_instr_remove(&intr->instr);
   return true;
}

static bool lower_global_atomic_intrinsic(nir_builder *b,
                                          nir_intrinsic_instr *intrin,
                                          UNUSED void *data)
{
   nir_intrinsic_op op;
   bool is_swap = false;
   switch (intrin->intrinsic) {
   case nir_intrinsic_global_atomic_2x32:
      op = nir_intrinsic_global_atomic_pco;
      break;
   case nir_intrinsic_global_atomic_swap_2x32:
      op = nir_intrinsic_global_atomic_swap_pco;
      is_swap = true;
      break;
   default:
      return false;
   }

   nir_src *addr_src = &intrin->src[0];
   nir_src *data_src = &intrin->src[1];
   nir_src *data2_src;
   if (is_swap)
      data2_src = &intrin->src[2];

   b->cursor = nir_before_instr(&intrin->instr);

   nir_def *new_src = nir_pad_vector(b, addr_src->ssa, is_swap ? 4 : 3);
   new_src = nir_vector_insert_imm(b, new_src, data_src->ssa, 2);
   if (is_swap)
      new_src = nir_vector_insert_imm(b, new_src, data2_src->ssa, 3);

   nir_intrinsic_instr *new_intrin = nir_intrinsic_instr_create(b->shader, op);
   new_intrin->num_components = intrin->num_components;
   nir_def_init(&new_intrin->instr,
                &new_intrin->def,
                intrin->def.num_components,
                intrin->def.bit_size);
   new_intrin->src[0] = nir_src_for_ssa(new_src);
   nir_intrinsic_set_access(new_intrin, nir_intrinsic_access(intrin));
   assert(nir_intrinsic_has_atomic_op(intrin));
   nir_intrinsic_set_atomic_op(new_intrin, nir_intrinsic_atomic_op(intrin));

   nir_builder_instr_insert(b, &new_intrin->instr);
   nir_def_rewrite_uses(&intrin->def, &new_intrin->def);
   nir_instr_remove(&intrin->instr);

   return true;
}

/**
 * \brief Atomics lowering pass.
 *
 * \param[in,out] shader NIR shader.
 * \return True if the pass made progress.
 */
bool pco_nir_lower_atomics(nir_shader *shader, pco_data *data, bool apple)
{
   bool progress = false;
   struct apple_atomic_ctx actx = { .uses_usclib = &data->common.uses.usclib, .apple = apple };

   progress |= nir_shader_intrinsics_pass(shader,
                                          lower_global_atomic_intrinsic,
                                          nir_metadata_control_flow,
                                          NULL);
   bool cas = nir_shader_intrinsics_pass(shader, lower_usclib_atomic, nir_metadata_none, &actx);
   if (cas && apple) /* apple_cas_lane_loop's variables */
      NIR_PASS(_, shader, nir_lower_vars_to_ssa);
   progress |= cas;

   return progress;
}

struct subgroup_state {
   nir_variable *per_subgroup_var;
   nir_variable *per_invoc_var;
};

static nir_variable *
subgroup_var(nir_shader *shader, struct subgroup_state *state, bool per_invoc)
{
   struct shader_info *info = &shader->info;

   unsigned num_invocations =
      info->workgroup_size[0] *
      info->workgroup_size[1] *
      info->workgroup_size[2];

   unsigned num_subgroups =
      DIV_ROUND_UP(num_invocations, ROGUE_MAX_INSTANCES_PER_TASK);

   if (!per_invoc) {
      /* Allocate a 32-bit var for each subgroup. */
      if (!state->per_subgroup_var) {
         const glsl_type *var_type =
            glsl_array_type(glsl_uint_type(), num_subgroups, 0);

         state->per_subgroup_var = nir_variable_create(shader,
                                                       nir_var_mem_shared,
                                                       var_type,
                                                       "per_subgroup_var");
      }

      return state->per_subgroup_var;
   }

   /* Allocate a 32-bit var for each subgroup invocation
    * aligned to the subgroup size.
    */
   if (!state->per_invoc_var) {
      unsigned num_invocations_aligned =
         ALIGN_POT(num_invocations, ROGUE_MAX_INSTANCES_PER_TASK);

      const glsl_type *var_type =
         glsl_array_type(glsl_uint_type(), num_invocations_aligned, 0);

      state->per_invoc_var = nir_variable_create(shader,
                                                 nir_var_mem_shared,
                                                 var_type,
                                                 "per_invoc_var");
   }

   return state->per_invoc_var;
}

static nir_def *
lower_read_invocation(nir_builder *b,
                      nir_intrinsic_instr *intr,
                      struct subgroup_state *state)
{
   nir_def *subgroup_id =
      nir_udiv_imm(b,
                   nir_load_local_invocation_index(b),
                   ROGUE_MAX_INSTANCES_PER_TASK);

   nir_def *value = intr->src[0].ssa;
   nir_def *invoc = intr->src[1].ssa;

   nir_variable *var = subgroup_var(b->shader, state, false);
   nir_deref_instr *deref = nir_build_deref_var(b, var);
   deref = nir_build_deref_array(b, deref, subgroup_id);

   nir_def *invocation_id = nir_load_instance_num_pco(b);

   nir_if *nif = nir_push_if(b, nir_ieq(b, invoc, invocation_id));
   {
      nir_store_deref(b, deref, value, 1);
   }
   nir_pop_if(b, nif);

   /* Retrieve the value. */
   return nir_load_deref(b, deref);
}

static inline nir_def *elect(nir_builder *b)
{
   return nir_ieq(b, nir_load_instance_num_pco(b), nir_first_invocation(b));
}

static nir_def *
lower_ballot(nir_builder *b,
             nir_intrinsic_instr *intr,
             struct subgroup_state *state)
{
   nir_def *subgroup_id =
      nir_udiv_imm(b,
                   nir_load_local_invocation_index(b),
                   ROGUE_MAX_INSTANCES_PER_TASK);

   nir_variable *var = subgroup_var(b->shader, state, false);
   nir_deref_instr *deref = nir_build_deref_var(b, var);
   deref = nir_build_deref_array(b, deref, subgroup_id);

   /* Initialize the ballot shared var to zero. */
   nir_if *nif = nir_push_if(b, elect(b));
   {
      nir_store_deref(b, deref, nir_imm_int(b, 0), 1);
   }
   nir_pop_if(b, nif);

   /* Each mask = value << invocation_num */
   nir_def *ballot_mask =
      nir_ishl(b, nir_b2i32(b, intr->src[0].ssa), nir_load_instance_num_pco(b));

   /* OR all the masks together. */
   nir_deref_atomic(b,
                    intr->def.bit_size,
                    &deref->def,
                    ballot_mask,
                    .atomic_op = nir_atomic_op_ior);

   /* Retrieve the value. */
   return nir_load_deref(b, deref);
}

static inline nir_def *
reduction_op_init_val(nir_op reduction_op, nir_builder *b, unsigned bit_size)
{
   switch (reduction_op) {
   case nir_op_iadd:
   case nir_op_umax:
      return nir_imm_intN_t(b, 0, bit_size);

   case nir_op_imul:
      return nir_imm_intN_t(b, 1, bit_size);

   case nir_op_imin:
      return nir_imm_intN_t(b, u_intN_max(bit_size), bit_size);

   case nir_op_imax:
      return nir_imm_intN_t(b, u_intN_min(bit_size), bit_size);

   case nir_op_umin:
      return nir_imm_intN_t(b, u_uintN_max(bit_size), bit_size);

   case nir_op_iand:
      return nir_imm_boolN_t(b, true, bit_size);

   case nir_op_ior:
   case nir_op_ixor:
      return nir_imm_boolN_t(b, false, bit_size);

   case nir_op_fadd:
      return nir_imm_floatN_t(b, 0.0f, bit_size);

   case nir_op_fmul:
      return nir_imm_floatN_t(b, 1.0f, bit_size);

   case nir_op_fmin:
      return nir_imm_floatN_t(b, INFINITY, bit_size);

   case nir_op_fmax:
      return nir_imm_floatN_t(b, -INFINITY, bit_size);

   default:
      break;
   }

   UNREACHABLE("Unknown reduction op.");
}

static inline nir_def *
do_reduction_op(nir_builder *b, nir_op op, nir_def *accum, nir_def *value)
{
   switch (op) {
   case nir_op_iadd:
      return nir_iadd(b, accum, value);

   case nir_op_imul:
      return nir_imul(b, accum, value);

   case nir_op_umin:
      return nir_umin(b, accum, value);

   case nir_op_imin:
      return nir_imin(b, accum, value);

   case nir_op_umax:
      return nir_umax(b, accum, value);

   case nir_op_imax:
      return nir_imax(b, accum, value);

   case nir_op_iand:
      return nir_iand(b, accum, value);

   case nir_op_ior:
      return nir_ior(b, accum, value);

   case nir_op_ixor:
      return nir_ixor(b, accum, value);

   case nir_op_fadd:
      return nir_fadd(b, accum, value);

   case nir_op_fmul:
      return nir_fmul(b, accum, value);

   case nir_op_fmin:
      return nir_fmin(b, accum, value);

   case nir_op_fmax:
      return nir_fmax(b, accum, value);

   default:
      break;
   }

   UNREACHABLE("Unknown reduction op.");
}

static nir_def *
lower_reduction(nir_builder *b,
                nir_intrinsic_instr *intr,
                struct subgroup_state *state)
{
   nir_def *value = intr->src[0].ssa;

   unsigned bit_size = value->bit_size;
   assert(bit_size == 32);

   nir_op reduction_op = nir_intrinsic_reduction_op(intr);

   nir_def *subgroup_id =
      nir_udiv_imm(b,
                   nir_load_local_invocation_index(b),
                   ROGUE_MAX_INSTANCES_PER_TASK);

   nir_def *invocation_id = nir_load_instance_num_pco(b);

   unsigned cluster_size = intr->intrinsic == nir_intrinsic_reduce ?
      nir_intrinsic_cluster_size(intr) :
      0;

   if (!cluster_size)
      cluster_size = ROGUE_MAX_INSTANCES_PER_TASK;

   assert(cluster_size <= ROGUE_MAX_INSTANCES_PER_TASK);

   nir_def *cluster_num = nir_udiv_imm(b, invocation_id, cluster_size);
   nir_def *cluster_id = nir_umod_imm(b, invocation_id, cluster_size);

   nir_variable *var = subgroup_var(b->shader, state, true);
   nir_deref_instr *deref = nir_build_deref_var(b, var);

   nir_def *reduction_base =
      nir_imul_imm(b, subgroup_id, ROGUE_MAX_INSTANCES_PER_TASK);

   nir_def *init_val = reduction_op_init_val(reduction_op, b, bit_size);

   nir_variable *i_var =
      nir_local_variable_create(b->impl, glsl_uint_type(), "reduction_iter");

   /* Initialise the reduction vars to the initial value in each subgroup. */
   nir_if *nif = nir_push_if(b, elect(b));
   {
      nir_store_var(b, i_var, nir_imm_int(b, 0), 1);

      nir_loop *loop = nir_push_loop(b);
      {
         nir_def *i = nir_load_var(b, i_var);
         nir_break_if(b, nir_uge_imm(b, i, ROGUE_MAX_INSTANCES_PER_TASK));

         nir_def *invoc_index = nir_iadd(b, reduction_base, i);

         nir_deref_instr *deref_invoc =
            nir_build_deref_array(b, deref, invoc_index);

         nir_store_deref(b, deref_invoc, init_val, 1);

         nir_store_var(b, i_var, nir_iadd_imm(b, i, 1), 1);
      }
      nir_pop_loop(b, loop);
   }
   nir_pop_if(b, nif);

   /* Have each running invocation store its value. */
   nir_deref_instr *deref_invoc =
      nir_build_deref_array(b,
                            deref,
                            nir_iadd(b, reduction_base, invocation_id));

   nir_store_deref(b, deref_invoc, value, 1);

   nir_def *cluster_base = nir_iadd(b,
                                    reduction_base,
                                    nir_imul_imm(b, cluster_num, cluster_size));

   /* Reset iterator. */
   nir_store_var(b, i_var, nir_imm_int(b, 0), 1);

   /* Create accumulator. */
   nir_variable *accum_var =
      nir_local_variable_create(b->impl, glsl_uint_type(), "reduction_accum");
   nir_store_var(b, accum_var, init_val, 1);

   /* Perform reduction op and accumulate. */
   nir_loop *loop = nir_push_loop(b);
   {
      nir_def *i = nir_load_var(b, i_var);

      nir_def *break_cond;

      switch (intr->intrinsic) {
      case nir_intrinsic_reduce:
         break_cond = nir_uge_imm(b, i, cluster_size);
         break;

      case nir_intrinsic_inclusive_scan:
         break_cond = nir_uge(b, i, nir_iadd_imm(b, cluster_id, 1));
         break;

      case nir_intrinsic_exclusive_scan:
         break_cond = nir_uge(b, i, cluster_id);
         break;

      default:
         UNREACHABLE("Unexpected intrinsic.");
      }

      nir_break_if(b, break_cond);

      nir_def *accum = nir_load_var(b, accum_var);

      nir_def *invoc_index = nir_iadd(b, cluster_base, i);

      nir_deref_instr *deref_invoc =
         nir_build_deref_array(b, deref, invoc_index);

      nir_def *iter_value = nir_load_deref(b, deref_invoc);

      accum = do_reduction_op(b, reduction_op, accum, iter_value);

      nir_store_var(b, accum_var, accum, 1);

      nir_store_var(b, i_var, nir_iadd_imm(b, i, 1), 1);
   }
   nir_pop_loop(b, loop);

   return nir_load_var(b, accum_var);
}

static nir_def *
lower_shuffle(nir_builder *b,
              nir_intrinsic_instr *intr,
              struct subgroup_state *state)
{
   nir_def *value = intr->src[0].ssa;
   nir_def *index = intr->src[1].ssa;

   unsigned bit_size = value->bit_size;
   assert(bit_size == 32);

   nir_def *subgroup_id =
      nir_udiv_imm(b,
                   nir_load_local_invocation_index(b),
                   ROGUE_MAX_INSTANCES_PER_TASK);

   nir_def *invocation_id = nir_load_instance_num_pco(b);

   nir_variable *var = subgroup_var(b->shader, state, true);
   nir_deref_instr *deref = nir_build_deref_var(b, var);

   nir_def *subgroup_base =
      nir_imul_imm(b, subgroup_id, ROGUE_MAX_INSTANCES_PER_TASK);

   /* Have each running invocation store its value. */
   nir_deref_instr *deref_invoc =
      nir_build_deref_array(b,
                            deref,
                            nir_iadd(b, subgroup_base, invocation_id));

   nir_store_deref(b, deref_invoc, value, 1);

   /* Load the value from the specified invocation. */
   nir_def *invoc_index = nir_iadd(b, subgroup_base, index);

   deref_invoc = nir_build_deref_array(b, deref, invoc_index);

   nir_def *iter_value = nir_load_deref(b, deref_invoc);

   return iter_value;
}

static bool lower_subgroup_intrinsic(nir_builder *b,
                                     nir_intrinsic_instr *intr,
                                     void *cb_data)
{
   const struct shader_info *info = &b->shader->info;
   struct subgroup_state *state = cb_data;
   nir_def *new_def;

   b->cursor = nir_before_instr(&intr->instr);

   switch (intr->intrinsic) {
   case nir_intrinsic_load_subgroup_size:
      new_def = nir_imm_int(b, info->api_subgroup_size);
      break;

   case nir_intrinsic_load_num_subgroups:
      new_def = nir_imm_int(b,
                            DIV_ROUND_UP(info->workgroup_size[0] *
                                            info->workgroup_size[1] *
                                            info->workgroup_size[2],
                                         ROGUE_MAX_INSTANCES_PER_TASK));
      break;

   case nir_intrinsic_load_subgroup_invocation:
      new_def = nir_load_instance_num_pco(b);
      break;

   case nir_intrinsic_load_subgroup_id:
      new_def = nir_udiv_imm(b,
                             nir_load_local_invocation_index(b),
                             ROGUE_MAX_INSTANCES_PER_TASK);
      break;

   case nir_intrinsic_read_invocation:
      new_def = lower_read_invocation(b, intr, state);
      break;

   case nir_intrinsic_ballot:
   case nir_intrinsic_ballot_relaxed:
      new_def = lower_ballot(b, intr, state);
      break;

   case nir_intrinsic_reduce:
   case nir_intrinsic_inclusive_scan:
   case nir_intrinsic_exclusive_scan:
      new_def = lower_reduction(b, intr, state);
      break;

   case nir_intrinsic_shuffle:
      new_def = lower_shuffle(b, intr, state);
      break;

   default:
      return false;
   }

   nir_def_rewrite_uses(&intr->def, new_def);
   nir_instr_remove(&intr->instr);
   assert(intr->def.num_components == 1);
   return true;
}

bool pco_nir_lower_subgroups(nir_shader *shader)
{
   if (shader->info.internal)
      return false;

   assert(!shader->info.api_subgroup_size ||
          shader->info.api_subgroup_size == ROGUE_MAX_INSTANCES_PER_TASK);

   struct subgroup_state state = { 0 };
   return nir_shader_intrinsics_pass(shader,
                                     lower_subgroup_intrinsic,
                                     nir_metadata_none,
                                     &state);
}
