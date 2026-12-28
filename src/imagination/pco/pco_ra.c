/*
 * Copyright © 2024 Imagination Technologies Ltd.
 *
 * based in part on asahi driver which is:
 * Copyright 2022 Alyssa Rosenzweig
 *
 * SPDX-License-Identifier: MIT
 */

/**
 * \file pco_ra.c
 *
 * \brief PCO register allocator.
 */

#include <stdlib.h>
#include <string.h>
#include "hwdef/rogue_hw_utils.h"
#include "util/os_time.h"
#include "util/log.h"
#include "pco.h"
#include "pco_builder.h"
#include "pco_internal.h"
#include "util/bitset.h"
#include "util/hash_table.h"
#include "util/macros.h"
#include "util/register_allocate.h"
#include "util/set.h"
#include "util/sparse_array.h"
#include "util/u_dynarray.h"

#include <assert.h>
#include <inttypes.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include "common/pvr_apple_options.h"

/** Live range of an SSA variable. */
struct live_range {
   unsigned start;
   unsigned end;
};

/** Vector override information. */
struct vec_override {
   pco_ref ref;
   unsigned offset;
};

enum pco_ra_ctx_state {
   PCO_RA_CTX_STATE_OPTIMAL,
   PCO_RA_CTX_STATE_MAXIMUM,
   PCO_RA_CTX_STATE_SPILLING,
   PCO_RA_CTX_STATE_DONE
};

typedef struct _pco_ra_ctx {
   enum pco_ra_ctx_state state;

   unsigned allocable_temps;
   unsigned allocable_vtxins;
   unsigned allocable_interns;

   unsigned temp_alloc_offset;
   unsigned spilled_temps;
   unsigned spill_rounds; /* apple-g4p: allocation rounds that spilled (the batch size grows with them) */
   /* apple-g4p: instructions vector spilling made or already spilled (never spilled again; NULL: none yet) */
   struct set *vspill_done;
   unsigned vspill_forced; /* apple-g4p: vectors G4P_VECSPILL_FORCE spilled */
   unsigned apple_grown; /* apple-g4p: registers added by growth (nothing scalar left to spill under the cap) */
   struct set *remat_done; /* apple-g4p: constant moves rematerialisation made (never spilled again; NULL: none) */

   pco_ref spill_inst_addr_comps[2];
   pco_ref spill_addr_comps[2];
   pco_ref spill_data;
   pco_ref spill_addr;
   pco_ref spill_addr_data;

   /** G4P_RADBG: nanoseconds, in all and in ra_allocate(). */
   int64_t time_total, time_color;
} pco_ra_ctx;

/**
 * \brief Checks if a vec has ssa sources that are referenced more than once.
 *
 * \param[in] vec Vec instruction.
 * \return True if the vec has ssa sources that are referenced more than once.
 */
static bool vec_has_repeated_ssas(pco_instr *vec)
{
   assert(vec->op == PCO_OP_VEC);

   pco_foreach_instr_src_ssa (psrc, vec) {
      pco_foreach_instr_src_ssa_from (psrc_inner, vec, psrc) {
         if (psrc_inner->val == psrc->val)
            return true;
      }
   }

   return false;
}

/* One instruction reading an ssa value; the value's next user is uses[next] (~0u: none). */
struct ssa_use {
   pco_instr *instr;
   unsigned next;
};

/* Collects the instructions reading each ssa value: *first[val] indexes the returned array. An instruction reading a
 * value more than once is listed once.
 */
static struct ssa_use *
pco_collect_ssa_uses(void *mem_ctx, pco_func *func, unsigned num_ssas, unsigned **first)
{
   unsigned num_uses = 0;
   pco_foreach_instr_in_func (instr, func) {
      pco_foreach_instr_src_ssa (psrc, instr)
         ++num_uses;
   }

   struct ssa_use *uses = ralloc_array(mem_ctx, struct ssa_use, MAX2(num_uses, 1u));
   *first = ralloc_array(mem_ctx, unsigned, MAX2(num_ssas, 1u));
   memset(*first, 0xff, sizeof(**first) * num_ssas);

   unsigned n = 0;
   pco_foreach_instr_in_func (instr, func) {
      pco_foreach_instr_src_ssa (psrc, instr) {
         const unsigned head = (*first)[psrc->val];
         if (head != ~0u && uses[head].instr == instr)
            continue;

         uses[n] = (struct ssa_use){ .instr = instr, .next = head };
         (*first)[psrc->val] = n++;
      }
   }

   return uses;
}

/* Extends @origin to the last use of @current_ref, a component taken from it (ssa: every use follows its definition). */
static void pco_extend_live_range(pco_ref origin,
                                  pco_ref current_ref,
                                  const struct ssa_use *uses,
                                  const unsigned *first_use,
                                  struct hash_table_u64 *overrides,
                                  struct live_range *live_ranges)
{
   for (unsigned u = first_use[current_ref.val]; u != ~0u; u = uses[u].next) {
      pco_instr *instr = uses[u].instr;

      pco_foreach_instr_dest_ssa (pdest, instr) {
         struct vec_override *override =
            _mesa_hash_table_u64_search(overrides, pdest->val);

         if (override) {
            live_ranges[origin.val].end =
               MAX2(live_ranges[origin.val].end,
                    live_ranges[override->ref.val].end);
            break;
         }

         live_ranges[origin.val].end =
            MAX2(live_ranges[origin.val].end, instr->index);
      }
   }
}

typedef struct _pco_use {
   pco_instr *instr;
   pco_ref *ref;
} pco_use;

static bool preproc_vecs(pco_func *func)
{
   bool progress = false;
   unsigned num_ssas = func->next_ssa;

   void *mem_ctx = ralloc_context(NULL);
   BITSET_WORD *multi_use_elems = rzalloc_array_size(mem_ctx,
                                                     sizeof(*multi_use_elems),
                                                     BITSET_WORDS(num_ssas));
   struct hash_table_u64 *elem_uses = _mesa_hash_table_u64_create(mem_ctx);

   bool needs_reindex = false;
   pco_foreach_instr_in_func (instr, func) {
      if (instr->op != PCO_OP_VEC)
         continue;

      pco_foreach_instr_src_ssa (psrc, instr) {
         struct util_dynarray *uses =
            _mesa_hash_table_u64_search(elem_uses, psrc->val);
         if (!uses) {
            uses = rzalloc_size(elem_uses, sizeof(*uses));
            util_dynarray_init(uses, uses);
            _mesa_hash_table_u64_insert(elem_uses, psrc->val, uses);
         }

         if (uses->size > 0)
            BITSET_SET(multi_use_elems, psrc->val);

         pco_use use = {
            .instr = instr,
            .ref = psrc,
         };
         util_dynarray_append(uses, use);
      }
   }

   unsigned b;
   BITSET_FOREACH_SET (b, multi_use_elems, num_ssas) {
      struct util_dynarray *uses = _mesa_hash_table_u64_search(elem_uses, b);

      pco_instr *producer = NULL;
      pco_ref var;
      pco_foreach_instr_in_func (instr, func) {
         pco_foreach_instr_dest_ssa (pdest, instr) {
            if (pdest->val == b) {
               producer = instr;
               var = *pdest;
               break;
            }
         }

         if (producer)
            break;
      }
      assert(producer);

      pco_builder b =
         pco_builder_create(func, pco_cursor_after_instr(producer));

      util_dynarray_foreach (uses, pco_use, use) {
         b.cursor = pco_cursor_before_instr(use->instr);
         if (pco_ref_get_chans(var) <= 4) {
            pco_ref dest = pco_ref_new_ssa_clone(func, var);
            pco_mbyp(&b,
                     dest,
                     var,
                     .exec_cnd = pco_instr_has_exec_cnd(producer)
                                    ? pco_instr_get_exec_cnd(producer)
                                    : PCO_EXEC_CND_E1_ZX,
                     .rpt = pco_ref_get_chans(var));
            *use->ref = dest;
            /*
             * 2026-12-24: the live ranges compare indices: a copy numbered past the end started its vector's range at
             * the vec, where the vec's other sources end, so the vector took one of their registers and the copy
             * overwrote it (GLES3.1 draw_indirect.compute_interop.*.drawarrays_compute_data). G4P_NOVECREINDEX=1: old.
             */
            if (!g4p_opt(NOVECREINDEX))
               needs_reindex = true;
         } else {
            assert(use->instr->op == PCO_OP_VEC && producer->op == PCO_OP_VEC);

            pco_instr *instr =
               pco_instr_create(func,
                                1,
                                use->instr->num_srcs + producer->num_srcs - 1);
            instr->op = PCO_OP_VEC;

            instr->dest[0] = use->instr->dest[0];

            unsigned num_srcs = 0;
            for (unsigned s = 0; s < use->instr->num_srcs; ++s) {
               if (&use->instr->src[s] != use->ref) {
                  instr->src[num_srcs++] = use->instr->src[s];
               } else {
                  for (unsigned t = 0; t < producer->num_srcs; ++t)
                     instr->src[num_srcs++] = producer->src[t];
               }
            }

            pco_instr_set_exec_cnd(instr, pco_instr_get_exec_cnd(use->instr));
            pco_builder_insert_instr(&b, instr);

            pco_instr_delete(use->instr);
            needs_reindex = true;
         }
         progress = true;
      }
   }

   ralloc_free(mem_ctx);

   if (needs_reindex)
      pco_index(func->parent_shader, false);

   return progress;
}

typedef struct _pco_copy {
   pco_ref src;
   pco_ref dest;
   bool s1;

   bool done;
} pco_copy;

static inline bool
copy_blocked(pco_copy *copy, unsigned *temp_use_counts, unsigned lowest_temp)
{
   return temp_use_counts[pco_ref_get_temp(copy->dest) - lowest_temp] > 0;
}

static inline void
do_copy(pco_builder *b, enum pco_exec_cnd exec_cnd, pco_copy *copy)
{
   if (copy->s1)
      pco_movs1(b, copy->dest, copy->src, .exec_cnd = exec_cnd);
   else
      pco_mbyp(b, copy->dest, copy->src, .exec_cnd = exec_cnd);
}

static inline void
do_swap(pco_builder *b, enum pco_exec_cnd exec_cnd, pco_copy *copy)
{
   assert(!copy->s1);

   pco_mbyp2(b,
             copy->dest,
             pco_ref_reset_mods(copy->src),
             copy->src,
             copy->dest,
             .exec_cnd = exec_cnd);
}

static void emit_copies(pco_builder *b,
                        struct util_dynarray *copies,
                        enum pco_exec_cnd exec_cnd,
                        unsigned highest_temp,
                        unsigned lowest_temp)
{
   unsigned temp_range = highest_temp - lowest_temp + 1;
   unsigned *temp_use_counts =
      rzalloc_array_size(NULL, sizeof(*temp_use_counts), temp_range);
   pco_copy **temp_writes =
      rzalloc_array_size(NULL, sizeof(*temp_writes), temp_range);

   util_dynarray_foreach (copies, pco_copy, copy) {
      if (pco_ref_is_temp(copy->src))
         ++temp_use_counts[pco_ref_get_temp(copy->src) - lowest_temp];

      temp_writes[pco_ref_get_temp(copy->dest) - lowest_temp] = copy;
   }

   bool progress = true;
   while (progress) {
      progress = false;

      util_dynarray_foreach (copies, pco_copy, copy) {
         if (!copy->done && !copy_blocked(copy, temp_use_counts, lowest_temp)) {
            copy->done = true;
            progress = true;
            do_copy(b, exec_cnd, copy);

            if (pco_ref_is_temp(copy->src))
               --temp_use_counts[pco_ref_get_temp(copy->src) - lowest_temp];

            temp_writes[pco_ref_get_temp(copy->dest) - lowest_temp] = NULL;
         }
      }

      if (progress)
         continue;

      util_dynarray_foreach (copies, pco_copy, copy) {
         if (copy->done)
            continue;

         if (pco_refs_are_equal(copy->src, copy->dest, true)) {
            copy->done = true;
            continue;
         }

         do_swap(b, exec_cnd, copy);
         copy->src = pco_ref_reset_mods(copy->src);

         util_dynarray_foreach (copies, pco_copy, blocking) {
            if (blocking->done)
               continue;

            if (pco_ref_is_temp(blocking->src) &&
                pco_ref_get_temp(blocking->src) >=
                   pco_ref_get_temp(copy->dest) &&
                pco_ref_get_temp(blocking->src) <
                   (pco_ref_get_temp(copy->dest) + 1)) {
               blocking->src = pco_ref_offset(blocking->src,
                                              pco_ref_get_temp(copy->src) -
                                                 pco_ref_get_temp(copy->dest));
            }
         }

         copy->done = true;
      }
   }

   util_dynarray_foreach (copies, pco_copy, copy) {
      assert(copy->done);
   }

   ralloc_free(temp_writes);
   ralloc_free(temp_use_counts);
}

static void setup_spill_base(pco_shader *shader,
                             pco_ref spill_inst_addr_comps[2])
{
   pco_func *entry = pco_entrypoint(shader);
   pco_block *first_block = pco_func_first_block(entry);
   pco_builder b =
      pco_builder_create(entry, pco_cursor_before_block(first_block));

   assert(shader->data.common.spill_info.count > 0);
   unsigned base_addr_lo_idx = shader->data.common.spill_info.start;
   unsigned base_addr_hi_idx = shader->data.common.spill_info.start + 1;
   unsigned block_size_idx = shader->data.common.spill_info.start + 2;

   pco_ref base_addr_lo = pco_ref_hwreg(base_addr_lo_idx, PCO_REG_CLASS_SHARED);
   pco_ref base_addr_hi = pco_ref_hwreg(base_addr_hi_idx, PCO_REG_CLASS_SHARED);
   pco_ref block_size = pco_ref_hwreg(block_size_idx, PCO_REG_CLASS_SHARED);
   pco_ref local_addr_inst_num =
      pco_ref_hwreg(PCO_SR_LOCAL_ADDR_INST_NUM, PCO_REG_CLASS_SPEC);

   pco_imadd64(&b,
               spill_inst_addr_comps[0],
               spill_inst_addr_comps[1],
               block_size,
               local_addr_inst_num,
               base_addr_lo,
               base_addr_hi,
               pco_ref_null());
}


/*
 * apple-g4p: temporaries taken off the allocation limits for this compile (thread-local: Zink compiles on several
 * threads); a shader the A8 encoder refused is compiled again with fewer (pvr_arch_pipeline.c)
 */
__thread unsigned pco_apple_temp_cut;
__thread uint64_t pco_apple_ra_work;
__thread bool pco_apple_wg3d_retry;
__thread bool pco_apple_no_b1;
__thread bool pco_apple_cf_borrow;
__thread unsigned pco_apple_vin_keep = PCO_APPLE_VIN_KEEP;
__thread bool pco_apple_tgbar_budget;

/* the RA temporaries of a compute program in the barrier's budget mode (G4P_TGBARBUDGETTEMPS=n, default 12) */
static unsigned apple_tgbar_budget_temps(void)
{
   return g4p_opt(TGBARBUDGETTEMPS) ? (unsigned)atoi(g4p_opt(TGBARBUDGETTEMPS)) : 12u;
}
__thread unsigned pco_apple_border_emitted;
__thread uint8_t pco_apple_extras_used, pco_apple_extras_off;

/*
 * apple-g4p (2026-12-02): vector spilling for compute programs as well, for the compiles that set it (the
 * geometry / tessellation emulation's kernels and variants, pvr_arch_pipeline.c: their vectors are pointers and
 * poly's structs); other compute programs keep G4P_VECSPILL_CS=1.
 */
__thread bool pco_apple_vecspill_cs;

/*
 * apple-g4p (2026-12-27): vectors before scalars, for the compile after every other one was refused: a vertex program's
 * vec4 inputs, passed through behind 2000 instructions of 64-bit division, held 16 registers to the end while hundreds
 * of short scalars went to homes, which freed nothing (spirv_assembly.type.vec4.i64.rem_vert).
 */
__thread bool pco_apple_vec_first;

/*
 * apple-g4p (2026-12-27): one value a round, at most APPLE_SPILL1_ROUNDS of them, for the very last compile of a refused
 * program. A batch picks all its values from one round's graph and so spills some that a round later need not go:
 * robustness.image_robustness rg32f dontunroll fragment programs took more than 96 homes in batches, 91 this way.
 */
__thread bool pco_apple_spill_one;
#define APPLE_SPILL1_ROUNDS 300

/* apple-g4p: spilling to homes is on: r0..r2 are the reload registers (Rogue's memory spilling reserves five) */
static inline bool apple_homes(const pco_func *func, const pco_ra_ctx *ctx)
{
   return func->parent_shader->ctx->apple_usc && ctx->temp_alloc_offset == APPLE_RELOAD_REGS;
}

/* apple-g4p: the reload registers r0..r2 an instruction already uses as a destination */
static unsigned apple_reload_busy_dst(pco_instr *instr)
{
   unsigned busy = 0;
   pco_foreach_instr_dest (pother, instr) {
      if (pco_ref_is_reg(*pother) && pco_ref_get_reg_class(*pother) == PCO_REG_CLASS_TEMP &&
          pco_ref_get_reg_index(*pother) < APPLE_RELOAD_REGS)
         busy |= 1u << pco_ref_get_reg_index(*pother);
   }
   return busy;
}

/*
 * apple-g4p: ops whose A8 expansion reads every source before writing a destination (pco_apple.c: add64_32 and
 * imadd64 compute the low word into a scratch register first): a spilled definition may take a source's reload
 * register, only the destinations must differ
 */
static bool apple_dst_after_srcs(const pco_instr *instr)
{
   if (instr->op == PCO_OP_ADD64_32 || instr->op == PCO_OP_IMADD64)
      return true;
   /*
    * 2026-12-24: FMAD too (pco_apple.c enc_float_alu: one fused instruction, or the product in a scratch register and
    * an add): three spilled sources and a spilled result found no fourth register, and the shader was refused (GLES31
    * separate_shader.random.64, fragment). G4P_NOFMADREUSE=1: as before.
    */
   if (instr->op == PCO_OP_FMAD && !g4p_opt(NOFMADREUSE))
      return true;
   /*
    * A select group (pco_apple.c enc_movc_group) reads its values into its own scratch and writes the destination
    * last, in its final movc, outside fragment programs (their pair form writes the destination first): a spilled
    * select's definition may take a source's reload register. 2026-12-09, default: without it soft-fp64's three-way
    * selects (a spilled condition, two spilled values and a spilled result) found no fourth reload register, and
    * spill_home handed r0 out twice: the condition overwrote a value (float_controls fp64 rounding_rte_sub: the sign
    * came out 0xffffffff, phone and emulator alike). G4P_NOSELREUSE=1: as before.
    */
   return (instr->op == PCO_OP_BCSEL || instr->op == PCO_OP_CSEL) && !g4p_opt(NOSELREUSE) &&
          instr->parent_func->parent_shader->stage != MESA_SHADER_FRAGMENT;
}

/* apple-g4p: the reload registers r0..r2 an instruction already uses as a source or a destination */
static unsigned apple_reload_busy(pco_instr *instr)
{
   unsigned busy = 0;
   pco_foreach_instr_src (pother, instr) {
      if (pco_ref_is_reg(*pother) && pco_ref_get_reg_class(*pother) == PCO_REG_CLASS_TEMP &&
          pco_ref_get_reg_index(*pother) < APPLE_RELOAD_REGS)
         busy |= 1u << pco_ref_get_reg_index(*pother);
   }
   pco_foreach_instr_dest (pother, instr) {
      if (pco_ref_is_reg(*pother) && pco_ref_get_reg_class(*pother) == PCO_REG_CLASS_TEMP &&
          pco_ref_get_reg_index(*pother) < APPLE_RELOAD_REGS)
         busy |= 1u << pco_ref_get_reg_index(*pother);
   }
   return busy;
}

/*
 * apple-g4p (2026-12-27): the instructions that read or write each SSA value, in program order, for one spill round.
 * Every candidate's fit check and every pick's rewrite walked the whole program (two thirds of the compile time of
 * large unrolled shaders). It stays valid while a round spills: the moves put in only touch hardware registers and
 * new constants (apple_remat), and only those moves and a remade constant's own definition are deleted.
 */
struct apple_ssa_instrs {
   unsigned *first; /* num_ssas + 1 offsets into instrs */
   pco_instr **instrs;
};

static struct apple_ssa_instrs apple_index_ssa_instrs(void *mem, pco_func *func, unsigned num_ssas)
{
   struct apple_ssa_instrs ix = { .first = rzalloc_array_size(mem, sizeof(*ix.first), num_ssas + 2) };
   pco_instr **last = rzalloc_array_size(mem, sizeof(*last), num_ssas);

   /* counts at [val + 2], so that filling from [val + 1] leaves the offsets at [val] */
   for (unsigned pass = 0; pass < 2; pass++) {
      pco_foreach_instr_in_func (instr, func) {
         for (unsigned d = 0; d < 2; d++) {
            const unsigned nrefs = d ? instr->num_dests : instr->num_srcs;
            for (unsigned i = 0; i < nrefs; i++) {
               const pco_ref ref = d ? instr->dest[i] : instr->src[i];
               if (!pco_ref_is_ssa(ref) || ref.val >= num_ssas || last[ref.val] == instr)
                  continue;
               last[ref.val] = instr;
               if (pass)
                  ix.instrs[ix.first[ref.val + 1]++] = instr;
               else
                  ix.first[ref.val + 2]++;
            }
         }
      }
      if (!pass) {
         for (unsigned u = 2; u < num_ssas + 2; u++)
            ix.first[u] += ix.first[u - 1];
         ix.instrs = rzalloc_array_size(mem, sizeof(*ix.instrs), MAX2(ix.first[num_ssas + 1], 1u));
         memset(last, 0, sizeof(*last) * num_ssas);
      }
   }
   ralloc_free(last);
   return ix;
}

#define apple_foreach_ssa_instr(instr, ix, val)                                              \
   for (pco_instr **_p = (ix)->instrs + (ix)->first[val], *instr;                            \
        _p < (ix)->instrs + (ix)->first[(val) + 1] && ((instr) = *_p, true); _p++)

/* apple-g4p: whether spilling @picks (SSA indices) leaves every instruction within the three reload registers */
static bool apple_spill_fits(const struct apple_ssa_instrs *ix, const unsigned *picks, unsigned np)
{
   for (unsigned p = 0; p < np; p++) apple_foreach_ssa_instr (instr, ix, picks[p]) {
      const unsigned dbusy = apple_reload_busy_dst(instr);
      unsigned need = util_bitcount(apple_reload_busy(instr)), nsrc = util_bitcount(apple_reload_busy(instr) & ~dbusy),
               ndst = util_bitcount(dbusy);
      bool any = false;
      for (unsigned i = 0; i < np; i++) {
         bool src = false, dst = false;
         pco_foreach_instr_src_ssa (ps, instr)
            src |= ps->val == picks[i];
         pco_foreach_instr_dest_ssa (pd, instr)
            dst |= pd->val == picks[i];
         need += src + dst;
         nsrc += src;
         ndst += dst;
         any |= src || dst;
      }
      if (any && need > APPLE_RELOAD_REGS && !(apple_dst_after_srcs(instr) && nsrc <= APPLE_RELOAD_REGS && ndst <= APPLE_RELOAD_REGS))
         return false;
   }
   return true;
}

/*
 * apple-g4p (2026-12-04): the home store after a spilled definition keeps the definition's predicate. Unpredicated, a
 * predicated write (pco_cf's predicated ifs: `if(!p0) mbyp r0 = ...`) stored the reload register to the home for the
 * lanes that skipped it as well, overwriting the vreg's value there with whatever r0 held (poly's tess_tri, if I25:
 * tessellation fractional_even triangles DeviceLost, "fixed" by the extra moves of the old if prologue)
 */
static void apple_home_store(pco_builder *b, pco_ref home, pco_ref r, const pco_instr *def)
{
   pco_instr *st = pco_mbyp(b, home, r);
   if (pco_instr_has_exec_cnd(def) && pco_instr_has_exec_cnd(st))
      pco_instr_set_exec_cnd(st, pco_instr_get_exec_cnd(def));
}

/*
 * apple-g4p (2026-12-09): an instruction needs more reload registers than r0..r2. Going on would hand one out twice
 * (one value overwrites another: wrong results, never an error); the shader is refused instead (the stand-in), which
 * the driver compiles again with fewer temporaries, where the spills differ.
 */
static void apple_reload_overflow(pco_func *func, unsigned spill_index, const pco_instr *instr, const char *what, unsigned n)
{
   mesa_loge("pco/apple: %s (%%%u, op %s, home %u): refused", what, spill_index, pco_op_info[instr->op].str, n);
   if (!pco_apple_refusal[0])
      snprintf(pco_apple_refusal, sizeof(pco_apple_refusal), "register allocation (reload registers)");
   func->parent_shader->data.common.apple_stub = true;
}

/*
 * apple-g4p (2026-12-09): whether a select may read spilled value @n straight from its home when no reload register
 * is left. The select encoder (pco_apple_alu.c enc_movc_group_inner, apple_src_to_reg) copies an operand in a home
 * register (r32..r127) into its own scratch first. Vertex and fragment programs only: their homes are all registers
 * (no memory homes; more than PCO_APPLE_MAX_HOMES live is refused), whatever index they have before compaction. Soft-fp64's
 * fragment selects (a spilled condition, two spilled values and a spilled result, where the fragment pair form writes
 * the destination first so the result cannot share a source's reload register) were refused for want of a fourth.
 * G4P_NOSELHOME=1: refused as before.
 */
static bool apple_sel_reads_home(const pco_func *func, const pco_instr *instr)
{
   return (instr->op == PCO_OP_BCSEL || instr->op == PCO_OP_CSEL) &&
          func->parent_shader->stage != MESA_SHADER_COMPUTE && !g4p_opt(NOSELHOME);
}

/*
 * apple-g4p (2026-12-09): a select whose sources fill r0..r2 and whose definition is spilled too: find a source
 * reloaded by a move from a home just before the select (the reloads spill_home put there), make the select read the
 * home itself (apple_sel_reads_home) and drop the move. Returns the reload register freed, ~0 when there is none.
 */
static unsigned apple_sel_unreload(pco_instr *instr)
{
   for (pco_instr *mv = pco_prev_instr(instr); mv && mv->op == PCO_OP_MBYP; mv = pco_prev_instr(mv)) {
      const pco_ref d = mv->dest[0], h = mv->src[0];
      if (!pco_ref_is_reg(d) || pco_ref_get_reg_class(d) != PCO_REG_CLASS_TEMP ||
          pco_ref_get_reg_index(d) >= APPLE_RELOAD_REGS || !pco_ref_is_reg(h) ||
          pco_ref_get_reg_class(h) != PCO_REG_CLASS_TEMP || pco_ref_get_reg_index(h) < PCO_APPLE_HOME_BASE)
         continue;
      const unsigned k = pco_ref_get_reg_index(d);
      bool used = false;
      pco_foreach_instr_src (ps, instr) {
         if (pco_ref_is_reg(*ps) && pco_ref_get_reg_class(*ps) == PCO_REG_CLASS_TEMP &&
             pco_ref_get_reg_index(*ps) == k) {
            pco_ref nr = h;
            pco_ref_xfer_mods(&nr, ps, false);
            *ps = nr;
            used = true;
         }
      }
      if (!used)
         continue;
      pco_instr_delete(mv);
      return k;
   }
   return ~0U;
}

/* apple-g4p: a spill into a home above r31 (pco_ra's spilling state with homes) */
static void spill_home(unsigned spill_index, pco_func *func, pco_ra_ctx *ctx, const struct apple_ssa_instrs *ix,
                       bool reindex)
{
   const unsigned n = ctx->spilled_temps++;
   const pco_ref home = pco_ref_hwreg(PCO_APPLE_HOME_BASE + n, PCO_REG_CLASS_TEMP);
   pco_ref r = pco_ref_hwreg(n % APPLE_RELOAD_REGS, PCO_REG_CLASS_TEMP);

   apple_foreach_ssa_instr (instr, ix, spill_index) {
      pco_builder b = pco_builder_create(func, pco_cursor_before_instr(instr));
      pco_foreach_instr_dest_ssa (pdest, instr) {
         if (pdest->val != spill_index)
            continue;
         /*
          * 9.65: a reload register no source or other destination of this instruction holds: the encoder expands some
          * ops into several A8 instructions that write the destination before reading every source
          */
         unsigned dbusy = apple_reload_busy(instr);
         if (dbusy == APPLE_RELOAD_MASK && apple_dst_after_srcs(instr))
            dbusy = apple_reload_busy_dst(instr);
         unsigned dk = n % APPLE_RELOAD_REGS;
         for (unsigned t = 0; t < APPLE_RELOAD_REGS && (dbusy & (1u << dk)); t++)
            dk = (dk + 1) % APPLE_RELOAD_REGS;
         if ((dbusy & (1u << dk)) && apple_sel_reads_home(func, instr)) {
            /* a select: one source back to reading its home, its reload register for the definition */
            const unsigned freed = apple_sel_unreload(instr);
            if (freed != ~0U)
               dk = freed;
         }
         if (dbusy & (1u << dk) && apple_reload_busy(instr) & (1u << dk))
            apple_reload_overflow(func, spill_index, instr, "no free reload register for a spilled definition", n);
         r = pco_ref_hwreg(dk, PCO_REG_CLASS_TEMP);
         *pdest = r;
         pco_instr *next_instr = pco_next_instr(instr);
         if (next_instr && next_instr->op == PCO_OP_WDF)
            b.cursor = pco_cursor_after_instr(next_instr);
         else
            b.cursor = pco_cursor_after_instr(instr);
         apple_home_store(&b, home, r, instr);
         break;
      }

      b.cursor = pco_cursor_before_instr(instr);
      bool load_done = false;
      pco_foreach_instr_src_ssa (psrc, instr) {
         if (psrc->val != spill_index)
            continue;
         if (!load_done) {
            /* a reload register no other source of this instruction holds (earlier spills reloaded into r0..r2) */
            unsigned busy = apple_reload_busy(instr);
            if (busy == APPLE_RELOAD_MASK && apple_dst_after_srcs(instr)) { /* the sources' reload registers only */
               busy = 0;
               pco_foreach_instr_src (po, instr) {
                  if (pco_ref_is_reg(*po) && pco_ref_get_reg_class(*po) == PCO_REG_CLASS_TEMP &&
                      pco_ref_get_reg_index(*po) < APPLE_RELOAD_REGS)
                     busy |= 1u << pco_ref_get_reg_index(*po);
               }
            }
            unsigned k = 0;
            while (k < APPLE_RELOAD_REGS && (busy & (1u << k)))
               k++;
            load_done = true;
            if (k == APPLE_RELOAD_REGS && apple_sel_reads_home(func, instr)) {
               /* the select reads this one from its home (no reload register left) */
               r = home;
            } else {
               if (k == APPLE_RELOAD_REGS)
                  apple_reload_overflow(func, spill_index, instr, "more than three reloaded homes in one instruction", n);
               r = pco_ref_hwreg(k % APPLE_RELOAD_REGS, PCO_REG_CLASS_TEMP);
               pco_mbyp(&b, r, home);
            }
         }
         /* 9.65: keep the use's source modifiers (flr / abs / neg: glmark2 terrain's noise lost a floor here) */
         pco_ref nr = r;
         pco_ref_xfer_mods(&nr, psrc, false);
         *psrc = nr;
      }
   }

   if (reindex)
      pco_index(func->parent_shader, false);
}

/*
 * apple-g4p (2026-12-02): a NIR register (vreg: phis out of SSA) to a home, as spill_home: every write through a
 * reload register then to the home, every read from the home into a reload register. vregs had no spill cost, so a
 * program whose loops keep more of them live than the registers hold did not allocate (poly's tess_tri / tess_quad:
 * 161 vregs, "nothing left to spill"). Only the emulation's compute programs (pco_apple_vecspill_cs): pco_ra_func.
 */
static bool apple_vreg_spill_fits(pco_func *func, unsigned v)
{
   pco_foreach_instr_in_func (instr, func) {
      bool src = false, dst = false;
      pco_foreach_instr_src_vreg (psrc, instr)
         src |= psrc->val == v;
      pco_foreach_instr_dest_vreg (pdest, instr)
         dst |= pdest->val == v;
      if (!src && !dst)
         continue;
      if (util_bitcount(apple_reload_busy(instr)) + src + dst > APPLE_RELOAD_REGS)
         return false;
   }
   return true;
}

static void spill_vreg_home(unsigned v, pco_func *func, pco_ra_ctx *ctx)
{
   const unsigned n = ctx->spilled_temps++;
   const pco_ref home = pco_ref_hwreg(PCO_APPLE_HOME_BASE + n, PCO_REG_CLASS_TEMP);

   pco_foreach_instr_in_func_safe (instr, func) {
      pco_builder b = pco_builder_create(func, pco_cursor_before_instr(instr));

      /* the read first: the reload register then counts as busy for the write */
      bool load_done = false;
      pco_ref r = pco_ref_null();
      pco_foreach_instr_src_vreg (psrc, instr) {
         if (psrc->val != v)
            continue;
         if (!load_done) {
            const unsigned busy = apple_reload_busy(instr);
            unsigned k = 0;
            while (k < APPLE_RELOAD_REGS && (busy & (1u << k)))
               k++;
            if (k == APPLE_RELOAD_REGS)
               mesa_loge("pco/apple: no free reload register for a spilled vreg read (%u, op %s)", v,
                         pco_op_info[instr->op].str);
            r = pco_ref_hwreg(k % APPLE_RELOAD_REGS, PCO_REG_CLASS_TEMP);
            pco_mbyp(&b, r, home);
            load_done = true;
         }
         pco_ref nr = r;
         pco_ref_xfer_mods(&nr, psrc, false);
         *psrc = nr;
      }

      pco_foreach_instr_dest_vreg (pdest, instr) {
         if (pdest->val != v)
            continue;
         unsigned dbusy = apple_reload_busy(instr);
         if (dbusy == APPLE_RELOAD_MASK && apple_dst_after_srcs(instr))
            dbusy = apple_reload_busy_dst(instr);
         unsigned dk = n % APPLE_RELOAD_REGS;
         for (unsigned t = 0; t < APPLE_RELOAD_REGS && (dbusy & (1u << dk)); t++)
            dk = (dk + 1) % APPLE_RELOAD_REGS;
         if (dbusy & (1u << dk))
            mesa_loge("pco/apple: no free reload register for a spilled vreg write (%u, op %s)", v,
                      pco_op_info[instr->op].str);
         pco_ref d = pco_ref_hwreg(dk, PCO_REG_CLASS_TEMP);
         *pdest = d;
         pco_instr *next_instr = pco_next_instr(instr);
         b.cursor = next_instr && next_instr->op == PCO_OP_WDF ? pco_cursor_after_instr(next_instr)
                                                               : pco_cursor_after_instr(instr);
         apple_home_store(&b, home, d, instr);
         break;
      }
   }
   pco_index(func->parent_shader, false);
}

/* the most read vreg that fits to a home (spill_vreg_home); false: none, or not the emulation's compute programs */
/*
 * apple-g4p (2026-12-07): any compute program where allocation failed (@failed: nothing else left to spill), not only
 * the emulation's: GLES31 precision matrixcompmult lowp_compute.mat4 keeps 32 bounds-checked loads in vregs.
 */
static bool apple_cs_spills(bool failed)
{
   return pco_apple_vecspill_cs || (failed);
}

/* apple-g4p: the home index a reference names (spill_home's registers from PCO_APPLE_HOME_BASE), else ~0 */
static unsigned apple_ref_home(pco_ref ref)
{
   if (!pco_ref_is_reg(ref) || pco_ref_get_reg_class(ref) != PCO_REG_CLASS_TEMP ||
       pco_ref_get_reg_index(ref) < PCO_APPLE_HOME_BASE)
      return ~0U;
   const unsigned h = pco_ref_get_reg_index(ref) - PCO_APPLE_HOME_BASE;
   return h < PCO_APPLE_HOME_INDICES ? h : ~0U;
}

/*
 * apple-g4p (2026-12-20): a home that one loop iteration writes before reading is not live around the back edge:
 * its first reference is an unconditional write directly in the body of its innermost loop L, every reference is
 * inside L and none after it. Such a home lives from that write to its last reference (to the end of any loop
 * inside L that references it), not over the whole outermost loop: graphicsfuzz cov-loop-struct-array-field-set-
 * value-self-dependency's in-iteration temporaries counted as live across both loops, "more than 96 homes live"
 * (167 with the cap off). Shared rule with the encoder (pco_apple_homes.c). G4P_HOMELOOPWIDE=1: off.
 */
struct apple_hl {
   const pco_cf_node *loop;
   unsigned lo, hi;
};

/* the side (PCO_CF_NODE_FLAG_*) of if pif that blk is in, -1 if outside it */
static int apple_if_side(const pco_block *blk, const pco_cf_node *pif)
{
   for (const pco_cf_node *c = &blk->cf_node; c->parent; c = c->parent)
      if (c->parent == pif)
         return c->flag;
   return -1;
}

/* a home's first write may start its lifetime in this iteration: directly in the body of loop l, or directly in the
 * then side of an if directly in that body (then the else side has to write it first as well), vertex / fragment
 * only (compute: robustness2 sampled_image null_descriptor .comp crashed with it); *pif: that if */
static bool apple_iter_start(const pco_block *blk, const pco_cf_node *l, const pco_cf_node **pif, bool gfx)
{
   const pco_cf_node *p = blk->cf_node.parent;
   *pif = NULL;
   if (p == l)
      return blk->cf_node.flag == PCO_CF_NODE_FLAG_BODY;
   if (gfx && !g4p_opt(HOMEIFNOT) && p && p->type == PCO_CF_NODE_TYPE_IF && blk->cf_node.flag == PCO_CF_NODE_FLAG_IF_THEN &&
       p->parent == l && p->flag == PCO_CF_NODE_FLAG_BODY) {
      *pif = p;
      return true;
   }
   return false;
}

static unsigned apple_loop_chain(const pco_block *blk, const pco_cf_node **chain, unsigned max)
{
   unsigned k = 0;
   for (const pco_cf_node *c = &blk->cf_node; c->parent && k < max; c = c->parent)
      if (c->parent->type == PCO_CF_NODE_TYPE_LOOP)
         chain[k++] = c->parent;
   return k;
}

static const struct apple_hl *apple_hl_find(const struct apple_hl *loops, unsigned n, const pco_cf_node *l)
{
   for (unsigned i = 0; i < n; i++)
      if (loops[i].loop == l)
         return &loops[i];
   return NULL;
}

static void apple_home_ranges_in_loops(pco_func *func, unsigned *first, unsigned *last)
{
   struct apple_hl loops[128];
   unsigned nloops = 0, n = 0;
   pco_foreach_block_in_func (blk, func) {
      const pco_cf_node *chain[16];
      const unsigned k = apple_loop_chain(blk, chain, ARRAY_SIZE(chain));
      pco_foreach_instr_in_block (instr, blk) {
         for (unsigned i = 0; i < k; i++) {
            struct apple_hl *l = (struct apple_hl *)apple_hl_find(loops, nloops, chain[i]);
            if (!l) {
               if (nloops == ARRAY_SIZE(loops))
                  return;
               l = &loops[nloops++];
               *l = (struct apple_hl){ chain[i], ~0U, 0 };
            }
            l->lo = MIN2(l->lo, n), l->hi = MAX2(l->hi, n);
         }
         n++;
      }
   }
   unsigned *rf = malloc(sizeof(unsigned) * PCO_APPLE_HOME_INDICES * 3);
   const pco_cf_node **rl_loop = malloc(sizeof(*rl_loop) * PCO_APPLE_HOME_INDICES * 2);
   bool *elig = calloc(PCO_APPLE_HOME_INDICES, sizeof(bool));
   if (!rf || !rl_loop || !elig) {
      free(rf), free(rl_loop), free(elig);
      return;
   }
   unsigned *rl = rf + PCO_APPLE_HOME_INDICES, *ext = rl + PCO_APPLE_HOME_INDICES;
   const pco_cf_node **pend_if = rl_loop + PCO_APPLE_HOME_INDICES;
   for (unsigned h = 0; h < PCO_APPLE_HOME_INDICES; h++)
      rf[h] = ~0U, rl[h] = 0, ext[h] = 0, rl_loop[h] = NULL, pend_if[h] = NULL;
   n = 0;
   pco_foreach_block_in_func (blk, func) {
      const pco_cf_node *chain[16];
      const unsigned k = apple_loop_chain(blk, chain, ARRAY_SIZE(chain));
      pco_foreach_instr_in_block (instr, blk) {
         unsigned rd[16], nrd = 0;
         pco_foreach_instr_src (ps, instr) {
            const unsigned h = apple_ref_home(*ps);
            if (h != ~0U && nrd < ARRAY_SIZE(rd))
               rd[nrd++] = h;
         }
         const bool uncond = !pco_instr_has_mod(instr, PCO_OP_MOD_EXEC_CND) ||
                            pco_instr_get_exec_cnd(instr) == PCO_EXEC_CND_E1_ZX;
         for (unsigned pass = 0; pass < 2; pass++) {
            /* pass 0: the writes (dests), pass 1: the reads */
            unsigned hs[16], nh = 0;
            if (pass == 0) {
               pco_foreach_instr_dest (pd, instr) {
                  const unsigned h = apple_ref_home(*pd);
                  if (h != ~0U && nh < ARRAY_SIZE(hs))
                     hs[nh++] = h;
               }
            } else {
               memcpy(hs, rd, sizeof(unsigned) * nrd);
               nh = nrd;
            }
            for (unsigned j = 0; j < nh; j++) {
               const unsigned h = hs[j];
               if (rf[h] == ~0U) {
                  bool read_too = false;
                  for (unsigned r = 0; r < nrd; r++)
                     read_too |= rd[r] == h;
                  rf[h] = n;
                  rl_loop[h] = k ? chain[0] : NULL;
                  elig[h] = k && pass == 0 && !read_too && uncond && apple_iter_start(blk, chain[0], &pend_if[h],
                                                                                    func->parent_shader->stage != MESA_SHADER_COMPUTE);
               } else if (elig[h] && pend_if[h]) {
                  /* inside the if until its else side wrote it */
                  const int side = apple_if_side(blk, pend_if[h]);
                  if (side == PCO_CF_NODE_FLAG_IF_ELSE && blk->cf_node.parent == pend_if[h] && pass == 0 && uncond) {
                     bool read_too = false;
                     for (unsigned r = 0; r < nrd; r++)
                        read_too |= rd[r] == h;
                     elig[h] = !read_too;
                     pend_if[h] = NULL;
                  } else if (side != PCO_CF_NODE_FLAG_IF_THEN || !k || chain[0] != rl_loop[h]) {
                     elig[h] = false;
                  }
               } else if (elig[h]) {
                  unsigned i = 0;
                  while (i < k && chain[i] != rl_loop[h])
                     i++;
                  if (i == k) {
                     elig[h] = false;
                  } else if (i > 0) {
                     const struct apple_hl *d = apple_hl_find(loops, nloops, chain[i - 1]);
                     ext[h] = MAX2(ext[h], d ? d->hi : ~0U);
                  }
               }
               rl[h] = MAX2(rl[h], n);
            }
         }
         n++;
      }
   }

   for (unsigned h = 0; h < PCO_APPLE_HOME_INDICES; h++)
      if (elig[h] && first[h] != ~0U && ext[h] != ~0U) { /* still pending: only referenced in the then side */
         first[h] = rf[h];
         last[h] = MAX2(rl[h], ext[h]);
      }
   free(rf), free(rl_loop), free(elig);
}

/*
 * apple-g4p (2026-12-08): each home's lifetime by the encoder's rule (pco_apple.c apple_map_homes: the first and
 * last reference in program order, over the whole outermost loop for one inside a loop), in instructions (the
 * encoder counts instruction groups, which keep the order). first[h] = ~0: home h unused. Returns the number of
 * instructions, 0 if there are too many loops to follow.
 */
static unsigned apple_home_ranges(pco_func *func, unsigned *first, unsigned *last)
{
   for (unsigned h = 0; h < PCO_APPLE_HOME_INDICES; h++)
      first[h] = ~0U, last[h] = 0;
   struct { const pco_cf_node *loop; unsigned lo, hi; } loops[64];
   unsigned nloops = 0, n = 0;
   pco_foreach_block_in_func (blk, func) {
      const pco_cf_node *outer = NULL;
      for (const pco_cf_node *c = &blk->cf_node; c->parent; c = c->parent)
         if (c->parent->type == PCO_CF_NODE_TYPE_LOOP)
            outer = c->parent;
      int li = -1;
      for (unsigned l = 0; outer && l < nloops; l++)
         if (loops[l].loop == outer)
            li = l;
      if (outer && li < 0) {
         if (nloops == ARRAY_SIZE(loops))
            return 0;
         li = nloops++;
         loops[li].loop = outer;
         loops[li].lo = ~0U;
         loops[li].hi = 0;
      }
      pco_foreach_instr_in_block (instr, blk) {
         if (li >= 0) {
            loops[li].lo = MIN2(loops[li].lo, n);
            loops[li].hi = MAX2(loops[li].hi, n);
         }
         n++;
      }
   }
   const unsigned total = n;
   n = 0;
   pco_foreach_block_in_func (blk, func) {
      const pco_cf_node *outer = NULL;
      for (const pco_cf_node *c = &blk->cf_node; c->parent; c = c->parent)
         if (c->parent->type == PCO_CF_NODE_TYPE_LOOP)
            outer = c->parent;
      unsigned lo = ~0U, hi = 0;
      for (unsigned l = 0; outer && l < nloops; l++)
         if (loops[l].loop == outer)
            lo = loops[l].lo, hi = loops[l].hi;
      pco_foreach_instr_in_block (instr, blk) {
         const unsigned a = outer ? MIN2(lo, n) : n, b = outer ? MAX2(hi, n) : n;
         pco_foreach_instr_dest (pd, instr) {
            const unsigned h = apple_ref_home(*pd);
            if (h != ~0U)
               first[h] = MIN2(first[h], a), last[h] = MAX2(last[h], b);
         }
         pco_foreach_instr_src (ps, instr) {
            const unsigned h = apple_ref_home(*ps);
            if (h != ~0U)
               first[h] = MIN2(first[h], a), last[h] = MAX2(last[h], b);
         }
         n++;
      }
   }
   if (!g4p_opt(HOMELOOPWIDE))
      apple_home_ranges_in_loops(func, first, last);
   return total;
}

/*
 * apple-g4p (2026-12-08): the most homes live at once (per instruction: never more than the encoder's count per
 * group). Further spills only add homes, so it never falls from one round to the next.
 */
static unsigned apple_live_homes_peak(pco_func *func)
{
   unsigned *first = malloc(sizeof(unsigned) * PCO_APPLE_HOME_INDICES * 2);
   if (!first)
      return 0;
   unsigned *last = first + PCO_APPLE_HOME_INDICES;
   const unsigned total = apple_home_ranges(func, first, last);
   unsigned peak = 0;
   int *delta = total ? calloc(total + 2, sizeof(int)) : NULL;
   if (delta) {
      for (unsigned h = 0; h < PCO_APPLE_HOME_INDICES; h++) {
         if (first[h] == ~0U)
            continue;
         delta[first[h]]++;
         delta[last[h] + 1]--;
      }
      int live = 0;
      for (unsigned i = 0; i <= total; i++) {
         live += delta[i];
         peak = MAX2(peak, (unsigned)MAX2(live, 0));
      }
      free(delta);
   }
   free(first);
   return peak;
}

/*
 * apple-g4p (2026-12-08): home index compaction. pco_ra gives every spill a home index of its own, and the table
 * ends at PCO_APPLE_HOME_INDICES (the 11-bit register fields), while the values in homes mostly live briefly (a
 * store after the definition, reloads before the uses): robustness2 ...unroll...sampled_image programs reached 1900
 * indices with at most a few dozen live at once. Homes whose lifetimes do not overlap share an index (the encoder
 * shares their registers by the same rule anyway), with a gap of two instructions between them, so that a reload of
 * one and the store of the next never land in the same instruction group. Returns the number of indices used now
 * (the old number if nothing could be done).
 */
static unsigned apple_compact_homes(pco_func *func, unsigned nidx)
{
   const unsigned gap = 2;
   if (nidx > PCO_APPLE_HOME_INDICES) /* G4P_NOHOMECAP=1: references past the table are not followed */
      return nidx;
   unsigned *first = malloc(sizeof(unsigned) * PCO_APPLE_HOME_INDICES * 3);
   if (!first)
      return nidx;
   unsigned *last = first + PCO_APPLE_HOME_INDICES, *map = last + PCO_APPLE_HOME_INDICES;
   if (!apple_home_ranges(func, first, last)) {
      free(first);
      return nidx;
   }
   /* linear scan in order of first reference: a slot is free once its last value ended gap instructions before */
   unsigned *slot_until = malloc(sizeof(unsigned) * PCO_APPLE_HOME_INDICES);
   bool *done = calloc(PCO_APPLE_HOME_INDICES, sizeof(bool));
   unsigned nslots = 0;
   if (!slot_until || !done) {
      free(slot_until);
      free(done);
      free(first);
      return nidx;
   }
   for (unsigned h = 0; h < PCO_APPLE_HOME_INDICES; h++)
      map[h] = h;
   for (;;) {
      unsigned best = ~0U;
      for (unsigned h = 0; h < nidx; h++)
         if (!done[h] && first[h] != ~0U && (best == ~0U || first[h] < first[best]))
            best = h;
      if (best == ~0U)
         break;
      done[best] = true;
      unsigned q = 0;
      while (q < nslots && slot_until[q] + gap >= first[best])
         q++;
      if (q == nslots)
         nslots++;
      slot_until[q] = last[best];
      map[best] = q;
   }
   free(slot_until);
   free(done);
   if (nslots >= nidx) {
      free(first);
      return nidx;
   }
   pco_foreach_instr_in_func (instr, func) {
      pco_foreach_instr_dest (pd, instr) {
         const unsigned h = apple_ref_home(*pd);
         if (h != ~0U)
            pd->val = PCO_APPLE_HOME_BASE + map[h];
      }
      pco_foreach_instr_src (ps, instr) {
         const unsigned h = apple_ref_home(*ps);
         if (h != ~0U)
            ps->val = PCO_APPLE_HOME_BASE + map[h];
      }
   }
   free(first);
   return nslots;
}

static bool apple_try_spill_vreg(pco_func *func, pco_ra_ctx *ctx, struct ra_graph *ra_graph, unsigned num_ssas,
                                 unsigned num_vregs, bool failed, const bool *needs_low)
{
   /*
    * 2026-12-08: vertex / fragment programs as well, once allocation failed (nothing else left to spill): their
    * homes are registers above r31 like compute's first 96, and the shaders that reach this were refused before
    * (robustness2 sampled_image ...3d / cube_array .vert: 73 vregs, "nothing left to spill"). Programs that allocate
    * are unchanged. It was opt-in: on the f20 shim sample every program it let allocate still needed more than 96
    * live homes (refused by the encoder), and one took 118 s instead of 14 s to be refused (613 rounds, 1912 homes).
    * 2026-12-20: the default, with the loop-local home rules (apple_home_ranges_in_loops) and the bounds below:
    * robustness2 ...sampled_image...null_descriptor...cube_array.frag encodes and passes on the A8.
    * G4P_NOVREGSPILLGFX=1: off.
    */
   if (!apple_homes(func, ctx) || !apple_cs_spills(failed) ||
       (func->parent_shader->stage != MESA_SHADER_COMPUTE && (!failed || g4p_opt(NOVREGSPILLGFX))) ||
       !num_vregs)
      return false;
   /*
    * 2026-12-20: vertex / fragment: stop where the other spills stop (more than 96 homes live: the encoder refuses
    * it), and after G4P_VREGSPILLGFXMAX rounds (default 160): robustness2 ...unroll...sampled_image...2d_array.frag
    * spent more than 15 minutes in vreg rounds (one allocation each) before this.
    */
   if (func->parent_shader->stage != MESA_SHADER_COMPUTE) {
      const char *mx = g4p_opt(VREGSPILLGFXMAX);
      if (ctx->spill_rounds >= (mx ? (unsigned)atoi(mx) : 160u))
         return false;
      if (ctx->spilled_temps > PCO_APPLE_MAX_HOMES && !g4p_opt(NOLIVEHOMECAP) &&
          apple_live_homes_peak(func) > PCO_APPLE_MAX_HOMES)
         return false;
   }
   unsigned *vuses = rzalloc_array_size(NULL, sizeof(*vuses), num_vregs);
   pco_foreach_instr_in_func (instr, func) {
      pco_foreach_instr_src_vreg (psrc, instr)
         ++vuses[psrc->val];
   }
   for (unsigned u = 0; u < num_ssas; ++u)
      ra_set_node_spill_cost(ra_graph, u, 0.0f);
   /* 2026-12-21: the low class's (a loop counter's phi register) last, as in the SSA spill costs */
   for (unsigned u = 0; u < num_vregs; ++u)
      ra_set_node_spill_cost(ra_graph,
                             num_ssas + u,
                             (float)vuses[u] * (needs_low && needs_low[num_ssas + u] ? 1000.0f : 1.0f));
   ralloc_free(vuses);
   for (unsigned tries = 0; tries < 64; tries++) {
      const unsigned node = ra_get_best_spill_node(ra_graph);
      if (node == ~0u || node < num_ssas || node >= num_ssas + num_vregs)
         break;
      if (apple_vreg_spill_fits(func, node - num_ssas)) {
         ctx->spill_rounds++;
         spill_vreg_home(node - num_ssas, func, ctx);
         return true;
      }
      ra_set_node_spill_cost(ra_graph, node, 0.0f);
   }
   return false;
}

/*
 * apple-g4p (2026-12-02): vector spilling. A vector the allocator needs contiguous registers for cannot use the
 * three reload registers, so it is split around its homes instead: after the definition every component goes to its
 * own home (comp + mbyp: the comp shares the vector's registers), before each use a new vector is assembled from the
 * homes (mbyp into scalars coalesced by a vec), and a component read (comp) becomes a scalar move from its home before
 * each use of it. The vector keeps a short life at its definition, the new ones at their uses; all of them go to
 * vspill_done and are not spilled again. Only reached where allocation failed before (nothing scalar left to spill
 * at the register cap), so programs that allocated before are unchanged. G4P_NOVECSPILL=1: off.
 */
static void vspill_mark(pco_ra_ctx *ctx, pco_instr *instr)
{
   _mesa_set_add(ctx->vspill_done, instr);
}

static pco_ref vspill_reload(pco_builder *b, pco_ra_ctx *ctx, pco_func *func, unsigned home)
{
   pco_ref t = pco_ref_new_ssa32(func);
   vspill_mark(ctx, pco_mbyp(b, t, pco_ref_hwreg(PCO_APPLE_HOME_BASE + home, PCO_REG_CLASS_TEMP)));
   return t;
}

static pco_instr *vspill_find_def(pco_func *func, unsigned val)
{
   pco_instr *sdef = NULL;
   pco_foreach_instr_in_func (instr, func) {
      pco_foreach_instr_dest_ssa (pd, instr) {
         if (pd->val == val)
            sdef = instr;
      }
   }
   return sdef;
}

/*
 * apple-g4p (2026-12-07): a vec's source @src to homes after its definition and back right before the vec (@b): a
 * scalar as one home; a vector (a load's result) component by component, rebuilt there from its homes; a vector made
 * by another vec rebuilt there from its own sources the same way (nested coalescing: GLES31 usubborrow uvec4
 * geometry's vertex program kept two 6-register store vectors live from their 4-component loads on, across a third,
 * and nothing was left to spill). Null: nothing to do (already a reload).
 */
static pco_ref vspill_src_home(pco_builder *b, pco_ra_ctx *ctx, pco_func *func, pco_ref src, unsigned depth)
{
   pco_instr *sdef = vspill_find_def(func, src.val);
   if (!sdef || _mesa_set_search(ctx->vspill_done, sdef) || depth > 4)
      return pco_ref_null();
   const unsigned chans = pco_ref_get_chans(src);
   pco_ref sv = pco_ref_reset_mods(src);

   if (sdef->op == PCO_OP_VEC && chans > 1) {
      pco_ref srcs[16];
      unsigned n = 0;
      bool changed = false;
      pco_foreach_instr_src (ps, sdef) {
         if (n >= ARRAY_SIZE(srcs))
            return pco_ref_null();
         pco_ref r = *ps;
         if (pco_ref_is_ssa(r)) {
            pco_ref t = vspill_src_home(b, ctx, func, r, depth + 1);
            if (!pco_ref_is_null(t)) {
               pco_ref_xfer_mods(&t, ps, false);
               r = t;
               changed = true;
            }
         }
         srcs[n++] = r;
      }
      if (!changed)
         return pco_ref_null();
      pco_ref nv = pco_ref_new_ssa(func, pco_ref_get_bits(sv), chans);
      vspill_mark(ctx, pco_vec(b, nv, n, srcs));
      return nv;
   }

   if (chans > 16)
      return pco_ref_null();
   if (chans > 1 && g4p_opt(SPILLDBG))
      mesa_loge("pco/apple: vec source %%%u (%u chans, op %s) to homes", src.val, chans, pco_op_info[sdef->op].str);
   const unsigned h = ctx->spilled_temps;
   ctx->spilled_temps += chans;
   pco_instr *snext = pco_next_instr(sdef);
   pco_builder sb = pco_builder_create(func, snext && snext->op == PCO_OP_WDF ? pco_cursor_after_instr(snext)
                                                                              : pco_cursor_after_instr(sdef));
   if (chans == 1) {
      vspill_mark(ctx, pco_mbyp(&sb, pco_ref_hwreg(PCO_APPLE_HOME_BASE + h, PCO_REG_CLASS_TEMP), sv));
      return vspill_reload(b, ctx, func, h);
   }
   pco_ref srcs[16];
   for (unsigned c = 0; c < chans; c++) {
      pco_ref t = pco_ref_new_ssa32(func);
      vspill_mark(ctx, pco_comp(&sb, t, sv, pco_ref_val16(c)));
      vspill_mark(ctx, pco_mbyp(&sb, pco_ref_hwreg(PCO_APPLE_HOME_BASE + h + c, PCO_REG_CLASS_TEMP), t));
   }
   for (unsigned c = 0; c < chans; c++)
      srcs[c] = vspill_reload(b, ctx, func, h + c);
   pco_ref nv = pco_ref_new_ssa(func, pco_ref_get_bits(sv), chans);
   vspill_mark(ctx, pco_vec(b, nv, chans, srcs));
   return nv;
}

/*
 * apple-g4p (2026-12-27): vecs nothing reads any more, left where vspill_src_home rebuilt a nested one next to its use:
 * their sources still counted as sharing their registers (overrides), so those were never spilled and stayed live up
 * to the dead vec (KHR gpu_shader5.texture_gather_offset_color_*: nine dead vec4, 36 values pinned, "nothing left to
 * spill"). A vec of such a vec dies with it. G4P_KEEPDEADVEC=1: old.
 */
static void vspill_delete_dead_vecs(pco_func *func, pco_ra_ctx *ctx)
{
   if (g4p_opt(KEEPDEADVEC))
      return;
   bool *used = malloc(func->next_ssa * sizeof(*used));
   bool progress = used != NULL;
   while (progress) {
      progress = false;
      memset(used, 0, func->next_ssa * sizeof(*used));
      pco_foreach_instr_in_func (instr, func) {
         pco_foreach_instr_src_ssa (psrc, instr)
            used[psrc->val] = true;
      }
      pco_foreach_if_in_func (pif, func) {
         if (pco_ref_is_ssa(pif->cond))
            used[pif->cond.val] = true;
      }
      pco_foreach_instr_in_func_safe (instr, func) {
         if (instr->op != PCO_OP_VEC || !pco_ref_is_ssa(instr->dest[0]) || used[instr->dest[0].val] ||
             _mesa_set_search(ctx->vspill_done, instr))
            continue;
         pco_instr_delete(instr);
         progress = true;
      }
   }
   free(used);
}

static void spill_vec_home(unsigned vi, pco_func *func, pco_ra_ctx *ctx)
{
   void *mem = ralloc_context(NULL);
   struct util_dynarray users = UTIL_DYNARRAY_INIT; /* instructions reading the vector or one of its comps */
   util_dynarray_init(&users, mem);
   struct util_dynarray comps = UTIL_DYNARRAY_INIT; /* comp instructions of the vector */
   util_dynarray_init(&comps, mem);
   pco_instr *def = NULL;
   pco_ref vref = pco_ref_null();

   pco_foreach_instr_in_func (instr, func) {
      pco_foreach_instr_dest_ssa (pdest, instr) {
         if (pdest->val == vi) {
            def = instr;
            vref = *pdest;
         }
      }
      if (instr->op == PCO_OP_COMP && pco_ref_is_ssa(instr->src[0]) && instr->src[0].val == vi &&
          pco_ref_is_ssa(instr->dest[0])) {
         util_dynarray_append(&comps, instr);
         continue;
      }
      bool reads = false;
      pco_foreach_instr_src_ssa (psrc, instr)
         reads |= psrc->val == vi;
      if (reads)
         util_dynarray_append(&users, instr);
   }
   assert(def);

   /*
    * a vector made by a vec: its scalar sources share its registers (overrides), so its registers are live from the
    * first source's definition on (GLES3 outerproduct.mediump_fragment.mat4: store data made early, stored at the
    * end). First each such source goes to a home after its definition and comes back right before the vec (no longer
    * coalesced; vector sources too since 2026-12-07, vspill_src_home); the vector itself is spilled when picked again.
    * G4P_VECSPILL_NOSRC=1: the vector only;
    */
   if (def->op == PCO_OP_VEC && !g4p_opt(VECSPILL_NOSRC)) {
      unsigned nsrc = 0;
      pco_builder db = pco_builder_create(func, pco_cursor_before_instr(def));
      pco_foreach_instr_src_ssa (psrc, def) {
         pco_ref t = vspill_src_home(&db, ctx, func, *psrc, 0);
         if (pco_ref_is_null(t))
            continue;
         pco_ref_xfer_mods(&t, psrc, false);
         *psrc = t;
         nsrc++;
      }
      if (nsrc) {
         if (g4p_opt(SPILLDBG))
            mesa_loge("pco/apple: vec %%%u: %u sources to homes", vi, nsrc);
         ralloc_free(mem);
         vspill_delete_dead_vecs(func, ctx);
         pco_index(func->parent_shader, false);
         return;
      }
   }

   const unsigned chans = pco_ref_get_chans(vref);
   const unsigned base = ctx->spilled_temps;
   ctx->spilled_temps += chans;

   /* the component reads: each comp's value is moved from its home right before each of its uses */
   util_dynarray_foreach (&comps, pco_instr *, pc) {
      pco_instr *comp = *pc;
      const unsigned c = pco_ref_get_imm(comp->src[1]);
      const unsigned cv = comp->dest[0].val;
      pco_foreach_instr_in_func (instr, func) {
         if (instr == comp)
            continue;
         pco_ref t = pco_ref_null();
         pco_foreach_instr_src_ssa (psrc, instr) {
            if (psrc->val != cv)
               continue;
            if (pco_ref_is_null(t)) {
               pco_builder b = pco_builder_create(func, pco_cursor_before_instr(instr));
               t = vspill_reload(&b, ctx, func, base + c);
            }
            pco_ref nr = t;
            pco_ref_xfer_mods(&nr, psrc, false);
            *psrc = nr;
         }
      }
      pco_instr_delete(comp);
   }

   /* the whole-vector reads: a new vector from the homes */
   util_dynarray_foreach (&users, pco_instr *, pu) {
      pco_instr *instr = *pu;
      pco_builder b = pco_builder_create(func, pco_cursor_before_instr(instr));
      pco_ref srcs[16];
      assert(chans <= ARRAY_SIZE(srcs));
      for (unsigned c = 0; c < chans; c++)
         srcs[c] = vspill_reload(&b, ctx, func, base + c);
      pco_ref nv = pco_ref_new_ssa(func, pco_ref_get_bits(vref), chans);
      vspill_mark(ctx, pco_vec(&b, nv, chans, srcs));
      pco_foreach_instr_src_ssa (psrc, instr) {
         if (psrc->val != vi)
            continue;
         pco_ref nr = nv;
         pco_ref_xfer_mods(&nr, psrc, false);
         *psrc = nr;
      }
   }

   /* the definition: every component into its home (after the data fence of a load / sample) */
   pco_instr *next = pco_next_instr(def);
   pco_builder b = pco_builder_create(func, next && next->op == PCO_OP_WDF ? pco_cursor_after_instr(next)
                                                                             : pco_cursor_after_instr(def));
   for (unsigned c = 0; c < chans; c++) {
      pco_ref t = pco_ref_new_ssa32(func);
      vspill_mark(ctx, pco_comp(&b, t, vref, pco_ref_val16(c)));
      vspill_mark(ctx, pco_mbyp(&b, pco_ref_hwreg(PCO_APPLE_HOME_BASE + base + c, PCO_REG_CLASS_TEMP), t));
   }
   vspill_mark(ctx, def);

   if (g4p_opt(SPILLDBG))
      mesa_loge("pco/apple: vector %%%u (%u chans, op %s) to homes %u..%u: %u reads, %u comps", vi, chans,
                pco_op_info[def->op].str, base, base + chans - 1, (unsigned)util_dynarray_num_elements(&users, pco_instr *),
                (unsigned)util_dynarray_num_elements(&comps, pco_instr *));
   ralloc_free(mem);
   pco_index(func->parent_shader, false);
}

/* apple-g4p: the vector spill_vec_home spills next (~0: none left) */
static unsigned apple_pick_vector(pco_func *func, pco_ra_ctx *ctx, struct ra_graph *ra_graph, void *mem,
                                  struct hash_table_u64 *overrides, unsigned num_ssas)
{
   float *vcost = rzalloc_array_size(mem, sizeof(*vcost), num_ssas);
   pco_foreach_instr_in_func (instr, func) {
      pco_foreach_instr_src_ssa (psrc, instr) {
         if (pco_ref_get_chans(*psrc) > 1)
            vcost[psrc->val] += 1.0f;
      }
   }
   pco_foreach_instr_in_func (instr, func) {
      pco_foreach_instr_dest_ssa (pdest, instr) {
         /* 2026-12-02: at most 16 components (spill_vec_home's rebuild; Vulkan opaque_type_indexing compute) */
         if (pco_ref_get_chans(*pdest) < 2 || pco_ref_get_chans(*pdest) > 16 ||
             _mesa_hash_table_u64_search(overrides, pdest->val) ||
             _mesa_set_search(ctx->vspill_done, instr))
            vcost[pdest->val] = 0.0f;
      }
   }
   /* a component read as an if condition (not an instruction source spill_vec_home rewrites): not that vector */
   pco_foreach_if_in_func (pif, func) {
      if (!pco_ref_is_ssa(pif->cond))
         continue;
      pco_foreach_instr_in_func (instr, func) {
         if (instr->op == PCO_OP_COMP && pco_ref_is_ssa(instr->dest[0]) && instr->dest[0].val == pif->cond.val &&
             pco_ref_is_ssa(instr->src[0]))
            vcost[instr->src[0].val] = 0.0f;
      }
   }
   for (unsigned u = 0; u < num_ssas; ++u)
      ra_set_node_spill_cost(ra_graph, u, vcost[u]);
   const unsigned vi = ra_get_best_spill_node(ra_graph);
   return vi < num_ssas ? vi : ~0u;
}

/*
 * apple-g4p (2026-12-07): a constant (movi32 of an immediate) picked for spilling is made again right before each use
 * instead of going to a home: no home, no reload register, and its long life ends. GLES / Vulkan programs keep
 * constants live across thousands of instructions (Vulkan robustness2 *.dontunroll.*.frag: 13 of the 43 values live
 * at the peak, 248 homes, refused past 96). The new moves are never spilled again. G4P_NOREMAT=1: off.
 */
static bool apple_remat(unsigned spill_index, pco_func *func, pco_ra_ctx *ctx, const struct apple_ssa_instrs *ix,
                        bool reindex)
{
   pco_instr *def = NULL;
   apple_foreach_ssa_instr (instr, ix, spill_index) {
      pco_foreach_instr_dest_ssa (pdest, instr) {
         if (pdest->val == spill_index)
            def = instr;
      }
   }
   if (!def || def->op != PCO_OP_MOVI32 || def->num_dests != 1 || pco_ref_get_chans(def->dest[0]) != 1 ||
       !pco_ref_is_imm(def->src[0]))
      return false;
   pco_foreach_if_in_func (pif, func) {
      if (pco_ref_is_ssa(pif->cond) && pif->cond.val == spill_index)
         return false;
   }
   if (!ctx->remat_done)
      ctx->remat_done = _mesa_pointer_set_create(NULL);
   const pco_ref imm = def->src[0];
   apple_foreach_ssa_instr (instr, ix, spill_index) {
      if (instr == def)
         continue;
      pco_ref t = pco_ref_null();
      pco_foreach_instr_src_ssa (psrc, instr) {
         if (psrc->val != spill_index)
            continue;
         if (pco_ref_is_null(t)) {
            pco_builder b = pco_builder_create(func, pco_cursor_before_instr(instr));
            t = pco_ref_new_ssa32(func);
            _mesa_set_add(ctx->remat_done, pco_movi32(&b, t, imm));
         }
         pco_ref nr = t;
         pco_ref_xfer_mods(&nr, psrc, false);
         *psrc = nr;
      }
   }
   pco_instr_delete(def);
   if (reindex)
      pco_index(func->parent_shader, false);
   return true;
}

static void spill(unsigned spill_index, pco_func *func, pco_ra_ctx *ctx, const struct apple_ssa_instrs *ix)
{
   if (apple_homes(func, ctx) && !g4p_opt(NOREMAT) &&
       apple_remat(spill_index, func, ctx, ix, true))
      return;
   if (apple_homes(func, ctx)) {
      spill_home(spill_index, func, ctx, ix, true);
      return;
   }
   unsigned spill_offset = ctx->spilled_temps++;

   pco_foreach_instr_in_func (instr, func) {
      pco_builder b = pco_builder_create(func, pco_cursor_before_instr(instr));
      pco_foreach_instr_dest_ssa (pdest, instr) {
         if (pdest->val != spill_index)
            continue;

         pco_ref imm_off = pco_ref_imm32(spill_offset);
         pco_movi32(&b, ctx->spill_data, imm_off);
         pco_imadd64(&b,
                     ctx->spill_addr_comps[0],
                     ctx->spill_addr_comps[1],
                     ctx->spill_data,
                     pco_4,
                     ctx->spill_inst_addr_comps[0],
                     ctx->spill_inst_addr_comps[1],
                     pco_ref_null());

         /**/

         *pdest = ctx->spill_data;

         pco_instr *next_instr = pco_next_instr(instr);
         if (next_instr && next_instr->op == PCO_OP_WDF)
            b.cursor = pco_cursor_after_instr(next_instr);
         else
            b.cursor = pco_cursor_after_instr(instr);

         pco_st32(&b,
                  ctx->spill_data,
                  pco_ref_drc(PCO_DRC_0),
                  pco_ref_imm8(1),
                  ctx->spill_addr_data,
                  pco_ref_null(),
                  .mcu_cache_mode_st = PCO_MCU_CACHE_MODE_ST_WRITE_THROUGH);

         pco_wdf(&b, pco_ref_drc(PCO_DRC_0));

         break;
      }

      b.cursor = pco_cursor_before_instr(instr);
      bool load_done = false;
      pco_foreach_instr_src_ssa (pdest, instr) {
         if (pdest->val != spill_index)
            continue;

         if (!load_done) {
            pco_ref imm_off = pco_ref_imm32(spill_offset);
            pco_movi32(&b, ctx->spill_data, imm_off);
            pco_imadd64(&b,
                        ctx->spill_addr_comps[0],
                        ctx->spill_addr_comps[1],
                        ctx->spill_data,
                        pco_4,
                        ctx->spill_inst_addr_comps[0],
                        ctx->spill_inst_addr_comps[1],
                        pco_ref_null());

            pco_ld(&b,
                   ctx->spill_data,
                   pco_ref_drc(PCO_DRC_0),
                   pco_ref_imm8(1),
                   ctx->spill_addr,
                   .mcu_cache_mode_ld = PCO_MCU_CACHE_MODE_LD_NORMAL);

            pco_wdf(&b, pco_ref_drc(PCO_DRC_0));

            load_done = true;
         }

         pco_ref nr = ctx->spill_data;
         pco_ref_xfer_mods(&nr, pdest, false);
         *pdest = nr;
      }
   }

   pco_index(func->parent_shader, false);
}

/**
 * \brief Performs register allocation on a function.
 *
 * \param[in,out] func PCO shader.
 * \param[in,out] ctx Register allocation context.
 * \return True if registers were allocated.
 */
/* apple-g4p: the instruction is inside a loop (pco_ra_func's low register class) */
static bool g4p_ra_in_loop(const pco_instr *instr)
{
   for (const pco_cf_node *n = instr->parent_block->cf_node.parent; n; n = n->parent)
      if (n->type == PCO_CF_NODE_TYPE_LOOP)
         return true;
   return false;
}

/*
 * apple-g4p (2026-12-21): the A8's registers sit in four banks (r mod 4; an instruction whose register shares the bank
 * of one 1 or 2 instructions earlier stalls, ~2 % of a loop each: re/A8-GPU-MODEL.md). Scalars used by nearby
 * instructions take registers of different banks where one of the lowest free four allows: neighbours within 2
 * (weight 4) or 4 (1) instructions of the same block, x8 in loops. The banks of temporaries relative to each other do
 * not depend on where the encoder places them (one offset for all). G4P_RABANK=0: lowest free register.
 */
struct g4p_bank_nb {
   unsigned node, w;
};

struct g4p_bank_data {
   struct ra_graph *g;
   struct util_dynarray *nb; /* per node: struct g4p_bank_nb */
   const bool *scalar;
   unsigned ntemps, nregs;
   const unsigned *loop_blk; /* per node: the loop block it is used in (~0: none / several) */
   unsigned (*hist)[4];      /* per loop block: registers chosen per bank so far */
};

static unsigned g4p_bank_select(unsigned n, BITSET_WORD *regs, void *data, bool optimistic)
{
   const struct g4p_bank_data *d = data;
   unsigned cand[4], nc = 0, r;
   BITSET_FOREACH_SET (r, regs, d->ntemps) {
      cand[nc++] = r;
      if (nc == 4 || !d->scalar[n] || !util_dynarray_num_elements(&d->nb[n], struct g4p_bank_nb))
         break;
   }
   if (!nc) { /* only vertex-input registers left */
      BITSET_FOREACH_SET (r, regs, d->nregs)
         return r;
   }
   unsigned best = cand[0], best_cost = ~0u;
   for (unsigned c = 0; c < nc; c++) {
      unsigned cost = 0;
      util_dynarray_foreach (&d->nb[n], struct g4p_bank_nb, e) {
         const unsigned q = ra_get_node_reg(d->g, e->node);
         if (q != NO_REG && q < d->ntemps && d->scalar[e->node] && q % 4 == cand[c] % 4)
            cost += e->w;
      }
      /* a loop block's scalars spread over the four banks (the encoder's FMA order needs them balanced) */
      if (d->loop_blk[n] != ~0u)
         cost += 4 * d->hist[d->loop_blk[n]][cand[c] % 4];
      if (cost < best_cost)
         best_cost = cost, best = cand[c];
   }
   if (d->loop_blk[n] != ~0u && best < d->ntemps)
      d->hist[d->loop_blk[n]][best % 4]++;
   return best;
}

static bool pco_ra_func(pco_func *func, pco_ra_ctx *ctx)
{
   /* TODO: support multiple functions and calls. */
   assert(func->type == PCO_FUNC_TYPE_ENTRYPOINT ||
          func->type == PCO_FUNC_TYPE_PREAMBLE);

   /* TODO: loop lifetime extension.
    * TODO: track successors/predecessors.
    */

   unsigned num_rsvd_vtxins = func->parent_shader->data.common.vtxins;
   unsigned num_ssas = func->next_ssa;
   unsigned num_vregs = func->next_vreg;
   unsigned num_vars = num_ssas + num_vregs + num_rsvd_vtxins;

   /* Collect used bit sizes. */
   uint8_t used_bits = 0;
   pco_foreach_instr_in_func (instr, func) {
      pco_foreach_instr_dest_ssa (pdest, instr) {
         used_bits |= (1 << pdest->bits);
      }
   }

   /* vregs are always 32x1. */
   if (num_vregs > 0) {
      used_bits |= (1 << PCO_BITS_32);
   }

   /* No registers to allocate. */
   if (!used_bits) {
      ctx->state = PCO_RA_CTX_STATE_DONE;
      return false;
   }

   /* 64-bit vars should've been lowered by now. */
   assert(!(used_bits & (1 << PCO_BITS_64)));

   /* TODO: support multiple bit sizes. */
   bool only_32bit = used_bits == (1 << PCO_BITS_32);
   assert(only_32bit);

   struct ra_regs *ra_regs =
      ra_alloc_reg_set(func,
                       ctx->allocable_temps + ctx->allocable_vtxins,
                       !only_32bit);

   BITSET_WORD *comps =
      rzalloc_array_size(ra_regs, sizeof(*comps), BITSET_WORDS(num_ssas));

   /* Overrides for vector coalescing. */
   struct hash_table_u64 *overrides = _mesa_hash_table_u64_create(ra_regs);
   pco_foreach_instr_in_func_rev (instr, func) {
      if (instr->op != PCO_OP_VEC)
         continue;

      /* Can't override vec ssa sources if they're referenced more than once. */
      if (vec_has_repeated_ssas(instr))
         continue;

      pco_ref dest = instr->dest[0];
      unsigned offset = 0;

      struct vec_override *src_override =
         _mesa_hash_table_u64_search(overrides, dest.val);

      if (src_override) {
         dest = src_override->ref;
         offset += src_override->offset;
      }

      pco_foreach_instr_src (psrc, instr) {
         /* TODO: skip if vector producer is used by multiple things in a way
          * that doesn't allow coalescing. */
         /* TODO: can NIR scalarise things so that the only remaining vectors
          * can be used in this way? */

         if (pco_ref_is_ssa(*psrc)) {
            /* Make sure this hasn't already been overridden somewhere else! */
#if 1
            if (_mesa_hash_table_u64_search(overrides, psrc->val)) {
               BITSET_SET(comps, psrc->val);
               /* its component is copied into place: the sources after it keep their own components (2026-12-23: they
                * moved down by one, the last never written: YCbCr sampler_array's alpha) */
               offset += pco_ref_get_chans(*psrc);
               continue;
            }
#else
            assert(!_mesa_hash_table_u64_search(overrides, psrc->val));
#endif

            struct vec_override *src_override =
               rzalloc_size(overrides, sizeof(*src_override));
            src_override->ref = dest;
            src_override->offset = offset;

            _mesa_hash_table_u64_insert(overrides, psrc->val, src_override);
         }

         offset += pco_ref_get_chans(*psrc);
      }
   }

   /* Overrides for vector component uses. */
   pco_foreach_instr_in_func (instr, func) {
      if (instr->op != PCO_OP_COMP)
         continue;

      pco_ref dest = instr->dest[0];
      pco_ref src = instr->src[0];
      unsigned offset = pco_ref_get_imm(instr->src[1]);

      if (!pco_ref_is_ssa(dest))
         continue;

      BITSET_SET(comps, dest.val);

      assert(pco_ref_is_ssa(src));
      assert(pco_ref_is_ssa(dest));

      struct vec_override *vec_override =
         _mesa_hash_table_u64_search(overrides, src.val);

      if (vec_override) {
         src = vec_override->ref;
         offset += vec_override->offset;
      }

      struct vec_override *src_override =
         rzalloc_size(overrides, sizeof(*src_override));
      src_override->ref = src;
      src_override->offset = offset;
      _mesa_hash_table_u64_insert(overrides, dest.val, src_override);
   }

   /* Allocate classes. */
   struct hash_table_u64 *ra_classes = _mesa_hash_table_u64_create(ra_regs);
   pco_foreach_instr_in_func (instr, func) {
      pco_foreach_instr_dest_ssa (pdest, instr) {
         unsigned chans = pco_ref_get_chans(*pdest);
         /* TODO: bitset instead of search? */
         if (_mesa_hash_table_u64_search(ra_classes, chans))
            continue;

         /* Skip if collated. */
         if (_mesa_hash_table_u64_search(overrides, pdest->val))
            continue;

         struct ra_class *ra_class = ra_alloc_contig_reg_class(ra_regs, chans);
         _mesa_hash_table_u64_insert(ra_classes, chans, ra_class);
      }
   }

   /* vregs are always 32x1. */
   if (num_vregs > 0) {
      if (!_mesa_hash_table_u64_search(ra_classes, 1)) {
         struct ra_class *ra_class = ra_alloc_contig_reg_class(ra_regs, 1);
         _mesa_hash_table_u64_insert(ra_classes, 1, ra_class);
      }
   }

   /*
    * apple-g4p (2026-12-21): bank-1 compute addresses r32..r63 only in FMAs; integer ops, compares, selects,
    * addresses read r0..r31. Scalars any such instruction reads or writes (and what moves connect to them: a loop
    * counter's phi register) take a register the encoder places at r10..r29 (CS_TEMPS + low mask + offset); the
    * FMA-only chains get the rest. 16-chain FMA loop: the counter had r55 (copied down and a generic exit compare
    * every iteration). G4P_NOLOWCLASS=1: off.
    */
   bool *needs_low = NULL;
   struct ra_class *low_class = NULL;
   {
      const pco_shader *sh = func->parent_shader;
      const unsigned off = ctx->temp_alloc_offset;
      const unsigned lowmax_hw = g4p_opt(LOWCLASSN) ? (unsigned)atoi(g4p_opt(LOWCLASSN)) : 20u;
      const unsigned lowmax = lowmax_hw > off ? lowmax_hw - off : 0u;
      if (sh->ctx->apple_usc && sh->stage == MESA_SHADER_COMPUTE && g4p_csbank1() && !pco_apple_no_b1 &&
          !sh->data.cs.apple_tgbar_kick && !pco_apple_tgbar_budget && ctx->allocable_temps > lowmax + 4 &&
          lowmax >= 4 && !g4p_opt(NOLOWCLASS) && func->type != PCO_FUNC_TYPE_PREAMBLE) {
         needs_low = rzalloc_array_size(ra_regs, sizeof(*needs_low), num_vars);
#define G4P_RA_IDX(r)                                                                                               \
   (pco_ref_is_ssa(r) ? (_mesa_hash_table_u64_search(overrides, (r).val) ? ~0U : (r).val)                          \
    : pco_ref_is_vreg(r) ? num_ssas + (r).val                                                                        \
                         : ~0U)
         /* only inside loops (the copies there cost every iteration; an accumulator's setup and sum outside one do not
          * pull it low: all 64 of the 16-chain loop's did, and it spilled) */
         pco_foreach_instr_in_func (instr, func) {
            if (instr->op == PCO_OP_FMAD || instr->op == PCO_OP_MBYP || instr->op == PCO_OP_MOV ||
                !g4p_ra_in_loop(instr))
               continue;
            pco_foreach_instr_dest (pd, instr) {
               const unsigned i = G4P_RA_IDX(*pd);
               if (i != ~0U)
                  needs_low[i] = true;
            }
            pco_foreach_instr_src (ps, instr) {
               const unsigned i = G4P_RA_IDX(*ps);
               if (i != ~0U)
                  needs_low[i] = true;
            }
         }
         for (bool chg = true; chg;) {
            chg = false;
            pco_foreach_instr_in_func (instr, func) {
               if ((instr->op != PCO_OP_MBYP && instr->op != PCO_OP_MOV) || !g4p_ra_in_loop(instr))
                  continue;
               const unsigned a = G4P_RA_IDX(instr->dest[0]), b = G4P_RA_IDX(instr->src[0]);
               if (a == ~0U || b == ~0U || needs_low[a] == needs_low[b])
                  continue;
               needs_low[a] = needs_low[b] = true;
               chg = true;
            }
         }
#undef G4P_RA_IDX
         low_class = ra_alloc_contig_reg_class(ra_regs, 1);
         for (unsigned t = 0; t < lowmax; ++t)
            ra_class_add_reg(low_class, t);
      }
   }

   /* Assign registers to classes. */
   hash_table_u64_foreach (ra_classes, entry) {
      const unsigned stride = entry.key;
      struct ra_class *ra_class = entry.data;

      /*
       * apple-g4p (9.69): a vector wider than the temporaries (the A8's smaller register budget) made
       * allocable_temps - (stride - 1) wrap: registers past the set were added (assertion in ra_class_add_reg,
       * GLES3 texturegradoffset). Such a class gets no registers; allocation then fails instead.
       */
      for (unsigned t = 0; t + (stride - 1) < ctx->allocable_temps; ++t)
         ra_class_add_reg(ra_class, t);

      for (unsigned t = ctx->allocable_temps;
           t + (stride - 1) < ctx->allocable_temps + ctx->allocable_vtxins;
           ++t)
         ra_class_add_reg(ra_class, t);
   }

   ra_set_finalize(ra_regs, NULL);

   struct ra_graph *ra_graph = ra_alloc_interference_graph(ra_regs, num_vars);
   ralloc_steal(ra_regs, ra_graph);

   /* Allocate and calculate live ranges. */
   struct live_range *live_ranges =
      rzalloc_array_size(ra_regs, sizeof(*live_ranges), num_vars);

   for (unsigned u = 0; u < num_vars; ++u)
      live_ranges[u].start = ~0U;

   pco_foreach_instr_in_func (instr, func) {
      pco_foreach_instr_dest_ssa (pdest, instr) {
         pco_ref dest = *pdest;
         struct vec_override *override =
            _mesa_hash_table_u64_search(overrides, dest.val);

         if (override)
            dest = override->ref;

         live_ranges[dest.val].start =
            MIN2(live_ranges[dest.val].start, instr->index);

         if (override)
            continue;

         /* Set class if it hasn't already been set up in an override. */
         unsigned chans = pco_ref_get_chans(dest);
         struct ra_class *ra_class =
            _mesa_hash_table_u64_search(ra_classes, chans);
         assert(ra_class);
         if (low_class && chans == 1 && needs_low[dest.val])
            ra_class = low_class;

         ra_set_node_class(ra_graph, dest.val, ra_class);
      }

      pco_foreach_instr_src_ssa (psrc, instr) {
         pco_ref src = *psrc;
         struct vec_override *override =
            _mesa_hash_table_u64_search(overrides, src.val);

         if (override)
            src = override->ref;

         live_ranges[src.val].end =
            MAX2(live_ranges[src.val].end, instr->index);
      }

      pco_foreach_instr_dest_vreg (pdest, instr) {
         pco_ref dest = *pdest;

         /* Place vregs after ssa vars. */
         dest.val += num_ssas;

         live_ranges[dest.val].start =
            MIN2(live_ranges[dest.val].start, instr->index);

         /* Set class if it hasn't already been set up in an override. */
         unsigned chans = pco_ref_get_chans(dest);
         struct ra_class *ra_class =
            _mesa_hash_table_u64_search(ra_classes, chans);
         assert(ra_class);
         if (low_class && chans == 1 && needs_low[dest.val])
            ra_class = low_class;

         ra_set_node_class(ra_graph, dest.val, ra_class);
      }

      pco_foreach_instr_src_vreg (psrc, instr) {
         pco_ref src = *psrc;

         /* Place vregs after ssa vars. */
         src.val += num_ssas;

         live_ranges[src.val].end =
            MAX2(live_ranges[src.val].end, instr->index);
      }

      /* Ensure that vertex input registers with pre-initialised data are not
       * clobbered too early.
       */
      if (ctx->allocable_vtxins > 0) {
         pco_foreach_instr_src_vtxin_reg (psrc, instr) {
            pco_ref src = *psrc;
            unsigned chans = pco_ref_get_chans(src);
            /* Place vtxin regs after ssa vars and vregs. */
            src.val += num_ssas + num_vregs;

            for (unsigned chan = 0; chan < chans; chan++) {
               live_ranges[src.val + chan].end =
                  MAX2(live_ranges[src.val + chan].end, instr->index);
               live_ranges[src.val + chan].start = 0;

               ra_set_node_reg(ra_graph,
                               src.val + chan,
                               psrc->val + chan + ctx->allocable_temps);
            }
         }
      }
   }

   /* Extend lifetimes of non-overriden vecs that have comp instructions. */
   unsigned *first_use;
   struct ssa_use *ssa_uses = pco_collect_ssa_uses(ra_regs, func, num_ssas, &first_use);
   pco_foreach_instr_in_func (instr, func) {
      if (instr->op != PCO_OP_COMP)
         continue;

      pco_ref dest = instr->dest[0];
      pco_ref src_vec = instr->src[0];

      if (!pco_ref_is_ssa(dest))
         continue;

      struct vec_override *vec_override =
         _mesa_hash_table_u64_search(overrides, src_vec.val);

      /* Already taken care of. */
      if (vec_override) {
         assert(live_ranges[src_vec.val].start == ~0U &&
                live_ranges[src_vec.val].end == 0);
         continue;
      }

      pco_extend_live_range(src_vec, dest, ssa_uses, first_use, overrides, live_ranges);
   }

   /* Extend lifetimes of vars in loops. */
   pco_foreach_loop_in_func (loop, func) {
      pco_block *prologue_block =
         pco_cf_node_as_block(pco_cf_node_head(&loop->prologue));

      pco_block *epilogue_block =
         pco_cf_node_as_block(pco_cf_node_tail(&loop->epilogue));

      unsigned loop_start_index = pco_first_instr(prologue_block)->index;
      unsigned loop_end_index = pco_last_instr(epilogue_block)->index;

      /* If a var is defined before a loop and stops being used during it,
       * extend its lifetime to the end of the loop.
       */

      for (unsigned var = 0; var < num_vars; ++var) {
         if (live_ranges[var].start < loop_start_index &&
             live_ranges[var].end > loop_start_index &&
             live_ranges[var].end < loop_end_index) {
            live_ranges[var].end = loop_end_index;
         }
      }
   }

   /* If there are instructions left with any unused dests that aren't/couldn't
    * be DCEd (e.g. because of side effects), ensure their range ends are setup
    * to avoid missing overlaps and clobbering regs.
    */
   for (unsigned var = 0; var < num_vars; ++var)
      if (live_ranges[var].start != ~0U && live_ranges[var].end == 0)
         live_ranges[var].end = live_ranges[var].start;

   /* Build interference graph from overlapping live ranges. */
   if (g4p_opt(RAOLDINTF)) {
   for (unsigned var0 = 0; var0 < num_vars; ++var0) {
      for (unsigned var1 = var0 + 1; var1 < num_vars; ++var1) {
         /* If the live ranges overlap, the register nodes interfere. */
         if ((live_ranges[var0].start != ~0U && live_ranges[var1].end != ~0U) &&
             !(live_ranges[var0].start >= live_ranges[var1].end ||
               live_ranges[var1].start >= live_ranges[var0].end)) {
            ra_add_node_interference(ra_graph, var0, var1);
         }
      }
   }
   } else {
      /*
       * apple-g4p (2026-12-08): the same edges by a sweep over the ranges in order of start instead of every pair: a
       * spilling round of a large unrolled compute program (robustness2 ...unroll...null_descriptor...comp, 37k
       * values) spent most of its time here, and such a program spills for hundreds of rounds (more than 15 minutes
       * to compile). Two ranges interfere when each starts before the other ends; a range is dropped from the active
       * list once a later start reaches its end. G4P_RAOLDINTF=1: the pairwise loop.
       */
      unsigned *order = malloc(sizeof(*order) * num_vars), *active = malloc(sizeof(*active) * num_vars);
      unsigned n = 0, na = 0;
      for (unsigned v = 0; v < num_vars; ++v)
         if (live_ranges[v].start != ~0U && live_ranges[v].end != ~0U)
            order[n++] = v;
      /* counting sort by start (instruction indices are dense) */
      unsigned max_start = 0;
      for (unsigned i = 0; i < n; ++i)
         max_start = MAX2(max_start, live_ranges[order[i]].start);
      unsigned *bucket = calloc(max_start + 2, sizeof(*bucket));
      unsigned *sorted = malloc(sizeof(*sorted) * MAX2(n, 1u));
      for (unsigned i = 0; i < n; ++i)
         bucket[live_ranges[order[i]].start + 1]++;
      for (unsigned b = 1; b <= max_start + 1; ++b)
         bucket[b] += bucket[b - 1];
      for (unsigned i = 0; i < n; ++i)
         sorted[bucket[live_ranges[order[i]].start]++] = order[i];
      /*
       * the pairs first, then added in the pairwise loop's order (by lower node, then higher): Mesa's register
       * search skips past the first conflicting neighbour it meets, so the adjacency order changes allocations
       */
      struct util_dynarray pairs;
      util_dynarray_init(&pairs, NULL);
      for (unsigned i = 0; i < n; ++i) {
         const unsigned v = sorted[i], sv = live_ranges[v].start, ev = live_ranges[v].end;
         unsigned k = 0;
         for (unsigned j = 0; j < na; ++j) {
            const unsigned a = active[j];
            if (live_ranges[a].end <= sv)
               continue; /* ended: no later range can overlap it */
            active[k++] = a;
            if (live_ranges[a].start < ev) {
               util_dynarray_append(&pairs, MIN2(a, v));
               util_dynarray_append(&pairs, MAX2(a, v));
            }
         }
         na = k;
         if (ev > sv)
            active[na++] = v;
      }
      const unsigned np = util_dynarray_num_elements(&pairs, unsigned) / 2;
      const unsigned *pr = util_dynarray_begin(&pairs);
      unsigned *first = calloc(num_vars + 1, sizeof(*first));
      unsigned *fill = calloc(num_vars + 1, sizeof(*fill));
      /* by higher node, then stably by lower node: each node's higher neighbours in ascending order */
      unsigned *lo = malloc(sizeof(*lo) * MAX2(np, 1u));
      for (unsigned e = 0; e < np; ++e) {
         first[pr[2 * e] + 1]++;
         fill[pr[2 * e + 1] + 1]++;
      }
      for (unsigned v = 1; v <= num_vars; ++v) {
         first[v] += first[v - 1];
         fill[v] += fill[v - 1];
      }
      for (unsigned e = 0; e < np; ++e)
         lo[fill[pr[2 * e + 1]]++] = pr[2 * e];
      util_dynarray_fini(&pairs);
      /* fill[h] is now the end of node h's lower neighbours */
      unsigned *hi = malloc(sizeof(*hi) * MAX2(np, 1u));
      unsigned *at = malloc(sizeof(*at) * MAX2(num_vars, 1u));
      memcpy(at, first, sizeof(*at) * num_vars);
      for (unsigned h = 0, e = 0; h < num_vars; ++h)
         for (; e < fill[h]; ++e)
            hi[at[lo[e]]++] = h;
      free(at);
      free(lo);
      for (unsigned v = 0; v < num_vars; ++v) {
         for (unsigned x = first[v]; x < first[v + 1]; ++x)
            ra_add_new_node_interference(ra_graph, v, hi[x]); /* the sweep gives each pair once */
      }
      free(fill);
      free(hi);
      free(first);
      free(sorted);
      free(bucket);
      free(active);
      free(order);
   }

   pco_foreach_instr_in_func_rev (vec, func) {
      if (vec->op != PCO_OP_VEC)
         continue;

      pco_foreach_instr_src_ssa (psrc, vec) {
         ra_add_node_interference(ra_graph, vec->dest[0].val, psrc->val);
      }
   }

   /* Make srcs and dests interfere for instructions with repeat > 1. */
   pco_foreach_instr_in_func_rev (instr, func) {
      if (!pco_instr_has_rpt(instr))
         continue;

      if (pco_instr_get_rpt(instr) < 2)
         continue;

      pco_foreach_instr_dest_ssa (pdest, instr) {
         pco_foreach_instr_src_ssa (psrc, instr) {
            ra_add_node_interference(ra_graph, pdest->val, psrc->val);
         }
      }
   }

   struct g4p_bank_data bank_data = { 0 };
   if (func->parent_shader->ctx->apple_usc && func->parent_shader->stage == MESA_SHADER_COMPUTE &&
       (!g4p_opt(RABANK) || strcmp(g4p_opt(RABANK), "0"))) {
      bool *scalar = rzalloc_array_size(ra_regs, sizeof(bool), num_vars);
      struct util_dynarray *nb = rzalloc_array_size(ra_regs, sizeof(struct util_dynarray), num_vars);
      for (unsigned u = 0; u < num_vars; ++u)
         util_dynarray_init(&nb[u], ra_regs);
      unsigned win[4][8], wn[4] = { 0 }, wl = 0; /* the last 4 instructions' scalar nodes */
      unsigned *loop_blk = ralloc_array(ra_regs, unsigned, num_vars);
      memset(loop_blk, 0xff, sizeof(unsigned) * num_vars);
      unsigned (*hist)[4] = rzalloc_array_size(ra_regs, sizeof(unsigned[4]), func->next_block + 1);
      const pco_block *blk = NULL;
      pco_foreach_instr_in_func (instr, func) {
         if (instr->parent_block != blk) {
            blk = instr->parent_block;
            memset(wn, 0, sizeof(wn));
         }
         if (instr->op == PCO_OP_VEC || instr->op == PCO_OP_COMP)
            continue;
         unsigned cur[8], nn = 0;
         pco_foreach_instr_dest (pd, instr) {
            const unsigned i = pco_ref_is_ssa(*pd) ? pd->val : pco_ref_is_vreg(*pd) ? num_ssas + pd->val : ~0U;
            if (i == ~0U || i >= num_vars || pco_ref_get_chans(*pd) != 1 || nn == 8)
               continue;
            scalar[i] = true;
            cur[nn++] = i;
         }
         pco_foreach_instr_src (ps, instr) {
            const unsigned i = pco_ref_is_ssa(*ps) ? ps->val : pco_ref_is_vreg(*ps) ? num_ssas + ps->val : ~0U;
            if (i == ~0U || i >= num_vars || pco_ref_get_chans(*ps) != 1 || nn == 8)
               continue;
            cur[nn++] = i;
         }
         const unsigned lw = g4p_ra_in_loop(instr) ? 8 : 1;
         if (lw > 1)
            for (unsigned a = 0; a < nn; a++) /* one loop block per node, else none */
               loop_blk[cur[a]] = loop_blk[cur[a]] == ~0u || loop_blk[cur[a]] == blk->index ? blk->index : ~0u - 1;
         for (unsigned dist = 1; dist <= 4; dist++) {
            const unsigned slot = (wl + 4 - dist) % 4;
            for (unsigned a = 0; a < nn; a++)
               for (unsigned b = 0; b < wn[slot]; b++) {
                  if (cur[a] == win[slot][b])
                     continue;
                  const struct g4p_bank_nb x = { win[slot][b], (dist <= 2 ? 4 : 1) * lw },
                                           y = { cur[a], (dist <= 2 ? 4 : 1) * lw };
                  util_dynarray_append_typed(&nb[cur[a]], struct g4p_bank_nb, x);
                  util_dynarray_append_typed(&nb[win[slot][b]], struct g4p_bank_nb, y);
               }
         }
         memcpy(win[wl], cur, sizeof(cur));
         wn[wl] = nn;
         wl = (wl + 1) % 4;
      }
      for (unsigned u = 0; u < num_vars; ++u)
         if (loop_blk[u] == ~0u - 1)
            loop_blk[u] = ~0u;
      bank_data = (struct g4p_bank_data){ ra_graph, nb, scalar, ctx->allocable_temps,
                                          ctx->allocable_temps + ctx->allocable_vtxins, loop_blk, hist };
      ra_set_select_reg_callback(ra_graph, g4p_bank_select, &bank_data);
   }
   const int64_t ra_t0 = os_time_get_nano();
   bool allocated = ra_allocate(ra_graph);
   ctx->time_color += os_time_get_nano() - ra_t0;
   bool force_spill = PCO_DEBUG(RA_FORCE_SPILL);
   if (ctx->state == PCO_RA_CTX_STATE_OPTIMAL && !allocated && !force_spill) {
      ralloc_free(ra_regs);
      return false;
   }
   /*
    * G4P_VECSPILL_FORCE=n (test only): n vectors of a vertex / fragment program that allocated go to homes anyway
    * (spill_vec_home), to compare its IR with the program's IR without (a8diff's IR interpreter): the rewrite's
    * semantics, on programs that allocate.
    */
   if (allocated && !force_spill && func->parent_shader->ctx->apple_usc && g4p_opt(VECSPILL_FORCE) &&
       func->type != PCO_FUNC_TYPE_PREAMBLE &&
       (func->parent_shader->stage == MESA_SHADER_FRAGMENT || func->parent_shader->stage == MESA_SHADER_VERTEX) &&
       ctx->vspill_forced < (unsigned)atoi(g4p_opt(VECSPILL_FORCE)) &&
       (ctx->temp_alloc_offset == APPLE_RELOAD_REGS || !ctx->temp_alloc_offset)) {
      if (!ctx->vspill_done)
         ctx->vspill_done = _mesa_pointer_set_create(NULL);
      const unsigned vi = apple_pick_vector(func, ctx, ra_graph, ra_regs, overrides, num_ssas);
      if (vi != ~0u) {
         if (!ctx->temp_alloc_offset) {
            ctx->spill_data = pco_ref_hwreg(0, PCO_REG_CLASS_TEMP);
            ctx->allocable_temps -= APPLE_RELOAD_REGS;
            ctx->temp_alloc_offset = APPLE_RELOAD_REGS;
            ctx->state = PCO_RA_CTX_STATE_SPILLING;
         }
         ctx->vspill_forced++;
         spill_vec_home(vi, func, ctx);
         ralloc_free(ra_regs);
         return false;
      }
   }
   if (!allocated || force_spill) {
      const bool homes = func->parent_shader->ctx->apple_usc &&
                         (func->parent_shader->stage == MESA_SHADER_FRAGMENT ||
                          (func->parent_shader->stage == MESA_SHADER_VERTEX) ||
                          (func->parent_shader->stage == MESA_SHADER_COMPUTE));
      if (homes && ctx->state < PCO_RA_CTX_STATE_SPILLING && !ctx->temp_alloc_offset) {
         /*
          * apple-g4p: spills into registers above r31; r0..r2 take the values moved back (rotating). Compute (9.69):
          * a shader that does not fit 24 temporaries spills with 16 (r9 + 16 + the frame mask leaves the per-group
          * scratch below r32 that spilling code needs; a fitting shader keeps 24, its selects borrowing r0..r4).
          */
         if (func->parent_shader->stage == MESA_SHADER_COMPUTE)
            ctx->allocable_temps =
               MIN2(ctx->allocable_temps, g4p_opt(CSTEMPS) ? (unsigned)atoi(g4p_opt(CSTEMPS)) :
                                          pco_apple_tgbar_budget ? apple_tgbar_budget_temps() :
                                          /*
                                           * 2026-12-21: a bank-1 program keeps 48 (G4P_CSB1SPILL), its homes in bank 3
                                           * (pco_apple.c b3homes; 16-chain FMA loop 138 -> 87 instructions, 43 -> 69
                                           * GFLOPS); one with more homes than bank 3 takes is encoded in bank 3
                                           */
                                          g4p_csbank1() && g4p_csb3homes() && !pco_apple_no_b1 &&
                                                !func->parent_shader->data.cs.apple_tgbar_kick
                                             ? (g4p_opt(CSB1SPILL) ? (unsigned)atoi(g4p_opt(CSB1SPILL)) : 48u)
                                             : 16u - MIN2(pco_apple_temp_cut, 8u));
         ctx->spill_data = pco_ref_hwreg(0, PCO_REG_CLASS_TEMP);
         ctx->allocable_temps -= APPLE_RELOAD_REGS;
         ctx->temp_alloc_offset = APPLE_RELOAD_REGS;
         ctx->state = PCO_RA_CTX_STATE_SPILLING;
      }
      if (ctx->state < PCO_RA_CTX_STATE_SPILLING && !ctx->temp_alloc_offset) {
         ctx->spill_inst_addr_comps[0] = pco_ref_hwreg(0, PCO_REG_CLASS_TEMP);
         ctx->spill_inst_addr_comps[1] = pco_ref_hwreg(1, PCO_REG_CLASS_TEMP);

         ctx->spill_addr_comps[0] = pco_ref_hwreg(2, PCO_REG_CLASS_TEMP);
         ctx->spill_addr_comps[1] = pco_ref_hwreg(3, PCO_REG_CLASS_TEMP);

         ctx->spill_data = pco_ref_hwreg(4, PCO_REG_CLASS_TEMP);

         ctx->spill_addr = pco_ref_hwreg_vec(2, PCO_REG_CLASS_TEMP, 2);
         ctx->spill_addr_data = pco_ref_hwreg_vec(2, PCO_REG_CLASS_TEMP, 3);

         ctx->allocable_temps -= 5;
         ctx->temp_alloc_offset = 5;

         setup_spill_base(func->parent_shader, ctx->spill_inst_addr_comps);
         ctx->state = PCO_RA_CTX_STATE_SPILLING;
      }

      /*
       * 2026-12-08: the home index table full: compact it first (apple_compact_homes), and refuse below only if
       * that frees less than a quarter of it. 64 indices early: a round adds up to 32 scalar homes or a 16-wide vector.
       * G4P_NOHOMECOMPACT=1: refuse at once. G4P_HOMECOMPACT_AT=n (test): compact from n indices on, every round
       * (tools: the same programs emulated with and without it).
       * 2026-12-27: before every kind of spill: the vector and vreg ones returned ahead of it and went on past the
       * table (2778 indices: the next compaction wrote behind its arrays).
       */
      const unsigned compact_at = g4p_opt(HOMECOMPACT_AT) ? (unsigned)atoi(g4p_opt(HOMECOMPACT_AT)) : 0;
      if (apple_homes(func, ctx) &&
          (ctx->spilled_temps + 64 >= PCO_APPLE_HOME_INDICES || (compact_at && ctx->spilled_temps >= compact_at)) && !g4p_opt(NOHOMECOMPACT)) {
         const unsigned before = ctx->spilled_temps;
         const unsigned after = apple_compact_homes(func, before);
         if (g4p_opt(RADBG))
            mesa_loge("pco/apple RADBG: home indices compacted %u -> %u (round %u)", before, after, ctx->spill_rounds);
         if (after <= PCO_APPLE_HOME_INDICES * 3 / 4 || (compact_at && after < before))
            ctx->spilled_temps = after;
      }
      /*
       * 2026-12-08: past the home index table every further home is refused by the encoder (legalised through idx0,
       * "mbyp form"), so allocation stops there instead of spilling on: robustness2 ...unroll...null_descriptor...comp
       * spilled 5997 values in 28 minutes and was refused at the end (a timeout in the shim runs).
       * G4P_NOHOMECAP=1: spill on.
       */
      const bool apple_homes_full = apple_homes(func, ctx) &&
                                    ctx->spilled_temps >= PCO_APPLE_HOME_INDICES &&
                                    !g4p_opt(NOHOMECAP);
      if (apple_homes_full) {
         mesa_loge("pco/apple: register allocation gave up after %u spill rounds (%u spilled)", ctx->spill_rounds,
                   ctx->spilled_temps);
         if (!pco_apple_refusal[0])
            snprintf(pco_apple_refusal, sizeof(pco_apple_refusal), "register allocation (home indices full)");
         func->parent_shader->data.common.apple_stub = true;
         ctx->state = PCO_RA_CTX_STATE_DONE;
         ralloc_free(ra_regs);
         return false;
      }

      /*
       * apple-g4p (2026-12-02): past the homes the registers hold, the emulation's compute programs spill their vregs
       * first: each lives across loops and branches, where spilling SSA values instead took thousands of homes
       * (tess_tri: 2111, near the 1900 home indices; 273 so). Below that as before (vregs first from the start lost
       * tess_isoline's encoding). G4P_VREGLAST=1: vregs only when nothing else is left.
       */
      if (!g4p_opt(VREGLAST) && ctx->spilled_temps >= PCO_APPLE_MAX_HOMES &&
          apple_try_spill_vreg(func, ctx, ra_graph, num_ssas, num_vregs, false, needs_low)) {
         ralloc_free(ra_regs);
         return false;
      }

      if (pco_apple_vec_first && apple_homes(func, ctx) && func->parent_shader->stage != MESA_SHADER_COMPUTE &&
          !g4p_opt(NOVECSPILL)) {
         if (!ctx->vspill_done)
            ctx->vspill_done = _mesa_pointer_set_create(NULL);
         const unsigned vi = apple_pick_vector(func, ctx, ra_graph, ra_regs, overrides, num_ssas);
         if (vi != ~0u) {
            ctx->spill_rounds++;
            spill_vec_home(vi, func, ctx);
            ralloc_free(ra_regs);
            return false;
         }
      }

      unsigned *uses = rzalloc_array_size(ra_regs, sizeof(*uses), num_ssas);
      pco_foreach_instr_in_func (instr, func) {
         pco_foreach_instr_src_ssa (psrc, instr) {
            if (pco_ref_get_chans(*psrc) > 1)
               continue;

            ++uses[psrc->val];
         }
      }

      /*
       * 9.64: a value coalesced into a vector (a vec's source sharing the vector's registers, overrides) must not be
       * spilled: its definition would then go to a reload register and a home, and the vector's component register
       * would keep a stale value (glmark2 terrain's noise at the 18-temp fragment cap: wrong at 19 homes, exact at 10)
       */
      if (!g4p_opt(SPILLVECSRC)) {
         hash_table_u64_foreach (overrides, entry) {
            if (entry.key < num_ssas)
               uses[entry.key] = 0;
         }
      }

      /* vector spilling's moves from and to homes are not spilled again (only set once it ran) */
      if (ctx->vspill_done) {
         pco_foreach_instr_in_func (instr, func) {
            if (!_mesa_set_search(ctx->vspill_done, instr))
               continue;
            pco_foreach_instr_dest_ssa (pdest, instr)
               uses[pdest->val] = 0;
         }
      }

      /* apple-g4p (2026-12-07): constants are cheap to spill (apple_remat), their remade moves never again */
      float *apple_cost_scale = NULL;
      if (apple_homes(func, ctx) && !g4p_opt(NOREMAT)) {
         apple_cost_scale = rzalloc_array_size(ra_regs, sizeof(float), num_ssas);
         for (unsigned u = 0; u < num_ssas; ++u)
            apple_cost_scale[u] = 1.0f;
         pco_foreach_instr_in_func (instr, func) {
            if (instr->op != PCO_OP_MOVI32 || instr->num_dests != 1 || !pco_ref_is_ssa(instr->dest[0]) ||
                instr->dest[0].val >= num_ssas)
               continue;
            apple_cost_scale[instr->dest[0].val] =
               ctx->remat_done && _mesa_set_search(ctx->remat_done, instr) ? 0.0f : 0.25f;
         }
      }
      /*
       * apple-g4p (2026-12-21): a value of the low class (needs_low: a non-FMA instruction in a loop uses it, e.g. the
       * counter, the exit test's bool) costs a copy and a slower exit test there when spilled; FMA chains fuse into
       * bank-3 FMAs for free. SSA values: not spilled at all (x8 and x1000 still spilled the 16-chain exit bool);
       * phi registers (apple_try_spill_vreg): x1000
       */
      for (unsigned u = 0; u < num_ssas; ++u)
         ra_set_node_spill_cost(ra_graph,
                                u,
                                needs_low && needs_low[u]
                                   ? 0.0f /* never: the vreg pass spills an FMA chain instead (bank-3 FMA, free) */
                                   : (float)uses[u] * (apple_cost_scale ? apple_cost_scale[u] : 1.0f));

      unsigned spill_index = ra_get_best_spill_node(ra_graph);
      /* G4P_FSGROW24: fragment programs at most 24 (glmark2 terrain then fails to allocate, 9.63) */
      /*
       * 2026-12-01: compute programs grow to 22 registers with the reload ones (r9 + 22, then the frame's mask
       * register at r31, pco_apple.c): past that the mask landed above r31, where its 5-bit field reads r0, and the
       * GPU hung (GLES3.1 precision outerproduct compute: 28 temporaries).
       */
      const unsigned apple_grow_max =
         func->parent_shader->stage == MESA_SHADER_FRAGMENT && g4p_opt(FSGROW24) ? 24
         : func->parent_shader->stage == MESA_SHADER_COMPUTE
            ? 22 - MIN2(ctx->temp_alloc_offset, 22u)
            /*
             * 2026-12-07: the encoder's retry (pco_apple_temp_cut) lowers the ceiling as well: growth took every retry
             * back to the same allocation (Vulkan fragment programs refused "fragment control-flow scratch": the
             * scratch start past r30 at 22 temporaries on each compile). G4P_NOGROWCUT=1: 26 on retries too.
             */
            : 26 - (g4p_opt(NOGROWCUT) ? 0u : MIN2(pco_apple_temp_cut, 8u));
      if (spill_index == ~0 && apple_homes(func, ctx) &&
          (ctx->vspill_done || ctx->allocable_temps >= apple_grow_max) && !g4p_opt(NOVECSPILL) &&
          /* vertex / fragment only (verified there); G4P_VECSPILL_CS=1 or pco_apple_vecspill_cs: compute too */
          (func->parent_shader->stage != MESA_SHADER_COMPUTE || apple_cs_spills(true) || g4p_opt(VECSPILL_CS))) {
         /*
          * apple-g4p (2026-12-02): nothing scalar left to spill at the cap: a vector (spill_vec_home). Candidates are
          * vectors that are not part of a bigger one (overrides) and not made by vector spilling; the cost is the
          * number of instructions that read the vector or one of its components.
          */
         if (!ctx->vspill_done) {
            ctx->vspill_done = _mesa_pointer_set_create(NULL);
            /*
             * the encoder's retry (pco_apple_temp_cut): back to the budget before growth, the grown registers left
             * loads without room below r32 (texture.units.8_units.only_cube.5: ld dest r30 count 3) and every retry
             * grew back to the same allocation. The first compile keeps the grown budget (fewer homes).
             * G4P_VECSPILL_NOGROW=1: the budget before growth on the first compile too.
             */
            if (pco_apple_temp_cut || g4p_opt(VECSPILL_NOGROW)) {
               ctx->allocable_temps -= ctx->apple_grown;
               ctx->apple_grown = 0;
            }
         }
         const unsigned vi = apple_pick_vector(func, ctx, ra_graph, ra_regs, overrides, num_ssas);
         if (vi != ~0u) {
            ctx->spill_rounds++;
            spill_vec_home(vi, func, ctx);
            ralloc_free(ra_regs);
            return false;
         }
      }
      if (spill_index == ~0 && func->parent_shader->ctx->apple_usc && ctx->allocable_temps < apple_grow_max) {
         /*
          * apple-g4p: nothing left to spill (vectors are not spilled) under the A8 cap: two more registers and
          * allocate again (the homes made so far stay; the encoder may then run short of select scratch)
          */
         ctx->allocable_temps += 2;
         ctx->apple_grown += 2;
         ralloc_free(ra_regs);
         return true;
      }
      if (spill_index == ~0 && apple_try_spill_vreg(func, ctx, ra_graph, num_ssas, num_vregs, true, needs_low)) {
         ralloc_free(ra_regs);
         return false;
      }
      if (spill_index == ~0 && func->parent_shader->ctx->apple_usc) {
         /* apple-g4p (9.69): not allocatable: the shader is not encoded (its pipeline is not created), no abort */
         mesa_loge("pco/apple: register allocation failed (nothing left to spill)");
         if (g4p_opt(RADBG))
            mesa_loge("pco/apple RADBG: stage %d homes %u alloc %u off %u grown %u vspill %d rounds %u ssas %u vregs %u",
                      func->parent_shader->stage, ctx->spilled_temps, ctx->allocable_temps, ctx->temp_alloc_offset,
                      ctx->apple_grown, ctx->vspill_done != NULL, ctx->spill_rounds, num_ssas, num_vregs);
         if (g4p_opt(RADBG) && atoi(g4p_opt(RADBG)) > 1)
            pco_print_shader(func->parent_shader, stderr, "ra failure");
         if (!pco_apple_refusal[0])
            snprintf(pco_apple_refusal, sizeof(pco_apple_refusal), "register allocation (nothing left to spill)");
         func->parent_shader->data.common.apple_stub = true;
         ctx->state = PCO_RA_CTX_STATE_DONE;
         ralloc_free(ra_regs);
         return false;
      }
      /*
       * apple-g4p (2026-11-29): G4P_SPILLROUNDS=n: a shader that keeps spilling past n rounds gets the stand-in.
       * Off by default: opaque_type_indexing compute spills ~1500 values in 670-900 rounds (the A8 reload registers
       * keep the batches at 1-2 values), 60-80 s on the phone, and then encodes and passes.
       */
      /*
       * 2026-12-08: vertex / fragment programs have no memory homes, so more than 96 homes live at once is refused
       * by the encoder ("home reuse failed"), and further spills only add homes: stop at the first round that gets
       * there (robustness2 ...unroll...sampled_image...frag: 159 rounds, 1911 homes, 78 s before the refusal).
       * G4P_NOLIVEHOMECAP=1: spill on.
       * 2026-12-27: not in the last compile (vectors first) for 300 rounds: the encoder's reuse of homes takes programs
       * this count does not (a home is live here from its first instruction to its last).
       */
      const bool apple_live_full = apple_homes(func, ctx) &&
                                   func->parent_shader->stage != MESA_SHADER_COMPUTE &&
                                   ctx->spilled_temps > PCO_APPLE_MAX_HOMES && !g4p_opt(NOLIVEHOMECAP) &&
                                   !(pco_apple_vec_first && ctx->spill_rounds < 300) &&
                                   apple_live_homes_peak(func) > PCO_APPLE_MAX_HOMES;
      /*
       * 2026-12-23: a bank-1 compute program with more homes live at once than bank 3 holds is refused by the encoder
       * (b3homes) after the whole allocation, then compiled again for bank 3: stop here, further spills only add
       * homes (GLES3.1 opaque_type_indexing tessellation samplercubeshadow: 572 rounds, then 612 for bank 3).
       * Checked every 8 rounds. G4P_NOB1HOMECAP=1: allocate to the end.
       */
      const bool apple_b1_full = apple_homes(func, ctx) && func->parent_shader->stage == MESA_SHADER_COMPUTE &&
                                 g4p_csbank1() && g4p_csb3homes() && !pco_apple_no_b1 &&
                                 ctx->spilled_temps > PCO_APPLE_B3HOMES_MAX && !(ctx->spill_rounds % 8) &&
                                 !g4p_opt(NOB1HOMECAP) && apple_live_homes_peak(func) > PCO_APPLE_B3HOMES_MAX;
      /*
       * 2026-12-27: a compute program with the 3-D group ID that ends with homes in memory is refused by the encoder and
       * compiled again with the linear grid (apple_wg3d_refused), after the whole allocation (precision_double
       * normalize.compute.vec3: 475 rounds, then 476). One that spills this long with this many homes live is
       * expected to: compiled again now. A wrong guess costs the 3-D grid, no more; small
       * programs (opaque_type_indexing samplercubeshadow: 78 rounds, 0.3 s, fits) have nothing to save. G4P_NOWG3DGUESS=1: off.
       */
      const bool apple_wg3d_full = apple_homes(func, ctx) && func->parent_shader->stage == MESA_SHADER_COMPUTE &&
                                   func->parent_shader->data.cs.apple_wg3d && pco_apple_wg3d_retry &&
                                   !(g4p_csbank1() && !pco_apple_no_b1) && ctx->spill_rounds >= 64 && num_ssas > 10000 &&
                                   !(ctx->spill_rounds % 16) && !g4p_opt(NOWG3DGUESS) &&
                                   apple_live_homes_peak(func) >= 50;
      if (apple_wg3d_full)
         func->parent_shader->data.common.apple_wg3d_refused = true;
      if (apple_wg3d_full || apple_live_full || apple_b1_full ||
          (pco_apple_spill_one && ctx->spill_rounds >= APPLE_SPILL1_ROUNDS) ||
          (func->parent_shader->ctx->apple_usc && g4p_opt(SPILLROUNDS) &&
           ctx->spill_rounds >= (unsigned)atoi(g4p_opt(SPILLROUNDS)))) {
         mesa_loge("pco/apple: register allocation gave up after %u spill rounds (%u spilled)", ctx->spill_rounds,
                   ctx->spilled_temps);
         if (!pco_apple_refusal[0])
            snprintf(pco_apple_refusal, sizeof(pco_apple_refusal),
                     apple_wg3d_full ? "register allocation (memory homes with the 3-D group ID)"
                     : apple_live_full ? "register allocation (more than 96 homes live)"
                     : apple_b1_full   ? "register allocation (bank-1 homes past bank 3)"
                                       : "register allocation (spill rounds)");
         func->parent_shader->data.common.apple_stub = true;
         ctx->state = PCO_RA_CTX_STATE_DONE;
         ralloc_free(ra_regs);
         return false;
      }
      if (spill_index == ~0) {
         fprintf(stderr, "FATAL: Failed to get best spill node.\n");
         abort();
      }

      /*
       * apple-g4p (9.69): several homes a round once a shader keeps spilling: each round re-ran allocation and live
       * ranges over the whole program, so a large unrolled shader (Vulkan robustness2 unroll ... null_descriptor,
       * hundreds of spills) took more than 10 minutes to compile. One a round for 8 rounds (small shaders as
       * before), then twice as many every 8 rounds, up to 32. The SSA indices stay valid until one re-index at the
       * end. G4P_SPILL1=1: one a round.
       */
      const bool batch = apple_homes(func, ctx) && !g4p_opt(SPILL1) && !pco_apple_spill_one;
      unsigned nbatch = batch ? MIN2(1u << MIN2(ctx->spill_rounds / 8, 5u), 32u) : 1;
      const struct apple_ssa_instrs ix = apple_index_ssa_instrs(ra_regs, func, num_ssas);
      ctx->spill_rounds++;
      if (apple_homes(func, ctx) &&
          !apple_spill_fits(&ix, &spill_index, 1)) {
         /* the best candidate would overflow an instruction's reload registers: the next best that fits */
         ra_set_node_spill_cost(ra_graph, spill_index, 0.0f);
         for (unsigned tries = 0; tries < 64; tries++) {
            const unsigned next = ra_get_best_spill_node(ra_graph);
            if (next == ~0u)
               break;
            ra_set_node_spill_cost(ra_graph, next, 0.0f);
            if (apple_spill_fits(&ix, &next, 1)) {
               spill_index = next;
               break;
            }
            if (g4p_opt(SPILLDBG))
               mesa_loge("pco/apple: round %u candidate %%%u does not fit either", ctx->spill_rounds, next);
         }
         if (g4p_opt(SPILLDBG))
            mesa_loge("pco/apple: round %u first pick %%%u after the fit search", ctx->spill_rounds, spill_index);
      }
      if (nbatch > 1) {
         unsigned picks[32];
         unsigned np = 0;
         picks[np++] = spill_index;
         ra_set_node_spill_cost(ra_graph, spill_index, 0.0f);
         /*
          * an instruction holds at most three reloaded values (r0..r2: a spilled source and a spilled definition
          * each take one): a batch takes a candidate only while every instruction it is in still fits, counting the
          * reload registers earlier rounds left there. Without it two spilled sources and two spilled definitions
          * shared a reload register (GLES3.1 transpose.lowp_compute.mat4: add64_32 w0 = r1, w1 = r1, the store
          * address made of data; found by the emulator, a8diff.py).
          */
         for (unsigned tries = 0; np < nbatch && tries < 4 * nbatch; tries++) {
            const unsigned next = ra_get_best_spill_node(ra_graph);
            if (next == ~0u)
               break;
            ra_set_node_spill_cost(ra_graph, next, 0.0f);
            picks[np] = next;
            if (apple_spill_fits(&ix, picks, np + 1))
               np++;
         }
         /*
          * 2026-12-08: ra_get_best_spill_node offers only the nodes coloured before the failure, often a single one
          * in a long unrolled program, so rounds spilled one value each (robustness2 ...unroll...null_descriptor
          * ...comp: 1074 rounds, each a whole allocation). The rest of the batch from the nodes not reached yet: the
          * longest live range per use first, under the same reload-register fit. Opt-in (G4P_BATCHFILL=1): on the
          * f20 shim sample it cut that case from 396 s to 48 s (refused either way), but the extra early spills cost
          * shaders that allocate without it (64bit_compare, ssbo.layout, fp64 precision: up to 614 rounds) their
          * allocation, so no round threshold separates the two.
          */
         /*
          * 2026-12-23: a compute program past 256 rounds (its homes go to memory anyway) fills them: GLES3.1
          * opaque_type_indexing tessellation samplercubeshadow, 612 rounds before. From 64 on, 80 programs of
          * vk-ra-quick.txt grew 13 %. G4P_BATCHFILL=n: from round n on, every stage (0: always); G4P_NOBATCHFILL=1:
          * never.
          * 2026-12-27: programs of more than 30000 values from round 32 on, every stage: a round is dear there and
          * they are far past the size of those that lost their allocation (robustness2 unroll null_descriptor: 194 ->
          * 69 rounds, 167 -> 72, 264 -> 121; they timed out on the phone).
          */
         const bool huge = num_ssas > 30000;
         const unsigned fill_from = g4p_opt(BATCHFILL) ? (unsigned)atoi(g4p_opt(BATCHFILL)) : huge ? 32 : 256;
         if (np < nbatch && !g4p_opt(NOBATCHFILL) && ctx->spill_rounds > fill_from &&
             (g4p_opt(BATCHFILL) || huge || func->parent_shader->stage == MESA_SHADER_COMPUTE)) {
            unsigned cand[32], ncand = 0;
            float score[32];
            for (unsigned u = 0; u < num_ssas; ++u) {
               const float c = (float)uses[u] * (apple_cost_scale ? apple_cost_scale[u] : 1.0f);
               if (c <= 0.0f || ra_get_node_reg(ra_graph, u) != NO_REG || live_ranges[u].start == ~0U ||
                   live_ranges[u].end <= live_ranges[u].start)
                  continue;
               bool taken = false;
               for (unsigned i = 0; i < np; i++)
                  taken |= picks[i] == u;
               if (taken)
                  continue;
               const float sc = (float)(live_ranges[u].end - live_ranges[u].start) / c;
               /* keep the 4 * nbatch best (insertion into a short sorted list) */
               const unsigned keep = MIN2(4 * nbatch, 32u);
               if (ncand == keep && sc <= score[ncand - 1])
                  continue;
               unsigned at = ncand < keep ? ncand++ : ncand - 1;
               while (at > 0 && score[at - 1] < sc) {
                  score[at] = score[at - 1];
                  cand[at] = cand[at - 1];
                  at--;
               }
               score[at] = sc;
               cand[at] = u;
            }
            for (unsigned i = 0; i < ncand && np < nbatch; i++) {
               picks[np] = cand[i];
               if (apple_spill_fits(&ix, picks, np + 1))
                  np++;
            }
         }
         if (g4p_opt(SPILLDBG))
            for (unsigned i = 0; i < np; i++)
               mesa_loge("pco/apple: round %u batch pick %%%u fits %d", ctx->spill_rounds, picks[i], apple_spill_fits(&ix, picks, i + 1));
         for (unsigned i = 0; i < np; i++) {
            if (apple_homes(func, ctx) && !g4p_opt(NOREMAT) &&
                apple_remat(picks[i], func, ctx, &ix, false))
               continue;
            spill_home(picks[i], func, ctx, &ix, false);
         }
         pco_index(func->parent_shader, false);
      } else {
         if (g4p_opt(SPILLDBG))
            mesa_loge("pco/apple: round %u single pick %%%u fits %d", ctx->spill_rounds, spill_index, apple_spill_fits(&ix, &spill_index, 1));
         spill(spill_index, func, ctx, &ix);
      }

      ralloc_free(ra_regs);
      return false;
   }

   if (pco_should_print_shader(func->parent_shader) && PCO_DEBUG_PRINT(RA)) {
      printf("RA live ranges:\n");
      for (unsigned u = 0; u < num_vars; ++u)
         printf("  %c%u: %u, %u\n",
                u >= num_ssas ? '$' : '%',
                u >= num_ssas ? u - num_ssas : u,
                live_ranges[u].start,
                live_ranges[u].end);

      if (_mesa_hash_table_u64_num_entries(overrides)) {
         printf("RA overrides:\n");
         hash_table_u64_foreach (overrides, entry) {
            struct vec_override *override = entry.data;
            printf("  %%%" PRIu64 ": ref = ", entry.key);
            pco_print_ref(func->parent_shader, override->ref);
            printf(", offset = %u\n", override->offset);
         }
         printf("\n");
      }
   }

   /* Replace vars with allocated registers. */
   unsigned temps = 0;
   unsigned vtxins = 0;
   unsigned interns = 0;
   pco_foreach_instr_in_func_safe (instr, func) {
#if 1
      if (pco_should_print_shader(func->parent_shader) && PCO_DEBUG_PRINT(RA))
         pco_print_shader(func->parent_shader, stdout, "ra debug");
#endif

      /* Insert movs for scalar components of super vecs. */
      if (instr->op == PCO_OP_VEC) {
         pco_builder b =
            pco_builder_create(func, pco_cursor_before_instr(instr));

         struct vec_override *override =
            _mesa_hash_table_u64_search(overrides, instr->dest[0].val);

         unsigned offset = override ? override->offset : 0;

         unsigned temp_dest_base =
            override ? ra_get_node_reg(ra_graph, override->ref.val)
                     : ra_get_node_reg(ra_graph, instr->dest[0].val);

         struct util_dynarray copies = UTIL_DYNARRAY_INIT;

         unsigned highest_temp = 0;
         unsigned lowest_temp = ~0;

         enum pco_exec_cnd exec_cnd = pco_instr_get_exec_cnd(instr);
         pco_foreach_instr_src (psrc, instr) {
            if (!pco_ref_is_ssa(*psrc) ||
                !_mesa_hash_table_u64_search(overrides, psrc->val) ||
                BITSET_TEST(comps, psrc->val)) {
               unsigned chans = pco_ref_get_chans(*psrc);

               unsigned temp_src_base = ~0U;
               if (pco_ref_is_ssa(*psrc)) {
                  temp_src_base = ra_get_node_reg(ra_graph, psrc->val);

                  struct vec_override *src_override =
                     _mesa_hash_table_u64_search(overrides, psrc->val);
                  if (src_override) {
                     temp_src_base =
                        ra_get_node_reg(ra_graph, src_override->ref.val);
                     temp_src_base += src_override->offset;
                  }
               } else if (pco_ref_is_vreg(*psrc)) {
                  temp_src_base =
                     ra_get_node_reg(ra_graph, psrc->val + num_ssas);
               }

               for (unsigned u = 0; u < chans; ++u) {
                  pco_ref dest;
                  if (temp_dest_base + offset >= ctx->allocable_temps) {
                     dest = pco_ref_hwreg(temp_dest_base + offset -
                                             ctx->allocable_temps,
                                          PCO_REG_CLASS_VTXIN);
                  } else {
                     dest = pco_ref_hwreg(temp_dest_base + offset,
                                          PCO_REG_CLASS_TEMP);
                  }

                  dest = pco_ref_offset(dest, u);
                  /* 9.64: as the generic rewrite below, vertex-input registers do not move with temp_alloc_offset */
                  if (pco_ref_get_reg_class(dest) == PCO_REG_CLASS_TEMP)
                     dest = pco_ref_offset(dest, ctx->temp_alloc_offset);

                  pco_ref src;
                  if (pco_ref_is_ssa(*psrc) || pco_ref_is_vreg(*psrc)) {
                     if (temp_src_base >= ctx->allocable_temps) {
                        src =
                           pco_ref_hwreg(temp_src_base - ctx->allocable_temps,
                                         PCO_REG_CLASS_VTXIN);
                     } else {
                        src = pco_ref_hwreg(temp_src_base, PCO_REG_CLASS_TEMP);
                     }
                  } else {
                     src = pco_ref_chans(*psrc, 1);
                  }

                  src = pco_ref_offset(src, u);
                  /*
                   * apple-g4p (9.64): only allocated registers move with temp_alloc_offset (3 with the A8's reload
                   * temporaries): a constant register source moved too, sc75 (0.5) read as sc78 (0.0625) in a vec
                   * (glmark2 terrain's noise)
                   */
                  if ((pco_ref_is_ssa(*psrc) || pco_ref_is_vreg(*psrc)) &&
                      pco_ref_get_reg_class(src) == PCO_REG_CLASS_TEMP)
                     src = pco_ref_offset(src, ctx->temp_alloc_offset);

                  pco_ref_xfer_mods(&src, psrc, false);

                  /* if (!pco_refs_are_equal(src, dest, true)) */ {
                     highest_temp =
                        MAX3(highest_temp,
                             pco_ref_is_temp(src) ? pco_ref_get_temp(src)
                                                  : highest_temp,
                             pco_ref_is_temp(dest) ? pco_ref_get_temp(dest)
                                                   : highest_temp);

                     lowest_temp =
                        MIN3(lowest_temp,
                             pco_ref_is_temp(src) ? pco_ref_get_temp(src)
                                                  : lowest_temp,
                             pco_ref_is_temp(dest) ? pco_ref_get_temp(dest)
                                                   : lowest_temp);
                     pco_copy copy = {
                        .src = src,
                        .dest = dest,
                        .s1 = pco_ref_is_reg(src) &&
                              pco_ref_get_reg_class(src) == PCO_REG_CLASS_SPEC,
                     };

                     /*
                     if (pco_ref_is_reg(src) &&
                         pco_ref_get_reg_class(src) == PCO_REG_CLASS_SPEC) {
                        pco_movs1(&b, dest, src, .exec_cnd = exec_cnd);
                     } else {
                        pco_mbyp(&b, dest, src, .exec_cnd = exec_cnd);
                     }
                     */

                     util_dynarray_append(&copies, copy);
                  }
               }

               temps = MAX2(temps, temp_dest_base + offset + chans);
            }

            offset += pco_ref_get_chans(*psrc);
         }

         /* Emit copies. */
         emit_copies(&b, &copies, exec_cnd, highest_temp, lowest_temp);

         util_dynarray_fini(&copies);

         pco_instr_delete(instr);
         continue;
      } else if (instr->op == PCO_OP_COMP) {
         if (pco_ref_is_ssa(instr->dest[0])) {
            pco_instr_delete(instr);
            continue;
         }
      }

      pco_foreach_instr_dest_ssa (pdest, instr) {
         struct vec_override *override =
            _mesa_hash_table_u64_search(overrides, pdest->val);

         unsigned val = ra_get_node_reg(ra_graph, pdest->val);
         unsigned dest_temps = val + pco_ref_get_chans(*pdest);
         if (override) {
            val = ra_get_node_reg(ra_graph, override->ref.val);
            dest_temps = val + pco_ref_get_chans(override->ref);
            val += override->offset;
         }

         pdest->type = PCO_REF_TYPE_REG;
         pdest->reg_class = PCO_REG_CLASS_TEMP;
         pdest->val = val + ctx->temp_alloc_offset;

         /* Got a vertex input register. */
         if (val >= ctx->allocable_temps) {
            pdest->reg_class = PCO_REG_CLASS_VTXIN;
            pdest->val = val - ctx->allocable_temps;
            vtxins = MAX2(vtxins, dest_temps - ctx->allocable_temps);
         } else {
            temps = MAX2(temps, dest_temps + ctx->temp_alloc_offset);
         }
      }

      pco_foreach_instr_src_ssa (psrc, instr) {
         struct vec_override *override =
            _mesa_hash_table_u64_search(overrides, psrc->val);

         unsigned val =
            override
               ? ra_get_node_reg(ra_graph, override->ref.val) + override->offset
               : ra_get_node_reg(ra_graph, psrc->val);

         psrc->type = PCO_REF_TYPE_REG;
         psrc->reg_class = PCO_REG_CLASS_TEMP;
         psrc->val = val + ctx->temp_alloc_offset;

         /* Got a vertex input register. */
         if (val >= ctx->allocable_temps) {
            psrc->reg_class = PCO_REG_CLASS_VTXIN;
            psrc->val = val - ctx->allocable_temps;
         }
      }

      pco_foreach_instr_dest_vreg (pdest, instr) {
         unsigned val = ra_get_node_reg(ra_graph, pdest->val + num_ssas);
         unsigned dest_temps = val + 1;

         pdest->type = PCO_REF_TYPE_REG;
         pdest->reg_class = PCO_REG_CLASS_TEMP;
         pdest->val = val + ctx->temp_alloc_offset;

         /* Got a vertex input register. */
         if (val >= ctx->allocable_temps) {
            pdest->reg_class = PCO_REG_CLASS_VTXIN;
            pdest->val = val - ctx->allocable_temps;
            vtxins = MAX2(vtxins, dest_temps - ctx->allocable_temps);
         } else {
            temps = MAX2(temps, dest_temps);
         }
      }

      pco_foreach_instr_src_vreg (psrc, instr) {
         unsigned val = ra_get_node_reg(ra_graph, psrc->val + num_ssas);

         psrc->type = PCO_REF_TYPE_REG;
         psrc->reg_class = PCO_REG_CLASS_TEMP;
         psrc->val = val + ctx->temp_alloc_offset;

         /* Got a vertex input register. */
         if (val >= ctx->allocable_temps) {
            psrc->reg_class = PCO_REG_CLASS_VTXIN;
            psrc->val = val - ctx->allocable_temps;
         }
      }

      /* Drop no-ops. */
      if (instr->op == PCO_OP_MBYP &&
          (pco_ref_is_ssa(instr->src[0]) || pco_ref_is_vreg(instr->src[0])) &&
          pco_refs_are_equal(instr->src[0], instr->dest[0], true)) {
         pco_instr_delete(instr);
      }
   }

   ralloc_free(ra_regs);

   func->temps = temps;
   func->vtxins = vtxins;

   if (pco_should_print_shader(func->parent_shader) && PCO_DEBUG_PRINT(RA)) {
      printf(
         "RA allocated %u (%s) temps, %u vtxins, %u interns from %u SSA vars, %u vregs.\n",
         temps,
         (ctx->state == PCO_RA_CTX_STATE_OPTIMAL ? "opt" : "max"),
         vtxins,
         interns,
         num_ssas,
         num_vregs);
   }

   ctx->state = PCO_RA_CTX_STATE_DONE;
   return true;
}

/**
 * \brief Register allocation pass.
 *
 * \param[in,out] shader PCO shader.
 * \return True if the pass made progress.
 */
bool pco_ra(pco_shader *shader)
{
   assert(!shader->is_grouped);

   /* Instruction indices need to be ordered for live ranges. */
   pco_index(shader, false);

   unsigned max_temps = rogue_get_temps(shader->ctx->dev_info);
   unsigned opt_temps = rogue_get_optimal_temps(shader->ctx->dev_info);
   if (shader->ctx->apple_usc && !shader->is_internal) {
      /*
       * apple-g4p: 5-bit register fields (32 registers); the encoder adds the pixel output base, the mask, the
       * position and per-group scratch in fragment programs, the ALU ring in vertex ones (9.60)
       */
      /*
       * vertex programs: the encoder puts the vertex inputs first, then the temps, the mask and per-group scratch
       * (fmad needs one): temps <= 29 - inputs
       */
      unsigned nvi = 0;
      if (shader->stage == MESA_SHADER_VERTEX) {
         pco_foreach_func_in_shader (f, shader) {
            pco_foreach_instr_in_func (in, f) {
               pco_foreach_instr_src (psrc, in) {
                  if (pco_ref_is_reg(*psrc) && pco_ref_get_reg_class(*psrc) == PCO_REG_CLASS_VTXIN)
                     nvi = MAX2(nvi, pco_ref_get_reg_index(*psrc) + pco_ref_get_chans(*psrc));
               }
            }
         }
      }
      const unsigned lim = g4p_opt(TEMPS) ? atoi(g4p_opt(TEMPS)) :
                           shader->stage == MESA_SHADER_FRAGMENT ? (g4p_opt(FSTEMPS) ? atoi(g4p_opt(FSTEMPS)) : 22) : /* 22 (9.64): at 18 glmark2 terrain's noise came out wrong (19 homes; cause open), exact at 22 / 24; scratch below r32 then comes from the reload temporaries when short */
                           shader->stage == MESA_SHADER_VERTEX
                              ? MAX2(10, MIN2(24, 25 - MIN2(MIN2(nvi, PCO_APPLE_VIN_KEEP), 15)))
                              : pco_apple_tgbar_budget ? apple_tgbar_budget_temps()
                              /* 2026-12-21: bank 1 (G4P_CSBANK1) addresses r32..r63 directly (pco_apple.c falls back
                               * to bank 3 when a form refuses; over 24 that refuses too and the retry cuts) */
                              : g4p_csbank1() && !pco_apple_no_b1 && !shader->data.cs.apple_tgbar_kick
                                 ? (g4p_opt(CSB1TEMPS) ? atoi(g4p_opt(CSB1TEMPS)) : 52)
                              : 24; /* selects need 6 scratch (compute: r0..r4 borrowed); the rest goes to homes */
      /* the encoder's retry (pco_apple_temp_cut, pvr_arch_pipeline.c): fewer temporaries, more scratch */
      const unsigned lim2 = pco_apple_temp_cut ? MAX2(8u, lim > pco_apple_temp_cut ? lim - pco_apple_temp_cut : 0u) : lim;
      max_temps = MIN2(max_temps, lim2);
      opt_temps = MIN2(opt_temps, lim2);
   }
   bool alloc_max = PCO_DEBUG(RA_SKIP_OPT);

   /* If any vertex input registers are already used, round up to the nearest
    * multiple of 4 as vertex input registers are allocated in blocks of 4.
    *
    * This number is used by default as the maximum safe number of vertex input
    * registers that can be used is not currently known.
    */
   unsigned hw_vtxins = ALIGN_POT(shader->data.common.vtxins,
                                  ROGUE_USRM_GRANULARITY_IN_REGISTERS);

   if (shader->stage != MESA_SHADER_FRAGMENT && !shader->is_internal) {
      if (PCO_DEBUG(ALLOC_EXTRA_VTXINS)) {
         hw_vtxins = MAX2(hw_vtxins, rogue_get_vtxins());
      }
   }

   /* FIXME: Temporarily disable vtxin allocation due to vec handling bug. */
   hw_vtxins = 0;

   /* TODO: different number of temps available if preamble/phase change. */
   /* TODO: different number of temps available if barriers are in use. */
   /* TODO: support for internal registers. */
   pco_ra_ctx ctx = {
      .allocable_vtxins = hw_vtxins,
      .allocable_interns = 0,
   };

   if (shader->stage == MESA_SHADER_COMPUTE) {
      unsigned wg_size = shader->data.cs.workgroup_size[0] *
                         shader->data.cs.workgroup_size[1] *
                         shader->data.cs.workgroup_size[2];
      max_temps = rogue_max_wg_temps(shader->ctx->dev_info,
                                     max_temps,
                                     wg_size,
                                     shader->data.common.uses.barriers);
      if (max_temps <= opt_temps)
         alloc_max |= true;
   }

   bool progress = false;

   /* Perform register allocation for the preamble function, if present. */
   pco_func *preamble = pco_preamble(shader);
   if (preamble) {
      /* We don't care about utilization as there's only one instance running,
       * use up to all of the available temps (but only temps).
       */
      pco_ra_ctx preamble_ctx = {
         .state = PCO_RA_CTX_STATE_MAXIMUM,
         .allocable_temps = max_temps,
         .allocable_vtxins = 0u,
         .allocable_interns = 0u,
      };

      progress |= pco_ra_func(preamble, &preamble_ctx);
      assert(preamble_ctx.state == PCO_RA_CTX_STATE_DONE);

      shader->data.common.preamble_temps = preamble->temps;
      assert(!preamble->vtxins);
   }

   /* Perform register allocation for each function. */
   pco_foreach_func_in_shader (func, shader) {
      /* Skip preamble, has its own temps. */
      if (func->type == PCO_FUNC_TYPE_PREAMBLE)
         continue;

      ctx.state = PCO_RA_CTX_STATE_OPTIMAL;
      ctx.allocable_temps = opt_temps;
      if (alloc_max) {
         ctx.state = PCO_RA_CTX_STATE_MAXIMUM;
         ctx.allocable_temps = max_temps;
      }
      progress |= preproc_vecs(func);
      while (ctx.state != PCO_RA_CTX_STATE_DONE) {
         const int64_t ra_t0 = os_time_get_nano();
         progress |= pco_ra_func(func, &ctx);
         ctx.time_total += os_time_get_nano() - ra_t0;
         if (ctx.state == PCO_RA_CTX_STATE_OPTIMAL) {
            /* Fallback to maximum temp allocation in case optimal allocation
             * fails
             */
            ctx.allocable_temps = max_temps;
            ctx.state = PCO_RA_CTX_STATE_MAXIMUM;
         }
      }
      shader->data.common.temps = MAX2(shader->data.common.temps, func->temps);
      shader->data.common.vtxins =
         MAX2(shader->data.common.vtxins, func->vtxins);
   }

   if (ctx.vspill_done)
      _mesa_set_destroy(ctx.vspill_done, NULL);
   if (ctx.remat_done)
      _mesa_set_destroy(ctx.remat_done, NULL);
   shader->data.common.spilled_temps = ctx.spilled_temps;
   shader->data.common.apple_spill_rounds = ctx.spill_rounds;
   pco_apple_ra_work += (uint64_t)ctx.spill_rounds * pco_entrypoint(shader)->next_ssa;
   if (shader->ctx->apple_usc && ctx.spill_rounds && g4p_opt(RADBG))
      mesa_loge("pco/apple RADBG: stage %d allocation ended after %u spill rounds (%u spilled), %.1f s, %.1f s colouring, %u values",
                shader->stage, ctx.spill_rounds, ctx.spilled_temps, ctx.time_total / 1e9, ctx.time_color / 1e9,
                pco_entrypoint(shader)->next_ssa);
   /* 2026-12-01: compute homes that do not fit the registers go to memory (pco_apple.c apple_map_homes) */
   if (shader->ctx->apple_usc && ctx.spilled_temps > PCO_APPLE_MAX_HOMES && shader->stage == MESA_SHADER_COMPUTE &&
       (g4p_opt(MEMHOMES) || g4p_opt(MEMHOMECAP))) {
      if (g4p_opt(WSIDBG))
         mesa_loge("pco/apple: %u temps spilled (stage %d): homes past the registers above r31 go to memory",
                   ctx.spilled_temps, shader->stage);
   } else if (shader->ctx->apple_usc && ctx.spilled_temps > PCO_APPLE_MAX_HOMES)
      mesa_loge("pco/apple: %u temps spilled (stage %d): more than %u registers above r31", ctx.spilled_temps,
                shader->stage, PCO_APPLE_MAX_HOMES);
   else if (shader->ctx->apple_usc && ctx.spilled_temps && g4p_opt(WSIDBG))
      mesa_loge("pco/apple: %u values in registers above r31 (stage %d)", ctx.spilled_temps, shader->stage);
   return progress;
}
