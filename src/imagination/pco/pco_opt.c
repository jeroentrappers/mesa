/*
 * Copyright © 2024 Imagination Technologies Ltd.
 *
 * SPDX-License-Identifier: MIT
 */

/**
 * \file pco_opt.c
 *
 * \brief PCO optimization passes.
 */

#include "pco.h"
#include "pco_builder.h"
#include "common/pvr_apple_options.h"
#include "util/bitscan.h"
#include "util/bitset.h"
#include "util/macros.h"
#include "util/ralloc.h"
#include "util/u_dynarray.h"

#include <assert.h>
#include <stdbool.h>

/** Source use. */
struct pco_use {
   pco_instr *instr;
   pco_ref *psrc;
};

/** Shared optimization context. */
struct pco_opt_ctx {
   void *mem_ctx;
   struct util_dynarray mods;
};

/**
 * \brief Prepares modifiers and their users for propagation.
 *
 * Instructions with commutative sources may use a modifier in the source which
 * can't have said modifier applied to it, e.g. fadd can have {abs,neg,flr} set
 * in src0, but src1 only supports abs.
 *
 * \param[in,out] shader PCO shader.
 * \param[in,out] ctx Shared optimization context.
 * \return True if any instructions were modified.
 */
static inline bool pco_opt_prep_mods(pco_shader *shader,
                                     struct pco_opt_ctx *ctx)
{
   bool progress = false;

   util_dynarray_init(&ctx->mods, ctx->mem_ctx);

   /* TODO: support for more modifiers/ops. */
   /* TODO: support cases where > 1 modifier can be applied (e.g. .abs.neg),
    * and where modifiers might need to be applied on more than one source.
    */
   pco_foreach_func_in_shader (func, shader) {
      pco_foreach_instr_in_func_safe (mod, func) {
         if (mod->op != PCO_OP_FNEG && mod->op != PCO_OP_FABS &&
             mod->op != PCO_OP_FFLR)
            continue;

         pco_foreach_instr_in_func_from (instr, mod) {
            if (instr->op != PCO_OP_FADD && instr->op != PCO_OP_FMUL)
               continue;

            pco_ref *match_src = NULL;
            pco_ref *other_src = NULL;
            pco_foreach_instr_src (psrc, instr) {
               if (!pco_ref_is_ssa(*psrc) || psrc->val != mod->dest[0].val)
                  other_src = psrc;
               else
                  match_src = psrc;
            }

            /* Instruction doesn't use the mod. */
            if (!match_src)
               continue;

            /* Mod used in *both* sources; swapping would do nothing. */
            if (!other_src)
               continue;

            unsigned match_src_index = match_src - instr->src;
            unsigned other_src_index = other_src - instr->src;

            bool match_has_mod = false;
            bool other_has_mod = false;

            switch (mod->op) {
            case PCO_OP_FNEG:
               match_has_mod = pco_instr_src_has_neg(instr, match_src_index);
               other_has_mod = pco_instr_src_has_neg(instr, other_src_index);
               break;

            case PCO_OP_FABS:
               match_has_mod = pco_instr_src_has_abs(instr, match_src_index);
               other_has_mod = pco_instr_src_has_abs(instr, other_src_index);
               break;

            case PCO_OP_FFLR:
               match_has_mod = pco_instr_src_has_flr(instr, match_src_index);
               other_has_mod = pco_instr_src_has_flr(instr, other_src_index);
               break;

            default:
               UNREACHABLE("");
            }

            /* Source can already have the mod set. */
            if (match_has_mod)
               continue;

            /* Other source can't have the mod set either. */
            if (!other_has_mod)
               continue;

            /* Swap the sources. */
            pco_ref tmp = *match_src;
            *match_src = *other_src;
            *other_src = tmp;

            progress = true;
         }

         /* Rewrite the mod op to a mov. */
         pco_ref src = mod->src[0];
         switch (mod->op) {
         case PCO_OP_FNEG:
            src = pco_ref_neg(src);
            break;

         case PCO_OP_FABS:
            src = pco_ref_abs(src);
            break;

         case PCO_OP_FFLR:
            src = pco_ref_flr(src);
            break;

         default:
            UNREACHABLE("");
         }

         pco_builder b = pco_builder_create(func, pco_cursor_before_instr(mod));
         pco_instr *mov = pco_mov(&b, mod->dest[0], src);
         util_dynarray_append(&ctx->mods, mov);
         pco_instr_delete(mod);

         progress = true;
      }
   }

   return progress;
}

/**
 * \brief Lowers modifiers to hardware instructions.
 *
 * \param[in,out] shader PCO shader.
 * \param[in,out] ctx Shared optimization context.
 * \return True if any instructions were modified.
 */
static inline bool pco_opt_lower_mods(pco_shader *shader,
                                      struct pco_opt_ctx *ctx)
{
   bool progress = false;

   util_dynarray_foreach (&ctx->mods, pco_instr *, pmod) {
      pco_instr *mod = *pmod;

      pco_builder b =
         pco_builder_create(mod->parent_func, pco_cursor_before_instr(mod));

      if (mod->src[0].flr)
         pco_fadd(&b, mod->dest[0], mod->src[0], pco_nzero);
      else
         pco_mbyp(&b, mod->dest[0], mod->src[0]);

      pco_instr_delete(mod);

      progress = true;
   }

   return progress;
}

/**
 * \brief Checks if an instruction can be back-propagated.
 *
 * \param[in] to Instruction being back-propagated to.
 * \param[in] from Instruction being back-propagated from.
 * \return True if from can be back-propagated.
 */
static inline bool can_back_prop_instr(const pco_instr *to,
                                       const pco_instr *from)
{
   const struct pco_op_info *info = &pco_op_info[from->op];

   /* Ensure any op mods set in from can also be set in to. */
   u_foreach_bit64 (mod, info->mods) {
      if (pco_instr_has_mod(from, mod) && pco_instr_mod_is_set(from, mod) &&
          !pco_instr_has_mod(to, mod))
         return false;
   }

   return true;
}

/**
 * \brief Transfers any op mods that have been set.
 *
 * \param[in] to Instruction receiving the op mods.
 * \param[in] from Instruction providing the op mods.
 */
static inline void xfer_set_op_mods(pco_instr *to, const pco_instr *from)
{
   const struct pco_op_info *info = &pco_op_info[from->op];

   /* Transfer set op mods. */
   u_foreach_bit64 (mod, info->mods) {
      if (pco_instr_has_mod(from, mod) && pco_instr_mod_is_set(from, mod)) {
         assert(pco_instr_has_mod(to, mod));
         pco_instr_set_mod(to, mod, pco_instr_get_mod(from, mod));
      }
   }
}

/**
 * \brief Tries to back-propagate an instruction.
 *
 * \param[in] uses Global list of uses.
 * \param[in] instr Instruction to try and back-propagate.
 * \return True if back-propagation was successful.
 */
static inline bool try_back_prop_instr(struct pco_use *uses, pco_instr *instr)
{
   pco_ref *pdest_to = &instr->dest[0];
   if (instr->num_dests != 1 || !pco_ref_is_ssa(*pdest_to))
      return false;

   struct pco_use *use = &uses[pdest_to->val];
   if (!use->instr)
      return false;

   /* TODO: allow propagating instructions which can have their dest/op
    * modifiers set to perform the same operations as use source modifiers.
    *
    * Make sure to check in can_back_prop_instr when implementing this.
    * We're fine for now since mov has no settable dest mods.
    */
   if (use->instr->op != PCO_OP_MOV || pco_ref_has_mods_set(*use->psrc))
      return false;

   if (!can_back_prop_instr(instr, use->instr))
      return false;

   pco_ref *pdest_from = &use->instr->dest[0];

   if (pco_ref_is_idx_reg(*pdest_from))
      return false;

   if (pco_ref_is_reg(*pdest_from) &&
       pco_ref_get_reg_class(*pdest_from) == PCO_REG_CLASS_PIXOUT) {
      return false;

      bool has_isp_fb = false;

      pco_foreach_instr_in_func_from_rev (rev_instr, use->instr) {
         if (rev_instr == instr)
            break;

         if (rev_instr->op == PCO_OP_ALPHAF || rev_instr->op == PCO_OP_DEPTHF) {
            has_isp_fb = true;
            break;
         }
      }

      if (has_isp_fb)
         return false;

      /* Don't move pixout regs into instructions that already use them. */
      pco_foreach_instr_src (psrc, instr) {
         if (pco_ref_is_reg(*psrc) &&
             pco_ref_get_reg_class(*psrc) == PCO_REG_CLASS_PIXOUT) {
            return false;
         }
      }
   }

   assert(pco_ref_get_bits(*pdest_from) == pco_ref_get_bits(*pdest_to));
   assert(pco_ref_get_chans(*pdest_from) == pco_ref_get_chans(*pdest_to));
   assert(!pco_ref_has_mods_set(*pdest_from) &&
          !pco_ref_has_mods_set(*pdest_to));

   /* Propagate the destination and the set op mods. */
   /* TODO: types? */
   *pdest_to = *pdest_from;
   xfer_set_op_mods(instr, use->instr);
   pco_instr_delete(use->instr);

   return true;
}

/**
 * \brief Instruction back-propagation pass.
 *
 * \param[in,out] shader PCO shader.
 * \return True if any back-propagations were performed.
 */
static inline bool pco_opt_back_prop(pco_shader *shader)
{
   bool progress = false;
   struct pco_use *uses;
   BITSET_WORD *multi_uses;

   pco_foreach_func_in_shader_rev (func, shader) {
      uses = rzalloc_array_size(NULL, sizeof(*uses), func->next_ssa);
      multi_uses = rzalloc_array_size(uses,
                                      sizeof(*multi_uses),
                                      BITSET_WORDS(func->next_ssa));

      pco_foreach_instr_in_func_safe_rev (instr, func) {
         pco_foreach_instr_src_ssa (psrc, instr) {
            if (BITSET_TEST(multi_uses, psrc->val) || uses[psrc->val].instr) {
               BITSET_SET(multi_uses, psrc->val);
               uses[psrc->val].instr = NULL;
               continue;
            }

            uses[psrc->val] = (struct pco_use){
               .instr = instr,
               .psrc = psrc,
            };
         }

         progress |= try_back_prop_instr(uses, instr);
      }

      ralloc_free(uses);
   }

   return progress;
}

/**
 * \brief Checks if a source can be forward-propagated.
 *
 * \param[in] to_instr Instruction being forward-propagated to.
 * \param[in] to Source being forward-propagated to.
 * \param[in] from Source being forward-propagated from.
 * \return True if from can be forward-propagated.
 */
static inline bool can_fwd_prop_src(const pco_instr *to_instr,
                                    const pco_ref *to,
                                    const pco_ref *from)
{
   /* Check sizes. */
   if (pco_ref_get_bits(*from) != pco_ref_get_bits(*to))
      return false;

   if (pco_ref_get_chans(*from) != pco_ref_get_chans(*to))
      return false;

   /* See if the modifiers can be propagated. */
   unsigned to_src_index = to - to_instr->src;
   if (pco_ref_has_mods_set(*from)) {
      if (from->oneminus && !pco_instr_src_has_oneminus(to_instr, to_src_index))
         return false;
      if (from->clamp && !pco_instr_src_has_clamp(to_instr, to_src_index))
         return false;
      if (from->flr && !pco_instr_src_has_flr(to_instr, to_src_index))
         return false;
      if (from->abs && !pco_instr_src_has_abs(to_instr, to_src_index))
         return false;
      if (from->neg && !pco_instr_src_has_neg(to_instr, to_src_index))
         return false;
      if (from->elem && !pco_instr_src_has_elem(to_instr, to_src_index))
         return false;
   }

   /* TODO: Also need to consider whether the source can be represented in the
    * propagated instruction.
    *  Or, a legalize pass to insert movs; probably better since
    * feature/arch-agnostic.
    */

   if (pco_ref_is_reg(*from) &&
       pco_ref_get_reg_class(*from) == PCO_REG_CLASS_PIXOUT) {
      return false;
   }

   return true;
}

/**
 * \brief Tries to forward-propagate an instruction.
 *
 * \param[in] writes Global list of writes.
 * \param[in] instr Instruction to try and forward-propagate.
 * \return True if forward-propagation was successful.
 */
static inline bool try_fwd_prop_instr(pco_instr **writes, pco_instr *instr)
{
   bool progress = false;

   pco_foreach_instr_src_ssa (psrc, instr) {
      pco_instr *parent_instr = writes[psrc->val];

      if (!parent_instr || parent_instr->op != PCO_OP_MOV)
         continue;

      if (!can_fwd_prop_src(instr, psrc, &parent_instr->src[0]))
         continue;

      /* Propagate the source. */
      pco_ref repl = parent_instr->src[0];
      if (psrc->flr)
         repl = pco_ref_flr(repl);
      else if (psrc->abs)
         repl = pco_ref_abs(repl);

      repl.neg ^= psrc->neg;

      /* TODO: types? */
      *psrc = repl;

      if (pco_instr_has_olchk(parent_instr) &&
          pco_instr_get_olchk(parent_instr)) {
         assert(pco_instr_has_olchk(instr));
         pco_instr_set_olchk(instr, true);
      }

      progress = true;
   }

   return progress;
}

/**
 * \brief Instruction forward-propagation pass.
 *
 * \param[in,out] shader PCO shader.
 * \return True if any forward-propagations were performed.
 */
static inline bool pco_opt_fwd_prop(pco_shader *shader)
{
   bool progress = false;
   pco_instr **writes;

   pco_foreach_func_in_shader (func, shader) {
      writes = rzalloc_array_size(NULL, sizeof(*writes), func->next_ssa);

      pco_foreach_instr_in_func (instr, func) {
         pco_foreach_instr_dest_ssa (pdest, instr) {
            writes[pdest->val] = instr;
         }

         progress |= try_fwd_prop_instr(writes, instr);
      }

      ralloc_free(writes);
   }

   return progress;
}

/**
 * \brief Tries to propagate a comp instruction referencing hw registers.
 *
 * \param[in] src Source to match for replacement.
 * \param[in] repl Replacement hw register reference.
 * \param[in] from Instruction to try and propagate from.
 * \return True if propagation was successful.
 */
static inline bool try_prop_hw_comp(pco_ref src, pco_ref repl, pco_instr *from)
{
   bool progress = false;

   pco_foreach_instr_in_func_from (instr, from) {
      pco_foreach_instr_src_ssa (psrc, instr) {
         if (psrc->val != src.val)
            continue;

         /* Propagate the source. */
         pco_ref _repl = repl;
         if (psrc->flr)
            _repl = pco_ref_flr(_repl);
         else if (psrc->abs)
            _repl = pco_ref_abs(_repl);

         _repl.neg ^= psrc->neg;

         /* TODO: types? */
         *psrc = _repl;

         progress = true;
      }
   }

   return progress;
}

/**
 * \brief Pass to propagate comp instructions referencing hw registers.
 *
 * \param[in,out] shader PCO shader.
 * \return True if any hw reg propagations were performed.
 */
static inline bool pco_opt_prop_hw_comps(pco_shader *shader)
{
   bool progress = false;
   pco_foreach_func_in_shader (func, shader) {
      pco_foreach_instr_in_func_safe (instr, func) {
         if (instr->op != PCO_OP_COMP)
            continue;

         pco_ref vec_src = instr->src[0];
         if (pco_ref_is_ssa(vec_src))
            continue;

         pco_ref dest = instr->dest[0];
         assert(pco_ref_is_ssa(dest));

         unsigned offset = pco_ref_get_imm(instr->src[1]);

         /* Construct a replacement scalar reference. */
         pco_ref repl = vec_src;
         repl = pco_ref_chans(repl, 1);
         repl = pco_ref_offset(repl, offset);

         progress |= try_prop_hw_comp(dest, repl, instr);

         pco_instr_delete(instr);
      }
   }

   return progress;
}

/**
 * \brief Performs shader optimizations.
 *
 * \param[in,out] shader PCO shader.
 * \return True if the pass made progress.
 */

/*
 * apple-g4p (2026-12-06): copies between NIR registers (vregs: phis out of SSA, loop-carried values) and SSA values
 * folded away within a block. "mbyp %t, $v" -> the uses of %t read $v (all of them in the block, before any write of
 * $v); "op %t ...; mbyp $v, %t" -> op writes $v (%t's only use, nothing reads or writes $v in between). A loop of 16
 * FMA chains took five instructions an FMA (copy in, two constants, fmad, copy out) and each loop-carried value a
 * register of its own next to its temporary (spills; the glperf compute kernel hung).
 */
static bool apple_vreg_prop_op_ok(const pco_instr *instr)
{
   switch (instr->op) {
   case PCO_OP_FADD:
   case PCO_OP_FMUL:
   case PCO_OP_FMAD:
   case PCO_OP_MBYP:
      return true;
   /* 2026-12-21: a loop counter (`i++; if (i >= n) break`: three copies per iteration; G4P_NOIVPROP: as before) */
   case PCO_OP_IADD32:
   case PCO_OP_IMADD32:
   case PCO_OP_BCMP:
      return !g4p_opt(NOIVPROP);
   default:
      return false;
   }
}

static bool apple_instr_reads_vreg(const pco_instr *instr, unsigned v)
{
   pco_foreach_instr_src (psrc, instr) {
      if (pco_ref_is_vreg(*psrc) && psrc->val == v)
         return true;
   }
   return false;
}

static bool apple_instr_writes_vreg(const pco_instr *instr, unsigned v)
{
   pco_foreach_instr_dest (pdest, instr) {
      if (pco_ref_is_vreg(*pdest) && pdest->val == v)
         return true;
   }
   return false;
}

static bool apple_same_exec(const pco_instr *a, const pco_instr *b)
{
   const unsigned ea = pco_instr_has_exec_cnd(a) ? pco_instr_get_exec_cnd(a) : 0;
   const unsigned eb = pco_instr_has_exec_cnd(b) ? pco_instr_get_exec_cnd(b) : 0;
   return ea == eb;
}

static bool apple_opt_vreg_prop(pco_shader *shader)
{
   bool progress = false;
   pco_foreach_func_in_shader (func, shader) {
      unsigned *nuses = rzalloc_array_size(NULL, sizeof(*nuses), func->next_ssa);
      pco_foreach_instr_in_func (instr, func) {
         pco_foreach_instr_src_ssa (psrc, instr)
            nuses[psrc->val]++;
      }
      /* an if reads its condition without an instruction: such a copy stays */
      pco_foreach_if_in_func (pif, func) {
         if (pco_ref_is_ssa(pif->cond))
            nuses[pif->cond.val]++;
      }

      pco_foreach_block_in_func (block, func) {
         /* forward: mbyp %t, $v */
         pco_foreach_instr_in_block_safe (instr, block) {
            if (instr->op != PCO_OP_MBYP || instr->num_dests != 1 || instr->num_srcs != 1 ||
                !pco_ref_is_ssa(instr->dest[0]) || !pco_ref_is_vreg(instr->src[0]) ||
                pco_ref_has_mods_set(instr->src[0]) || pco_ref_get_chans(instr->dest[0]) != 1 ||
                pco_ref_get_chans(instr->src[0]) != 1)
               continue;
            const unsigned t = instr->dest[0].val, v = instr->src[0].val;
            unsigned found = 0;
            bool ok = true;
            for (pco_instr *u = pco_next_instr(instr); u && u->parent_block == block; u = pco_next_instr(u)) {
               bool uses = false;
               pco_foreach_instr_src_ssa (psrc, u) {
                  if (psrc->val == t)
                     uses = true;
               }
               if (uses) {
                  if (!apple_vreg_prop_op_ok(u) || !apple_same_exec(instr, u)) {
                     ok = false;
                     break;
                  }
                  pco_foreach_instr_src_ssa (psrc, u) {
                     if (psrc->val == t)
                        found++;
                  }
               }
               if (found == nuses[t] || apple_instr_writes_vreg(u, v))
                  break;
            }
            if (!ok || found != nuses[t] || !found)
               continue;
            for (pco_instr *u = pco_next_instr(instr); u && u->parent_block == block && found; u = pco_next_instr(u)) {
               pco_foreach_instr_src_ssa (psrc, u) {
                  if (psrc->val == t) {
                     pco_ref r = instr->src[0];
                     r.neg = psrc->neg;
                     r.abs = psrc->abs;
                     r.flr = psrc->flr;
                     *psrc = r;
                     found--;
                  }
               }
            }
            nuses[t] = 0;
            pco_instr_delete(instr);
            progress = true;
         }

         /* backward: op %t ...; mbyp $v, %t */
         pco_foreach_instr_in_block_safe (instr, block) {
            if (instr->op != PCO_OP_MBYP || instr->num_dests != 1 || instr->num_srcs != 1 ||
                !pco_ref_is_vreg(instr->dest[0]) || !pco_ref_is_ssa(instr->src[0]) ||
                pco_ref_has_mods_set(instr->src[0]) || pco_ref_get_chans(instr->src[0]) != 1 ||
                nuses[instr->src[0].val] != 1)
               continue;
            const unsigned t = instr->src[0].val, v = instr->dest[0].val;
            pco_instr *def = NULL;
            bool clash = false;
            for (pco_instr *d = pco_prev_instr(instr); d && d->parent_block == block; d = pco_prev_instr(d)) {
               bool defines = false;
               pco_foreach_instr_dest_ssa (pdest, d) {
                  if (pdest->val == t)
                     defines = true;
               }
               if (defines) {
                  def = d;
                  break;
               }
               if (apple_instr_reads_vreg(d, v) || apple_instr_writes_vreg(d, v)) {
                  clash = true;
                  break;
               }
            }
            if (!def || clash || def->num_dests != 1 || def->op == PCO_OP_MBYP || !apple_vreg_prop_op_ok(def) ||
                !apple_same_exec(def, instr) || pco_ref_has_mods_set(def->dest[0]))
               continue;
            def->dest[0] = instr->dest[0];
            nuses[t] = 0;
            pco_instr_delete(instr);
            progress = true;
         }
      }
      ralloc_free(nuses);
   }
   return progress;
}


/*
 * apple-g4p (2026-12-06): one movi32 per constant per block: later identical ones (same value, same execution
 * condition) read the first one's value instead (nir_opt_sink places a constant before each use: two per FMA in a
 * loop of FMA chains)
 */
static bool apple_opt_cse_movi32(pco_shader *shader)
{
   bool progress = false;
   pco_foreach_func_in_shader (func, shader) {
      unsigned *repl = rzalloc_array_size(NULL, sizeof(*repl), func->next_ssa);
      for (unsigned i = 0; i < func->next_ssa; i++)
         repl[i] = ~0u;
      bool any = false;
      pco_foreach_block_in_func (block, func) {
         /* loop bodies only: elsewhere the longer-lived constants cost registers (two unrolled robustness2 and an
          * ssbo layout case were refused) for no repeated work */
         bool in_loop = false;
         for (pco_cf_node *cf = block->cf_node.parent; cf; cf = cf->parent) {
            if (cf->type == PCO_CF_NODE_TYPE_LOOP) {
               in_loop = true;
               break;
            }
         }
         if (!in_loop)
            continue;
         pco_instr *seen[16];
         unsigned nseen = 0;
         pco_foreach_instr_in_block_safe (instr, block) {
            if (instr->op != PCO_OP_MOVI32 || instr->num_dests != 1 || !pco_ref_is_ssa(instr->dest[0]) ||
                pco_ref_get_chans(instr->dest[0]) != 1 || !pco_ref_is_imm(instr->src[0]))
               continue;
            pco_instr *first = NULL;
            for (unsigned k = 0; k < nseen; k++) {
               if (seen[k]->src[0].val == instr->src[0].val && apple_same_exec(seen[k], instr) &&
                   pco_ref_get_bits(seen[k]->dest[0]) == pco_ref_get_bits(instr->dest[0])) {
                  first = seen[k];
                  break;
               }
            }
            if (!first) {
               if (nseen < ARRAY_SIZE(seen))
                  seen[nseen++] = instr;
               continue;
            }
            repl[instr->dest[0].val] = first->dest[0].val;
            pco_instr_delete(instr);
            any = progress = true;
         }
      }
      if (any) {
         pco_foreach_instr_in_func (instr, func) {
            pco_foreach_instr_src_ssa (psrc, instr) {
               if (repl[psrc->val] != ~0u)
                  psrc->val = repl[psrc->val];
            }
         }
      }
      ralloc_free(repl);
   }
   return progress;
}

/*
 * apple-g4p (2026-12-21): a constant source of a vertex / compute FMAD as an immediate. The A8 FMA takes two 10-bit
 * float literals (iOS: `v * 0.9999 + 1e-4` is one instruction; pco_apple.c's literal form); as registers the
 * constants cost two moves per FMA and two registers, which pushed compute loops of FMA chains past r31 into homes.
 * The immediates stay in the IR through register allocation; apple_fmad_imm_stash moves them aside before grouping.
 * Only the form the encoder writes: A (src0 or src1) a literal, C a literal or a register.
 */
/* the distinct immediates apple_imm_stash will keep (its table: pco_shader::apple_imm) */
struct apple_imms {
   uint32_t v[64];
   unsigned n;
};

static bool apple_imm_room(struct apple_imms *t, uint32_t v)
{
   for (unsigned i = 0; i < t->n; i++)
      if (t->v[i] == v)
         return true;
   if (t->n == ARRAY_SIZE(t->v))
      return false;
   t->v[t->n++] = v;
   return true;
}

static bool apple_opt_fmad_imm(pco_shader *shader)
{
   bool progress = false;
   struct apple_imms imms = { .n = 0 };
   pco_foreach_func_in_shader (func, shader) {
      pco_foreach_instr_in_func (instr, func) {
         if (instr->op != PCO_OP_FMAD && instr->op != PCO_OP_BCMP)
            continue;
         for (unsigned i = 0; i < instr->num_srcs; i++)
            if (pco_ref_is_imm(instr->src[i]))
               apple_imm_room(&imms, pco_ref_get_imm(instr->src[i]));
      }
   }
   if ((shader->stage == MESA_SHADER_FRAGMENT && !g4p_fsfmalit()) || g4p_opt(NOFMALIT) || g4p_opt(NOFMAIMM))
      return false;
   pco_foreach_func_in_shader (func, shader) {
      pco_instr **def = rzalloc_array_size(NULL, sizeof(*def), func->next_ssa);
      pco_foreach_instr_in_func (instr, func) {
         if (instr->op == PCO_OP_MOVI32 && instr->num_dests == 1 && pco_ref_is_ssa(instr->dest[0]) &&
             pco_ref_get_chans(instr->dest[0]) == 1 && pco_ref_is_imm(instr->src[0]))
            def[instr->dest[0].val] = instr;
      }
      pco_foreach_instr_in_func (instr, func) {
         if (instr->op != PCO_OP_FMAD)
            continue;
         /* which sources are movi32 constants, and their values with the source's neg / abs folded in */
         bool k[3] = { false, false, false };
         uint32_t kv[3];
         bool plain = true;
         for (unsigned i = 0; i < 3; i++) {
            const pco_ref r = instr->src[i];
            if (r.flr || r.oneminus || r.clamp)
               plain = false;
            if (!pco_ref_is_ssa(r) || pco_ref_get_chans(r) != 1 || !def[r.val] || !apple_same_exec(def[r.val], instr))
               continue;
            k[i] = true;
            kv[i] = pco_ref_get_imm(def[r.val]->src[0]);
            if (r.abs)
               kv[i] &= 0x7fffffffu;
            if (r.neg)
               kv[i] ^= 0x80000000u;
         }
         /* the literal form (pco_apple.c): A a literal (src0 or src1), B a register, C a literal or a register;
          * B and a register C with at most a negate */
         const int a = k[0] && !k[1] ? 0 : k[1] && !k[0] ? 1 : -1;
         if (!plain || a < 0 || instr->src[!a].abs || (!k[2] && instr->src[2].abs))
            continue;
         if (!apple_imm_room(&imms, kv[a]) || (k[2] && !apple_imm_room(&imms, kv[2])))
            continue;
         instr->src[a] = pco_ref_imm32(kv[a]);
         if (k[2])
            instr->src[2] = pco_ref_imm32(kv[2]);
         progress = true;
      }

      /*
       * an integer compare whose result is only an if's condition (a loop's `i >= n; break`): its constant as an
       * immediate, so the encoder writes the compare straight into the predicate (Apple: `cmp #0x400, r5` before the
       * loop's mask op; pco: a 0 / ~0 select into a register, then a test of that register, the bound held in a
       * register over the whole loop)
       */
      unsigned *nuse = rzalloc_array_size(NULL, sizeof(*nuse), func->next_ssa);
      pco_foreach_instr_in_func (instr, func) {
         pco_foreach_instr_src_ssa (psrc, instr)
            nuse[psrc->val]++;
      }
      pco_foreach_if_in_func (pif, func) {
         if (pco_ref_is_ssa(pif->cond))
            nuse[pif->cond.val] += 0x10000;
      }
      pco_foreach_instr_in_func (instr, func) {
         if (shader->stage != MESA_SHADER_COMPUTE || g4p_opt(NOCMPFUSE) || instr->op != PCO_OP_BCMP ||
             !pco_ref_is_ssa(instr->dest[0]) || nuse[instr->dest[0].val] != 0x10000)
            continue;
         const unsigned ty = pco_instr_get_mod(instr, PCO_OP_MOD_TST_TYPE_MAIN);
         if (ty != PCO_TST_TYPE_MAIN_S32 && ty != PCO_TST_TYPE_MAIN_U32)
            continue;
         for (unsigned i = 0; i < 2; i++) {
            const pco_ref r = instr->src[i];
            if (!pco_ref_is_ssa(r) || pco_ref_has_mods_set(r) || pco_ref_get_chans(r) != 1 || !def[r.val] ||
                !apple_same_exec(def[r.val], instr) || pco_ref_is_imm(instr->src[!i]))
               continue;
            if (!apple_imm_room(&imms, pco_ref_get_imm(def[r.val]->src[0])))
               continue;
            instr->src[i] = pco_ref_imm32(pco_ref_get_imm(def[r.val]->src[0]));
            progress = true;
            break;
         }
      }
      ralloc_free(nuse);
      ralloc_free(def);
   }
   return progress;
}

/*
 * before grouping (pco_map takes registers only): the immediates into the shader's table, constant registers
 * PCO_APPLE_IMM_BASE + i in their place (pco_const_reg_value gives the value back to the encoder)
 */
bool apple_imm_stash(pco_shader *shader)
{
   bool progress = false;
   pco_foreach_func_in_shader (func, shader) {
      pco_foreach_instr_in_func (instr, func) {
         if (instr->op != PCO_OP_FMAD && instr->op != PCO_OP_BCMP)
            continue;
         for (unsigned i = 0; i < instr->num_srcs; i++) {
            if (!pco_ref_is_imm(instr->src[i]))
               continue;
            const uint32_t v = pco_ref_get_imm(instr->src[i]);
            unsigned k = 0;
            while (k < shader->apple_nimm && shader->apple_imm[k] != v)
               k++;
            if (k == ARRAY_SIZE(shader->apple_imm))
               UNREACHABLE("apple_opt_fmad_imm keeps to the table size");
            if (k == shader->apple_nimm)
               shader->apple_imm[shader->apple_nimm++] = v;
            instr->src[i] = pco_ref_hwreg(PCO_APPLE_IMM_BASE + k, PCO_REG_CLASS_CONST);
            progress = true;
         }
      }
   }
   return progress;
}

bool pco_opt(pco_shader *shader)
{
   bool progress = false;
   struct pco_opt_ctx ctx = { .mem_ctx = ralloc_context(NULL) };

   PCO_PASS(progress, shader, pco_opt_prep_mods, &ctx);
   PCO_PASS(progress, shader, pco_opt_back_prop);
   PCO_PASS(progress, shader, pco_opt_fwd_prop);
   /* TODO: Track whether there are any comp instructions referencing hw
    * registers resulting from the previous passes, and only run
    * pco_opt_prop_hw_comps if this is the case.
    */

   PCO_PASS(progress, shader, pco_opt_prop_hw_comps);
   if (shader->ctx->apple_usc)
      PCO_PASS(progress, shader, apple_opt_vreg_prop);
   if (shader->ctx->apple_usc)
      PCO_PASS(progress, shader, apple_opt_cse_movi32);
   if (shader->ctx->apple_usc)
      PCO_PASS(progress, shader, apple_opt_fmad_imm);

   PCO_PASS(progress, shader, pco_opt_lower_mods, &ctx);
   ralloc_free(ctx.mem_ctx);
   return progress;
}

/**
 * \brief Checks whether an instruction has side-effects.
 *
 * \param[in] instr Instruction to check.
 * \return True if the instruction has side-effects.
 */
static inline bool instr_has_side_effects(pco_instr *instr)
{
   /* Atomic instructions. */
   if (pco_instr_has_atom(instr) && pco_instr_get_atom(instr))
      return true;

   switch (instr->op) {
   case PCO_OP_ATOMIC:
   case PCO_OP_FDSX:
   case PCO_OP_FDSY:

   /* TODO: we don't really want to mark this as having side-effects, but
    * idfwdf does smp without using the results.
    */
   case PCO_OP_SMP:

   case PCO_OP_IADD32_ATOMIC:
   case PCO_OP_XCHG_ATOMIC:
   case PCO_OP_CMPXCHG_ATOMIC:
   case PCO_OP_MIN_ATOMIC:
   case PCO_OP_MAX_ATOMIC:
   case PCO_OP_LOGICAL_ATOMIC:

   case PCO_OP_OP_ATOMIC_OFFSET:

   case PCO_OP_FLUSH_DMA:

      return true;

   default:
      break;
   }

   /* TODO:
    * - gradient
    * - conditional
    * - sample writes (+ set the destination pointer to point to the write data)
    * - others
    */
   return false;
}

/**
 * \brief Performs DCE.
 *
 * \param[in,out] shader PCO shader.
 * \return True if the pass made progress.
 */
bool pco_dce(pco_shader *shader)
{
   bool progress = false;
   BITSET_WORD *ssa_used;
   BITSET_WORD *vreg_used;

   pco_foreach_func_in_shader (func, shader) {
      ssa_used = rzalloc_array_size(NULL,
                                    sizeof(*ssa_used),
                                    BITSET_WORDS(func->next_ssa));

      vreg_used = rzalloc_array_size(NULL,
                                     sizeof(*vreg_used),
                                     BITSET_WORDS(func->next_vreg));

      /* Collect used SSA/vreg sources. */
      pco_foreach_instr_in_func (instr, func) {
         pco_foreach_instr_src_vreg_ssa (psrc, instr) {
            if (pco_ref_is_ssa(*psrc))
               BITSET_SET(ssa_used, psrc->val);
            else
               BITSET_SET(vreg_used, psrc->val);
         }
      }

      pco_foreach_vreg_ssa_if_in_func (pif, func) {
         if (pco_ref_is_ssa(pif->cond))
            BITSET_SET(ssa_used, pif->cond.val);
         else
            BITSET_SET(vreg_used, pif->cond.val);
      }

      /* Remove instructions with unused SSA/vreg destinations (if they also
       * have no side-effects).
       */
      pco_foreach_instr_in_func_safe (instr, func) {
         bool has_dce_dests = false;
         bool dests_used = false;

         pco_foreach_instr_dest_vreg_ssa (pdest, instr) {
            has_dce_dests = true;
            if (pco_ref_is_ssa(*pdest))
               dests_used |= BITSET_TEST(ssa_used, pdest->val);
            else
               dests_used |= BITSET_TEST(vreg_used, pdest->val);
         }

         if (has_dce_dests && !dests_used && !instr_has_side_effects(instr)) {
            pco_instr_delete(instr);
            progress = true;
         }
      }

      ralloc_free(vreg_used);
      ralloc_free(ssa_used);
   }

   return progress;
}

static inline bool only_uncollated_elems(pco_instr *vec)
{
   pco_foreach_instr_src (psrc, vec) {
      if (pco_ref_get_chans(*psrc) > 1)
         return false;
   }

   return true;
}

/**
 * \brief Shrinks vectors with unused components.
 *
 * \param[in,out] shader PCO shader.
 * \return True if the pass made progress.
 */
bool pco_shrink_vecs(pco_shader *shader)
{
   bool progress = false;

   pco_foreach_func_in_shader (func, shader) {
      pco_foreach_instr_in_func (vec, func) {
         if (vec->op != PCO_OP_VEC)
            continue;

         /* Can't shrink if has collated elems. */
         if (!only_uncollated_elems(vec))
            continue;

         pco_ref *pdest = &vec->dest[0];
         unsigned chans_used = 0;
         unsigned chans = pco_ref_get_chans(*pdest);
         pco_foreach_instr_in_func_from (instr, vec) {
            if (instr->op == PCO_OP_COMP) {
               pco_ref src = instr->src[0];
               if (!pco_ref_is_ssa(src))
                  continue;

               if (src.val != pdest->val)
                  continue;

               unsigned offset = pco_ref_get_imm(instr->src[1]);
               chans_used = MAX2(chans_used, offset);

               continue;
            }

            pco_foreach_instr_src_ssa (psrc, instr) {
               if (psrc->val == pdest->val) {
                  chans_used = MAX2(chans_used, pco_ref_get_chans(*psrc) - 1);
               }
            }
         }

         ++chans_used;
         assert(chans_used <= chans);

         /* Whole vec used, skip. */
         if (chans_used == chans)
            continue;

         /* Update the vec. */
         vec->num_srcs = chans_used;
         *pdest = pco_ref_chans(*pdest, chans_used);

         progress = true;
      }
   }

   return progress;
}

bool pco_opt_comp_only_vecs(pco_shader *shader)
{
   bool progress = false;

   pco_foreach_func_in_shader (func, shader) {
      pco_foreach_instr_in_func (vec, func) {
         if (vec->op != PCO_OP_VEC)
            continue;

         bool used_by_noncomps = false;
         pco_ref dest = vec->dest[0];

         struct util_dynarray comps = UTIL_DYNARRAY_INIT;

         pco_foreach_instr_in_func_from (instr, vec) {
            if (instr->op == PCO_OP_COMP) {
               if (instr->src[0].val == dest.val) {
                  util_dynarray_append(&comps, instr);
               }

               continue;
            }

            pco_foreach_instr_src_ssa (psrc, instr) {
               if (psrc->val == dest.val) {
                  used_by_noncomps = true;
                  break;
               }
            }

            if (used_by_noncomps)
               break;
         }

         if (used_by_noncomps) {
            util_dynarray_fini(&comps);
            continue;
         }

         /* Has collated vec, skip. */
         /* TODO: support this. */
         if (vec->num_srcs != util_dynarray_num_elements(&comps, pco_instr *)) {
            util_dynarray_fini(&comps);
            continue;
         }

         util_dynarray_foreach (&comps, pco_instr *, _comp) {
            pco_instr *comp = *_comp;
            pco_ref dest = comp->dest[0];
            assert(pco_ref_is_ssa(dest));

            unsigned offset = pco_ref_get_imm(comp->src[1]);
            assert(offset < vec->num_srcs);

            pco_builder b =
               pco_builder_create(func, pco_cursor_before_instr(comp));
            pco_mov(&b, comp->dest[0], vec->src[offset]);

            pco_instr_delete(comp);
         }

         util_dynarray_fini(&comps);
         progress = true;
      }
   }

   return progress;
}
