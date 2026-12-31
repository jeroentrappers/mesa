/*
 * Copyright © 2026 Jeroen Trappers
 * SPDX-License-Identifier: MIT
 *
 * A8 encoder (pco_apple_priv.h): homes: spilled values in the registers above
 * r31 and, for compute, in memory.
 */

#include "pco_apple_priv.h"

static unsigned ref_home(pco_ref ref);

/* 2026-12-31: fragment memory homes (pco_internal.h) */
bool pco_apple_fs_mem_homes(const pco_shader *shader)
{
   return shader->stage == MESA_SHADER_FRAGMENT && !g4p_opt(NOFSMEMHOMES) && !shader->data.fs.uses.sample_shading;
}

void apple_enc_home_read(struct apple_enc *e, uint16_t dst, unsigned r)
{
   EMIT(e,
        A8_ALU2_W0(e->b1),
        dst,
        (uint16_t)(0x0101 | (r & 31) << 2 | (r & 31) << 10),
        (uint16_t)(0x0100 | (r >> 5) << 1 | (r >> 5) << 9),
        ALU_OR);
}

/* 2026-12-01: the memory word (slot) of a compute home in memory
 * (apple_map_homes), ~0 for anything else */
unsigned apple_mem_home(struct apple_enc *e, pco_ref ref)
{
   if (!e->home_mapped || !e->mem_slots)
      return ~0U;
   const unsigned h = ref_home(ref);
   return h != ~0U && e->home_mem[h] ? e->home_mem[h] - 1u : ~0U;
}

/*
 * 2026-12-01: pco_ra's move to (spill) or from (reload) a compute home that
 * lives in memory: the invocation's word at mem_base's address + 4 slot,
 * through the verified compute store (r2 -> [r0:r1], 8.52) and load (`2510
 * (0500 | 2 d) (0100 | 2 pair) 0020`) with a wait after each (a reload must see
 * the spill's word). The address registers r0..r2 are the encoder's in compute
 * (CS_TEMPS); the move's register is one of pco_ra's reload temporaries.
 * Per-invocation addresses as in Apple's compute spill (iOS capture
 * c30-a7-spill-*: ld.groupid, the local index, a buffer address in shared
 * registers): set up once in the prologue.
 */
bool apple_enc_mem_home(struct apple_enc *e,
                        pco_igrp *igrp,
                        unsigned ms,
                        unsigned md,
                        pco_ref sr,
                        pco_ref dr)
{
   const unsigned v = apple_hw_reg(e, ms != ~0U ? dr : sr);
   /* the address and data registers: r0..r2 in compute (CS_TEMPS), a fragment group's scratch (free between groups) */
   unsigned t = e->cs ? 0 : e->grp_scratch;
   /* the move's own register among the first three: the other three of the group's six */
   if (!e->cs && v >= t && v <= t + 2)
      t += 3;
   bool ok = (ms == ~0U) != (md == ~0U) && igrp->hdr.rpt <= 1 &&
             !igrp->hdr.end && !apple_ref_has_mods(sr) &&
             !apple_ref_has_mods(dr) && v != ~0U && (v >= 3 || !e->cs) &&
             v <= APPLE_MAX_REG && e->mem_base + 1 < 128 && (!e->b1 || e->fs) /* bank-1 compute: G4P_CSBANK1 */ &&
             t + 2 <= APPLE_MAX_REG && (v < t || v > t + 2);
   /* an index register's copy in the three would be overwritten */
   for (unsigned k = 0; k < 2; k++)
      ok &= !(e->idx_val[k] && e->idx_val[k] - 1 >= t && e->idx_val[k] - 1 < t + 3);
   if (!ok) {
      if (g4p_opt(WSIDBG))
         mesa_loge(
            "pco/apple: memory home move refused: slot %d / %d, register r%d, rpt %u (scratch r%u, end %d, mods %d / %d, "
            "address r%u, index copies %u %u)",
            (int)ms,
            (int)md,
            (int)v,
            igrp->hdr.rpt, t, igrp->hdr.end, apple_ref_has_mods(sr), apple_ref_has_mods(dr), e->mem_base,
            e->idx_val[0], e->idx_val[1]);
      apple_unsupported(e, "memory home move", 0);
      return false;
   }
   const unsigned slot = ms != ~0U ? ms : md;
   apple_enc_home_read(e, REG(t), e->mem_base);
   apple_enc_home_read(e, REG(t + 1), e->mem_base + 1);
   if (slot) {
      apple_enc_mov_imm(e, REG(t + 2), 4 * slot);
      /* no carry: the user range is 0x3_2000_0000..0x3_3c00_0000 */
      apple_enc_alu2(e, REG(t), t, t + 2, ALU_IADD);
   }
   if (md != ~0U) {
      apple_enc_alu2(e, REG(t + 2), v, v, ALU_OR);
      /* fragment programs: the bank-1 forms (W0 and the data word without bit 10), as their loads / stores */
      EMIT(e, e->b1 ? 0x2110 : 0x2510, (uint16_t)((e->b1 ? 0x0100 : 0x0500) | 2 * (t + 2)), (uint16_t)(0x8100 | 2 * t),
           0x4020);
   } else {
      EMIT(e, e->b1 ? 0x2110 : 0x2510, (uint16_t)((e->b1 ? 0x0100 : 0x0500) | 2 * v), (uint16_t)(0x0100 | 2 * t),
           0x0020);
      if (v < 64)
         e->kmask &= ~(1ull << v);
   }
   EMIT(e, A8_WAIT(0));
   e->kmask &= ~(7ull << t);
   e->max_temp = MAX2(e->max_temp, MAX2(e->mem_base + 2, v + 1));
   return !e->failed;
}

/* a home index referenced by @ref (pco_ra's spills: temporaries from
 * PCO_APPLE_HOME_BASE), else ~0 */
static unsigned ref_home(pco_ref ref)
{
   if (!pco_ref_is_reg(ref) ||
       pco_ref_get_reg_class(ref) != PCO_REG_CLASS_TEMP ||
       pco_ref_get_reg_index(ref) < PCO_APPLE_HOME_BASE)
      return ~0U;
   const unsigned h = pco_ref_get_reg_index(ref) - PCO_APPLE_HOME_BASE;
   return h < PCO_APPLE_HOME_INDICES ? h : ~0U;
}

/*
 * 2026-12-20: a home one loop iteration writes before reading is not live
 * around the back edge (the rule and its conditions: pco_ra.c
 * apple_home_ranges_in_loops, which must match). Here in instruction groups.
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
   if (gfx && p && p->type == PCO_CF_NODE_TYPE_IF && blk->cf_node.flag == PCO_CF_NODE_FLAG_IF_THEN &&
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

static struct apple_hl *apple_hl_find(struct apple_hl *loops, unsigned n, const pco_cf_node *l)
{
   for (unsigned i = 0; i < n; i++)
      if (loops[i].loop == l)
         return &loops[i];
   return NULL;
}

static void apple_homes_in_loops(pco_shader *shader, unsigned *first, unsigned *last)
{
   struct apple_hl loops[128];
   unsigned nloops = 0, n = 0;
   pco_foreach_func_in_shader (f, shader) {
      pco_foreach_block_in_func (blk, f) {
         const pco_cf_node *chain[16];
         const unsigned k = apple_loop_chain(blk, chain, ARRAY_SIZE(chain));
         pco_foreach_igrp_in_block (g, blk) {
            for (unsigned i = 0; i < k; i++) {
               struct apple_hl *l = apple_hl_find(loops, nloops, chain[i]);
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
   pco_foreach_func_in_shader (f, shader) {
      pco_foreach_block_in_func (blk, f) {
         const pco_cf_node *chain[16];
         const unsigned k = apple_loop_chain(blk, chain, ARRAY_SIZE(chain));
         pco_foreach_igrp_in_block (g, blk) {
            unsigned rd[64], nrd = 0, wr[64], nwr = 0;
            bool uncond = true;
            for (unsigned i = 0; i < ARRAY_SIZE(g->srcs.s); i++) {
               const unsigned h = ref_home(g->srcs.s[i]);
               if (h != ~0U && nrd < 64)
                  rd[nrd++] = h;
            }
            for (unsigned i = 0; i < ARRAY_SIZE(g->iss.is); i++) {
               const unsigned h = ref_home(g->iss.is[i]);
               if (h != ~0U && nrd < 64)
                  rd[nrd++] = h;
            }
            for (unsigned i = 0; i < ARRAY_SIZE(g->dests.w); i++) {
               const unsigned h = ref_home(g->dests.w[i]);
               if (h != ~0U && nwr < 64)
                  wr[nwr++] = h;
            }
            pco_foreach_instr_in_igrp (in, g) {
               uncond &= !pco_instr_has_mod(in, PCO_OP_MOD_EXEC_CND) || pco_instr_get_exec_cnd(in) == PCO_EXEC_CND_E1_ZX;
               pco_foreach_instr_dest (pd, in) {
                  const unsigned h = ref_home(*pd);
                  if (h != ~0U && nwr < 64)
                     wr[nwr++] = h;
               }
               pco_foreach_instr_src (ps, in) {
                  const unsigned h = ref_home(*ps);
                  if (h != ~0U && nrd < 64)
                     rd[nrd++] = h;
               }
            }
            for (unsigned pass = 0; pass < 2; pass++) {
               const unsigned *hs = pass ? rd : wr, nh = pass ? nrd : nwr;
               for (unsigned j = 0; j < nh; j++) {
                  const unsigned h = hs[j];
                  if (rf[h] == ~0U) {
                     bool read_too = false;
                     for (unsigned r = 0; r < nrd; r++)
                        read_too |= rd[r] == h;
                     rf[h] = n;
                     rl_loop[h] = k ? chain[0] : NULL;
                     elig[h] = k && pass == 0 && !read_too && uncond && apple_iter_start(blk, chain[0], &pend_if[h],
                                                                                    shader->stage != MESA_SHADER_COMPUTE);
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
   }
   for (unsigned h = 0; h < PCO_APPLE_HOME_INDICES; h++)
      if (elig[h] && first[h] != ~0U && ext[h] != ~0U) { /* still pending: only referenced in the then side */
         first[h] = rf[h];
         last[h] = MAX2(rl[h], ext[h]);
      }
   free(rf), free(rl_loop), free(elig);
}

/*
 * Home reuse (9.63, after brkosebay's home_reuse): pco_ra gives every spilled
 * temporary its own home index, so a shader with more than 96 spills (glmark2
 * terrain: 113) ran out of registers above r31. Values whose lifetimes do not
 * overlap share a register: per home index the first and last group that names
 * it (program order; a home named inside a loop is live over the whole
 * outermost loop), then a linear scan onto r32..r127.
 */
bool apple_map_homes(struct apple_enc *e,
                     pco_shader *shader,
                     unsigned cap,
                     bool mem)
{
   static_assert(PCO_APPLE_HOME_BASE + PCO_APPLE_HOME_INDICES <= 2048,
                 "11-bit register fields");
   unsigned first[PCO_APPLE_HOME_INDICES], last[PCO_APPLE_HOME_INDICES],
      nidx = 0, n = 0;
   for (unsigned h = 0; h < PCO_APPLE_HOME_INDICES; h++)
      first[h] = ~0U, last[h] = 0;
   /* loops: the outermost loop of each group's block, and each loop's span */
   struct {
      const pco_cf_node *loop;
      unsigned lo, hi;
   } loops[64];
   unsigned nloops = 0;
   pco_foreach_func_in_shader (f, shader) {
      pco_foreach_block_in_func (blk, f) {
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
               return false;
            li = nloops++;
            loops[li].loop = outer;
            loops[li].lo = ~0U;
            loops[li].hi = 0;
         }
         pco_foreach_igrp_in_block (g, blk) {
            if (li >= 0) {
               loops[li].lo = MIN2(loops[li].lo, n);
               loops[li].hi = MAX2(loops[li].hi, n);
            }
            n++;
         }
      }
   }
   n = 0;
   pco_foreach_func_in_shader (f, shader) {
      pco_foreach_block_in_func (blk, f) {
         const pco_cf_node *outer = NULL;
         for (const pco_cf_node *c = &blk->cf_node; c->parent; c = c->parent)
            if (c->parent->type == PCO_CF_NODE_TYPE_LOOP)
               outer = c->parent;
         unsigned lo = ~0U, hi = 0;
         for (unsigned l = 0; outer && l < nloops; l++)
            if (loops[l].loop == outer)
               lo = loops[l].lo, hi = loops[l].hi;
         pco_foreach_igrp_in_block (g, blk) {
            unsigned hs[64], nh = 0;
            for (unsigned i = 0; i < ARRAY_SIZE(g->srcs.s) && nh < 64; i++)
               hs[nh] = ref_home(g->srcs.s[i]), nh += hs[nh] != ~0U;
            for (unsigned i = 0; i < ARRAY_SIZE(g->dests.w) && nh < 64; i++)
               hs[nh] = ref_home(g->dests.w[i]), nh += hs[nh] != ~0U;
            for (unsigned i = 0; i < ARRAY_SIZE(g->iss.is) && nh < 64; i++)
               hs[nh] = ref_home(g->iss.is[i]), nh += hs[nh] != ~0U;
            pco_foreach_instr_in_igrp (in, g) {
               pco_foreach_instr_dest (pd, in)
                  if (nh < 64)
                     hs[nh] = ref_home(*pd), nh += hs[nh] != ~0U;
               pco_foreach_instr_src (ps, in)
                  if (nh < 64)
                     hs[nh] = ref_home(*ps), nh += hs[nh] != ~0U;
            }
            for (unsigned k = 0; k < nh; k++) {
               const unsigned h = hs[k];
               first[h] = MIN2(first[h], outer ? MIN2(lo, n) : n);
               last[h] = MAX2(last[h], outer ? MAX2(hi, n) : n);
               nidx = MAX2(nidx, h + 1);
            }
            n++;
         }
      }
   }
   apple_homes_in_loops(shader, first, last);
   /* linear scan in order of first use */
   unsigned busy_until[PCO_APPLE_MAX_HOMES], owner[PCO_APPLE_MAX_HOMES];
   bool used[PCO_APPLE_MAX_HOMES] = { false };
   const unsigned first0_n = nidx;
   /* the lifetimes again for the memory slots (the scan consumes first[]) */
   unsigned first0[PCO_APPLE_HOME_INDICES];
   memcpy(first0, first, sizeof(first0[0]) * first0_n);
   cap = MIN2(cap, PCO_APPLE_MAX_HOMES);
   e->nhomes = 0;
   memset(e->home_mem, 0, sizeof(e->home_mem));
   bool any_mem = false;
   for (unsigned done = 0; done < nidx; done++) {
      unsigned best = ~0U;
      for (unsigned h = 0; h < nidx; h++)
         if (first[h] != ~0U && (best == ~0U || first[h] < first[best]))
            best = h;
      if (best == ~0U)
         break;
      unsigned p = ~0U;
      for (unsigned r = 0; r < cap && p == ~0U; r++)
         if (!used[r] || busy_until[r] < first[best])
            p = r;
      if (p == ~0U && !mem)
         return false;
      if (p == ~0U) {
         /*
          * 2026-12-01 (compute): every register taken: the value whose lifetime
          * ends last (this one or a register's occupant, the linear-scan
          * choice) goes to memory; homes are only named by pco_ra's moves
          * (spill_home), so a home index is a register or a memory word for its
          * whole lifetime
          */
         unsigned far = 0;
         for (unsigned r = 1; r < cap; r++)
            if (busy_until[r] > busy_until[far])
               far = r;
         if (cap && busy_until[far] > last[best]) {
            e->home_mem[owner[far]] = 1; /* slot assigned below */
            p = far;
         } else {
            e->home_mem[best] = 1;
            any_mem = true;
            first[best] = ~0U;
            continue;
         }
         any_mem = true;
      }
      used[p] = true;
      busy_until[p] = last[best];
      owner[p] = best;
      e->home_map[best] = p;
      e->nhomes = MAX2(e->nhomes, p + 1);
      first[best] = ~0U;
   }
   e->mem_slots = 0;
   if (any_mem) {
      /* the memory homes' words by the same scan (no limit; words whose values
       * do not overlap are shared) */
      unsigned *slot_until = calloc(first0_n, sizeof(unsigned));
      if (!slot_until)
         return false;
      for (;;) {
         unsigned best = ~0U;
         for (unsigned h = 0; h < first0_n; h++)
            if (e->home_mem[h] && first0[h] != ~0U &&
                (best == ~0U || first0[h] < first0[best]))
               best = h;
         if (best == ~0U)
            break;
         unsigned q = 0;
         while (q < e->mem_slots && slot_until[q] >= first0[best])
            q++;
         slot_until[q] = last[best];
         e->mem_slots = MAX2(e->mem_slots, q + 1);
         e->home_mem[best] = (uint16_t)(q + 1);
         first0[best] = ~0U;
      }
      free(slot_until);
   }
   e->home_mapped = true;
   if (g4p_opt(WSIDBG) && nidx > PCO_APPLE_MAX_HOMES)
      mesa_loge("pco/apple: %u home indices share %u registers above r31",
                nidx,
                e->nhomes);
   return true;
}
