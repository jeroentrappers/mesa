#include <stdlib.h>
#include <string.h>
/*
 * Copyright © 2026 Jeroen Trappers
 * SPDX-License-Identifier: MIT
 *
 * A8 encoder (pco_apple_priv.h): control flow: jumps, ifs, breaks and loops.
 */

#include "pco_apple_priv.h"

static void
cf_scratch2(struct apple_enc *e, unsigned avoid, unsigned *a, unsigned *b);
static void
enc_if(struct apple_enc *e, pco_if *pif, unsigned scratch, unsigned depth);
static unsigned fs_cmp_scratch_c(struct apple_enc *e, unsigned c);
static void fs_cmp_restore(struct apple_enc *e);
static void enc_break(struct apple_enc *e, pco_if *pif, unsigned scratch);

/* the last instruction of a program, with the end flag, starts a 64-byte block:
 * jump there, pad (8.99) */
void apple_enc_jump_to_block_end(struct apple_enc *e)
{
   const unsigned at = 2 * apple_enc_halfwords(e);
   unsigned target = (at + 6 + 63) & ~63U;

   EMIT(e, 0x0100, 0x0100 | (target - at), 0x0000);
   while (2 * apple_enc_halfwords(e) < target)
      EMIT(e, A8_PAD);
}

/* a jump with a condition word (0x0100 always, 0x0101 any active, 0x0120 /
 * 0x0121 / 0x0161 Apple's barrier forms), offset in bytes from the jump */
void apple_enc_jump_word(struct apple_enc *e, uint16_t cond, int32_t off)
{
   EMIT(e,
        cond,
        (uint16_t)((off & 0xfe) | ((off >> 8) & 1) | 0x100 | (off & 0xfe00)),
        (uint16_t)(((off >> 16) & 0xff) | ((off >> 24) & 0x7f) << 9));
}

void apple_enc_jump_patch(struct apple_enc *e, unsigned at, int32_t off)
{
   uint16_t *w = (uint16_t *)e->buf->data + at;
   w[1] = (uint16_t)((off & 0xfe) | ((off >> 8) & 1) | 0x100 | (off & 0xfe00));
   w[2] = (uint16_t)(((off >> 16) & 0xff) | ((off >> 24) & 0x7f) << 9);
}

/* whether a CF list holds an if (compute shaders with ifs get the frame: its
 * mask register carries the if stack) */
bool apple_cf_list_has_if(struct list_head *list)
{
   list_for_each_entry (pco_cf_node, node, list, link) {
      if (node->type == PCO_CF_NODE_TYPE_IF ||
          node->type == PCO_CF_NODE_TYPE_LOOP)
         return true;
   }
   return false;
}

/* an if's condition register: the prologue's `tst.u32.z p0 = (cond == 0)` (the
 * then-lanes: cond != 0) */
static unsigned if_cond_reg(struct apple_enc *e, pco_if *pif)
{
   unsigned c = ~0U;

   list_for_each_entry (pco_cf_node, node, &pif->prologue, link) {
      if (node->type != PCO_CF_NODE_TYPE_BLOCK)
         continue;
      pco_foreach_igrp_in_block (igrp, pco_cf_node_as_block(node)) {
         const pco_instr *t = igrp->instrs[PCO_OP_PHASE_2_TST];
         pco_ref cr;
         bool z;
         if (t && t->op == PCO_OP_TST &&
             pco_instr_get_mod(t, PCO_OP_MOD_TST_OP_MAIN) ==
                PCO_TST_OP_MAIN_ZERO &&
             apple_movc_operand(igrp, t->src[0], &cr, &z, 0) && !z &&
             !apple_ref_has_mods(cr))
            c = apple_hw_reg(e, cr);
      }
   }
   return c;
}

/*
 * The prologue's work (the emulator sweep 2026-11-27: 15 compute programs lost
 * it): pco_ra puts the home reload of the condition there (`mbyp w0 =
 * r<home>`). Everything before the condition test (if_cond_reg) but the branch
 * bookkeeping (cndst / cndef / cndend / br / nop) is encoded, before the
 * compare that reads it.
 *
 * 2026-12-04: nothing after the test. What follows it is pco_ra's reload and
 * spill around cndst (Rogue's execution mask counter, `mbyp r0 = r<home>; cndst
 * r1; mbyp r<home> = r1`), which this encoder does not use: encoded, the reload
 * overwrote the condition's register (r0) before the compare read it, so the
 * then-body ran whatever the condition (the quad tessellator's centre strip:
 * tessellation.misc_draw.fill_cover_quads_*). (The triangle tessellator only
 * seemed to need those moves: as memory home moves they freed r1..r2 for the
 * compare's scratch, which otherwise borrowed live registers: cf_scratch2.)
 */
static unsigned
enc_if_prologue(struct apple_enc *e, pco_if *pif, unsigned scratch, unsigned c)
{
   list_for_each_entry (pco_cf_node, node, &pif->prologue, link) {
      if (node->type != PCO_CF_NODE_TYPE_BLOCK)
         continue;
      pco_foreach_igrp_in_block (igrp, pco_cf_node_as_block(node)) {
         bool work = false;
         if (igrp->instrs[PCO_OP_PHASE_2_TST])
            return c;
         for (unsigned ph = 0; ph < _PCO_OP_PHASE_COUNT; ph++) {
            const pco_instr *in = igrp->instrs[ph];
            if (in && in->op != PCO_OP_CNDST && in->op != PCO_OP_CNDEF &&
                in->op != PCO_OP_CNDEND && in->op != PCO_OP_BR &&
                in->op != PCO_OP_NOP)
               work = true;
         }
         if (work)
            apple_enc_igrp(e, igrp, scratch);
         if (e->failed)
            return c;
      }
   }
   return c;
}

/* whether an if is a loop break: its then-body only masks the lanes off
 * (cndsm), no else */
/*
 * 2026-12-04: pco_ra's reload and spill of the execution mask counter around a
 * cndsm (`mbyp r0 = r<home>; cndsm r1, r0; mbyp r<home> = r1`, as around the if
 * prologue's cndst): Rogue bookkeeping this encoder does not use. A move into
 * the cndsm's counter source or out of its result is part of the break, not
 * work: unrecognised, a break whose counter was spilled was encoded as an if
 * with the cndsm dropped, so its lanes never left the loop (poly's quad
 * tessellator, writing pass: tessellation.common_edge.quads_* hung, a store at
 * VA 0xbc0).
 */
static pco_igrp *if_then_cndsm(pco_if *pif)
{
   pco_igrp *sm = NULL;

   list_for_each_entry (pco_cf_node, node, &pif->then_body, link) {
      if (node->type != PCO_CF_NODE_TYPE_BLOCK)
         return NULL;
      pco_foreach_igrp_in_block (igrp, pco_cf_node_as_block(node)) {
         for (unsigned ph = 0; ph < _PCO_OP_PHASE_COUNT; ph++) {
            if (igrp->instrs[ph] && igrp->instrs[ph]->op == PCO_OP_CNDSM) {
               if (sm)
                  return NULL;
               sm = igrp;
            }
         }
      }
   }
   return sm;
}

static bool same_reg(pco_ref a, pco_ref b)
{
   return pco_ref_is_reg(a) && pco_ref_is_reg(b) &&
          pco_ref_get_reg_class(a) == pco_ref_get_reg_class(b) &&
          pco_ref_get_reg_index(a) == pco_ref_get_reg_index(b);
}

/* a group that only moves the cndsm's counter in (its source) or its result out
 * (group registers) */
static bool is_emc_move(const pco_igrp *g, const pco_igrp *sm)
{
   unsigned n = 0;

   if (!sm)
      return false;
   for (unsigned ph = 0; ph < _PCO_OP_PHASE_COUNT; ph++) {
      if (g->instrs[ph] && g->instrs[ph]->op != PCO_OP_NOP) {
         if (g->instrs[ph]->op != PCO_OP_MBYP)
            return false;
         n++;
      }
   }
   return n == 1 && (same_reg(g->dests.w[0], sm->srcs.s[0]) ||
                     same_reg(g->srcs.s[0], sm->dests.w[0]));
}

static bool if_is_break(pco_if *pif)
{
   bool sm = false;
   const pco_igrp *cndsm = if_then_cndsm(pif);

   if (!list_is_empty(&pif->else_body))
      return false;
   list_for_each_entry (pco_cf_node, node, &pif->then_body, link) {
      if (node->type != PCO_CF_NODE_TYPE_BLOCK)
         return false;
      pco_foreach_igrp_in_block (igrp, pco_cf_node_as_block(node)) {
         for (unsigned ph = 0; ph < _PCO_OP_PHASE_COUNT; ph++) {
            const pco_instr *instr = igrp->instrs[ph];
            if (!instr)
               continue;
            if (instr->op == PCO_OP_CNDSM)
               sm = true;
            else if (instr->op != PCO_OP_NOP && !is_emc_move(igrp, cndsm))
               return false;
         }
      }
   }
   return sm;
}

/*
 * 2026-12-02: an if whose then-body does some work and ends in the break (cndsm
 * last, no else, blocks only): GLES3 shaders.discard.dynamic_loop_* (`if (c) {
 * discard-flag = 0; break; }`: "cndsm (73)"). Encoded as the if with the body
 * (the cndsm skipped), then the break on the same condition.
 */
static bool if_is_body_break(pco_if *pif)
{
   const pco_instr *last = NULL;

   if (!list_is_empty(&pif->else_body))
      return false;
   list_for_each_entry (pco_cf_node, node, &pif->then_body, link) {
      if (node->type != PCO_CF_NODE_TYPE_BLOCK)
         return false;
      pco_foreach_igrp_in_block (igrp, pco_cf_node_as_block(node)) {
         for (unsigned ph = 0; ph < _PCO_OP_PHASE_COUNT; ph++) {
            const pco_instr *instr = igrp->instrs[ph];
            if (!instr || instr->op == PCO_OP_NOP)
               continue;
            /* nothing after the break, and no other control (a second break, an
             * end, a branch) */
            if (last && last->op == PCO_OP_CNDSM)
               return false;
            /* PCO_OP_PHASE_CTRL is phase 0: a control group by its ALU type */
            if (igrp->hdr.alutype == PCO_ALUTYPE_CONTROL &&
                instr->op != PCO_OP_CNDSM)
               return false;
            last = instr;
         }
      }
   }
   return last && last->op == PCO_OP_CNDSM &&
          pco_instr_get_mod(last, PCO_OP_MOD_CND) != PCO_CND_ALWAYS;
}

/*
 * Skip when no lane is active (iOS vs-if / compute frame: `0900 (0x0100 |
 * bytes) 0000` right after a push, the offset in bytes from the skip to its
 * target): needed because memory loads issue even with every lane masked off
 * (9.54: Zink's null-descriptor guard faulted at address 0). Offsets past 254
 * bytes use the backward jump's bit layout (0101; not seen with 0900 yet).
 */
static unsigned enc_skip(struct apple_enc *e)
{
   const unsigned at = apple_enc_halfwords(e);
   EMIT(e, 0x0900, 0x0100, 0x0000);
   return at;
}

static void enc_skip_patch(struct apple_enc *e, unsigned at)
{
   const uint32_t off = 2 * (apple_enc_halfwords(e) - at);
   uint16_t *w = (uint16_t *)e->buf->data + at;
   w[1] = (uint16_t)((off & 0xfe) | ((off >> 8) & 1) | 0x100 | (off & 0xfe00));
   w[2] = (uint16_t)(((off >> 16) & 0xff) | ((off >> 24) & 0x7f) << 9);
}

/*
 * The deepest if / loop nesting encoded: 24. Compute (the mask counter in a
 * full register): 12 and 24 nested lane-dependent if / else levels with a store
 * in each are exact on the A8 (tools/vk/ifnest.comp, ifnest24.comp: 256 / 256).
 * Fragment programs (the mask on a half register): 12, 16, 24 and 32 levels
 * exact (tools/vk/g4pvkfs G4PVKFS_NEST=n, gen-fsnest.py: 4096 / 4096, with and
 * without a colour attachment); vertex programs use the same mask. Deeper than
 * 32 is not probed. G4P_IFDEPTH=n sets it.
 */
unsigned apple_if_depth_max(bool cs)
{
   const char *v = g4p_opt(IFDEPTH);
   (void)cs;
   return v ? (unsigned)atoi(v) : 24;
}

/*
 * 2026-12-04: the two scratch registers of a compute control-flow compare
 * (enc_if / enc_break / the continue). They are taken between groups, where
 * apple_new_scratch() past r31 borrowed through the previous group (e->cur_igrp
 * still set): the borrowed registers were saved but never restored (a borrow is
 * undone at the end of apple_enc_igrp, and the next group starts with none), so
 * the compare's zero and result overwrote two live registers (poly's tess_tri:
 * r31 / r30, tessellation fractional_even triangles DeviceLost). Between groups
 * r1..r4 are the encoder's and free (9.69: not r0); a register @avoid (the
 * condition) is skipped.
 */
static void
cf_scratch2(struct apple_enc *e, unsigned avoid, unsigned *a, unsigned *b)
{
   e->nscratch = e->cs_scratch;
   if (e->cs_scratch + 1 <= APPLE_MAX_REG) {
      *a = apple_new_scratch(e);
      *b = apple_new_scratch(e);
      return;
   }
   unsigned got[2], n = 0;
   for (unsigned r = 1; r < 5 && n < 2; r++)
      if (r != avoid)
         got[n++] = r;
   *a = got[0];
   *b = got[1];
}

static void
enc_if_fs(struct apple_enc *e, pco_if *pif, unsigned scratch, unsigned depth)
{
   const unsigned c = enc_if_prologue(e, pif, scratch, if_cond_reg(e, pif));

   if (e->failed)
      return;
   if (!e->fs_mask || depth > apple_if_depth_max(false) || c > APPLE_MAX_REG) {
      apple_unsupported(e, "fragment if", depth);
      return;
   }
   const unsigned sc = fs_cmp_scratch_c(e, c);
   if (sc == ~0U)
      return;
   apple_enc_mov_imm(e, apple_reg_word(e, sc), 0);
   EMIT(e,
        A8_ALU2_W0(e->b1),
        apple_reg_word(e, sc + 1),
        (uint16_t)(sc << 2 | (0x01 | c << 2) << 8),
        0x61b6,
        0x0008); /* p = 0 < c */
   fs_cmp_restore(e);
   apple_fs_mask_op(e, 0x46d1, e->fs_depth == 0, false);
   e->fs_depth++;
   unsigned skip = enc_skip(e);
   apple_enc_cf_list(e, &pif->then_body, scratch, depth + 1);
   enc_skip_patch(e, skip); /* to the else (or the pop) */
   if (!list_is_empty(&pif->else_body)) {
      apple_fs_mask_op(e, 0x46d4, false, false);
      skip = enc_skip(e);
      apple_enc_cf_list(e, &pif->else_body, scratch, depth + 1);
      enc_skip_patch(e, skip);
   }
   e->fs_depth--;
   apple_fs_mask_op(e, 0x46d2, false, e->fs_depth == 0);
}

static void
enc_if(struct apple_enc *e, pco_if *pif, unsigned scratch, unsigned depth)
{
   const unsigned m = e->cs_mask;
   unsigned c;

   /* fragment and vertex programs: the mask on a half register (9.47, 9.50) */
   if (!e->cs) {
      enc_if_fs(e, pif, scratch, depth);
      return;
   }

   c = enc_if_prologue(e, pif, scratch, if_cond_reg(e, pif));
   if (e->failed)
      return;
   if (!e->cs || !e->cs_frame || depth > apple_if_depth_max(true) ||
       c > APPLE_MAX_REG) {
      apple_unsupported(e, "if", depth);
      return;
   }
   unsigned z, t;
   cf_scratch2(e, c, &z, &t);
   if (e->failed)
      return;
   apple_enc_mov_imm(e, REG(z), 0);
   EMIT(e,
        A8_ALU2_W0(e->b1),
        REG(t),
        (uint16_t)(z << 2 | (0x01 | c << 2) << 8),
        0x61b6,
        0x0008);
   /*
    * 2026-12-22: each side skipped when no lane takes it (as the fragment if and Apple's compute): masked, the
    * body was fetched and issued anyway, and a loop body past the ~8 KB instruction cache refetched it every
    * iteration (robustness2 1D dontunroll null_descriptor: 2101 iterations of 12.9 KB, mostly the formatless
    * image paths a null descriptor skips, past the kernel's 1 s; glperf probe bigloop200L). G4P_NOCSSKIP=1: not.
    */
   const bool skips = !g4p_opt(NOCSSKIP);
   unsigned skip = 0;
   EMIT(e, e->b1 ? 0x01c8 : 0x21c8, CSMW1(e, m), CSMW2(e, m), 0x46d1);
   if (skips)
      skip = enc_skip(e);
   apple_enc_cf_list(e, &pif->then_body, scratch, depth + 1);
   if (skips)
      enc_skip_patch(e, skip);
   if (!list_is_empty(&pif->else_body)) {
      EMIT(e, e->b1 ? 0x01c8 : 0x21c8, CSMW1(e, m), CSMW2(e, m), 0x46d4);
      if (skips)
         skip = enc_skip(e);
      apple_enc_cf_list(e, &pif->else_body, scratch, depth + 1);
      if (skips)
         enc_skip_patch(e, skip);
   }
   EMIT(e, e->b1 ? 0x01c8 : 0x21c8, CSMW1(e, m), CSMW2(e, m), 0x46d2);
}

/* a loop break (9.44): the lanes with cond != 0 leave the loop: p = 0 < cond,
 * `21c8 m m a6d7` */
/* fragment: a scratch pair (constant zero, compare result) at the ring /
 * scratch start */
/*
 * 2026-12-02 (experiment, G4P_CFBORROW=1): no pair left below r32 (Vulkan
 * robustness2 fragment programs, graphicsfuzz: "fragment control-flow scratch
 * (31 / 32)"): a pair the program holds values in, saved above the homes, used
 * for the compare, and restored right after it, before the mask op (which reads
 * the predicate, not the pair), so lanes a break or an if switches off keep
 * their values. Not the condition, the mask half, the pixel position or the
 * coverage. Unproven: that the restoring moves leave the compare's predicate
 * alone (no A8 test yet).
 */
static unsigned fs_cmp_scratch_c(struct apple_enc *e, unsigned c)
{
   unsigned sc = e->ring_blocks ? e->ring_base : e->nscratch;
   /*
    * 2026-12-07: every caller is a control-flow point between groups (if,
    * break, loop entry), where the per-group scratch is free again
    * (apple_enc_igrp_ops resets it at each group): the pair from the group
    * scratch start, not from where the previous group (or the condition's
    * prologue) left nscratch. The condition is a register pco_ra gave, never
    * scratch, but it is skipped anyway. Vulkan spirv_assembly
    * float_controls2.fp64 / robustness2 / descriptorset_random frag: scratch
    * from r29, the previous group had taken up to r31: "fragment control-flow
    * scratch (32)". G4P_CFSCRATCHOLD=1: as before.
    */
   if (!e->ring_blocks && !e->cs && !g4p_opt(CFSCRATCHOLD)) {
      unsigned b = e->grp_scratch;
      while (c != ~0U && (b == c || b + 1 == c))
         b++;
      if (b < sc)
         sc = b;
   }

   e->cf_borrow = 0;
   if (sc + 2 > APPLE_MAX_REG + 1) {
      /* 2026-12-20: also the pipeline's last retry of a fragment program (pvr_arch_pipeline.c) */
      if (g4p_opt(CFBORROW) || (pco_apple_cf_borrow && e->shader->stage == MESA_SHADER_FRAGMENT)) {
         for (unsigned r = APPLE_MAX_REG - 1; r >= 1; r--) {
            bool skip = false;
            for (unsigned q = r; q <= r + 1 && !skip; q++)
               skip =
                  q == c || (e->fs_mask && q == e->fs_mask) ||
                  (e->pos_reg && (q == e->pos_reg || q == e->pos_reg + 1)) ||
                  (e->cov_reg && (q == e->cov_reg || q == e->cov_reg + 1));
            if (skip)
               continue;
            const unsigned h = apple_high_scratch(e) + 1;
            e->max_temp = MAX2(e->max_temp, h + 2);
            apple_enc_alu2(e, apple_reg_word(e, h), r, r, ALU_OR);
            apple_enc_alu2(e, apple_reg_word(e, h + 1), r + 1, r + 1, ALU_OR);
            e->cf_borrow = r;
            e->cf_home = h;
            return r;
         }
      }
      apple_unsupported(e, "fragment control-flow scratch", sc);
      e->shader->data.common.apple_cf_scratch_refusal = true;
      return ~0U;
   }
   e->max_temp = MAX2(e->max_temp, sc + 2);
   return sc;
}

static unsigned fs_cmp_scratch(struct apple_enc *e)
{
   return fs_cmp_scratch_c(e, ~0U);
}

/* after the compare, before the mask op: the borrowed pair back (G4P_CFBORROW)
 */
static void fs_cmp_restore(struct apple_enc *e)
{
   if (!e->cf_borrow)
      return;
   apple_enc_home_read(e, apple_reg_word(e, e->cf_borrow), e->cf_home);
   apple_enc_home_read(e, apple_reg_word(e, e->cf_borrow + 1), e->cf_home + 1);
   e->cf_borrow = 0;
}


static bool enc_break_fused_x(struct apple_enc *e, unsigned c, bool dry);

/*
 * 2026-12-21: the block's last group is the compare of the loop break that follows (apple_opt_fmad_imm kept its
 * constant an immediate: the result's only use is the if): not encoded here; enc_break writes the compare into the
 * predicate (Apple's loop: `cmp #0x400, r5; mask; jmp`; was: a 0 / ~0 select into a register, then 0 < it)
 */
static bool apple_brk_take(struct apple_enc *e, pco_block *block, pco_igrp *igrp, struct list_head *list,
                           pco_cf_node *node)
{
   e->brk_ok = false;
   if (!e->cs || !e->in_loop || igrp->link.next != &block->instrs || node->link.next == list)
      return false;
   pco_cf_node *nx = list_entry(node->link.next, pco_cf_node, link);
   if (nx->type != PCO_CF_NODE_TYPE_IF || !if_is_break(pco_cf_node_as_if(nx)))
      return false;
   const pco_instr *t = igrp->instrs[PCO_OP_PHASE_2_TST], *m = igrp->instrs[PCO_OP_PHASE_2_MOV];
   if (!t || !m || t->op != PCO_OP_TST || m->op != PCO_OP_MOVC || igrp->instrs[PCO_OP_PHASE_BACKEND] ||
       igrp->hdr.end)
      return false;
   /* the group is not encoded at all: nothing else in it may write anything (bypasses into ft0 / ft1 and a
    * pck.zero / one feeding the compare are read through apple_movc_operand) */
   for (unsigned p = PCO_OP_PHASE_0; p <= PCO_OP_PHASE_2_PCK; p++) {
      const pco_instr *o = igrp->instrs[p];
      if (!o)
         continue;
      if (p == PCO_OP_PHASE_2_PCK ? o->op != PCO_OP_PCK ||
                                       (pco_instr_get_mod(o, PCO_OP_MOD_PCK_FMT) != PCO_PCK_FMT_ZERO &&
                                        pco_instr_get_mod(o, PCO_OP_MOD_PCK_FMT) != PCO_PCK_FMT_ONE)
                                  : o->op != PCO_OP_MBYP)
         return false;
   }
   for (unsigned i = 1; i < ARRAY_SIZE(igrp->dests.w); i++)
      if (!pco_ref_is_null(igrp->dests.w[i]))
         return false;
   const unsigned ty = pco_instr_get_mod(t, PCO_OP_MOD_TST_TYPE_MAIN);
   if (ty != PCO_TST_TYPE_MAIN_S32 && ty != PCO_TST_TYPE_MAIN_U32)
      return false;
   pco_ref a, b;
   bool za, zb;
   if (pco_ref_is_null(t->src[1]) || !apple_movc_operand(igrp, t->src[0], &a, &za, 0) ||
       !apple_movc_operand(igrp, t->src[1], &b, &zb, 0) || za || zb || apple_ref_has_mods(a) ||
       apple_ref_has_mods(b))
      return false;
   /* only apple_opt_fmad_imm's compares (an operand from the shader's immediate table) */
   bool stashed = false;
   for (unsigned i = 0; i < 2; i++) {
      const pco_ref r = i ? b : a;
      stashed |= pco_ref_is_reg(r) && pco_ref_get_reg_class(r) == PCO_REG_CLASS_CONST &&
                 pco_ref_get_reg_index(r) >= PCO_APPLE_IMM_BASE;
   }
   const unsigned c = apple_hw_reg(e, igrp->dests.w[0]);
   if (!stashed || c == ~0U || c != if_cond_reg(e, pco_cf_node_as_if(nx)))
      return false;
   e->brk_c = c;
   e->brk_type = ty;
   e->brk_cond = pco_instr_get_mod(t, PCO_OP_MOD_TST_OP_MAIN);
   e->brk_a = a;
   e->brk_b = b;
   /* 2026-12-21: only what enc_break_fused writes (`i != 1000` stays a select: iOS probe loop_ne) */
   e->brk_ok = enc_break_fused_x(e, c, true);
   return e->brk_ok;
}

/* the taken compare into the predicate (the lanes that break); false: not writable here (the group is lost: the
 * caller refuses the program) */
static bool enc_break_fused(struct apple_enc *e, unsigned c)
{
   return enc_break_fused_x(e, c, false);
}

/*
 * The compare's register operand as the encode reads it: a register r0..r31 (a home or anything past r31 would
 * fail in the encode, after apple_brk_take has skipped the select: the dry run must refuse it)
 */
static bool brk_reg_direct(struct apple_enc *e, pco_ref r)
{
   return pco_ref_is_reg(r) && apple_hw_reg(e, r) <= APPLE_MAX_REG;
}

/* @dry: only whether the compare is writable (apple_brk_take: a compare it cannot write stays a select) */
static bool enc_break_fused_x(struct apple_enc *e, unsigned c, bool dry)
{
   const bool sgn = e->brk_type == PCO_TST_TYPE_MAIN_S32;
   pco_ref x, y;
   bool le;
   /*
    * 2026-12-21: an equality with a constant (the counted-loop exits apple_eqbrk makes) as Apple's `1181 .. a1bd`:
    * the iOS probes use it only where the counter lands on the bound, and as an `i >= k` exit it hung loops that
    * stepped past (loop_step3), so it is an equality test
    */
   if (e->brk_cond == PCO_TST_OP_MAIN_EQUAL) {
      uint32_t k, other;
      pco_ref r;
      if (apple_ref_const(e->brk_a, &k) && !apple_ref_const(e->brk_b, &other))
         r = e->brk_b;
      else if (apple_ref_const(e->brk_b, &k) && !apple_ref_const(e->brk_a, &other))
         r = e->brk_a;
      else
         return false;
      if (k >= 0x10000 || g4p_opt(NOEQBRK))
         return false;
      if (dry)
         return brk_reg_direct(e, r);
      const unsigned rr = apple_int_src(e, r);
      if (rr > APPLE_MAX_REG)
         return false;
      EMIT(e, (uint16_t)((e->b1 ? 0x0181 : 0x1181) | ((k >> 9) & 1) << 13), (uint16_t)(0x0001 | (k & 0x3f) << 1 | (0x01 | rr << 2) << 8),
           (uint16_t)(0x0120 | ((k >> 6) & 7) << 1 | ((k >> 10) & 1) << 4 | ((k >> 14) & 3) << 6 | ((k >> 11) & 7) << 12),
           0xa1bd, 0x0070);
      return true;
   }
   switch (e->brk_cond) {
   case PCO_TST_OP_MAIN_LESS:
      x = e->brk_a, y = e->brk_b, le = false;
      break;
   case PCO_TST_OP_MAIN_GREATER:
      x = e->brk_b, y = e->brk_a, le = false;
      break;
   case PCO_TST_OP_MAIN_GEQUAL:
      x = e->brk_b, y = e->brk_a, le = true;
      break;
   case PCO_TST_OP_MAIN_LEQUAL:
      x = e->brk_a, y = e->brk_b, le = true;
      break;
   default:
      return false;
   }
   uint32_t kx, ky;
   const bool cx = apple_ref_const(x, &kx), cy = apple_ref_const(y, &ky);
   if (cx == cy)
      return false;
   if (le) {
      const uint32_t lo = sgn ? 0x80000000u : 0, hi = sgn ? 0x7fffffffu : 0xffffffffu;
      if ((cx && kx == lo) || (cy && ky == hi))
         return false;
   }
   if (dry)
      return brk_reg_direct(e, cx ? y : x);
   unsigned one, t;
   cf_scratch2(e, c, &one, &t);
   if (e->failed)
      return false;
   /* x < y (61be signed / 61b6 unsigned, the select's compare); x <= y with a constant side as x - 1 < y or
    * x < y + 1 */
   if (le) {
      if (cx)
         kx--;
      else
         ky++;
   }
   unsigned rx, ry;
   if (cx) {
      apple_enc_mov_imm(e, REG(one), kx);
      rx = one;
      ry = apple_int_src(e, y);
   } else {
      apple_enc_mov_imm(e, REG(one), ky);
      ry = one;
      rx = apple_int_src(e, x);
   }
   if (rx > APPLE_MAX_REG || ry > APPLE_MAX_REG)
      return false;
   EMIT(e, A8_ALU2_W0(e->b1), REG(t), (uint16_t)(rx << 2 | (0x01 | ry << 2) << 8), sgn ? 0x61be : 0x61b6, 0x0008);
   return true;
}

static void enc_break(struct apple_enc *e, pco_if *pif, unsigned scratch)
{
   const unsigned m = e->cs_mask,
                  c = enc_if_prologue(e, pif, scratch, if_cond_reg(e, pif));

   if (e->failed)
      return;
   /* fragment and vertex programs: the mask on a half register (9.47, 9.50) */
   if (!e->cs) {
      const unsigned sc = c > APPLE_MAX_REG ? ~0U : fs_cmp_scratch_c(e, c);
      if (c > APPLE_MAX_REG || sc == ~0U) {
         apple_unsupported(e, "fragment break", c);
         return;
      }
      apple_enc_mov_imm(e, apple_reg_word(e, sc), 0);
      EMIT(e,
           A8_ALU2_W0(e->b1),
           apple_reg_word(e, sc + 1),
           (uint16_t)(sc << 2 | (0x01 | c << 2) << 8),
           0x61b6,
           0x0008);
      fs_cmp_restore(e);
      apple_fs_mask_op(e, 0xa6d7, false, false);
      return;
   }

   if (e->brk_ok) {
      const bool mine = e->brk_c == c;
      e->brk_ok = false;
      if (!mine || !enc_break_fused(e, c)) {
         apple_unsupported(e, "fused break compare", c);
         return;
      }
      EMIT(e, e->b1 ? 0x01c8 : 0x21c8, CSMW1(e, m), CSMW2(e, m), 0xa6d7);
      return;
   }
   if (c > APPLE_MAX_REG) {
      apple_unsupported(e, "break condition", c);
      return;
   }
   unsigned one, t;
   cf_scratch2(e, c, &one, &t);
   if (e->failed)
      return;
   /* p = 0 < cond (the lanes that break); a6d7 drops the predicate lanes from
    * the loop (measured: 9.44) */
   apple_enc_mov_imm(e, REG(one), 0);
   EMIT(e,
        A8_ALU2_W0(e->b1),
        REG(t),
        (uint16_t)(one << 2 | (0x01 | c << 2) << 8),
        0x61b6,
        0x0008);
   EMIT(e, e->b1 ? 0x01c8 : 0x21c8, CSMW1(e, m), CSMW2(e, m), 0xa6d7);
}

/* every active lane leaves the loop: the break with a true predicate (p = 0 <
 * 1) */
static void enc_break_all(struct apple_enc *e)
{
   if (!e->cs) {
      const unsigned sc = fs_cmp_scratch(e);
      if (sc == ~0U) {
         apple_unsupported(e, "fragment break", 0);
         return;
      }
      apple_enc_mov_imm(e, apple_reg_word(e, sc), 0);
      apple_enc_mov_imm(e, apple_reg_word(e, sc + 1), 1);
      EMIT(e,
           A8_ALU2_W0(e->b1),
           apple_reg_word(e, sc + 1),
           (uint16_t)(sc << 2 | (0x01 | (sc + 1) << 2) << 8),
           0x61b6,
           0x0008);
      fs_cmp_restore(e);
      apple_fs_mask_op(e, 0xa6d7, false, false);
      return;
   }
   const unsigned m = e->cs_mask;
   unsigned zero, t;
   cf_scratch2(e, ~0U, &zero, &t);
   if (e->failed)
      return;
   apple_enc_mov_imm(e, REG(zero), 0);
   apple_enc_mov_imm(e, REG(t), 1);
   EMIT(e,
        A8_ALU2_W0(e->b1),
        REG(t),
        (uint16_t)(zero << 2 | (0x01 | t << 2) << 8),
        0x61b6,
        0x0008);
   EMIT(e, e->b1 ? 0x01c8 : 0x21c8, CSMW1(e, m), CSMW2(e, m), 0xa6d7);
}

/*
 * A loop (iOS mem.while, 9.44): `21c8 m m 86d0`; the body (breaks: enc_break);
 * a jump back to the body while any lane is active: `0101 W1 W2`, byte offset
 * from the jump, W1 = off[7:1] | off[8] | 0x100 | off[15:9], W2 = off[23:16] |
 * off[30:24] << 9; `21c8 m m 86d2`. pco's prologue / interlogue / epilogue
 * (Rogue's predicate bookkeeping and branches) are not encoded. Not nested in
 * other loops or ifs.
 *
 * 2026-12-04: W2 is verified on the device for jumps past 64 KiB
 * (tools/vk/bigloop.comp: a 250 KB loop body, 64 / 64 against the CPU); W2 laid
 * out like W1 (off[22:16] in bits 1-7, off[23] in bit 0) hung the same probe.
 */
void apple_enc_jump_back(struct apple_enc *e, unsigned start)
{
   const int32_t off = 2 * ((int32_t)start - (int32_t)apple_enc_halfwords(e));
   /* W1 = off[7:1] | off[8] (bit 0) | 0x100 | off[15:9]; W2 = off[23:16] |
    * off[30:24] << 9 */
   EMIT(e,
        0x0101,
        (uint16_t)((off & 0xfe) | ((off >> 8) & 1) | 0x100 | (off & 0xfe00)),
        (uint16_t)(((off >> 16) & 0xff) | ((off >> 24) & 0x7f) << 9));
}

/*
 * A fragment loop (iOS fs-loop, 9.49): the mask ops on the fragment mask half;
 * outside any if, iOS opens a push with an immediate source around the loop:
 * here p = 0 < 1 (every pixel), push, loop, last pop.
 */
static void
enc_loop_fs(struct apple_enc *e, pco_loop *lp, unsigned scratch, unsigned depth)
{
   const bool wrap = e->fs_depth == 0;

   if (!e->fs_mask || depth > apple_if_depth_max(false)) {
      apple_unsupported(e, "fragment loop", depth);
      return;
   }
   if (wrap) {
      const unsigned sc = fs_cmp_scratch(e);
      if (sc == ~0U)
         return;
      apple_enc_mov_imm(e, apple_reg_word(e, sc), 0);
      apple_enc_mov_imm(e, apple_reg_word(e, sc + 1), 1);
      EMIT(e,
           A8_ALU2_W0(e->b1),
           apple_reg_word(e, sc + 1),
           (uint16_t)(sc << 2 | (0x01 | (sc + 1) << 2) << 8),
           0x61b6,
           0x0008);
      fs_cmp_restore(e);
      apple_fs_mask_op(e, 0x46d1, true, false);
   }
   e->fs_depth++;
   apple_fs_mask_op(e, 0x86d0, false, false);
   const unsigned start = apple_enc_halfwords(e);
   const bool outer_loop = e->in_loop;
   e->in_loop = true;
   apple_enc_cf_list(e, &lp->body, scratch, depth + 1);
   e->in_loop = outer_loop;
   if (e->failed)
      return;
   apple_enc_jump_back(e, start);
   apple_fs_mask_op(e, 0x86d2, false, false);
   e->fs_depth--;
   if (wrap)
      apple_fs_mask_op(e, 0x46d2, false, true);
}

/*
 * The issue order of a run of in-place literal FMAs (each reads and writes only its own register, so any order of
 * different registers computes the same; one register's FMAs keep their order). Registers sit in four banks (r mod
 * 4): a bank repeated 1 / 2 instructions back costs ~2 % (A8-GPU-MODEL). With @cnt (loops) the counter add that
 * splits a run goes after it (Apple's order: the add right before the compare). G4P_FMAORD=0: off.
 */
static unsigned fma_key(const uint16_t *w)
{
   return (w[1] >> 8 == 3 ? 64u : 0u) + ((w[1] & 0xff) >> 1);
}

/*
 * The exact search over bank sequences (4 symbols): seq[0..k) the FMAs' banks, then the tail (the counter add,
 * compare, mask: banks tail[0..nt)), cyclic. Cost 4 per repeat 1 / 2 slots back, 1 per repeat 3 / 4 back.
 */
struct fma_dfs {
   unsigned k, nt, tail[3], cnt[4], seq[136], best[136], best_cost, nodes;
};

static unsigned fma_pair_cost(unsigned a, unsigned b, unsigned d)
{
   return a == b && a != ~0u ? (d <= 2 ? 4 : 1) : 0;
}

static unsigned fma_tail_cost(const struct fma_dfs *s)
{
   /* pairs that reach into the tail or wrap from it to the start */
   unsigned c = 0;
   const unsigned n = s->k + s->nt;
   for (unsigned q = 0; q < n; q++)
      for (unsigned d = 1; d <= 4; d++) {
         const unsigned r = (q + d) % n;
         if (q < s->k && r < s->k && q < r)
            continue; /* counted during the search */
         if (q >= s->k && r >= s->k)
            continue; /* the tail's own: constant */
         const unsigned a = q < s->k ? s->seq[q] : s->tail[q - s->k], b = r < s->k ? s->seq[r] : s->tail[r - s->k];
         c += fma_pair_cost(a, b, d);
      }
   return c;
}

static void fma_dfs_run(struct fma_dfs *s, unsigned pos, unsigned cost)
{
   if (cost >= s->best_cost || ++s->nodes > 200000)
      return;
   if (pos == s->k) {
      const unsigned c = cost + fma_tail_cost(s);
      if (c < s->best_cost) {
         s->best_cost = c;
         memcpy(s->best, s->seq, sizeof(unsigned) * s->k);
      }
      return;
   }
   for (unsigned b = 0; b < 4; b++) {
      if (!s->cnt[b])
         continue;
      unsigned c = cost;
      for (unsigned d = 1; d <= 4 && d <= pos; d++)
         c += fma_pair_cost(s->seq[pos - d], b, d);
      s->seq[pos] = b;
      s->cnt[b]--;
      fma_dfs_run(s, pos + 1, c);
      s->cnt[b]++;
   }
}

void apple_fma_reorder(struct apple_enc *e, bool cnt, unsigned start, unsigned from)
{
   uint16_t *buf = (uint16_t *)e->buf->data;
   unsigned i = from;
   while (i < e->fma_n) {
      /* a run: consecutive FMAs (with cnt, at most one 6-halfword alu2i `0199 .. 01a1 0070` in between) */
      unsigned j = i + 1, gap_at = 0;
      while (j < e->fma_n && j - i < 128) {
         const unsigned end = e->fma_at[j - 1] + e->fma_len[j - 1];
         if (end == e->fma_at[j]) {
            j++;
            continue;
         }
         if (cnt && !gap_at && end + 6 == e->fma_at[j] && buf[end] == 0x0199 && buf[end + 4] == 0x01a1 &&
             buf[end + 5] == 0x0070) {
            gap_at = end;
            j++;
            continue;
         }
         break;
      }
      if (gap_at) {
         /*
          * The add moves after the run: only if no FMA of the run writes its source or destination (in-place FMAs
          * read only their own register). Its source is r0..r31 of the program's bank, compared by number in both
          * banks. Otherwise the run ends at the add, which stays.
          */
         const unsigned akey = fma_key(buf + gap_at), asrc = (buf[gap_at + 2] >> 10) & 0x3f;
         bool clash = false;
         for (unsigned a = i; a < j && !clash; a++) {
            const unsigned key = fma_key(buf + e->fma_at[a]);
            clash = key == akey || (key & 63) == asrc;
         }
         if (clash) {
            for (j = i + 1; e->fma_at[j] != gap_at + 6; j++)
               ;
            gap_at = 0;
         }
      }
      const unsigned first = e->fma_at[i], last_end = e->fma_at[j - 1] + e->fma_len[j - 1];
      uint16_t cntw[6];
      if (cnt && !gap_at) { /* the add right after the run */
         if (buf[last_end] == 0x0199 && last_end + 6 <= apple_enc_halfwords(e) && buf[last_end + 4] == 0x01a1 &&
             buf[last_end + 5] == 0x0070)
            gap_at = ~0u;
      }
      unsigned ord[128];
      const unsigned k = j - i;
      for (unsigned a = 0; a < k; a++)
         ord[a] = i + a;
      bool dup = false; /* a register more than once: straight-line chains (each register's FMAs keep their order) */
      for (unsigned a = 0; a < k && !dup; a++)
         for (unsigned b = a + 1; b < k && !dup; b++)
            dup = fma_key(buf + e->fma_at[ord[a]]) == fma_key(buf + e->fma_at[ord[b]]);
      if (dup) {
         /*
          * 2026-12-21: interleave the chains: each step the register whose last FMA is furthest back (up to 8: the
          * dependent result's latency, hidden otherwise only by other instances), then no bank repeat 1 / 2 back.
          * Fragment fragfma 4 chains: one register's 32 FMAs back to back.
          */
         unsigned nord[128], done[128] = { 0 }, h0 = ~0u, h1 = ~0u;
         int last[256];
         for (unsigned a = 0; a < 256; a++)
            last[a] = -100;
         for (unsigned pos = 0; pos < k; pos++) {
            unsigned best = ~0u;
            int best_cost = 1 << 30;
            for (unsigned a = 0; a < k; a++) {
               if (done[a])
                  continue;
               const unsigned key = fma_key(buf + e->fma_at[ord[a]]);
               bool head = true; /* the first not yet issued of its register */
               for (unsigned b = 0; b < a && head; b++)
                  head = done[b] || fma_key(buf + e->fma_at[ord[b]]) != key;
               if (!head)
                  continue;
               const int dist = MIN2((int)pos - last[key], 8);
               const int c = -10 * dist + 4 * (key % 4 == h0) + 4 * (key % 4 == h1);
               if (c < best_cost)
                  best_cost = c, best = a;
            }
            const unsigned key = fma_key(buf + e->fma_at[ord[best]]);
            done[best] = 1;
            nord[pos] = ord[best];
            last[key] = (int)pos;
            h1 = h0;
            h0 = key % 4;
         }
         memcpy(ord, nord, sizeof(unsigned) * k);
      } else { /* greedy: no register of the same bank (r mod 4) one or two instructions back */
         unsigned left[128], nl = k, placed = 0, hist[4] = { ~0u, ~0u, ~0u, ~0u };
         /*
          * the loop's tail around the run: the counter add and compare after it (on the counter's bank), and when the
          * run starts the body, the jump, mask (the frame mask register) and compare / add before it
          */
         const unsigned cnt_at = gap_at == ~0u ? last_end : gap_at;
         const unsigned cnt_bank = gap_at ? ((buf[cnt_at + 1] & 0xff) >> 1) % 4 : ~0u;
         if (first == start && cnt_bank != ~0u) {
            hist[0] = e->cs_mask % 4;
            hist[1] = hist[2] = cnt_bank;
         }
         memcpy(left, ord, sizeof(unsigned) * k);
         while (nl) {
            unsigned best = 0, best_cost = ~0u;
            for (unsigned a = 0; a < nl; a++) {
               const unsigned bk = fma_key(buf + e->fma_at[left[a]]) % 4;
               const unsigned c = 4 * (bk == hist[0]) + 4 * (bk == hist[1]) + (bk == hist[2]) + (bk == hist[3]);
               if (c < best_cost)
                  best_cost = c, best = a;
            }
            const unsigned bk = fma_key(buf + e->fma_at[left[best]]) % 4;
            ord[placed++] = left[best];
            memmove(left + best, left + best + 1, sizeof(unsigned) * (nl - best - 1));
            nl--;
            memmove(hist + 1, hist, sizeof(unsigned) * 3);
            hist[0] = bk;
         }
         /* a whole body: the exact search over bank sequences first (the swaps below then only confirm it) */
         if (first == start && cnt_bank != ~0u && k <= 128) {
            struct fma_dfs *ds = calloc(1, sizeof(*ds));
            ds->k = k;
            ds->nt = 3;
            ds->tail[0] = ds->tail[1] = cnt_bank;
            ds->tail[2] = e->cs_mask % 4;
            for (unsigned a = 0; a < k; a++)
               ds->cnt[fma_key(buf + e->fma_at[ord[a]]) % 4]++;
            /* the current order's cost bounds the search */
            for (unsigned a = 0; a < k; a++)
               ds->seq[a] = fma_key(buf + e->fma_at[ord[a]]) % 4;
            unsigned c0 = 0;
            for (unsigned a = 0; a < k; a++)
               for (unsigned d = 1; d <= 4 && d <= a; d++)
                  c0 += fma_pair_cost(ds->seq[a - d], ds->seq[a], d);
            ds->best_cost = c0 + fma_tail_cost(ds);
            memcpy(ds->best, ds->seq, sizeof(unsigned) * k);
            const unsigned before = ds->best_cost;
            fma_dfs_run(ds, 0, 0);
            if (ds->best_cost < before) { /* the instructions in the found bank order (each bank's in their order) */
               unsigned nord[128], used[128] = { 0 };
               for (unsigned a = 0; a < k; a++)
                  for (unsigned b = 0; b < k; b++)
                     if (!used[b] && fma_key(buf + e->fma_at[ord[b]]) % 4 == ds->best[a]) {
                        used[b] = 1;
                        nord[a] = ord[b];
                        break;
                     }
               memcpy(ord, nord, sizeof(unsigned) * k);
            }
            free(ds);
         }
         /* then pairwise swaps while the whole sequence's cost (with the tail, cyclic for a whole body) drops */
         const bool whole = first == start && cnt_bank != ~0u;
         unsigned seq[136], ns = 0;
         for (bool better = true; better;) {
            better = false;
            for (unsigned a = 0; a < k; a++)
               for (unsigned b = a + 1; b < k; b++) {
                  unsigned cost[2];
                  for (unsigned t = 0; t < 2; t++) {
                     if (t) {
                        const unsigned x = ord[a];
                        ord[a] = ord[b];
                        ord[b] = x;
                     }
                     ns = 0;
                     for (unsigned q = 0; q < k; q++)
                        seq[ns++] = fma_key(buf + e->fma_at[ord[q]]) % 4;
                     if (cnt_bank != ~0u) {
                        seq[ns++] = cnt_bank; /* add */
                        seq[ns++] = cnt_bank; /* compare */
                        seq[ns++] = e->cs_mask % 4; /* the jump takes no slot (1 chain: 60.7 vs 54.2 GFLOPS) */
                     }
                     unsigned c = 0;
                     for (unsigned q = 0; q < ns; q++)
                        for (unsigned d = 1; d <= 4; d++) {
                           if (q + d >= ns && !whole)
                              break;
                           const unsigned r = (q + d) % ns;
                           if (seq[q] != ~0u && seq[q] == seq[r]) /* (the tail's own pairs: a constant) */
                              c += d <= 2 ? 4 : 1;
                        }
                     cost[t] = c;
                  }
                  if (cost[1] < cost[0])
                     better = true;
                  else {
                     const unsigned x = ord[a];
                     ord[a] = ord[b];
                     ord[b] = x;
                  }
               }
         }
      }
      uint16_t tmp[128 * 12];
      unsigned n = 0;
      for (unsigned a = 0; a < k; a++) {
         memcpy(tmp + n, buf + e->fma_at[ord[a]], e->fma_len[ord[a]] * 2);
         n += e->fma_len[ord[a]];
      }
      if (gap_at == ~0u) /* the add after the run already */
         gap_at = 0;
      if (gap_at) {
         memcpy(cntw, buf + gap_at, sizeof(cntw));
         memcpy(tmp + n, cntw, sizeof(cntw));
         n += 6;
      }
      memcpy(buf + first, tmp, n * 2);
      i = j;
   }
}

static void
enc_loop(struct apple_enc *e, pco_loop *lp, unsigned scratch, unsigned depth)
{
   const unsigned m = e->cs_mask;

   /* fragment and vertex programs: the mask on a half register (9.47, 9.50) */
   if (!e->cs) {
      enc_loop_fs(e, lp, scratch, depth);
      return;
   }
   if (!e->cs || !e->cs_frame || depth > apple_if_depth_max(true)) {
      apple_unsupported(e, "loop", depth);
      return;
   }
   const bool outer_loop = e->in_loop;
   EMIT(e, e->b1 ? 0x01c8 : 0x21c8, CSMW1(e, m), CSMW2(e, m), 0x86d0);
   const unsigned start = apple_enc_halfwords(e);
   e->in_loop = true;
   const unsigned outer_fma_n = e->fma_n; /* the FMAs before the loop: the program's straight-line pass */
   apple_enc_cf_list(e, &lp->body, scratch, depth + 1);
   e->in_loop = outer_loop;
   if (e->failed)
      return;
   /* 2026-12-21: registers in four banks (r mod 4): FMA runs issued without bank repeats (G4P_FMAORD=0: off) */
   if (!g4p_opt(FMAORD) || strcmp(g4p_opt(FMAORD), "0"))
      apple_fma_reorder(e, true, start, outer_fma_n);
   e->fma_n = outer_fma_n;
   apple_enc_jump_back(e, start);
   EMIT(e, e->b1 ? 0x01c8 : 0x21c8, CSMW1(e, m), CSMW2(e, m), 0x86d2);
}

void apple_enc_cf_list(struct apple_enc *e,
                       struct list_head *list,
                       unsigned scratch,
                       unsigned depth)
{
   list_for_each_entry (pco_cf_node, node, list, link) {
      if (e->failed)
         return;
      switch (node->type) {
      case PCO_CF_NODE_TYPE_BLOCK: {
         pco_block *block = pco_cf_node_as_block(node);
         e->kmask = 0; /* known constants hold within a block only */
         e->kvirt = 0;
         /*
          * G4P_SH512 (limit probe only: shareds past 255 hold nothing,
          * apple_enc_shared_move()): pco reaches them through an index register
          * loaded with a constant (bbyp0bm_imm32 idx0 = k; sh<o>[idx0]); the
          * source becomes sh<o + k>, the index load nothing
          */
         uint32_t idxk[2] = { 0, 0 };
         bool idxv[2] = { false, false };
         pco_foreach_igrp_in_block (igrp, block) {
            /*
             * 2026-11-28: on by default: the descriptor-array ladders
             * (pco_nir.c apple_lower_dyn_deref) leave constant indices in index
             * registers; shared and coefficient registers (compute shared
             * memory) both, sources and the destination
             */
            const pco_instr *p0 = igrp->instrs[PCO_OP_PHASE_0];
            const pco_ref w0 = igrp->dests.w[0];
            if (p0 && p0->op == PCO_OP_BBYP0BM_IMM32 &&
                !igrp->instrs[PCO_OP_PHASE_2] &&
                (pco_ref_is_reg(w0) || pco_ref_is_idx_reg(w0)) &&
                w0.reg_class == PCO_REG_CLASS_INDEX) {
               const unsigned n = pco_ref_is_idx_reg(w0)
                                     ? w0.idx_reg.num
                                     : pco_ref_get_reg_index(w0);
               uint32_t k;
               if (n < 2 && apple_ref_const(p0->src[1], &k)) {
                  idxk[n] = k;
                  idxv[n] = true;
                  continue;
               }
            }
            for (unsigned w = 0; w < ARRAY_SIZE(igrp->dests.w); w++) {
               pco_ref r = igrp->dests.w[w];
               if (pco_ref_is_idx_reg(r) &&
                   r.reg_class == PCO_REG_CLASS_COEFF && r.idx_reg.num < 2 &&
                   idxv[r.idx_reg.num] &&
                   r.idx_reg.offset + idxk[r.idx_reg.num] < 256) {
                  pco_ref d =
                     pco_ref_hwreg(r.idx_reg.offset + idxk[r.idx_reg.num],
                                   PCO_REG_CLASS_COEFF);
                  d.chans = r.chans;
                  igrp->dests.w[w] = d;
               }
            }
            for (unsigned i = 0; i < ARRAY_SIZE(igrp->srcs.s); i++) {
               pco_ref r = igrp->srcs.s[i];
               if (pco_ref_is_idx_reg(r) &&
                   (r.reg_class == PCO_REG_CLASS_SHARED ||
                    r.reg_class == PCO_REG_CLASS_COEFF) &&
                   r.idx_reg.num < 2 && idxv[r.idx_reg.num] &&
                   (g4p_opt(SH512) ||
                    r.idx_reg.offset + idxk[r.idx_reg.num] < 256)) {
                  pco_ref d =
                     pco_ref_hwreg(r.idx_reg.offset + idxk[r.idx_reg.num],
                                   r.reg_class);
                  d.chans = r.chans;
                  d.flr = r.flr, d.abs = r.abs, d.neg = r.neg,
                  d.oneminus = r.oneminus, d.clamp = r.clamp;
                  d.elem = r.elem;
                  igrp->srcs.s[i] = d;
               }
            }

            /*
             * 2026-11-28: an unconditional break in a loop body (cndsm.if(1): a
             * switch's last break, GLES3 shaders.switch.*_fall_through_*):
             * every active lane leaves the loop
             */
            const pco_instr *ci = igrp->instrs[PCO_OP_PHASE_CTRL];
            if (e->skip_cndsm && ci && ci->op == PCO_OP_CNDSM)
               continue;
            if (e->in_loop && ci && ci->op == PCO_OP_CNDSM &&
                pco_instr_get_mod(ci, PCO_OP_MOD_CND) == PCO_CND_ALWAYS) {
               enc_break_all(e);
               if (e->failed)
                  return;
               continue;
            }
            if (apple_brk_take(e, block, igrp, list, node))
               continue;
            apple_enc_igrp(e, igrp, scratch);
            if (e->failed)
               return;
         }
         break;
      }
      case PCO_CF_NODE_TYPE_IF: {
         pco_if *pif = pco_cf_node_as_if(node);
         if (e->in_loop && if_is_break(pif)) {
            enc_break(e, pif, scratch);
         } else if (e->in_loop && !e->skip_cndsm && if_is_body_break(pif)) {
            e->skip_cndsm = true;
            enc_if(e, pif, scratch, depth);
            e->skip_cndsm = false;
            if (e->failed)
               return;
            enc_break(e, pif, scratch);
         } else {
            enc_if(e, pif, scratch, depth);
         }
         break;
      }
      case PCO_CF_NODE_TYPE_LOOP:
         enc_loop(e, pco_cf_node_as_loop(node), scratch, depth);
         break;
      default:
         apple_unsupported(e, "cf node", node->type);
         return;
      }
   }
}
