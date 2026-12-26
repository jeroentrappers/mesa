/*
 * Copyright © 2026 Jeroen Trappers
 * SPDX-License-Identifier: MIT
 *
 * A8 encoder (pco_apple_priv.h): the encoder core: the program frame, the group
 * dispatch and the entry point.
 */

#include "pco_apple_priv.h"

__thread char pco_apple_refusal[96];

unsigned apple_enc_halfwords(struct apple_enc *e)
{
   return e->buf->size / 2;
}

void apple_emit(struct apple_enc *e, const uint16_t *w, unsigned n)
{
   for (unsigned i = 0; i < n; i++)
      util_dynarray_append_typed(e->buf, uint16_t, w[i]);
}

void apple_unsupported(struct apple_enc *e, const char *what, unsigned arg)
{
   if (!e->failed && !pco_apple_refusal[0])
      snprintf(pco_apple_refusal,
               sizeof(pco_apple_refusal),
               "%s (%u)",
               what,
               arg);
   /* Mesa's internal shaders (clears, copies, ...) are not all encodable yet:
    * only the application's are errors. G4P_CSBANK1's bank-1 attempt: quiet (encoded again in bank 3) */
   if (e->b1 && e->cs) {
      /* nothing logged */
   } else if (!e->failed && !e->shader->is_internal) {
      mesa_loge(
         "pco/apple: %s (%u) not encodable yet: %s shader '%s' left in Rogue encoding (does not run on the A8)",
         what,
         arg,
         _mesa_shader_stage_to_abbrev(e->shader->stage),
         e->shader->name ? e->shader->name : "");
      if (e->cur_igrp && g4p_opt(WSIDBG)) {
         fflush(stdout);
         pco_print_igrp(e->shader, e->cur_igrp);
         fflush(stdout);
      }
   } else if (!e->failed && g4p_opt(WSIDBG)) /* 2026-12-18: shown with G4P_WSIDBG (a refused load program ran its stand-in) */
   {
      mesa_loge("pco/apple: internal shader '%s': %s (%u) not encodable yet",
                e->shader->name ? e->shader->name : "", what, arg);
      if (e->cur_igrp) {
         fflush(stdout);
         pco_print_igrp(e->shader, e->cur_igrp);
         fflush(stdout);
      }
   }
   else if (!e->failed)
      mesa_logd("pco/apple: internal shader: %s (%u) not encodable yet",
                what,
                arg);
   /*
    * G4P_FORMGATE=1: no recompile with fewer temporaries after a form refusal
    * other than tst / ld. Off: a retry also fixes smp refusals
    * (opaque_type_indexing uniform.compute.sampler2dshadow: smp, then encoded
    * at 8 fewer).
    */
   if (!e->failed && strcmp(what, "tst") && strcmp(what, "ld") &&
       g4p_opt(FORMGATE))
      e->shader->data.common.apple_form_refusal = true;
   e->failed = true;
}

/* the group's instructions read hardware register @r */
static bool apple_igrp_reads(struct apple_enc *e, pco_igrp *igrp, unsigned r)
{
   for (unsigned p = 0; p < ARRAY_SIZE(igrp->instrs); p++) {
      const pco_instr *in = igrp->instrs[p];
      if (!in)
         continue;
      for (unsigned i = 0; i < in->num_srcs; i++) {
         /* a vector source covers registers base .. base + chans - 1 (stores read 4 at once: the 12-21 kvirt bug,
          * 14 Vulkan ssbo.layout cases) */
         const pco_ref src = apple_group_src(igrp, in->src[i]);
         const unsigned b = apple_hw_reg(e, src);
         if (b != ~0U && r >= b && r < b + MAX2(pco_ref_get_chans(src), 1))
            return true;
      }
      for (unsigned i = 0; i < in->num_dests; i++) {	/* and a read-modify-write destination's other channels */
         const unsigned b = apple_hw_reg(e, in->dest[i]);
         if (b != ~0U && r >= b && r < b + MAX2(pco_ref_get_chans(in->dest[i]), 1) && r != b &&
             pco_ref_get_chans(in->dest[i]) > 1)
            return true;
      }
   }
   /*
    * 2026-12-24: and the group's source slots: a vertex output write names its value only there. A constant a literal
    * FMA and such a write read was never moved into its register (GLES3.1 separate_shader.random.80: a varying of
    * stale values). Not the slots that are an instruction's destination (smp, ld).
    */
   for (unsigned s = 0; s < ARRAY_SIZE(igrp->srcs.s); s++) {
      const unsigned b = apple_hw_reg(e, igrp->srcs.s[s]);
      if (b == ~0U || r < b || r >= b + MAX2(pco_ref_get_chans(igrp->srcs.s[s]), 1))
         continue;
      bool dest = false;
      for (unsigned p = 0; p < ARRAY_SIZE(igrp->instrs); p++) {
         const pco_instr *in = igrp->instrs[p];
         for (unsigned i = 0; in && i < in->num_dests; i++)
            dest |= apple_hw_reg(e, apple_group_src(igrp, in->dest[i])) == b;
      }
      if (!dest)
         return true;
   }
   return false;
}

#define APPLE_IGRP_MAX_DESTS 16

/*
 * Every register reference @igrp writes. 2026-12-23: not only dests.w: the backend instructions (smp, ld, atomic,
 * fitr) have their destination in a source slot (s[4] / s[3], pco_map.py). A register that held a constant before a
 * sample wrote it was still taken as that constant (GLES3.1 opaque_type_indexing tessellation_control.isamplercubearray:
 * alpha 0).
 */
static unsigned apple_igrp_dests(pco_igrp *igrp, pco_ref out[static APPLE_IGRP_MAX_DESTS])
{
   unsigned n = 0;
   for (unsigned i = 0; i < ARRAY_SIZE(igrp->dests.w); i++)
      out[n++] = igrp->dests.w[i];
   for (unsigned p = 0; p < ARRAY_SIZE(igrp->instrs); p++) {
      const pco_instr *in = igrp->instrs[p];
      for (unsigned i = 0; in && i < in->num_dests; i++) {
         assert(n < APPLE_IGRP_MAX_DESTS);
         out[n++] = apple_group_src(igrp, in->dest[i]);
      }
   }
   return n;
}

static bool apple_igrp_writes(struct apple_enc *e, pco_igrp *igrp, unsigned r)
{
   pco_ref d[APPLE_IGRP_MAX_DESTS];
   const unsigned n = apple_igrp_dests(igrp, d);
   for (unsigned i = 0; i < n; i++) {
      const unsigned b = apple_hw_reg(e, d[i]);
      if (b != ~0U && r >= b && r < b + MAX2(pco_ref_get_chans(d[i]), 1))
         return true;
   }
   return false;
}

static bool apple_uncond(const pco_instr *in);

/* every instruction of @igrp unconditional, and its destination covering @r written whole (no channel mask) */
static bool apple_igrp_full_write(struct apple_enc *e, pco_igrp *igrp, unsigned r)
{
   if (igrp->hdr.cc != PCO_CC_E1_ZX)
      return false;
   for (unsigned p = 0; p < ARRAY_SIZE(igrp->instrs); p++)
      if (igrp->instrs[p] && !apple_uncond(igrp->instrs[p]))
         return false;
   pco_ref dests[APPLE_IGRP_MAX_DESTS];
   const unsigned n = apple_igrp_dests(igrp, dests);
   for (unsigned i = 0; i < n; i++) {
      const pco_ref d = dests[i];
      const unsigned b = apple_hw_reg(e, d);
      if (b != ~0U && r >= b && r < b + MAX2(pco_ref_get_chans(d), 1) && d.elem && d.elem != 0xf)
         return false;
   }
   return true;
}

/* a lone FMAD group (vertex / compute): its constant sources become literals (enc FMAD path) */
static bool apple_igrp_fmad(struct apple_enc *e, pco_igrp *igrp)
{
   unsigned n = 0;
   const pco_instr *f = NULL;
   for (unsigned p = 0; p < ARRAY_SIZE(igrp->instrs); p++)
      if (igrp->instrs[p]) {
         n++;
         f = igrp->instrs[p];
      }
   return !e->fs && n == 1 && f->op == PCO_OP_FMAD;
}

/*
 * 2026-12-21: a constant move whose register is read only by FMADs (as literals) until it is written again, all in
 * this block: left out (iOS writes `v * 0.9999 + 1e-4` as one instruction; we wrote two moves before each FMA)
 */
static bool apple_movk_only_literals(struct apple_enc *e, pco_igrp *igrp, unsigned r)
{
   bool any = false;
   for (pco_igrp *g = list_entry(igrp->link.next, pco_igrp, link); &g->link != &igrp->parent_block->instrs;
        g = list_entry(g->link.next, pco_igrp, link)) {
      const bool rd = apple_igrp_reads(e, g, r);
      if (rd) {
         if (!apple_igrp_fmad(e, g))
            return false;
         any = true;
      }
      if (apple_igrp_writes(e, g, r))
         /* a conditional or partial write leaves the constant in the lanes / channels it skips */
         return apple_igrp_full_write(e, g, r) && (any || !rd);
   }
   return false; /* may be live past the block */
}

/* the left-out constant moves this group reads, written now (@all: also for an FMAD, whose literal form failed) */
void apple_kvirt_flush(struct apple_enc *e, pco_igrp *igrp, bool all)
{
   if (!e->kvirt || (!all && apple_igrp_fmad(e, igrp)))
      return;
   for (unsigned r = 0; r < 64; r++)
      if ((e->kvirt >> r) & 1 && apple_igrp_reads(e, igrp, r)) {
         e->kvirt &= ~(1ull << r);
         apple_enc_mov_imm(e, apple_reg_word(e, r), e->kval[r]);
      }
}

static bool apple_uncond(const pco_instr *in)
{
   return !pco_instr_has_mod(in, PCO_OP_MOD_EXEC_CND) || pco_instr_get_exec_cnd(in) == PCO_EXEC_CND_E1_ZX;
}

/* the group's only instruction (phase 0), unconditional, not repeated, not the end; NULL otherwise */
static const pco_instr *apple_lone_instr(pco_igrp *g, enum pco_op op)
{
   if (!g || g->hdr.rpt > 1 || g->hdr.end)
      return NULL;
   for (unsigned p = 1; p < ARRAY_SIZE(g->instrs); p++)
      if (g->instrs[p])
         return NULL;
   const pco_instr *in = g->instrs[PCO_OP_PHASE_0];
   return in && in->op == op && apple_uncond(in) ? in : NULL;
}

static bool apple_plain_reg(pco_ref r)
{
   return pco_ref_is_reg(r) && !apple_ref_has_mods(r) && (!r.elem || r.elem == 0xf);
}

/*
 * 2026-12-21 (G4P_CSBANK1): pco_ra's spill of an FMA's value, `mbyp T = H; fmad D = T * k1 + k2; mbyp H = D` with T
 * and D reload registers (pco temps r0..r2, live only around the one instruction) and H a home register r32..r63,
 * as the one literal FMA H = H * k1 + k2: bank 1 addresses B and the destination up to r63 directly (iOS fma:16:
 * r56 = r56 * k + k). The 8-chain FMA loop had a home read and a home write around 20 of its 32 FMAs.
 */
static bool apple_spill_fma_triple(struct apple_enc *e, pco_igrp *g1)
{
   if (!e->b1 || !e->cs || g4p_opt(NOFMALIT) || g4p_opt(NOSPILLFUSE))
      return false;
   const pco_instr *m1 = apple_lone_instr(g1, PCO_OP_MBYP);
   if (!m1)
      return false;
   pco_igrp *g2 = list_entry(g1->link.next, pco_igrp, link);
   if (&g2->link == &g1->parent_block->instrs)
      return false;
   pco_igrp *g3 = list_entry(g2->link.next, pco_igrp, link);
   if (&g3->link == &g1->parent_block->instrs)
      return false;
   const pco_instr *f = apple_lone_instr(g2, PCO_OP_FMAD), *m3 = apple_lone_instr(g3, PCO_OP_MBYP);
   if (!f || !m3 || !apple_igrp_fmad(e, g2))
      return false;
   const pco_ref hs = apple_group_src(g1, m1->src[0]), t = g1->dests.w[0];
   const unsigned h3 = apple_b3_home(e, hs); /* G4P_CSB3HOMES: the home in bank 3 */
   const unsigned h = h3 != ~0U ? h3 : apple_hw_reg(e, hs);
   if (!apple_plain_reg(hs) || (h3 == ~0U && (h < 32 || h >= 64)) || !apple_plain_reg(t) ||
       pco_ref_get_reg_class(t) != PCO_REG_CLASS_TEMP || pco_ref_get_reg_index(t) >= APPLE_RELOAD_REGS)
      return false;
   /* the FMA: T and two constants (C one of them, as the literal form needs) */
   uint32_t kk;
   unsigned nt = 0;
   int ti = -1;
   for (unsigned i = 0; i < 3; i++) {
      const pco_ref s = apple_group_src(g2, f->src[i]);
      if (apple_ref_const(s, &kk) && !s.neg)
         continue;
      if (!apple_plain_reg(s) || s.neg || apple_hw_reg(e, s) != apple_hw_reg(e, t))
         return false;
      nt++;
      ti = i;
   }
   if (nt != 1 || ti == 2)
      return false;
   if (pco_instr_has_mod(f, PCO_OP_MOD_SAT) && pco_instr_get_mod(f, PCO_OP_MOD_SAT))
      return false;
   const pco_ref d = g2->dests.w[0];
   if (!apple_plain_reg(d) || pco_ref_get_reg_class(d) != PCO_REG_CLASS_TEMP ||
       pco_ref_get_reg_index(d) >= APPLE_RELOAD_REGS)
      return false;
   const pco_ref ds = apple_group_src(g3, m3->src[0]), hd = g3->dests.w[0];
   if (!apple_plain_reg(ds) || apple_hw_reg(e, ds) != apple_hw_reg(e, d) || !apple_plain_reg(hd) ||
       (h3 != ~0U ? apple_b3_home(e, hd) : apple_hw_reg(e, hd)) != h)
      return false;
   e->fuse_home = h;
   e->fuse_b3 = h3 != ~0U;
   e->fuse_state = 1;
   if (!e->fuse_b3)
      e->max_temp = MAX2(e->max_temp, h + 1);
   return true;
}

/* encode a group, then update the known-constant registers from its
 * destinations */
void apple_enc_igrp(struct apple_enc *e, pco_igrp *igrp, unsigned scratch)
{
   uint32_t k;

   if (e->fuse_state == 2) { /* the fused triple's home store: done by the FMA */
      e->fuse_state = 0;
      if (e->fuse_home < 64 && !e->fuse_b3) {
         e->kmask &= ~(1ull << e->fuse_home);
         e->kvirt &= ~(1ull << e->fuse_home);
      }
      e->fuse_home = 0;
      e->fuse_b3 = false;
      return;
   }
   if (!e->fuse_state && apple_spill_fma_triple(e, igrp))
      return; /* the home read: the FMA reads the home itself */

   {
      const pco_instr *q0 = igrp->instrs[PCO_OP_PHASE_0];
      const unsigned qr = apple_hw_reg(e, igrp->dests.w[0]);
      if (!e->fs && !g4p_opt(NOFMALIT) && !g4p_opt(NOKVIRT) && q0 && q0->op == PCO_OP_BBYP0BM_IMM32 &&
          !igrp->instrs[PCO_OP_PHASE_2] && !igrp->instrs[PCO_OP_PHASE_1] && qr < 32 &&
          apple_ref_const(q0->src[1], &k) && apple_movk_only_literals(e, igrp, qr)) {
         e->kmask |= 1ull << qr;
         e->kval[qr] = k;
         e->kvirt |= 1ull << qr;
         return;
      }
   }
   apple_kvirt_flush(e, igrp, false);
   e->borrow_n = 0;
   apple_enc_igrp_ops(e, igrp, scratch);
   if (e->fuse_state == 3) {
      e->fuse_state = 2; /* the fused FMA written: its home store next */
   } else if (e->fuse_state == 1) {
      /* the FMA took another form: the home read was left out, so refused (bank 3 instead) */
      e->fuse_state = 0;
      apple_unsupported(e, "spill fusion", 0);
   }
   /* the registers borrowed as scratch (apple_borrow_scratch) back */
   for (unsigned b = 0; b < e->borrow_n; b++)
      apple_enc_home_read(e,
                          apple_reg_word(e, e->borrow_reg[b]),
                          e->borrow_home[b]);
   e->borrow_n = 0;
   pco_ref dests[APPLE_IGRP_MAX_DESTS];
   const unsigned ndests = apple_igrp_dests(igrp, dests);
   for (unsigned i = 0; i < ndests; i++) {
      /* every register a vector destination covers (not only its first) */
      const unsigned r0 = apple_hw_reg(e, dests[i]);
      const unsigned n = MAX2(pco_ref_get_chans(dests[i]), 1);
      for (unsigned r = r0; r0 != ~0U && r < r0 + n && r < 64; r++) {
         e->kmask &= ~(1ull << r);
         e->kvirt &= ~(1ull << r);
      }
   }
   const pco_instr *p0 = igrp->instrs[PCO_OP_PHASE_0];
   const unsigned r = apple_hw_reg(e, igrp->dests.w[0]);
   if (p0 && p0->op == PCO_OP_BBYP0BM_IMM32 && !igrp->instrs[PCO_OP_PHASE_2] &&
       r < 64 && apple_ref_const(p0->src[1], &k)) {
      e->kmask |= 1ull << r;
      e->kval[r] = k;
   }
}

bool apple_is_io(pco_ref ref, enum pco_io io)
{
   return pco_ref_is_io(ref) && pco_ref_get_io(ref) == io;
}

/*
 * The group's single main-phase move (s0 -> w0) with the forms around it:
 * memory homes, shared and special registers, immediates, the pixel emit.
 * Returns true when the group is finished, false for its next phase.
 */
static bool enc_move_group(struct apple_enc *e,
                           pco_igrp *igrp,
                           pco_instr *instr,
                           unsigned p)
{
   /* the group's single main-phase move: s0 -> w0 */
   /*
    * G4P_CSB3HOMES: a reload from / spill to a bank-3 home of a bank-1 program, one move across the banks: the
    * source banks in W0 (bits 12 / 13: 0x3199 reads bank 3), the destination's in its word (0x0300 | 2h)
    */
   if (e->b3homes) {
      const pco_ref bsr = apple_group_src(igrp, instr->src[0]), bdr = igrp->dests.w[0];
      const unsigned hs = apple_b3_home(e, bsr), hd = apple_b3_home(e, bdr);
      if (hs != ~0U || hd != ~0U) {
         if ((hs != ~0U && hd != ~0U) || igrp->hdr.rpt > 1 || igrp->hdr.end || p != PCO_OP_PHASE_0) {
            apple_unsupported(e, "bank-3 home move form", instr->op);
            return true;
         }
         if (hs != ~0U) {
            const uint16_t dst = apple_dst_word(e, bdr);
            if (!dst) {
               apple_unsupported(e, "bank-3 home reload destination", instr->op);
               return true;
            }
            EMIT(e, 0x3199, dst, (uint16_t)(hs << 2 | (0x01 | hs << 2) << 8), ALU_OR);
         } else {
            const unsigned s = apple_hw_reg(e, bsr);
            if (s == ~0U || s > 63 || apple_ref_has_mods(bsr)) {
               apple_unsupported(e, "bank-3 home spill source", instr->op);
               return true;
            }
            apple_enc_alu2(e, (uint16_t)(0x0300 | 2 * hd), s, s, ALU_OR);
         }
         return false;
      }
   }
   /* 2026-12-01: a spill to / reload from a home in memory */
   if (e->cs && e->mem_slots) {
      const pco_ref msr = apple_group_src(igrp, instr->src[0]),
                    mdr = igrp->dests.w[0];
      const unsigned ms = apple_mem_home(e, msr), md = apple_mem_home(e, mdr);
      if (ms != ~0U || md != ~0U) {
         if (!apple_enc_mem_home(e, igrp, ms, md, msr, mdr))
            return true;
         return false;
      }
   }
   /*
    * on by default; before the 2026-11-27 capture the address was ignored
    * (every lane hit one word: the corpus kernel's `0d16 8106 000e` after
    * its store, or an addressing bit, is still missing)
    */
   if (e->cs && (p == PCO_OP_PHASE_0 || p == PCO_OP_PHASE_1) &&
       igrp->hdr.rpt <= 1 && !igrp->hdr.end) {
      const pco_ref sr = apple_group_src(igrp, instr->src[0]),
                    dr = igrp->dests.w[0];
      const unsigned sh0 = e->shader->data.cs.shmem.start,
                     shn = e->shader->data.cs.shmem.count;
      /*
       * 9.69: shared memory. pco keeps it in coefficient registers
       * (cf<start>.. , indexed as cf<n>[idx0]); the A8 has threadgroup
       * memory (iOS corpus tgmem): store `1514 (0x0500 | 2 d) (0x8001 | 2
       * a)`, load `1515 (0x0500 | 2 d) (2 a) 024d`, a = the byte offset.
       * An index register's value is remembered. The address operand is a
       * 16-bit register, bit 0 the high half (iOS capture 2026-11-27,
       * xtra-cs-tgaddr: the store offset in r5.hi as 0x800b, the load
       * offset in r5 as 0x000a): ours is the low half of a 32-bit offset,
       * 0x8000 | 2 a (0x8001 named the high half, 0 for every lane: "one
       * word")
       */
      const bool to_idx = (pco_ref_is_reg(dr) || pco_ref_is_idx_reg(dr)) &&
                          dr.reg_class == PCO_REG_CLASS_INDEX;
      const unsigned idx_n = pco_ref_is_idx_reg(dr) ? dr.idx_reg.num
                             : to_idx               ? pco_ref_get_reg_index(dr)
                                                    : 0;
      if (to_idx && idx_n < 2) {
         const unsigned r = apple_int_src(e, sr);
         if (r == ~0U || r > APPLE_MAX_REG) {
            apple_unsupported(e, "index register source", instr->op);
            return true;
         }
         /* a private copy: the source register may be reused before the
          * access */
         const unsigned c = apple_new_scratch(e);
         apple_enc_alu2(e, REG(c), r, r, ALU_OR);
         e->idx_val[idx_n] = c + 1;
         return false;
      }
      const bool st = pco_ref_get_reg_class(dr) == PCO_REG_CLASS_COEFF &&
                      (pco_ref_is_idx_reg(dr) || pco_ref_is_reg(dr));
      const bool ld =
         pco_ref_get_reg_class(sr) == PCO_REG_CLASS_COEFF &&
         (pco_ref_is_idx_reg(sr) ||
          (pco_ref_is_reg(sr) && pco_ref_get_reg_index(sr) >= sh0 &&
           pco_ref_get_reg_index(sr) < sh0 + shn));
      if ((st || ld) && shn && e->b1) {
         /* G4P_CSBANK1: the threadgroup memory words are bank 3 (0x0500 | 2 d); no bank-1 form known */
         apple_unsupported(e, "bank-1 threadgroup memory", instr->op);
         return true;
      }
      if ((st || ld) && shn) {
         const pco_ref m = st ? dr : sr;
         const bool ix = pco_ref_is_idx_reg(m);
         const unsigned off = ix ? m.idx_reg.offset : pco_ref_get_reg_index(m);
         const unsigned ir = ix ? e->idx_val[m.idx_reg.num & 1] : 0;
         if (off < sh0 || (ix && !ir)) {
            apple_unsupported(e, "shared memory access", instr->op);
            return true;
         }
         apple_shm_keep_idx(e, m);
         const unsigned a = apple_new_scratch(e);
         apple_enc_mov_imm(e, REG(a), off - sh0);
         if (ix)
            apple_enc_alu2(e, REG(a), a, ir - 1, ALU_IADD);
         for (unsigned k = 0; k < apple_shm_doublings(); k++)
            apple_enc_alu2(e, REG(a), a, a, ALU_IADD);
         unsigned aw = a;
         /* experiment: the corpus words with the address in r4 */
         if (g4p_opt(SHMR4)) {
            apple_enc_alu2(e, REG(4), a, a, ALU_OR);
            aw = 4;
         }
         if (st) {
            const unsigned dv = apple_int_src(e, sr);
            if (dv == ~0U || dv > APPLE_MAX_REG) {
               apple_unsupported(e, "shared store data", instr->op);
               return true;
            }
            EMIT(e,
                 0x1514,
                 (uint16_t)(0x0500 | 2 * dv),
                 (uint16_t)(0x8000 | 2 * aw | (g4p_opt(SHMHI) ? 1 : 0)),
                 A8_WAIT(0));
         } else {
            const unsigned d = apple_hw_reg(e, dr);
            if (d == ~0U || d > APPLE_MAX_REG) {
               apple_unsupported(e, "shared load destination", instr->op);
               return true;
            }
            e->max_temp = MAX2(e->max_temp, d + 1);
            EMIT(e,
                 0x1515,
                 (uint16_t)(0x0500 | 2 * d),
                 (uint16_t)(g4p_opt(SHMFMTL) ? (0x0001 | aw << 2) : (2 * aw)),
                 A8_WAIT(1));
         }
         if (e->failed)
            return true;
         return false;
      }
   }
   const uint16_t dst = apple_dst_word(e, igrp->dests.w[0]);
   {
      /* a negated / absolute move: the f32 move with its modifier bits
       * (9.53) straight into the destination */
      const pco_ref ms = apple_group_src(igrp, instr->src[0]);
      if (p == PCO_OP_PHASE_0 && dst && igrp->hdr.rpt <= 1 &&
          pco_ref_is_reg(ms) && (ms.neg || ms.abs) && !ms.flr && !ms.oneminus &&
          !ms.clamp && (!ms.elem || ms.elem == 0xf)) {
         pco_ref base = ms;
         base.neg = base.abs = false;
         const unsigned r = apple_src_to_reg(e, base, e->nscratch);
         if (r <= APPLE_MAX_REG) {
            EMIT(e,
                 e->b1 ? 0x0199 : 0x1199,
                 dst,
                 (uint16_t)(0x01 | (0x01 | r << 2) << 8),
                 0x01a0,
                 (uint16_t)(0x0944 | (ms.neg ? 0x8000 : 0)),
                 (uint16_t)(0x0070 | (ms.abs ? 0x8000 : 0)));
            if (igrp->hdr.end && e->shader->stage == MESA_SHADER_FRAGMENT)
               EMIT(e, e->emit_word, 0x0900, 0x8200, A8_END);
            else if (igrp->hdr.end)
               apple_unsupported(e, "end on a move", instr->op);
            return false;
         }
      }
   }
   if (igrp->hdr.rpt > 1 && p == PCO_OP_PHASE_0 && !igrp->hdr.end) {
      /* a repeated move (shared uniform-buffer words, 9.60): one move per
       * word */
      const pco_ref s0 = apple_group_src(igrp, instr->src[0]),
                    d0 = igrp->dests.w[0];
      bool ok = pco_ref_is_reg(s0) && pco_ref_is_reg(d0) &&
                !apple_ref_has_mods(s0);
      /*
       * 2026-12-26: onto registers overlapping the source from above, the last word first (the first word's move
       * overwrote a later source: a vector copy r0..r3 -> r2..r5 gave x y x y, KHR-GLES31
       * shader_image_load_store.basic-allTargets-loadStore*)
       */
      const bool down = ok && pco_ref_get_reg_class(s0) == pco_ref_get_reg_class(d0) &&
                        pco_ref_get_reg_index(d0) > pco_ref_get_reg_index(s0) &&
                        pco_ref_get_reg_index(d0) < pco_ref_get_reg_index(s0) + igrp->hdr.rpt;
      for (unsigned k = 0; ok && k < igrp->hdr.rpt; k++) {
         const unsigned r = down ? igrp->hdr.rpt - 1 - k : k;
         const uint16_t dw =
            apple_dst_word(e, pco_ref_offset(pco_ref_chans(d0, 1), r));
         ok = dw &&
              apple_enc_move(e, dw, pco_ref_offset(pco_ref_chans(s0, 1), r));
      }
      if (!ok) {
         apple_unsupported(e, "mbyp repeat", instr->op);
         return true;
      }
      return false;
   }
   {
      /* a move onto itself (seen in phase 1, 9.63): nothing */
      const pco_ref sr = apple_group_src(igrp, instr->src[0]),
                    dr = igrp->dests.w[0];
      if (pco_ref_is_reg(sr) && pco_ref_is_reg(dr) && !apple_ref_has_mods(sr) &&
          apple_hw_reg(e, sr) != ~0U &&
          apple_hw_reg(e, sr) == apple_hw_reg(e, dr) &&
          pco_ref_get_reg_class(sr) == pco_ref_get_reg_class(dr) &&
          !igrp->hdr.end)
         return false;
   }
   /* phase 1 moves encode as phase 0 ones (the groups' phases do not
    * change a lone move, 9.63) */
   if ((p != PCO_OP_PHASE_0 && p != PCO_OP_PHASE_1) || !dst ||
       !apple_enc_move(e, dst, apple_group_src(igrp, instr->src[0]))) {
      const pco_ref sr = apple_group_src(igrp, instr->src[0]),
                    dr = igrp->dests.w[0];
      mesa_loge("pco/apple: mbyp types: dest %d (val %u) source %d (val %u)",
                (int)dr.type,
                (unsigned)dr.val,
                (int)sr.type,
                (unsigned)sr.val);
      if (pco_ref_is_idx_reg(dr) || pco_ref_is_idx_reg(sr)) {
         const pco_ref x = pco_ref_is_idx_reg(dr) ? dr : sr;
         const unsigned k = e->idx_val[x.idx_reg.num & 1];
         mesa_loge(
            "pco/apple: mbyp indexed %s: class %d offset %u idx%u (value register %d)",
            pco_ref_is_idx_reg(dr) ? "dest" : "source",
            (int)x.reg_class,
            (unsigned)x.idx_reg.offset,
            (unsigned)x.idx_reg.num,
            k ? (int)k - 1 : -1);
      }
      mesa_loge(
         "pco/apple: mbyp in phase %u (stage %d internal %d): dest class %d index %u, source class %d index %u",
         p,
         e->shader->stage,
         e->shader->is_internal,
         pco_ref_is_reg(dr) ? (int)pco_ref_get_reg_class(dr) : -1,
         pco_ref_is_reg(dr) ? pco_ref_get_reg_index(dr) : 0,
         pco_ref_is_reg(sr) ? (int)pco_ref_get_reg_class(sr) : -1,
         pco_ref_is_reg(sr) ? pco_ref_get_reg_index(sr) : 0);
      if (e->cs)
         mesa_loge(
            "pco/apple: cs layout: wgid %u+%u numwgs %u+%u shmem %u+%u coeffs %u",
            e->shader->data.common.sys_vals[SYSTEM_VALUE_WORKGROUP_ID].start,
            e->shader->data.common.sys_vals[SYSTEM_VALUE_WORKGROUP_ID].count,
            e->shader->data.common.sys_vals[SYSTEM_VALUE_NUM_WORKGROUPS].start,
            e->shader->data.common.sys_vals[SYSTEM_VALUE_NUM_WORKGROUPS].count,
            e->shader->data.cs.shmem.start,
            e->shader->data.cs.shmem.count,
            e->shader->data.common.coeffs);
      apple_unsupported(e, "mbyp form", instr->op);
      return true;
   }
   if (igrp->hdr.end && e->shader->stage == MESA_SHADER_FRAGMENT) {
      if (g4p_opt(TAP) && !e->shader->is_internal) {
         /* debug (9.64): the outputs replaced by hardware register
          * G4P_TAP as f16 (all four channels) */
         unsigned t = atoi(g4p_opt(TAP));
         if (t > APPLE_MAX_REG && t < 128 && e->nscratch <= APPLE_MAX_REG) {
            apple_enc_home_read(e, apple_reg_word(e, e->nscratch), t);
            t = e->nscratch;
         }
         /* t * 0.25 + 0.5: signs visible */
         if (e->nscratch + 1 <= APPLE_MAX_REG) {
            const unsigned u = e->nscratch + 1;
            apple_enc_alu_lit(e,
                              apple_reg_word(e, u),
                              0x3e800000,
                              t,
                              ALU_FMUL,
                              false);
            apple_enc_alu_lit(e,
                              apple_reg_word(e, u),
                              0x3f000000,
                              u,
                              ALU_FADD,
                              false);
            t = u;
         }
         for (unsigned h = 0; h < 4; h++)
            EMIT(e,
                 0x0189,
                 (uint16_t)(0x0100 + h),
                 (uint16_t)(0x01 | (0x01 | t << 2) << 8),
                 0x01a0,
                 0x0b44,
                 0x0070);
      }
      /* emit the pixel, end of program (9.08) */
      EMIT(e, e->emit_word, 0x0900, 0x8200, A8_END);
   } else if (igrp->hdr.end)
      apple_unsupported(e, "end on a move", instr->op);
   return false;
}

/*
 * Float min / max, add, multiply and multiply-add of a group. Returns true when
 * the group is finished, false for its next phase.
 */
static bool enc_float_alu(struct apple_enc *e,
                          pco_igrp *igrp,
                          pco_instr *instr,
                          unsigned p,
                          unsigned scratch)
{
   const uint16_t dst = apple_dst_word(e, igrp->dests.w[0]);
   /* fresh scratch registers per instruction (simple; the window is sized
    * to cover them) */
   unsigned sc = e->ring_blocks
                    ? e->ring_base + 3 * (e->ring_pos++ % e->ring_blocks)
                    : e->nscratch;
   const bool ring = e->ring_blocks != 0;
   unsigned r[3] = { ~0U, ~0U, ~0U };
   const unsigned n = instr->op == PCO_OP_FMAD ? 3 : 2;
   if (p != PCO_OP_PHASE_0 || !dst || igrp->hdr.end) {
      apple_unsupported(e, "alu form", instr->op);
      return true;
   }
   /*
    * saturate (9.64): bit 1 of the operation (brkosebay's binop_code | 2:
    * fadd 44 -> 46, fmul 48 -> 4a, fma 4c -> 4e); it was dropped, and pco
    * folds max(x, 0) / clamp into fadd.sat x, 0 (glmark2 terrain's noise)
    */
   const uint16_t sat = instr->op != PCO_OP_MIN && instr->op != PCO_OP_MAX &&
                              pco_instr_has_mod(instr, PCO_OP_MOD_SAT) &&
                              pco_instr_get_mod(instr, PCO_OP_MOD_SAT)
                           ? 2
                           : 0;
   if ((instr->op == PCO_OP_FADD || instr->op == PCO_OP_FMUL)) {
      /* a constant source as the literal (no move into a scratch
       * register) */
      const pco_ref s0 = apple_group_src(igrp, instr->src[0]),
                    s1 = apple_group_src(igrp, instr->src[1]);
      uint32_t kv;
      int li = apple_ref_const(s0, &kv) ? 0 : apple_ref_const(s1, &kv) ? 1 : -1;
      if (li >= 0) {
         pco_ref b = li ? s0 : s1;
         const bool negb = b.neg;
         b.neg = false;
         uint32_t bk;
         if (!apple_ref_const(b, &bk) && !b.abs && !b.flr && !b.oneminus &&
             !b.clamp && (!b.elem || b.elem == 0xf)) {
            const unsigned rb = apple_src_to_reg(e, b, sc);
            if (rb <= APPLE_MAX_REG) {
               e->max_temp = MAX2(e->max_temp, rb == sc ? sc + 1 : sc);
               if (g4p_opt(WSIDBG))
                  mesa_logi("pco/apple: literal %s %08x fs %d",
                            instr->op == PCO_OP_FADD ? "fadd" : "fmul",
                            kv,
                            e->fs);
               apple_enc_alu_lit(
                  e,
                  dst,
                  kv,
                  rb,
                  (instr->op == PCO_OP_FADD ? ALU_FADD : ALU_FMUL) | sat,
                  negb);
               return false;
            }
         }
      }
   }
   if (instr->op == PCO_OP_FMAD && (!e->fs || g4p_fsfmalit()) && !g4p_opt(NOFMALIT)) {
      /*
       * 2026-12-21: constant sources as literals, Apple's compute FMA form
       * (iOS capture var/gpu-cap/fma-1221, Metal `v = v * 0.9999 + 1e-4`):
       * (hdr << 8 | 9a) dst, source A (literal: the split-immediate layout of
       * apple_enc_alu_lit, B's (01 | b << 2) in the high byte), source C
       * (literal: the same layout, high byte 01; register: c << 2 | 0100),
       * (4c | sat | 01 << 8 | negate) 0070. Header: 01 | A's bank bit or
       * immediate bit 9 << 5 | B's bank 1 << 4 | C's bank bit or immediate
       * bit 9 << 3. Was: a move of each constant into a scratch register
       * before every FMA (two moves per FMA in an FMA loop, a serial
       * dependency on the scratch).
       */
      const pco_ref ls[3] = { apple_group_src(igrp, instr->src[0]),
                              apple_group_src(igrp, instr->src[1]),
                              apple_group_src(igrp, instr->src[2]) };
      uint32_t ka = 0, kc = 0;
      bool la = false, lc = false;
      int ai = -1, bi = -1;
      pco_ref cst[3];
      bool isk[3];
      uint32_t kv[3];
      for (unsigned i = 0; i < 3; i++) {
         cst[i] = ls[i];
         const bool n = cst[i].neg;
         cst[i].neg = false;
         isk[i] = apple_ref_known(e, cst[i], &kv[i]);
         if (isk[i] && n)
            kv[i] ^= 0x80000000u;
      }
      if (g4p_opt(WSIDBG))
         for (unsigned i = 0; i < 3; i++)
            mesa_logi("pco/apple: fmad src %u type %u class %u const %d mods %u%u%u%u%u elem %x", i, ls[i].type,
                      pco_ref_is_reg(ls[i]) ? pco_ref_get_reg_class(ls[i]) : 99, isk[i], ls[i].neg, ls[i].abs,
                      ls[i].flr, ls[i].oneminus, ls[i].clamp, ls[i].elem);
      if (isk[0] && !isk[1])
         ai = 0, bi = 1;
      else if (isk[1] && !isk[0])
         ai = 1, bi = 0;
      if (ai >= 0) {
         la = true;
         ka = kv[ai];
      }
      if (isk[2]) {
         lc = true;
         kc = kv[2];
      }
      const pco_ref b = bi >= 0 ? ls[bi] : ls[1];
      const pco_ref c = ls[2];
      if (la && !b.abs && !b.flr && !b.oneminus && !b.clamp && (!b.elem || b.elem == 0xf) &&
          (lc || (!c.abs && !c.flr && !c.oneminus && !c.clamp && (!c.elem || c.elem == 0xf)))) {
         pco_ref bb = b, cc = c;
         bb.neg = false;
         cc.neg = false;
         unsigned lsc = sc;
         /*
          * 2026-12-21: B above r31 directly: iOS fma:16 (bank 1) `099a 0170 6165 f3eb ..` = r56 = r56 * k + k,
          * the source byte r & 31 and word 3 bit 9 = r >> 5 (f1eb for r24). Bank 1 only (as iOS; not
          * seen from Apple in bank 3). Was: the home read into a scratch register.
          */
         const unsigned hb = e->fuse_state == 1 ? e->fuse_home : apple_hw_reg(e, bb);
         const bool bhi = hb >= 32 && hb < 64 && e->b1;
         /* G4P_CSB3HOMES: the fused home in bank 3 (iOS fma:4 `199a 030e 1d65 ..`: B's bank bit and the bank-3 dest) */
         const bool b3f = e->fuse_state == 1 && e->fuse_b3;
         const unsigned rb = bhi || b3f ? hb : apple_src_to_reg(e, bb, lsc);
         if (rb == lsc)
            lsc++;
         const unsigned rc = lc ? 0 : apple_src_to_reg(e, cc, lsc);
         if (!lc && rc == lsc)
            lsc++;
         if ((rb <= APPLE_MAX_REG || bhi) && (lc || rc <= APPLE_MAX_REG)) {
            uint16_t w[12];
            unsigned n = 0;
            e->max_temp = MAX2(e->max_temp, lsc);
            /* bank 1 (G4P_CSBANK1): B's and a register C's bank bits clear (iOS fma:8 `099a 010a`) */
            const unsigned bk = e->b1 ? 0 : 1;
            const unsigned hdr = 0x01 | ((ka >> 9) & 1) << 5 | (b3f ? 1 : bk) << 4 | (lc ? ((kc >> 9) & 1) : bk) << 3;
            w[n++] = (uint16_t)(hdr << 8 | 0x9a);
            w[n++] = b3f                    ? (uint16_t)(0x0300 | 2 * e->fuse_home)
                     : e->fuse_state == 1 ? apple_reg_word(e, e->fuse_home)
                                          : dst;
            if (e->fuse_state == 1)
               e->fuse_state = 3; /* the fused FMA written */
            w[n++] = (uint16_t)(0x0001 | (ka & 0x3f) << 1 | (0x01 | (rb & 31) << 2) << 8);
            w[n++] = 0x0120 | ((ka >> 6) & 7) << 1 | ((ka >> 10) & 1) << 4 | ((ka >> 14) & 3) << 6 |
                     ((ka >> 11) & 7) << 12 | (rb >> 5) << 9;
            if (ka >= 0x10000) {
               w[n - 1] |= 1 | ((ka >> 24) & 1) << 15;
               w[n++] = 0x0100 | ((ka >> 16) & 0xff) | ((ka >> 25) & 0x7f) << 9;
            }
            if (lc) {
               w[n++] = (uint16_t)(0x0101 | (kc & 0x3f) << 1);
               w[n++] = 0x0120 | ((kc >> 6) & 7) << 1 | ((kc >> 10) & 1) << 4 | ((kc >> 14) & 3) << 6 |
                        ((kc >> 11) & 7) << 12;
               if (kc >= 0x10000) {
                  w[n - 1] |= 1 | ((kc >> 24) & 1) << 15;
                  w[n++] = 0x0100 | ((kc >> 16) & 0xff) | ((kc >> 25) & 0x7f) << 9;
               }
            } else {
               w[n++] = (uint16_t)(rc << 2 | 0x0100);
            }
            const unsigned neg = (b.neg ? 0x40 : 0) | (!lc && c.neg ? 0x20 : 0);
            w[n++] = (uint16_t)((0x4c | sat) | (0x01 | neg) << 8);
            w[n++] = 0x0070;
            if (lc && w[1] == (b3f ? (uint16_t)(0x0300 | 2 * rb) : apple_reg_word(e, rb)) &&
                e->fma_n < ARRAY_SIZE(e->fma_at)) {
               e->fma_at[e->fma_n] = apple_enc_halfwords(e);
               e->fma_len[e->fma_n++] = n;
            }
            apple_emit(e, w, n);
            return false;
         }
      }
   }
   if (e->kvirt)	/* the literal form did not apply: the left-out constants into their registers */
      apple_kvirt_flush(e, igrp, true);
   if (instr->op == PCO_OP_FMAD) {
      /*
       * the fused form (Apple's ffma as brkosebay's A8 / A9 encoder
       * writes it, re/COMPARE-BRKOSEBAY-A8.md): (hdr << 8 | 9a) dst (a <<
       * 2 | (01 | b << 2) << 8) (c << 2 | 0100) (4c | neg << 8), header
       * 01 (fragment) / 39 (vertex: sources A, B, C in our bank), negate
       * flags 80 / 40 / 20 for a / b / c. Source modifiers other than
       * negate (and operands past r31) take the multiply + add path
       * below.
       */
      const pco_ref fs0 = apple_group_src(igrp, instr->src[0]),
                    fs1 = apple_group_src(igrp, instr->src[1]),
                    fs2 = apple_group_src(igrp, instr->src[2]);
      unsigned q[3];
      const pco_ref fsr[3] = { fs0, fs1, fs2 };
      bool ok = true;
      unsigned neg = 0;
      unsigned fsc = sc;
      for (unsigned i = 0; i < 3 && ok; i++) {
         pco_ref base = fsr[i];
         if (base.abs || base.flr || base.oneminus || base.clamp ||
             (base.elem && base.elem != 0xf)) {
            ok = false;
            break;
         }
         if (base.neg)
            neg |= 0x80 >> i;
         base.neg = false;
         q[i] = apple_src_to_reg(e, base, fsc);
         if (q[i] == fsc)
            fsc++;
         ok = q[i] <= APPLE_MAX_REG;
      }
      if (ok) {
         e->max_temp = MAX2(e->max_temp, fsc);
         EMIT(e,
              (uint16_t)((e->b1 ? 0x01 : 0x39) << 8 | 0x9a),
              dst,
              (uint16_t)(q[0] << 2 | (0x01 | q[1] << 2) << 8),
              (uint16_t)(q[2] << 2 | 0x0100),
              (uint16_t)((0x4c | sat) | neg << 8));
         return false;
      }
   }
   for (unsigned i = 0; i < n; i++) {
      r[i] = apple_src_to_reg(e, apple_group_src(igrp, instr->src[i]), sc);
      if (r[i] == sc)
         sc++;
      if (r[i] == ~0U) {
         if (g4p_opt(WSIDBG)) {
            const pco_ref q = apple_group_src(igrp, instr->src[i]);
            mesa_loge(
               "pco/apple: alu source %u: type %u class %u index %u mods %u%u%u%u%u elem %x scratch %u",
               i,
               q.type,
               pco_ref_is_reg(q) ? pco_ref_get_reg_class(q) : 99,
               pco_ref_is_reg(q) ? pco_ref_get_reg_index(q) : 0,
               q.neg,
               q.abs,
               q.flr,
               q.oneminus,
               q.clamp,
               q.elem,
               sc);
         }
         apple_unsupported(e, "alu source", instr->op);
         return true;
      }
   }
   if (instr->op == PCO_OP_FMAD) {
      /* d = a * b + c as a multiply into a scratch register and an add */
      if (sc > APPLE_MAX_REG) {
         /* out of scratch: the product in the destination, unless the
          * addend lives there */
         const unsigned dr = apple_hw_reg(e, igrp->dests.w[0]);
         if (dr == ~0U || dr == r[2]) {
            /* then in the register above the homes, added back through
             * the wide form */
            const unsigned h = apple_high_scratch(e);
            apple_enc_alu2(e, apple_reg_word(e, h), r[0], r[1], ALU_FMUL);
            apple_enc_alu2_wide(e, dst, h, r[2], ALU_FADD | sat);
            return false;
         }
         apple_enc_alu2(e, dst, r[0], r[1], ALU_FMUL);
         apple_enc_alu2(e, dst, dr, r[2], ALU_FADD | sat);
      } else {
         e->max_temp = MAX2(e->max_temp, sc + 1);
         apple_enc_alu2(e, apple_reg_word(e, sc), r[0], r[1], ALU_FMUL);
         apple_enc_alu2(e, dst, sc, r[2], ALU_FADD | sat);
         sc++;
      }
   } else if (instr->op == PCO_OP_MIN || instr->op == PCO_OP_MAX) {
      /* 5-word compare forms (iOS corpus uint/int/float.min/max): op
       * word, then 0x0008 */
      const bool mx = instr->op == PCO_OP_MAX;
      uint16_t opw;
      switch (pco_instr_get_mod(instr, PCO_OP_MOD_TST_TYPE_MAIN)) {
      case PCO_TST_TYPE_MAIN_F32:
         opw = mx ? 0x415c : 0x4158;
         break;
      case PCO_TST_TYPE_MAIN_U32:
         opw = mx ? 0x21b3 : 0x21b2;
         break;
      case PCO_TST_TYPE_MAIN_S32:
         opw = mx ? 0x21bb : 0x21ba;
         break;
      default:
         apple_unsupported(e,
                           "min/max type",
                           pco_instr_get_mod(instr, PCO_OP_MOD_TST_TYPE_MAIN));
         return true;
      }
      EMIT(e,
           A8_ALU2_W0(e->b1),
           dst,
           (uint16_t)(r[0] << 2 | (0x01 | r[1] << 2) << 8),
           opw,
           0x0008);
   } else {
      apple_enc_alu2(e,
                     dst,
                     r[0],
                     r[1],
                     (instr->op == PCO_OP_FADD ? ALU_FADD : ALU_FMUL) | sat);
   }
   if (!ring)
      e->nscratch = sc;
   return false;
}

void apple_enc_igrp_ops(struct apple_enc *e, pco_igrp *igrp, unsigned scratch)
{
   /* scratch registers live within a group: every group starts from the first
    * one (compute: 9.31; others: 9.53) */
   e->nscratch = e->cs ? e->cs_scratch : e->grp_scratch;
   e->cur_igrp = igrp;
   e->reload_taken = 0;
   if (igrp->hdr.atom && e->cs) { /* shared-memory atomics (2026-12-01) */
      if (!apple_enc_shared_atomic_group(e, igrp))
         apple_unsupported(e,
                           "shared atomic",
                           igrp->instrs[PCO_OP_PHASE_0]
                              ? igrp->instrs[PCO_OP_PHASE_0]->op
                              : 0);
      return;
   }
   if (apple_enc_discard_group(e, igrp) || apple_enc_depthf_group(e, igrp) ||
       apple_enc_minmax_group(e, igrp) || apple_enc_movc_group(e, igrp) ||
       apple_enc_dual_move_group(e, igrp))
      return;
   if (igrp->instrs[PCO_OP_PHASE_2_MOV] &&
       igrp->instrs[PCO_OP_PHASE_2_MOV]->op == PCO_OP_MOVC && g4p_opt(WSIDBG))
      mesa_loge(
         "pco/apple: select not encoded: fs %d fs_mask %u nscratch %u grp_scratch %u dst %04x",
         e->fs,
         e->fs_mask,
         e->nscratch,
         e->grp_scratch,
         apple_dst_word(e, igrp->dests.w[0]));
   if (igrp->instrs[PCO_OP_PHASE_2_MOV] &&
       igrp->instrs[PCO_OP_PHASE_2_MOV]->op == PCO_OP_MOVC && g4p_opt(SELDBG)) {
      const pco_instr *tt = igrp->instrs[PCO_OP_PHASE_2_TST],
                      *mm = igrp->instrs[PCO_OP_PHASE_2_MOV];
      for (unsigned ph = 0; ph < _PCO_OP_PHASE_COUNT; ph++)
         if (igrp->instrs[ph])
            mesa_loge("  phase %u op %u", ph, igrp->instrs[ph]->op);
      if (tt)
         mesa_loge("  tst type %u cond %u",
                   pco_instr_get_mod(tt, PCO_OP_MOD_TST_TYPE_MAIN),
                   pco_instr_get_mod(tt, PCO_OP_MOD_TST_OP_MAIN));
      for (unsigned i = 0; i < 3 && mm; i++) {
         const pco_ref q = apple_group_src(igrp, mm->src[i]);
         mesa_loge("  movc src%u: reg %d class %d idx %u io %d",
                   i,
                   pco_ref_is_reg(q),
                   pco_ref_is_reg(q) ? (int)pco_ref_get_reg_class(q) : -1,
                   pco_ref_is_reg(q) ? pco_ref_get_reg_index(q) : 0,
                   pco_ref_is_io(q) ? (int)pco_ref_get_io(q) : -1);
      }
   }
   for (unsigned p = 0; p < _PCO_OP_PHASE_COUNT && !e->failed; p++) {
      pco_instr *instr = igrp->instrs[p];
      if (!instr)
         continue;

      switch (instr->op) {
      case PCO_OP_UVSW_WRITE:
      case PCO_OP_UVSW_WRITE_EMIT_ENDTASK: {
         /* data: the group's source s0 (the instruction reads it through the
          * internal source path) */
         const bool last = instr->op == PCO_OP_UVSW_WRITE_EMIT_ENDTASK;
         const unsigned out = pco_ref_get_imm(instr->src[1]);
         /*
          * not r0 for a constant at the final write: the output writes read
          * their register late, overwriting an already written one changes that
          * output (9.27)
          */
         const unsigned r = apple_vertex_src_reg(e, igrp->srcs.s[0], scratch);
         if (r == ~0U)
            return;
         if (last) {
            apple_enc_jump_to_block_end(e);
            /* write r -> out, end of program */
            EMIT(e, 0x155e, 0xc100 | 2 * r, out, 0x0000);
         } else if (r == 0 && out == 0) {
            /* r0 -> output 0: the short form iOS always uses (8.99) */
            EMIT(e, 0x141e);
         } else {
            EMIT(e, 0x151e, 0x0100 | 2 * r, out); /* write r -> out */
         }
         break;
      }
      case PCO_OP_MBYP:
         if (enc_move_group(e, igrp, instr, p))
            return;
         break;
      case PCO_OP_FRCP:
      case PCO_OP_FRSQ:
      case PCO_OP_FLOG:
      case PCO_OP_FEXP: {
         /*
          * one-source float ops (iOS corpus 2198 / 219c family; g4psel FLOATIN
          * exact, 9.57): `219c d (0x0100 | s << 2) op`, op 0080 rcp, 0081
          * rsqrt, 0084 log2, 0085 exp2. Bank 3 (compute / vertex) only so far.
          */
         const uint16_t dst = apple_dst_word(e, igrp->dests.w[0]);
         const unsigned sc =
            e->ring_blocks ? e->ring_base + 3 * (e->ring_pos++ % e->ring_blocks)
                           : e->nscratch;
         const unsigned r =
            dst && p == PCO_OP_PHASE_0
               ? apple_src_to_reg(e, apple_group_src(igrp, instr->src[0]), sc)
               : ~0U;
         if (r > APPLE_MAX_REG || igrp->hdr.end) {
            apple_unsupported(e, pco_op_info[instr->op].str, instr->op);
            return;
         }
         const uint16_t op = instr->op == PCO_OP_FRCP   ? 0x0080
                             : instr->op == PCO_OP_FRSQ ? 0x0081
                             : instr->op == PCO_OP_FLOG ? 0x0084
                                                        : 0x0085;
         EMIT(e,
              e->b1 ? 0x019c : 0x219c,
              dst,
              (uint16_t)(0x0100 | r << 2),
              op); /* fragment: 019c (g4pvar 9.59) */
         break;
      }
      case PCO_OP_MIN:
      case PCO_OP_MAX:
      case PCO_OP_FADD:
      case PCO_OP_FMUL:
      case PCO_OP_FMAD:
         if (enc_float_alu(e, igrp, instr, p, scratch))
            return;
         break;
      case PCO_OP_BBYP0BM:
         /* the shift group's bypass of its value (s1) into the bitwise
          * pipeline: part of PCO_OP_SHIFT */
         if (p != PCO_OP_PHASE_0 || !igrp->instrs[PCO_OP_PHASE_2] ||
             igrp->instrs[PCO_OP_PHASE_2]->op != PCO_OP_SHIFT) {
            apple_unsupported(e, "bbyp0bm form", instr->op);
            return;
         }
         break;
      case PCO_OP_BBYP0S1:
         /* the logical group's bypass of its first operand (s2): part of
          * PCO_OP_LOGICAL */
         if (p != PCO_OP_PHASE_0 || !igrp->instrs[PCO_OP_PHASE_1] ||
             igrp->instrs[PCO_OP_PHASE_1]->op != PCO_OP_LOGICAL) {
            apple_unsupported(e, "bbyp0s1 form", instr->op);
            return;
         }
         break;
      case PCO_OP_BBYP0BM_IMM32:
         /* a constant: every stage */
         if (igrp->hdr.end || !apple_enc_int(e, igrp, instr))
            apple_unsupported(e, pco_op_info[instr->op].str, instr->op);
         if (e->failed)
            return;
         break;
      case PCO_OP_IADD32:
      case PCO_OP_IMADD32:
      case PCO_OP_IMADD64:
         /* integer adds (ALU forms with the bank of the program): every stage
          */
         if (igrp->hdr.end || !apple_enc_int(e, igrp, instr))
            apple_unsupported(e, pco_op_info[instr->op].str, instr->op);
         if (e->failed)
            return;
         break;
      case PCO_OP_LOGICAL:
         /* bit logic (ALU forms in the program's bank): every stage */
         if (igrp->hdr.end || !apple_enc_int(e, igrp, instr))
            apple_unsupported(e, pco_op_info[instr->op].str, instr->op);
         if (e->failed)
            return;
         break;
      case PCO_OP_ATOMIC:
      case PCO_OP_LD:
      case PCO_OP_SHIFT:
      case PCO_OP_ADD64_32:
      case PCO_OP_ST:
         /*
          * compute; vertex and fragment programs: loads, their 64-bit address
          * adds (9.53, 9.60) and shifts (9.67: the packing of 565 / 5551
          * targets), not stores
          */
         if (igrp->hdr.end || !apple_enc_int(e, igrp, instr))
            apple_unsupported(e, pco_op_info[instr->op].str, instr->op);
         if (e->failed)
            return;
         break;
      case PCO_OP_FITR:
      case PCO_OP_FITRP:
      case PCO_OP_SMP:
      case PCO_OP_PCK:
      case PCO_OP_UNPCK:
         if (!apple_enc_tex(e, igrp, instr))
            apple_unsupported(e, pco_op_info[instr->op].str, instr->op);
         if (e->failed)
            return;
         break;
      case PCO_OP_MOVWM: {
         /* a move of a special register (the pixel position: pco_trans_nir's
          * apple path) */
         const uint16_t dst = apple_dst_word(e, igrp->dests.w[0]);
         if (!dst || igrp->hdr.end ||
             !apple_enc_move(e, dst, igrp->srcs.s[1])) {
            apple_unsupported(e, "movwm form", instr->op);
            return;
         }
         break;
      }
      case PCO_OP_MUTEX:
         /*
          * 2026-12-22: the atomic-emulation mutex (pco_nir_sync.c apple_cas_lane_loop) as Apple's device
          * compare-and-swap brackets its loop (iOS mem.atomic_cas; brkosebay g5p_device_cas): lock `000e` + wait,
          * release `040e`
          */
         if (pco_ref_is_imm(instr->src[0]) && pco_ref_get_imm(instr->src[0]) == PCO_MUTEX_ID_ATOMIC_EMU &&
             !igrp->hdr.end) {
            const unsigned mop = pco_instr_get_mod(instr, PCO_OP_MOD_MUTEX_OP);
            if (mop == PCO_MUTEX_OP_LOCK) {
               EMIT(e, 0x000e);
               EMIT(e, A8_WAIT(0));
            } else {
               EMIT(e, 0x040e);
            }
            break;
         }
         /* 2026-12-02: Apple's workgroup barrier (pco_nir_sync.c's marker,
          * G4P_TGBARRIER=1) */
         if (!pco_ref_is_imm(instr->src[0]) ||
             pco_ref_get_imm(instr->src[0]) != PCO_MUTEX_ID_BARRIER ||
             igrp->hdr.end || !apple_enc_tgbarrier(e))
            apple_unsupported(e, pco_op_info[instr->op].str, instr->op);
         if (e->failed)
            return;
         break;
      case PCO_OP_WDF:
      case PCO_OP_NOP:
         /*
          * a fragment program without colour writes (depth-only passes): emit,
          * end (9.60). 9.69: the tile's colour loaded into the output registers
          * first, so the emit stores what was there: the emit of the unwritten
          * registers stored garbage under a zero colour write mask, and those
          * draws lost depth writes in part of their area (GLES3
          * fragment_ops.depth_stencil, g4pvk TRI=7 G4PVK_ZMASK0=1).
          */
         if (igrp->hdr.end && e->fs) {
            if (e->fs_noout && !e->tile_loaded) {
               EMIT(e,
                    !g4p_opt(TILELD2)
                       ? (uint16_t)((e->emit_word & 0xf000) | 0x11c)
                       : 0x211c,
                    0x2900,
                    0x0200,
                    A8_WAIT(0));
               e->tile_loaded = true;
            }
            EMIT(e, e->emit_word, 0x0900, 0x8200, A8_END);
         } else if (igrp->hdr.end && !e->cs)
            apple_unsupported(e, "end on a nop", instr->op);
         break;
      case PCO_OP_FDSX:
      case PCO_OP_FDSXF:
      case PCO_OP_FDSY:
      case PCO_OP_FDSYF: {
         /*
          * 9.69: screen-space derivatives (fragment), the A9's form (brkosebay
          * g5p_usc_derivative, from Apple's A9 output) in our fragment move's
          * layout: `0198 d (0x0100 | s << 2) 0144 0200` (x) / `... 0400` (y).
          */
         const uint16_t dst = apple_dst_word(e, igrp->dests.w[0]);
         const pco_ref sr = apple_group_src(igrp, instr->src[0]);
         const unsigned r = apple_src_to_reg(e, sr, e->nscratch);
         if (!e->fs || p != PCO_OP_PHASE_0 || !dst || r > APPLE_MAX_REG ||
             igrp->hdr.end) {
            apple_unsupported(e, pco_op_info[instr->op].str, instr->op);
            return;
         }
         e->max_temp = MAX2(e->max_temp, r + 1);
         const bool y = instr->op == PCO_OP_FDSY || instr->op == PCO_OP_FDSYF;
         EMIT(e,
              0x0198,
              dst,
              (uint16_t)(0x0100 | r << 2),
              0x0144,
              y ? 0x0400 : 0x0200);
         break;
      }
      default:
         apple_unsupported(e, pco_op_info[instr->op].str, instr->op);
         return;
      }
   }
}

/* vertex input registers (one past the highest named) and one past every
 * register (vertex inputs + temps) */
static void regs_count(pco_shader *shader, unsigned *nvtx, unsigned *nall)
{
   unsigned v = 0, t = 0;

   pco_foreach_func_in_shader (func, shader) {
      pco_foreach_block_in_func (block, func) {
         pco_foreach_igrp_in_block (igrp, block) {
            pco_ref refs[ARRAY_SIZE(igrp->srcs.s) + ARRAY_SIZE(igrp->dests.w)];
            unsigned n = 0;
            for (unsigned i = 0; i < ARRAY_SIZE(igrp->srcs.s); i++)
               refs[n++] = igrp->srcs.s[i];
            for (unsigned i = 0; i < ARRAY_SIZE(igrp->dests.w); i++)
               refs[n++] = igrp->dests.w[i];
            for (unsigned i = 0; i < n; i++) {
               if (!pco_ref_is_reg(refs[i]))
                  continue;
               const unsigned end =
                  pco_ref_get_reg_index(refs[i]) + pco_ref_get_chans(refs[i]);
               if (pco_ref_get_reg_class(refs[i]) == PCO_REG_CLASS_VTXIN)
                  v = MAX2(v, end);
               else if (pco_ref_get_reg_class(refs[i]) == PCO_REG_CLASS_TEMP &&
                        pco_ref_get_reg_index(refs[i]) < PCO_APPLE_HOME_BASE)
                  t = MAX2(t, end);
            }
         }
      }
   }
   t = MAX2(t, shader->data.common.temps);
   *nvtx = v;
   *nall = v + t;
}

/* compute: instances per workgroup, and whether the dispatch pads them (more
 * than one task, not whole tasks) */
static unsigned apple_cs_size(pco_shader *shader)
{
   const pco_cs_data *cs = &shader->data.cs;

   return cs->workgroup_size[0] * cs->workgroup_size[1] * cs->workgroup_size[2];
}

static bool apple_cs_padded(pco_shader *shader)
{
   const unsigned n = apple_cs_size(shader);

   return n > 32 && n % 32;
}

/*
 * G4P_CODEDUMP=FILE: append the program as a JSON line {"name", "stage", "usc":
 * hex}, the format of the iOS capture corpus, for tools/g4pisa/a8isa.py (our
 * encodings checked against Apple's)
 */
static void apple_code_dump(const pco_shader *shader,
                            const struct apple_enc *e,
                            const char *dump)
{
   /* one write() per line on an O_APPEND file: Zink compiles on several
    * threads, stdio lines interleaved */
   const char *nm = shader->name ? shader->name : "?";
   const size_t cap = strlen(nm) + 128 + 2 * shader->binary.size;
   char *line = malloc(cap);
   if (line) {
      static uint32_t dump_seq;
      const uint32_t seq = p_atomic_inc_return(&dump_seq);
      size_t n = (size_t)snprintf(
         line,
         cap,
         "{\"name\": \"%s\", \"stage\": %d, \"seq\": \"%d.%u\", \"usc\": \"",
         nm,
         shader->stage,
         (int)getpid(),
         seq);
      const uint8_t *b8 = shader->binary.data;
      for (unsigned i = 0; i < shader->binary.size && n + 3 < cap; i++)
         n += (size_t)snprintf(line + n, cap - n, "%02x", b8[i]);
      n += (size_t)snprintf(line + n, cap - n, "\"");
      /* the coefficient-register layout (the emulator: a8diff.py) */
      if (shader->stage == MESA_SHADER_COMPUTE)
         n += (size_t)snprintf(
            line + n,
            cap - n,
            ", \"shmem\": [%u, %u], \"wgid\": [%u, %u], \"spill\": [%u, %u, %u]",
            shader->data.cs.shmem.start,
            shader->data.cs.shmem.count,
            shader->data.common.sys_vals[SYSTEM_VALUE_WORKGROUP_ID].start,
            shader->data.common.sys_vals[SYSTEM_VALUE_WORKGROUP_ID].count,
            shader->data.common.spill_info.start,
            shader->data.common.apple_spill_group_bytes,
            e->mem_slots);
      n += (size_t)snprintf(line + n, cap - n, "}\n");
      const int fd = open(dump, O_WRONLY | O_APPEND | O_CREAT, 0644);
      if (fd >= 0) {
         if (write(fd, line, n) < 0)
            mesa_loge("pco/apple: G4P_CODEDUMP write failed");
         close(fd);
      }
      /* G4P_CODEDUMP_MARK=1: the program's sequence number on stderr, so a
       * log interleaving the test's case names maps each dump line to its
       * case (tools/g4pisa/casemap.py) */
      if (g4p_opt(CODEDUMP_MARK))
         fprintf(stderr, "g4p codedump %d.%u\n", (int)getpid(), seq);
      free(line);
   }
}

/*
 * The stand-in for a program the encoder refused: a minimal valid A8 program
 * instead (9.69: the draw or dispatch then gives wrong results, which the
 * caller sees, but the GPU never runs non-A8 code; under the Vulkan CTS that
 * hung the GPU and lost the device each time). Vertex: r0 to output 0 with end
 * (8.99); fragment: emit the pixel, end (9.08); compute: end.
 */
static void apple_emit_stand_in(pco_shader *shader, struct apple_enc *e)
{
   util_dynarray_fini(&shader->binary);
   util_dynarray_init(&shader->binary, shader);
   shader->data.common.apple_stub = true;
   shader->data.common.apple_spill_group_bytes = 0;
   if (shader->stage == MESA_SHADER_VERTEX) {
      EMIT(e, 0x155e, 0xc100, 0x0000);
   } else if (shader->stage == MESA_SHADER_FRAGMENT) {
      /* the emit word of this shader's outputs (a fixed 211c hung renders of
       * 1- / 4-dword targets) */
      EMIT(e, e->emit_word ? e->emit_word : 0x211c, 0x0900, 0x8200, A8_END);
   } else {
      /* compute: the end word at a 64-byte boundary (8.62) */
      apple_enc_jump_to_block_end(e);
      EMIT(e, A8_END);
   }
   shader->data.common.temps = MAX2(shader->data.common.temps, 8);
}

/* the output registers a fragment program reads: the highest one + 1, 0 if none */
static unsigned apple_fs_pixout_read_regs(pco_shader *shader)
{
   unsigned n = 0;
   pco_foreach_func_in_shader (f, shader) {
      pco_foreach_block_in_func (blk, f) {
         pco_foreach_igrp_in_block (g, blk) {
            for (unsigned i = 0; i < ARRAY_SIZE(g->srcs.s); i++)
               if (pco_ref_is_reg(g->srcs.s[i]) && pco_ref_get_reg_class(g->srcs.s[i]) == PCO_REG_CLASS_PIXOUT)
                  n = MAX2(n, pco_ref_get_reg_index(g->srcs.s[i]) + pco_ref_get_chans(g->srcs.s[i]));
            for (unsigned p = 0; p < ARRAY_SIZE(g->instrs); p++) {
               if (!g->instrs[p])
                  continue;
               pco_foreach_instr_src (ps, g->instrs[p])
                  if (pco_ref_is_reg(*ps) && pco_ref_get_reg_class(*ps) == PCO_REG_CLASS_PIXOUT)
                     n = MAX2(n, pco_ref_get_reg_index(*ps) + pco_ref_get_chans(*ps));
            }
         }
      }
   }
   return n;
}

/*
 * The pixel outputs of a fragment program: whether it writes any colour, the
 * emit word covering the output registers written (9.67: iOS emits 1 register
 * for R / RG targets, 2 for RGBA, 4 for RGBA32F), and the colour target layout
 * the end of tile must take.
 */
static void apple_pixel_outputs(struct apple_enc *e, pco_shader *shader)
{
   unsigned npo = 0;
   pco_foreach_func_in_shader (f, shader) {
      pco_foreach_block_in_func (blk, f) {
         pco_foreach_igrp_in_block (g, blk) {
            for (unsigned i = 0; i < ARRAY_SIZE(g->dests.w); i++) {
               const pco_ref q = g->dests.w[i];
               if (pco_ref_is_reg(q) &&
                   pco_ref_get_reg_class(q) == PCO_REG_CLASS_PIXOUT)
                  npo =
                     MAX2(npo, pco_ref_get_reg_index(q) + pco_ref_get_chans(q));
            }
            pco_foreach_instr_in_igrp (in, g) {
               pco_foreach_instr_dest (pd, in) {
                  if (pco_ref_is_reg(*pd) &&
                      pco_ref_get_reg_class(*pd) == PCO_REG_CLASS_PIXOUT)
                     npo = MAX2(npo,
                                pco_ref_get_reg_index(*pd) +
                                   pco_ref_get_chans(*pd));
               }
            }
         }
      }
   }
   e->fs_noout = !npo;
   /*
    * 2026-12-23: the tile load takes the emit's register count: every output register the program reads, and for a
    * program without colour writes (it stores the tile back) every register of the render's targets. Was two: the
    * third and fourth R32 target read as input attachments gave wrong values (Vulkan dynamic_rendering local_read
    * depth_mapping_stencil_not). G4P_NOLDCOUNT=1: two (old).
    */
   if (!g4p_opt(NOLDCOUNT)) {
      unsigned need = apple_fs_pixout_read_regs(shader);
      if (e->fs_noout && !shader->is_internal) {
         const enum pipe_format *of = &shader->data.fs.output_formats[FRAG_RESULT_DATA0];
         const bool pack8 = pvr_apple_mrt_pack8_slots(of);
         unsigned regs = 0;
         for (unsigned i = 0; i < 4; i++)
            if (of[i] != PIPE_FORMAT_NONE && !(shader->data.fs.output_tile_buffers & BITFIELD_BIT(i)))
               regs += pack8 && pvr_apple_mrt_pack8_fmt(of[i]) ? 1 : pvr_apple_mrt_regs_pipe(of[i]);
         need = MAX2(need, regs);
      }
      if (need > 2 && need <= pvr_apple_out_regs_max())
         npo = MAX2(npo, need);
   }
   /* 2026-12-18: past four the emit covers every register written (iOS: out.6 / out.7, cap1218 d18-mrt-mix4-*) */
   npo = !npo || npo == 2 ? 2 : npo == 1 ? 1 : npo <= 4 ? 4 : npo;
   /*
    * Colour targets: the end of tile takes up to four (the layouts below); a
    * shader whose targets it cannot take is not encoded (its pipeline is not
    * created). G4P_MRT=1: try anyway.
    */
   unsigned ntargets = 0;
   /* the four colour attachments' slots only (later slots carry other data,
    * with formats in GLES3 cases) */
   /* targets in tile buffers are stores (pco_trans_nir.c), not the end of
    * tile's */
   for (unsigned i = FRAG_RESULT_DATA0; i < FRAG_RESULT_DATA0 + 4; i++)
      ntargets += shader->data.fs.outputs[i].count > 0 &&
                  shader->data.fs.output_formats[i] != PIPE_FORMAT_NONE &&
                  !(shader->data.fs.output_tile_buffers &
                    BITFIELD_BIT(i - FRAG_RESULT_DATA0));
   /*
    * several targets (9.69): up to four, RGBA8 / BGRA8 UNORM (two output
    * registers each, f16 pairs) and R32 float / integer (one), at most four
    * registers, each target's outputs right after the previous target's: the
    * winsys's multi-target end of tile (formats checked at render pass /
    * rendering creation, pvr_apple_mrt_ok()).
    */
   bool mrt2 = ntargets > 1;
   unsigned mrt_reg = 0;
   /* 2026-11-28: RGBA8 / BGRA8 targets packed into one register each when
    * the f16 pairs do not fit (pco_nir_pvfio.c) */
   enum pipe_format mrt_fl[4] = { PIPE_FORMAT_NONE };
   for (unsigned i = 0; i < ntargets && i < 4; i++)
      mrt_fl[i] = shader->data.fs.output_formats[FRAG_RESULT_DATA0 + i];
   const bool mrt_pack8 = ntargets <= 4 &&
                          pvr_apple_mrt_pack8(mrt_fl, ntargets);
   for (unsigned i = FRAG_RESULT_DATA0;
        mrt2 && i < FRAG_RESULT_DATA0 + ntargets;
        i++) {
      const enum pipe_format f = shader->data.fs.output_formats[i];
      const unsigned regs = mrt_pack8 && pvr_apple_mrt_pack8_fmt(f)
                               ? 1
                               : pvr_apple_mrt_regs_pipe(f);
      if (!regs || !shader->data.fs.outputs[i].count ||
          shader->data.fs.outputs[i].start != mrt_reg)
         mrt2 = false;
      mrt_reg += regs;
   }
   if (mrt_reg > pvr_apple_out_regs_max())
      mrt2 = false;
   /*
    * 2026-12-02 (common/pvr_apple_mrt.h): unused colour slots between
    * targets (or a first slot the shader does not write): any layout whose
    * targets' registers do not overlap and fit in the eight. Each target's
    * first register goes to the end of tile from the render's layout
    * (bits 4..6 of its format word, pvr_g4p.c).
    */
   if (ntargets > 1 && !mrt2) {
      const bool pack8 = pvr_apple_mrt_pack8_slots(
         &shader->data.fs.output_formats[FRAG_RESULT_DATA0]);
      unsigned used = 0;
      mrt2 = true;
      for (unsigned i = FRAG_RESULT_DATA0; i < FRAG_RESULT_DATA0 + 4; i++) {
         const enum pipe_format f = shader->data.fs.output_formats[i];
         if (!shader->data.fs.outputs[i].count || f == PIPE_FORMAT_NONE ||
             (shader->data.fs.output_tile_buffers &
              BITFIELD_BIT(i - FRAG_RESULT_DATA0)))
            continue;
         const unsigned regs = pack8 && pvr_apple_mrt_pack8_fmt(f)
                                  ? 1
                                  : pvr_apple_mrt_regs_pipe(f);
         const unsigned start = shader->data.fs.outputs[i].start;
         if (!regs || start + regs > pvr_apple_out_regs_max() || (used & BITFIELD_RANGE(start, regs)))
            mrt2 = false;
         else
            used |= BITFIELD_RANGE(start, regs);
      }
   }
   if (ntargets > 1 && !mrt2 && !shader->is_internal && !g4p_opt(MRT)) {
      for (unsigned i = FRAG_RESULT_DATA0; i < FRAG_RESULT_MAX; i++)
         if (shader->data.fs.outputs[i].count)
            mesa_loge(
               "pco/apple: output %u: start %u count %u format %s (%u regs)",
               i - FRAG_RESULT_DATA0,
               shader->data.fs.outputs[i].start,
               shader->data.fs.outputs[i].count,
               util_format_short_name(shader->data.fs.output_formats[i]),
               pvr_apple_mrt_regs_pipe(shader->data.fs.output_formats[i]));
      mesa_loge("pco/apple: %u colour targets: not encodable yet (one only)",
                ntargets);
      e->failed = true;
   }
   if (g4p_opt(EMIT2))
      npo = 2;
   /* G4P_FSEMITN=n (probe, 2026-12-18): the fragment emit's register count (iOS emits 3, 6, 7: cap1218 d18-mrt-*) */
   if (g4p_opt(FSEMITN))
      npo = (unsigned)atoi(g4p_opt(FSEMITN)) & 0xf;
   e->emit_word = (uint16_t)(npo << 12 | 0x11c);
}

/*
 * 2026-12-22: the banks (r mod 4) of the loop counters: the destination of each loop body's last integer add (iadd32,
 * imadd32 by 1) at its top level (the encoder ends an iteration with the counter's add, its compare and the frame
 * mask's pop; the FMA reorder moves the rest before them), for apple_compute_layout
 */
static void apple_loop_counter_banks(struct apple_enc *e, struct list_head *list, unsigned banks[4])
{
   list_for_each_entry (pco_cf_node, node, list, link) {
      if (node->type == PCO_CF_NODE_TYPE_IF) {
         pco_if *pif = pco_cf_node_as_if(node);
         apple_loop_counter_banks(e, &pif->then_body, banks);
         apple_loop_counter_banks(e, &pif->else_body, banks);
      } else if (node->type == PCO_CF_NODE_TYPE_LOOP) {
         pco_loop *loop = pco_cf_node_as_loop(node);
         pco_ref cnt = pco_ref_null();
         list_for_each_entry (pco_cf_node, n2, &loop->body, link) {
            if (n2->type != PCO_CF_NODE_TYPE_BLOCK)
               continue;
            pco_foreach_igrp_in_block (igrp, pco_cf_node_as_block(n2)) {
               for (unsigned p = 0; p < _PCO_OP_PHASE_COUNT; p++) {
                  if (igrp->instrs[p] && (igrp->instrs[p]->op == PCO_OP_IADD32 || igrp->instrs[p]->op == PCO_OP_IMADD32))
                     cnt = igrp->dests.w[0];
               }
            }
         }
         if (pco_ref_is_reg(cnt) && pco_ref_get_reg_class(cnt) == PCO_REG_CLASS_TEMP &&
             pco_ref_get_reg_index(cnt) < PCO_APPLE_HOME_BASE)
            banks[(e->nvtx + pco_ref_get_reg_index(cnt)) % 4]++;
         apple_loop_counter_banks(e, &loop->body, banks);
      }
   }
}

/*
 * The compute register layout: the temporaries from CS_TEMPS, the frame (its
 * mask register below r32) when the program has ifs, padding, shared atomics or
 * barriers, and the per-group scratch start.
 */
static void apple_compute_layout(struct apple_enc *e, pco_shader *shader)
{
   if (g4p_opt(REGDBG))
      mesa_loge("pco/apple: compute: nscratch %u nvtx %u temps %u spilled %u",
                e->nscratch,
                e->nvtx,
                shader->data.common.temps,
                shader->data.common.spilled_temps);
   e->nscratch = CS_TEMPS + (e->nscratch - e->nvtx);
   e->nvtx = CS_TEMPS;
   e->max_temp = CS_TEMPS;
   pco_foreach_func_in_shader (f, shader)
      e->cs_frame |= apple_cf_list_has_if(&f->body);
   e->cs_frame |= apple_cs_padded(shader);
   /* the atomic loop's mask level */
   e->cs_frame |= apple_shader_has_shared_atomic(shader);
   e->tgbar_left =
      shader->data.cs.apple_tgbar_kick ? apple_shader_tgbarriers(shader) : 0;
   /* the barrier's push / pop (apple_enc_tgbarrier) */
   e->cs_frame |= e->tgbar_left > 0;
   /*
    * 2026-12-01: MAX2 evaluates the ++ twice, so the mask register is one
    * past the next free one (a hole). Kept for programs where that still
    * lands below r32 (their encoding unchanged); where it would land on r32,
    * the mask takes the free register instead (GLES3.1 precision
    * outerproduct.lowp_compute.mat2x3: r9 + 22 temporaries, mask r31).
    */
   if (e->cs_frame && e->nscratch + 1 > APPLE_MAX_REG &&
       e->nscratch <= APPLE_MAX_REG) {
      e->nscratch++;
      e->max_temp = MAX2(e->max_temp, e->nscratch);
   } else if (e->cs_frame) { /* the frame's mask register */
      e->max_temp = MAX2(e->max_temp, ++e->nscratch);
   }
   e->cs_scratch = e->nscratch;
   /*
    * 2026-12-01: the frame's mask register (cs_scratch - 1: r9 + the RA's
    * temporaries, + 1 with the hole above) must be below r32: the push / pop
    * / if forms carry it in a 5-bit field (0x0100 | m << 2: r32 sets the
    * operand's bit-7 flag and reads r0). With 23+ temporaries it landed on
    * r32 / r33 and the GPU hung (GLES3.1 precision asin.lowp_compute.vec3,
    * outerproduct.highp_compute.mat3x2 / mediump_compute.mat2x4,
    * usubborrow.uvec4 compute). Refused here, so the pipeline compiles it
    * again with fewer temporaries (pvr_arch_pipeline.c).
    */
   e->cs_mask = e->cs_scratch - 1;
   /*
    * 2026-12-21: bank 1 (G4P_CSBANK1) addresses r32..r63 directly, but the mask register stays in the 5-bit push /
    * pop field: when it would land above r31, it takes r9 and the temporaries move up by one (Apple's bank-1
    * compute programs: temporaries up to r56)
    */
   if (e->cs_frame && e->b1 && (e->cs_mask > APPLE_MAX_REG || g4p_opt(LOWMASKALL)) && !g4p_opt(NOLOWMASK)) {
      e->cs_mask = CS_TEMPS;
      e->nvtx++;
      e->nscratch++;
      e->cs_scratch++;
      e->max_temp = MAX2(e->max_temp, e->nscratch);
      /* 2026-12-22: a loop counter in r9's bank: the temporaries one further up (below) */
      unsigned banks[4] = { 0 };
      if (!g4p_opt(NOMASKBANK)) {
         pco_foreach_func_in_shader (f, shader) {
            apple_loop_counter_banks(e, &f->body, banks);
         }
      }
      if (banks[CS_TEMPS % 4] && !banks[(CS_TEMPS + 3) % 4]) {
         e->nvtx++;
         e->nscratch++;
         e->cs_scratch++;
         e->max_temp = MAX2(e->max_temp, e->nscratch);
      }
      if (g4p_opt(REGDBG))
         mesa_loge("pco/apple: compute: mask r9, loop counter banks %u %u %u %u", banks[0], banks[1], banks[2], banks[3]);
   }
   /*
    * 2026-12-21, measured and dropped (re/HANDOFF-GPU.md, bank-1 section): the mask register at a chosen rN, the
    * temporaries shifted by k (also down into r0..r8, the input copies moved up: flat), the mask in its register's
    * high half, r9 and r10 kept for the mask, loop bodies aligned, the dying bit on counter adds. The bank rule
    * (r mod 4) was the difference.
    */
   /*
    * 2026-12-22: the mask register (the frame's pop ends every loop iteration, right after the counter's add and
    * compare) out of the loop counter's bank: a register of the same bank one or two instructions back costs ~2% each
    * (A8-GPU-MODEL). One register of hole, below r31, not past 32 registers. fma 1 chain: the counter r10 and the mask
    * r22 (both bank 2) 56.5 GFLOPS, c39h's r11 / r22 60.3. G4P_NOMASKBANK: off.
    */
   if (e->cs_frame && e->cs_mask == e->cs_scratch - 1 && !g4p_opt(NOMASKBANK)) {
      unsigned banks[4] = { 0 };
      pco_foreach_func_in_shader (f, shader) {
         apple_loop_counter_banks(e, &f->body, banks);
      }
      const bool move = banks[e->cs_mask % 4] && !banks[(e->cs_mask + 1) % 4] && e->cs_mask + 1 <= APPLE_MAX_REG &&
                        e->max_temp + 1 <= 32;
      if (g4p_opt(REGDBG))
         mesa_loge("pco/apple: compute: loop counter banks %u %u %u %u, mask r%u%s", banks[0], banks[1], banks[2],
                   banks[3], e->cs_mask, move ? " + 1" : "");
      if (move) {
         e->nscratch++;
         e->cs_scratch++;
         e->cs_mask++;
         e->max_temp = MAX2(e->max_temp, e->nscratch);
      }
   }
   if (e->cs_frame && e->cs_mask > APPLE_MAX_REG) {
      apple_unsupported(e,
                        "compute frame mask register above r31",
                        e->cs_mask);
   }
   if (g4p_opt(REGDBG))
      mesa_loge("pco/apple: compute: frame %d, mask register r%u",
                e->cs_frame,
                e->cs_mask);
}

/*
 * The fragment register layout: the temporaries after the pixel output
 * registers used, the mask register, and the pixel position and coverage
 * registers the prologue fills when the program reads them.
 */
static void apple_fragment_layout(struct apple_enc *e, pco_shader *shader)
{
   /*
    * temporaries after the pixel output registers actually used (bank 1
    * r0..: two per 8 / 16-bit target) instead of a fixed 8: registers are
    * scarce (9.60)
    */
   unsigned fs_base = 2;
   for (unsigned l = FRAG_RESULT_DATA0; l < FRAG_RESULT_DATA0 + 8; l++) {
      const pco_range *o = &shader->data.fs.outputs[l];
      if (o->count && !(shader->data.fs.output_tile_buffers &
                        BITFIELD_BIT(l - FRAG_RESULT_DATA0)))
         fs_base = MAX2(fs_base, o->start + o->count);
   }
   /*
    * 2026-12-23: and after those the tile load fills for a program that reads them (they are the same registers r0..:
    * temporaries overwrote the third and fourth target's values, read as input attachments)
    */
   if (!g4p_opt(NOLDCOUNT) && apple_fs_pixout_read_regs(shader))
      fs_base = MAX2(fs_base, (unsigned)e->emit_word >> 12);
   fs_base = MIN2(fs_base, FS_TEMPS);
   if (g4p_opt(FSBASE8))
      fs_base = FS_TEMPS;
   e->nscratch = fs_base + (e->nscratch - e->nvtx);
   e->nvtx = fs_base;
   e->max_temp = fs_base;
   /* the mask's register (its high half): ifs and selects */
   e->fs_mask = e->nscratch++;
   e->max_temp = MAX2(e->max_temp, e->nscratch);
   /* the pixel position, when read: two registers, filled by the prologue */
   bool pos = false;
   pco_foreach_func_in_shader (f, shader)
      pco_foreach_block_in_func (blk, f)
         pco_foreach_igrp_in_block (g, blk) {
            for (unsigned k = 0; k < ARRAY_SIZE(g->srcs.s); k++)
               pos |= pco_ref_is_reg(g->srcs.s[k]) &&
                      pco_ref_get_reg_class(g->srcs.s[k]) ==
                         PCO_REG_CLASS_SPEC &&
                      (pco_ref_get_reg_index(g->srcs.s[k]) == PCO_SR_X_P ||
                       pco_ref_get_reg_index(g->srcs.s[k]) == PCO_SR_Y_P);
            /* 9.69: also as an instruction's own operand (GLES3.1
             * separate_shader.random: alu source x_p) */
            for (unsigned p = 0; p < ARRAY_SIZE(g->instrs); p++) {
               if (!g->instrs[p])
                  continue;
               pco_foreach_instr_src (ps, g->instrs[p])
                  pos |= pco_ref_is_reg(*ps) &&
                         pco_ref_get_reg_class(*ps) == PCO_REG_CLASS_SPEC &&
                         (pco_ref_get_reg_index(*ps) == PCO_SR_X_P ||
                          pco_ref_get_reg_index(*ps) == PCO_SR_Y_P);
            }
         }
   if (pos) {
      e->pos_reg = e->nscratch;
      e->nscratch += 2;
      e->max_temp = MAX2(e->max_temp, e->nscratch);
   }
   /* G4P_FSSTGUARD=5: the coverage for the stores' guard, two registers
    * (when they fit below r32) */
   if (apple_fsst_variant(e) == 5 && apple_shader_has_fs_store(shader) &&
       e->nscratch + 2 <= APPLE_MAX_REG + 1) {
      e->cov_reg = e->nscratch;
      e->nscratch += 2;
      e->max_temp = MAX2(e->max_temp, e->nscratch);
   }
}

static bool encode_ir_apple(pco_ctx *ctx, pco_shader *shader, bool b1, bool force_mem, bool *past_regs);

/*
 * the shader's immediates (apple_imm_stash) readable as constant registers while it is encoded.
 * 2026-12-21 (G4P_CSBANK1=1): compute programs first with their temporaries in bank 1 (as iOS's compute kernels:
 * fma:8 keeps 25 of its 32 accumulators there, addressed directly up to r56); a program a bank-1 form refuses
 * (threadgroup memory, atomics, barriers, samples, memory homes) is encoded again as before.
 */
void pco_encode_ir_apple(pco_ctx *ctx, pco_shader *shader)
{
   const pco_shader *prev = pco_apple_imm_shader;
   pco_apple_imm_shader = shader;
   bool done = false;
   if (shader->stage == MESA_SHADER_COMPUTE && g4p_csbank1() && !pco_apple_no_b1 && !shader->data.common.apple_stub) {
      const pco_data saved = shader->data;
      char refusal[sizeof(pco_apple_refusal)];
      memcpy(refusal, pco_apple_refusal, sizeof(refusal));
      pco_apple_refusal[0] = 0;
      if (!encode_ir_apple(ctx, shader, true, false, NULL)) {
         done = true;
         memcpy(pco_apple_refusal, refusal, sizeof(refusal));
      } else {
         if (g4p_opt(REGDBG))
            mesa_loge("pco/apple: compute in bank 1 refused (%s): bank 3", pco_apple_refusal);
         memcpy(pco_apple_refusal, refusal, sizeof(refusal));
         shader->data = saved;
         shader->data.common.apple_b1_refused = true;
         util_dynarray_clear(&shader->binary);
      }
   }
   /*
    * 2026-12-21: register allocation for bank 1 gave up (its budget, the low class: robustness2 sampled_image
    * samples_4 comp): the pipeline compiles it again for bank 3 (pco_apple_no_b1), as for a bank-1 refusal
    */
   if (shader->stage == MESA_SHADER_COMPUTE && g4p_csbank1() && !pco_apple_no_b1 && shader->data.common.apple_stub)
      shader->data.common.apple_b1_refused = true;
   if (!done) {
      /*
       * 2026-12-23: the homes fitted below r127, a register borrowed for a group and saved above them did not (86 homes
       * from r42: r128; GLES3.1 opaque_type_indexing tessellation_control.sampler2darrayshadow). Known only once
       * encoded: a compute program is then encoded again with the homes past the ceiling in memory.
       * G4P_NOMEMRETRY=1: refused.
       */
      const pco_data saved = shader->data;
      char refusal[sizeof(pco_apple_refusal)];
      memcpy(refusal, pco_apple_refusal, sizeof(refusal));
      bool past_regs = false;
      if (encode_ir_apple(ctx, shader, false, false, g4p_opt(NOMEMRETRY) ? NULL : &past_regs) && past_regs) {
         shader->data = saved;
         memcpy(pco_apple_refusal, refusal, sizeof(refusal));
         util_dynarray_clear(&shader->binary);
         encode_ir_apple(ctx, shader, false, true, NULL);
      }
   }
   pco_apple_imm_shader = prev;
}

/*
 * false: encoded; true: refused (the stand-in written). @force_mem: compute homes past the register ceiling in memory
 * even if they fit; @past_regs: set (and nothing logged) when the refusal was registers past r127 and memory homes may avoid it.
 */
static bool encode_ir_apple(pco_ctx *ctx, pco_shader *shader, bool b1, bool force_mem, bool *past_regs)
{
   struct apple_enc e = { .buf = &shader->binary,
                          .shader = shader,
                          .cs = shader->stage == MESA_SHADER_COMPUTE,
                          .b1 = shader->stage == MESA_SHADER_FRAGMENT || (b1 && shader->stage == MESA_SHADER_COMPUTE),
                          .disc_src = ~0U,
                          .cs_lid = CS_LID };
   unsigned mask_at = 0;
   shader->data.common.apple_spill_group_bytes = 0;
   if (shader->data.common.apple_stub) {
      /* register allocation gave up (pco_ra.c): ungrouped IR, the stand-in only
       */
      e.failed = true;
      goto stand_in;
   }
   regs_count(shader, &e.nvtx, &e.nscratch);
   /* vertex inputs past pco_apple_vin_keep move above r31 (the prologue below);
    * the temporaries start after the kept */
   if (shader->stage == MESA_SHADER_VERTEX && e.nvtx > pco_apple_vin_keep) {
      e.vin_total = e.nvtx;
      e.nscratch = pco_apple_vin_keep + (e.nscratch - e.nvtx);
      e.nvtx = pco_apple_vin_keep;
   }
   apple_pixel_outputs(&e, shader);
   e.home_skip = g4p_opt(HOMESKIP) ? atoi(g4p_opt(HOMESKIP)) : 0;
   /*
    * 2026-12-01: compute homes that do not fit the registers go to memory
    * (mapped again below, once the registers left above the scratch are known).
    * 81 homes + 38 memory words hung robustness2 on the phone (2026-12-01);
    * with the register ceiling below r64 and the long-job deadline (2026-12-02)
    * default: on the phone robustness2 compute 11 -> 15 / 20 pass, no hang,
    * nothing lost. Only programs that were refused take memory homes.
    * G4P_NOMEMHOMES=1: refused as before. G4P_MEMHOMECAP=n (test): memory past
    * n home registers in every compute shader with homes (tools: compare
    * against the all-register encoding).
    */
   bool mem_homes = false;
   const bool mem_ok = e.cs && !g4p_opt(NOMEMHOMES) && !g4p_opt(NOHOMEREUSE);
   if (shader->data.common.spilled_temps && !g4p_opt(NOHOMEREUSE)) {
      if (mem_ok && (force_mem || g4p_opt(MEMHOMECAP) || pco_apple_tgbar_budget))
         mem_homes = true; /* 2026-12-18: the barrier's budget mode: every home in memory */
      else if (!apple_map_homes(&e, shader, PCO_APPLE_MAX_HOMES, false)) {
         if (mem_ok)
            mem_homes = true;
         else
            mesa_loge(
               "pco/apple: home reuse failed: more than %u values live above r31 at once",
               PCO_APPLE_MAX_HOMES);
      }
   }
   /* G4P_CSB3HOMES (experiment): a bank-1 compute program's register homes in bank 3 (apple_b3_home) */
   e.b3homes = e.cs && e.b1 && g4p_csb3homes() && shader->data.common.spilled_temps && e.home_mapped &&
               !mem_homes && e.nhomes <= CS_B3HOMES_MAX;
   /* allocated with bank 1's spill budget (48) but too many homes for bank 3: bank 3 instead (pco_apple_no_b1) */
   if (e.cs && e.b1 && g4p_csb3homes() && shader->data.common.spilled_temps && !e.b3homes) {
      apple_unsupported(&e, "bank-1 homes past bank 3", e.nhomes);
      e.failed = true;
      goto stand_in;
   }
   if (e.cs)
      apple_compute_layout(&e, shader);
   e.fs = shader->stage == MESA_SHADER_FRAGMENT;
   if (e.fs)
      apple_fragment_layout(&e, shader);
   if (shader->stage == MESA_SHADER_VERTEX) {
      /* the mask's register (its high half), as in fragment programs (iOS
       * vs-if, 9.50): ifs, loops and selects */
      {
         e.fs_mask = e.nscratch++;
         e.max_temp = MAX2(e.max_temp, e.nscratch);
      }
   }
   /* the ALU ring (blocks of 3), leaving 6 registers for per-group scratch
    * (selects / loads need 5, 9.58) */
   if (!e.cs && e.nscratch + 3 + 6 <= APPLE_MAX_REG + 1) {
      e.ring_base = e.nscratch;
      e.ring_blocks = MIN2(4, (APPLE_MAX_REG + 1 - 6 - e.nscratch) / 3);
      e.nscratch += 3 * e.ring_blocks;
   }
   /*
    * 2026-12-18: in the barrier's budget mode the spill address takes the two registers after the RA's, below r32
    * (the homes' place above r31 would cost the registers up to it)
    */
   const bool mem_low = e.cs && mem_homes && pco_apple_tgbar_budget;
   if (mem_low) {
      e.mem_base = e.nscratch;
      e.nscratch += 2;
      e.max_temp = MAX2(e.max_temp, e.nscratch);
   }
   /* scratch registers for constants: the first ones the shader does not use */
   const unsigned scratch = e.nscratch;
   e.grp_scratch = e.nscratch;
   /*
    * 9.65: per-group scratch past r31 (vertex inputs + RA temporaries + mask
    * fill r0..r31: glmark2 terrain.vert, 11 + 20
    * + 1) runs into the homes, which start at r32: they then start above the
    * scratch (6 for a group, up to 4 more in the sample / unpck paths)
    */
   /*
    * 2026-12-21: bank-1 compute temporaries and scratch reach past r31 without any home, and the registers borrowed
    * for a group are saved above the homes (apple_high_scratch: r32 + homes): those moved up too (GLES3.1 bitfield*
    * geometry: r31 saved in the live temporary r33, the emulation's compute job hung)
    */
   /* 2026-12-22: relocated vertex inputs start there as well, with or without homes */
   if ((shader->data.common.spilled_temps || (e.cs && e.b1) || e.vin_total) && e.grp_scratch + 10 > 32)
      e.home_skip = MAX2(e.home_skip, e.grp_scratch + 10 - 32);
   /*
    * 2026-12-23: the homes fitted 96 registers, but not above the scratch (home_skip): the last ones were past r127
    * (GLES3.1 opaque_type_indexing sampler2darrayshadow in evaluation shaders: "mbyp form")
    */
   if (mem_ok && !mem_homes && !e.b3homes && e.home_mapped && 32 + e.home_skip + e.nhomes > APPLE_NUM_TEMPS)
      mem_homes = true;
   if (mem_homes) {
      /*
       * 2026-12-01: the home registers left above the scratch, less the two for
       * the invocation's spill address and six for borrowed registers (saved
       * above the homes, apple_high_scratch); the rest of the homes in memory
       */
      /*
       * 2026-12-02: within r0..r63 by default. Every compute program verified
       * on the phone stays below r64 (GLES3.1 compute list: highest 64
       * registers, opaque_type_indexing samplercubeshadow); the four
       * robustness2 programs that hung (DEVICE_LOST) were the only ones past it
       * (81 homes from r39, the spill address in r120:r121, borrowed registers
       * to r127), while 18 memory words with the address in r34 passed. Whether
       * r64+ is not addressable by the 0x80 bit of the destination byte
       * (Apple's corpus sets that bit on ~14% of its destinations, the
       * disassembler reads it as a flag) or the instance allocation is limited
       * is open. G4P_MEMREGS=n: the register ceiling (128 = the 2026-12-01
       * layout).
       */
      const unsigned regmax =
         MIN2(g4p_opt(MEMREGS) ? (unsigned)atoi(g4p_opt(MEMREGS)) : 64u, 128u);
      e.mem_regmax = regmax;
      const pco_range *si = &shader->data.common.spill_info;
      unsigned cap = 32 + e.home_skip + 2 + 6 < regmax
                        ? regmax - (32 + e.home_skip + 2 + 6)
                        : 0;
      if (g4p_opt(MEMHOMECAP))
         cap = MIN2(cap, (unsigned)atoi(g4p_opt(MEMHOMECAP)));
      if (mem_low)
         cap = 0;
      if (si->count < 2 || si->start + 1 >= 256 ||
          !apple_map_homes(&e, shader, cap, true)) {
         mesa_loge(
            "pco/apple: home reuse failed: more than %u values live above r31 at once (memory homes: spill info "
            "%u+%u)",
            cap,
            si->start,
            si->count);
         e.failed = true;
      } else if (e.mem_slots && !mem_low) {
         e.mem_base = 32 + e.home_skip + e.nhomes;
         e.nhomes += 2;
         e.max_temp = MAX2(e.max_temp, e.mem_base + 2);
         if (g4p_opt(WSIDBG) || g4p_opt(REGDBG))
            mesa_loge(
               "pco/apple: compute: %u home registers from r%u, %u words in memory per invocation (address in r%u, "
               "ceiling r%u)",
               e.nhomes - 2,
               32 + e.home_skip,
               e.mem_slots,
               e.mem_base,
               regmax - 1);
      }
   }
   if (g4p_opt(REGDBG))
      mesa_loge(
         "pco/apple: stage %d: nvtx %u, ring %u x %u, group scratch from r%u, RA temps %u, homes from r%u",
         shader->stage,
         e.nvtx,
         e.ring_base,
         e.ring_blocks,
         e.nscratch,
         shader->data.common.temps,
         32 + e.home_skip);
   if (!e.cs && 32 + e.home_skip +
                      (e.home_mapped ? e.nhomes
                                     : MIN2(shader->data.common.spilled_temps,
                                            PCO_APPLE_MAX_HOMES)) >
                   128)
      mesa_loge("pco/apple: homes past r127 (from r%u)", 32 + e.home_skip);
   if (e.vin_total) { /* the relocated vertex inputs after the homes */
      e.vin_home = 32 + e.home_skip +
                   (e.home_mapped ? e.nhomes
                                  : MIN2(shader->data.common.spilled_temps,
                                         PCO_APPLE_MAX_HOMES));
      if (e.vin_home + e.vin_total - pco_apple_vin_keep > 128) {
         mesa_loge("pco/apple: relocated vertex inputs past r127");
         e.failed = true;
      }
      e.max_temp =
         MAX2(e.max_temp, e.vin_home + e.vin_total - pco_apple_vin_keep);
      if (g4p_opt(REGDBG))
         mesa_loge("pco/apple: vertex inputs %u..%u relocated to r%u..",
                   pco_apple_vin_keep,
                   e.vin_total - 1,
                   e.vin_home);
   }

   util_dynarray_init(&shader->binary, shader);
   if (e.pos_reg) {
      /*
       * the pixel position (iOS fs_uint4: `211c 6800`, wait: x / y in r0 / r1;
       * u2f with the 0x80 source flag)
       */
      const unsigned t = e.nscratch;
      e.max_temp = MAX2(e.max_temp, t + 1);
      EMIT(&e, 0x211c, 0x6800, A8_WAIT(0));
      EMIT(&e, 0x0199, apple_reg_word(&e, e.pos_reg), 0x8115, 0x0120, 0x0468);
      EMIT(&e,
           0x0199,
           apple_reg_word(&e, e.pos_reg + 1),
           0x8515,
           0x0120,
           0x0468);
      /* the raw value is the sample position in 1/16 pixels (pixel centre: 16 x
       * + 8, g4pgl G4PGL_FC, 9.60) */
      apple_enc_mov_imm(&e, apple_reg_word(&e, t), 0x3d800000);
      apple_enc_alu2(&e, apple_reg_word(&e, e.pos_reg), e.pos_reg, t, ALU_FMUL);
      apple_enc_alu2(&e,
                     apple_reg_word(&e, e.pos_reg + 1),
                     e.pos_reg + 1,
                     t,
                     ALU_FMUL);
   }
   if (e.cov_reg)
      /* the coverage (G4P_FSSTGUARD=5), wait */
      EMIT(&e, 0x8104, (uint16_t)(2 * e.cov_reg), A8_WAIT(0));
   /*
    * 2026-12-18: the tile load (`211c 2900 0200`, the pixel position's `211c 6800` form) writes r0 too: issued at the
    * first output read, it overwrote a live r0 with the first target's tile value (GLES3 draw_buffers_indexed
    * random.max_implementation_draw_buffers.12; g4pglmrt MRT_VARY=1 MRT_MASK=3:0010 MRT_NONE=1). Now first, as in
    * iOS's blend programs, but after the position / coverage reads: before them it lost 9 Vulkan renderpass
    * self_dep_* cases (a write to r0 right after the load spoils output 0: keeping r0 in a spare register around a
    * late load did the same). G4P_TILELDLATE=1: at the first read (old).
    */
   if (e.fs && !g4p_opt(TILELDLATE) && apple_fs_pixout_read_regs(shader)) {
      EMIT(&e,
           e.emit_word && !g4p_opt(TILELD2) ? (uint16_t)((e.emit_word & 0xf000) | 0x11c) : 0x211c,
           0x2900,
           0x0200,
           A8_WAIT(0));
      e.tile_loaded = true;
   }
   if (shader->stage == MESA_SHADER_FRAGMENT && !e.pos_reg && !e.cov_reg &&
       apple_enc_varying_passthrough(&e, shader)) {
      /* done */
   } else if (shader->stage != MESA_SHADER_VERTEX &&
              shader->stage != MESA_SHADER_FRAGMENT && !e.cs) {
      e.failed = true; /* other stages: not yet (quietly) */
   } else {
      if (e.cs && e.cs_frame) {
         /*
          * The dispatch pads this workgroup to whole 32-instance tasks
          * (pvr_compute_update_kernel_apple): iOS's frame masks the instances
          * from the count on (r0 >= count), tested with g4pframe (9.30):
          * prologue with the count as an immediate, mask push into register M
          * (inside the register window: patched below, once the program's
          * registers are known), pop at the end. No skip branch (its offset
          * reaches 255 bytes).
          */
         const unsigned count = apple_cs_size(shader);
         EMIT(&e,
              0x1181,
              0x0101 | (count & 0x3f) << 1,
              0x0120 | ((count >> 6) & 7) << 1 | ((count >> 10) & 1) << 4,
              0xacb7);
         mask_at = apple_enc_halfwords(&e) + 1;
         EMIT(&e, 0x01c8, 0, 0x0101, 0x0120, 0x46d1);
      }
      /*
       * the relocated vertex inputs, first: before any temporary (now in their
       * registers) is written. 9.69: inputs at r32 and above through the
       * extension-word form (the plain form's 5-bit field read them as r0:
       * found by tools/g4pisa/a8diff.py,
       * precision.matrixcompmult.lowp_vertex.mat4 with 34 input registers)
       */
      /*
       * 2026-11-28: from the top down (a memmove: the homes are above the
       * inputs and overlap those at r32+): upwards, input 12 went to vin_home =
       * r32 before input 32 was read there, so inputs 32.. read inputs 12..
       * (a8diff: GLES3 transform_feedback.* with 33+ input registers, o30 =
       * vi12 instead of vi32). G4P_VINUP=1: upwards.
       */
      if (g4p_opt(VINUP)) {
         for (unsigned i = pco_apple_vin_keep; e.vin_home && i < e.vin_total;
              i++)
            apple_enc_alu2_wide(
               &e,
               apple_reg_word(&e, e.vin_home + i - pco_apple_vin_keep),
               i,
               i,
               ALU_OR);
      } else {
         for (unsigned i = e.vin_total; e.vin_home && i-- > pco_apple_vin_keep;)
            apple_enc_alu2_wide(
               &e,
               apple_reg_word(&e, e.vin_home + i - pco_apple_vin_keep),
               i,
               i,
               ALU_OR);
      }
      if (e.cs) {
         /*
          * r5 = r0 | r0: the local index. G4P_CSBANK1: the inputs stay in bank 3 (the kick's DOUTW, the group ID
          * load), the copies go to the bank-1 temporaries (sources' bank bits set, the destination word bank 1)
          */
         EMIT(&e, 0x3199, e.b1 ? apple_reg_word(&e, e.cs_lid) : REG3(e.cs_lid), 0x0100, ALU_OR);
         /* r2..r4 = workgroup ID (8.74), wait */
         if (shader->data.cs.apple_wg3d) {
            /*
             * 2026-12-22: the grid kick's y / z (common dwords 1 / 2) as iOS loads them (B-compute-store1234
             * +0x1c79a4: `1516 0004`, `1516 010a 0002`, `1517 0106 0004`, `024d`): word 1 = 0x0100 (a third word
             * follows) | 2 x the register, word 2 = 2 x the dword; the last load 1517; wait group 1. (0x0300 | 2r
             * there, a bank-3 ALU destination word, loaded nothing.)
             */
            EMIT(&e, 0x1516, 0x0004);
            EMIT(&e, 0x1516, (uint16_t)(0x0100 | 2 * 3), 0x0002);
            EMIT(&e, 0x1517, (uint16_t)(0x0100 | 2 * 4), 0x0004);
            EMIT(&e, 0x024d);
            EMIT(&e, A8_WAIT(0));
         } else
            EMIT(&e, 0x1516, 0x0004, A8_WAIT(0));
         for (unsigned i = 0; i < 3; i++) {
            if (e.b1)
               EMIT(&e, 0x3199, apple_reg_word(&e, e.cs_lid + 1 + i), (uint16_t)((2 + i) << 2 | (0x01 | (2 + i) << 2) << 8), ALU_OR);
            else
               apple_enc_alu2(&e, REG3(e.cs_lid + 1 + i), 2 + i, 2 + i, ALU_OR);
         }
         if (e.mem_slots && e.b1)
            apple_unsupported(&e, "bank-1 spill frame", 0); /* REG3 words below */
         if (e.mem_slots && !e.b1 && shader->data.cs.apple_wg3d) {
            /* the frame is indexed by a linear group index: compiled again with a linear grid (pco_apple_no_wg3d) */
            shader->data.common.apple_wg3d_refused = true;
            apple_unsupported(&e, "spill frame with the 3-D group ID", 0);
         }
         if (e.mem_slots && !e.b1 && !e.failed) {
            /*
             * 2026-12-01: the invocation's spill words: base + group * group
             * bytes + local index * 4 slots (the dispatch is linear: the group
             * ID's x is the group's index, pvr_compute_update_kernel_apple; the
             * local index runs to the padded task size)
             */
            const unsigned sb = 4 * e.mem_slots,
                           gb = ALIGN_POT(apple_cs_size(shader), 32) * sb;
            const unsigned si = shader->data.common.spill_info.start;
            apple_enc_mov_imm(&e, REG3(0), gb);
            apple_enc_alu2(&e, REG3(0), e.cs_lid + 1, 0, ALU_IMUL);
            apple_enc_mov_imm(&e, REG3(1), sb);
            apple_enc_alu2(&e, REG3(1), e.cs_lid, 1, ALU_IMUL);
            apple_enc_alu2(&e, REG3(0), 0, 1, ALU_IADD);
            apple_enc_shared_move(&e, REG3(1), si);
            apple_enc_alu2(&e, REG3(0), 0, 1, ALU_IADD);
            apple_enc_shared_move(&e, REG3(1), si + 1);
            apple_enc_alu2(&e, REG3(e.mem_base), 0, 0, ALU_OR);
            apple_enc_alu2(&e, REG3(e.mem_base + 1), 1, 1, ALU_OR);
            shader->data.common.apple_spill_group_bytes = gb;
         }
      }
      pco_foreach_func_in_shader (func, shader) {
         if (func->type != PCO_FUNC_TYPE_ENTRYPOINT) {
            apple_unsupported(&e, "function type", func->type);
            break;
         }
         shader->data.common.entry_offset = 0;
         func->enc_offset = 0;
         if (e.cs || e.fs || shader->stage == MESA_SHADER_VERTEX) {
            apple_enc_cf_list(&e, &func->body, scratch, 0);
            /* straight-line FMA runs (outside loops): interleaved for latency, banks apart (G4P_FMAORD=0: off) */
            if (!e.failed && (!g4p_opt(FMAORD) || strcmp(g4p_opt(FMAORD), "0")))
               apple_fma_reorder(&e, false, ~0u, 0);
            e.fma_n = 0;
         } else {
            pco_foreach_block_in_func (block, func) {
               e.kmask = 0; /* known constants hold within a block only */
               e.kvirt = 0;
               pco_foreach_igrp_in_block (igrp, block) {
                  apple_enc_igrp(&e, igrp, scratch);
                  if (e.failed)
                     break;
               }
            }
         }
      }
   }
   if (e.cs && !e.failed && mask_at) {
      /* reserved before the groups' scratch registers */
      const unsigned m = e.cs_mask;
      ((uint16_t *)shader->binary.data)[mask_at] = e.b1 ? CSMW1(&e, m) : REG3(m);
      if (e.b1)
         EMIT(&e, 0x01c8, CSMW1(&e, m), (uint16_t)(0x0180 | 4 * m), 0x46d2); /* pop the mask (bank 1: W0 bit 13 clear) */
      else
         EMIT(&e, 0x21c8, REG3(m), 0x0180 | 4 * m, 0x46d2); /* pop the mask */
   }
   if (e.cs && !e.failed) {
      /* the end word at a 64-byte boundary (8.62; no frame needed: g4pframe) */
      apple_enc_jump_to_block_end(&e);
      EMIT(&e, A8_END);
   }
stand_in:
   if (e.failed) {
      apple_emit_stand_in(shader, &e);
      return true;
   }
   /*
    * 2026-12-02: a program with memory homes that still ended above its
    * register ceiling (borrowed or scratch registers past the reserve) is
    * refused rather than run (the robustness2 hang)
    */
   if (e.cs && e.mem_slots && e.mem_regmax && e.max_temp > e.mem_regmax) {
      mesa_loge(
         "pco/apple: compute with memory homes uses %u registers, over the ceiling of %u (G4P_MEMREGS)",
         e.max_temp,
         e.mem_regmax);
      e.failed = true;
      goto stand_in;
   }
   /*
    * 2026-12-18: a workgroup with Apple's barrier (more than one task) runs only if all its tasks' registers fit at
    * once: tasks x registers per instance (in the kick's units of 4) <= 128. Measured on the phone with G4P_CSTEMPSMIN:
    * 4 tasks pass at 32 registers and hang (sleeping tasks wait for ones that never start) at 36; 2 tasks pass at 64,
    * hang at 68 (GLES3.1 inter_invocation ssbo_alias_overwrite: 56 registers, 4 tasks). Refused here; the pipeline
    * is compiled again without the barrier (pvr_arch_pipeline.c). G4P_TGBARNOBUDGET=1: not checked.
    */
   if (e.cs && shader->data.cs.apple_tgbar_kick && shader->data.cs.apple_tgbar_tasks > 1 &&
       !g4p_opt(TGBARNOBUDGET)) {
      const unsigned regs = ALIGN_POT(MAX2(shader->data.common.temps, e.max_temp), 4);
      if (regs * shader->data.cs.apple_tgbar_tasks > 128) {
         mesa_logw("pco/apple: barrier workgroup of %u tasks with %u registers each, over the budget of 128",
                   shader->data.cs.apple_tgbar_tasks, regs);
         shader->data.common.apple_tgbar_budget_refusal = true; /* the retries with fewer temporaries first */
         e.failed = true;
         goto stand_in;
      }
   }
   /*
    * 2026-12-23: more registers than the hardware has (92 homes from r36 plus a sample's saved registers: 131) hung the
    * GPU (GLES3.1 opaque_type_indexing dynamically_uniform.geometry.sampler2dshadow): refused, the retries have fewer
    * temporaries
    */
   if (e.max_temp > APPLE_NUM_TEMPS) {
      if (past_regs && mem_ok && shader->data.common.spilled_temps && !e.mem_slots) {
         *past_regs = true; /* not logged: encoded again */
         e.failed = true;
      } else {
         apple_unsupported(&e, "registers past r127", e.max_temp);
      }
      goto stand_in;
   }
   /* the registers the program uses, for the USC allocation */
   shader->data.common.temps = MAX2(shader->data.common.temps, e.max_temp);
   shader->data.common.apple_b1_regs = e.cs && e.b1 ? MAX2(e.max_temp, 8u) : 0;
   shader->data.common.apple_b3_regs = e.b3homes ? CS_B3HOME + e.nhomes : 0;
   if (g4p_opt(MINTEMPS) && shader->stage == MESA_SHADER_FRAGMENT &&
       !shader->is_internal) /* experiment: pad the allocation */
      shader->data.common.temps =
         MAX2(shader->data.common.temps, (unsigned)atoi(g4p_opt(MINTEMPS)));
   if (g4p_opt(REGDBG))
      mesa_loge("pco/apple: stage %d uses %u registers (highest home r%u)",
                shader->stage,
                shader->data.common.temps,
                e.home_mapped ? 31 + e.nhomes : 0);
   /* fragment shaders: with 0 temporaries the pixel task does not run; iOS's
    * kicks allocate 8 (9.27) */
   if (shader->stage == MESA_SHADER_FRAGMENT)
      shader->data.common.temps = MAX2(shader->data.common.temps, 8);
   while (shader->binary.size % 64)
      util_dynarray_append_typed(&shader->binary, uint16_t, 0x0000);

   if (g4p_opt(CODEDUMP))
      apple_code_dump(shader, &e, g4p_opt(CODEDUMP));

   if (pco_should_print_binary(shader))
      pco_print_binary(shader, stdout, "after Apple encoding");
   return false;
}
