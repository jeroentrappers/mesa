/*
 * Copyright © 2026 Jeroen Trappers
 * SPDX-License-Identifier: MIT
 *
 * A8 encoder (pco_apple_priv.h): shared memory, its atomics and the workgroup
 * barrier.
 */

#include "pco_apple_priv.h"

/*
 * Threadgroup-memory address scale: the doublings of a word index. Ours: the
 * byte offset (index * 4, 2). Apple's compiler addresses in 16-bit units (iOS
 * 2026-11-30, c30-a4-tgatomic: (U2 + 4 * (l & 3)) >> 1 into the address half;
 * xtra-cs-tgaddr: 2 * index + base), so ours touches twice the memory Apple's
 * does (the same words for every access of a program, so results agree while
 * the allocation holds). G4P_SHMX2=1: Apple's scale (index * 2); G4P_SHMDW=1:
 * the index itself (probe). 2026-12-02: Apple's scale is the default. The byte
 * scale ran past the allocation (the threadgroup memory the kick sizes from the
 * shared words, usc_common_size): on the phone a 32-word probe (t[l] = 5 l + 1;
 * barrier; o[l] = t[(l + 19) % 32]) read garbage for the words t[24..31] by
 * default, all 32 right with G4P_SHMX2=1, and memory_model write_after_read ...
 * payload_local.image.guard_nonlocal.workgroup hung by default, passed with it.
 * Every threadgroup access (load, store, the LL / SC atomics) takes its address
 * from here. G4P_SHMX4=1: the byte scale as before.
 */
unsigned apple_shm_doublings(void)
{
   return g4p_opt(SHMDW) ? 0 : g4p_opt(SHMX4) ? 2 : 1;
}

/* whether a shader holds a shared-memory atomic group (pco's iadd32 / xchg /
 * cmpxchg / min / max / logical .atomic) */
bool apple_shader_has_shared_atomic(pco_shader *shader)
{
   pco_foreach_func_in_shader (f, shader) {
      pco_foreach_igrp_in_func (igrp, f) {
         if (igrp->hdr.atom)
            return true;
      }
   }
   return false;
}

/*
 * 2026-12-01: the register holding an index register's value (idx_val: a
 * scratch copy made by the group that wrote the index register) is the group's
 * first scratch register again in the group that uses it (scratch restarts at
 * cs_scratch every group): the address computation's `mov a, off` overwrote it,
 * so every computed shared offset was off * 4 (a8diff, VK compute with s[j] at
 * a computed j). Keep scratch allocation of this group above it.
 */
void apple_shm_keep_idx(struct apple_enc *e, pco_ref m)
{
   if (!pco_ref_is_idx_reg(m))
      return;
   const unsigned ir = e->idx_val[m.idx_reg.num & 1];
   if (ir && ir - 1 >= e->nscratch && ir - 1 <= APPLE_MAX_REG) {
      e->nscratch = ir;
      e->max_temp = MAX2(e->max_temp, ir);
   }
}

/*
 * A threadgroup-memory byte offset in a fresh scratch register for a shared
 * (coefficient) reference: cf<n> or cf<idx + n>, as the shared load / store
 * (PCO_OP_MBYP) computes it. ~0 when not encodable.
 */
static unsigned enc_shm_addr(struct apple_enc *e, pco_ref m)
{
   const unsigned sh0 = e->shader->data.cs.shmem.start;
   const bool ix = pco_ref_is_idx_reg(m);
   const unsigned off = ix ? m.idx_reg.offset : pco_ref_get_reg_index(m);
   const unsigned ir = ix ? e->idx_val[m.idx_reg.num & 1] : 0;

   if (off < sh0 || (ix && !ir))
      return ~0U;
   const unsigned a = apple_new_scratch(e);
   if (e->failed || a > APPLE_MAX_REG)
      return ~0U;
   apple_enc_mov_imm(e, REG(a), off - sh0);
   if (ix)
      apple_enc_alu2(e, REG(a), a, ir - 1, ALU_IADD);
   for (unsigned k = 0; k < apple_shm_doublings(); k++)
      apple_enc_alu2(e, REG(a), a, a, ALU_IADD);
   return a;
}

static bool is_shm_ref(struct apple_enc *e, pco_ref r)
{
   return (pco_ref_is_reg(r) || pco_ref_is_idx_reg(r)) &&
          pco_ref_get_reg_class(r) == PCO_REG_CLASS_COEFF &&
          e->shader->data.cs.shmem.count;
}

/*
 * 2026-12-01: a 32-bit threadgroup (shared) memory atomic in compute, Apple's
 * A8 form (iOS capture gfx-20261130-105349,
 * c30-a4-tgatomic-{add,min,max,xchg,cmpxchg}-*, all correct on iOS): a
 * load-linked / store-conditional retry loop on the threadgroup-memory access
 * words. push    21c8 m m 86d0                                (a loop level) L:
 * LL   1515 (0x0500 | 2 o) (0x4000 | h)   024d      (o = [h], h = the address
 * half register; 0x4000 exclusive) op      n = f(o, value) (iadd / and / or /
 * xor / umin.. / select) SC      1514 (0x0500 | 2 n) (0xc000 | h) (store n to
 * [h] if the reservation holds; 0x8000 store) 042f (Apple's word after every
 * SC: the SC outcome -> predicate) 21c8 m m a6d7 (the lanes whose SC took leave
 * the loop) 004d jump back to L while any lane is active (0101), pop 21c8 m m
 * 86d2. The address is the same half-register offset our shared load / store
 * use (h = 2 a: the low half of a, which holds the byte offset). Apple also
 * spins a lane-dependent back-off (counter, `000f`, up to 64 rounds) between
 * attempts: left out (progress needs only one SC per address per round); pco's
 * group layouts (pco_map.py): old value -> the TEMP destination, memory -> the
 * COEFF destination / source.
 */
bool apple_enc_shared_atomic_group(struct apple_enc *e, pco_igrp *igrp)
{
   const pco_instr *p0 = igrp->instrs[PCO_OP_PHASE_0],
                   *p1 = igrp->instrs[PCO_OP_PHASE_1];
   const pco_instr *tst = igrp->instrs[PCO_OP_PHASE_2_TST];
   enum {
      A_ADD,
      A_AND,
      A_OR,
      A_XOR,
      A_XCHG,
      A_UMIN,
      A_UMAX,
      A_IMIN,
      A_IMAX,
      A_CMPXCHG
   } kind;
   pco_ref vref = pco_ref_null(), sref = pco_ref_null(), shm = pco_ref_null(),
           dref = pco_ref_null();

   if (!e->cs || !e->cs_frame || igrp->hdr.rpt > 1 || igrp->hdr.end || !p0)
      return false;
   for (unsigned i = 0; i < 4; i++) {
      if (is_shm_ref(e, igrp->srcs.s[i])) {
         shm = igrp->srcs.s[i];
         break;
      }
   }
   for (unsigned i = 0; i < 2; i++) {
      if (!is_shm_ref(e, igrp->dests.w[i]))
         dref = igrp->dests.w[i];
   }
   if (pco_ref_is_null(shm))
      return false;
   if (p0->op == PCO_OP_IMADD32) {
      kind = A_ADD;
      vref = apple_group_src(igrp, p0->src[2]);
   } else if (p0->op == PCO_OP_BBYP0S1 && p1 && p1->op == PCO_OP_LOGICAL) {
      switch (pco_instr_get_mod(p1, PCO_OP_MOD_LOGIOP)) {
      case PCO_LOGIOP_AND:
         kind = A_AND;
         break;
      case PCO_LOGIOP_OR:
         kind = A_OR;
         break;
      case PCO_LOGIOP_XOR:
         kind = A_XOR;
         break;
      default:
         return false;
      }
      vref = apple_group_src(igrp, p1->src[3]);
   } else if (p0->op == PCO_OP_MBYP && tst && tst->op == PCO_OP_TST) {
      const bool s = pco_instr_get_mod(tst, PCO_OP_MOD_TST_TYPE_MAIN) ==
                     PCO_TST_TYPE_MAIN_S32;
      if (!s && pco_instr_get_mod(tst, PCO_OP_MOD_TST_TYPE_MAIN) !=
                   PCO_TST_TYPE_MAIN_U32)
         return false;
      switch (pco_instr_get_mod(tst, PCO_OP_MOD_TST_OP_MAIN)) {
      case PCO_TST_OP_MAIN_LESS:
         kind = s ? A_IMIN : A_UMIN;
         break;
      case PCO_TST_OP_MAIN_GREATER:
         kind = s ? A_IMAX : A_UMAX;
         break;
      case PCO_TST_OP_MAIN_EQUAL:
         kind = A_CMPXCHG;
         sref = igrp->srcs.s[1];
         break;
      default:
         return false;
      }
      vref = apple_group_src(igrp, p0->src[0]);
   } else if (p0->op == PCO_OP_MBYP && p1 && p1->op == PCO_OP_MBYP && !tst) {
      kind = A_XCHG;
      vref = apple_group_src(igrp, p0->src[0]);
   } else {
      return false;
   }

   const unsigned m = e->cs_scratch - 1;
   apple_shm_keep_idx(e, shm);
   const unsigned v = apple_int_src(e, vref);
   const unsigned sw = kind == A_CMPXCHG ? apple_int_src(e, sref) : 0;
   const unsigned a = enc_shm_addr(e, shm);
   const unsigned o = apple_new_scratch(e), n = apple_new_scratch(e);
   unsigned t = ~0U, ones = ~0U;
   if (kind == A_CMPXCHG) {
      t = apple_new_scratch(e);
      ones = apple_new_scratch(e);
   }
   const unsigned d = pco_ref_is_null(dref) ? ~0U : apple_hw_reg(e, dref);
   if (e->failed || v > APPLE_MAX_REG || sw > APPLE_MAX_REG ||
       a > APPLE_MAX_REG || o > APPLE_MAX_REG || n > APPLE_MAX_REG ||
       (kind == A_CMPXCHG && (t > APPLE_MAX_REG || ones > APPLE_MAX_REG)) ||
       (d != ~0U && d > APPLE_MAX_REG))
      return false;
   if (kind == A_CMPXCHG)
      apple_enc_mov_imm(e, REG(ones), 0xffffffffu);

   EMIT(e, 0x21c8, REG(m), (uint16_t)(0x0100 | m << 2), 0x86d0);
   const unsigned start = apple_enc_halfwords(e);
   EMIT(e,
        0x1515,
        (uint16_t)(0x0500 | 2 * o),
        (uint16_t)(0x4000 | 2 * a),
        A8_WAIT(1));
   switch (kind) {
   case A_ADD:
      apple_enc_alu2(e, REG(n), o, v, ALU_IADD);
      break;
   case A_AND:
      apple_enc_alu2(e, REG(n), o, v, ALU_AND);
      break;
   case A_OR:
      apple_enc_alu2(e, REG(n), o, v, ALU_OR);
      break;
   case A_XOR:
      apple_enc_alu2(e, REG(n), o, v, ALU_XOR);
      break;
   case A_XCHG:
      apple_enc_alu2(e, REG(n), v, v, ALU_OR);
      break;
   case A_UMIN:
   case A_UMAX:
   case A_IMIN:
   case A_IMAX: {
      /* Apple: `3199 n (o | v) 21b2 0008` (umin; umax 21b3), the signed pair
       * 21ba / 21bb (apple_enc_minmax_group) */
      static const uint16_t mm[] = { [A_UMIN] = 0x21b2,
                                     [A_UMAX] = 0x21b3,
                                     [A_IMIN] = 0x21ba,
                                     [A_IMAX] = 0x21bb };
      EMIT(e,
           0x3199,
           REG(n),
           (uint16_t)(o << 2 | (0x01 | v << 2) << 8),
           mm[kind],
           0x0008);
      break;
   }
   case A_CMPXCHG:
      /*
       * n = o == cmp ? swap : o, branch-free from proven ops (Apple's one-word
       * select `399a n (cmp | o) swap 20bd` is not used): t = min_u(o ^ cmp, 1)
       * - 1 (all ones where equal), n = o ^ ((o ^ swap) & t). The SC runs for
       * every lane (a strong compare-exchange, as Apple's).
       */
      apple_enc_alu2(e, REG(t), o, v, ALU_XOR);
      apple_enc_mov_imm(e, REG(n), 1);
      EMIT(e,
           0x3199,
           REG(t),
           (uint16_t)(t << 2 | (0x01 | n << 2) << 8),
           0x21b2,
           0x0008);
      apple_enc_alu2(e, REG(t), t, ones, ALU_IADD);
      apple_enc_alu2(e, REG(n), o, sw, ALU_XOR);
      apple_enc_alu2(e, REG(n), n, t, ALU_AND);
      apple_enc_alu2(e, REG(n), n, o, ALU_XOR);
      break;
   }
   EMIT(e, 0x1514, (uint16_t)(0x0500 | 2 * n), (uint16_t)(0xc000 | 2 * a));
   EMIT(e, 0x042f);
   EMIT(e, 0x21c8, REG(m), (uint16_t)(0x0100 | m << 2), 0xa6d7);
   EMIT(e, A8_WAIT(0));
   apple_enc_jump_back(e, start);
   EMIT(e, 0x21c8, REG(m), (uint16_t)(0x0100 | m << 2), 0x86d2);
   if (d != ~0U) {
      apple_enc_alu2(e, REG(d), o, o, ALU_OR);
      e->max_temp = MAX2(e->max_temp, d + 1);
   }
   e->kmask = 0;
   return !e->failed;
}

/* the Apple workgroup-barrier markers (pco_nir_sync.c: a mutex op of the
 * barrier id) in a shader */
unsigned apple_shader_tgbarriers(pco_shader *shader)
{
   unsigned n = 0;
   pco_foreach_func_in_shader (f, shader) {
      pco_foreach_igrp_in_func (igrp, f) {
         for (unsigned p = 0; p < _PCO_OP_PHASE_COUNT; p++) {
            const pco_instr *in = igrp->instrs[p];
            n += in && in->op == PCO_OP_MUTEX && pco_ref_is_imm(in->src[0]) &&
                 pco_ref_get_imm(in->src[0]) == PCO_MUTEX_ID_BARRIER;
         }
      }
   }
   return n;
}

/*
 * 2026-12-02: Apple's A8 workgroup barrier (G4P_TGBARRIER=1), word for word
 * from Apple's compiler output (iOS capture gfx-20261130-105349:
 * c30-a3-barrier-32 / -256 and reduce-64 / -256 (two barriers, one in a loop),
 * xtra-cs-barrier64 / 128, every tgatomic kernel; the same structure as
 * brkosebay's A9 g5p_barrier.h, MIT, whose word formulas these are). The
 * barrier word is a 32-bit word in the common store (the `1516` load family,
 * address in 16-bit units; `1516 0004` reads the workgroup ID the kick DOUTWs
 * there): low half the tasks arrived, high half the generation. iOS's kick for
 * these kernels DOUTWs a 64-bit zero into common dwords 0..1 (data 0x90000002)
 * instead of the workgroup ID (pvr_compute_update_kernel_apple,
 * pco_cs_data.apple_tgbar_kick). One lane per task (0182: lane == 0) arrives:
 *         (T = tasks - 1: Apple loads it from a driver uniform, `0d16 8106
 * 0008`; here an immediate) 1181 (0101 | T << 9) 0120 a5bd 0070          T ==
 * 0? 0120 -> skip                                 (one task: nothing to wait
 * for) 0182 0101 0120 0121 0110 a1bd 00b0           lane == 0 21c8 m m 86d1
 * push LL:   1516 (0100 | 2r) (4000 | a)  004d            r = [a], load-linked
 *         398a (0300 | 2r) (017f | T << 9) 71fe (0100 | r << 2) 3fbd 0058 r.lo
 * == T ? 0xffff : r.lo 1189 (0300 | 2r) (0103 | r << 10) 0120 0ea1  r += 1 (the
 * last: count 0, generation + 1) 21a8 (0300 | 2r + 1) (0102 | r << 2) 06c5 1516
 * (0100 | 2r) (c000 | a)  004d            store-conditional 0161 -> LL (the SC
 * failed) 1181 (0101 | r << 10) 0120 a5bd 0070         r.lo == 0: the last to
 * arrive (N << 11) | 042f                             wake the tasks sleeping
 * on barrier N 0120 -> pop spin: (N << 11) | 000f sleep on barrier N 0d16 (0100
 * | T) (a + 1)  004d                T = the generation (16-bit load of the high
 * half) 3181 (0100 | T << 9 | (2r + 1) << 1) acbd    still the old one? 0121 ->
 * spin pop:  21c8 m m 86d2 skip: 004d N: Apple numbers a program's barriers
 * down to 1, wrapping in 1..15 (brkosebay, A9 b30..b70; A8 reduce-256: 2, 1).
 * T and r are two scratch registers (T, r: 16-bit register halves in the
 * formulas). a: the barrier word's half index (0 for kick form 1, 4 = dword 2
 * for form 2, Apple's xtra-cs-tgaddr / corpus tgmem address).
 */
bool apple_enc_tgbarrier(struct apple_enc *e)
{
   const unsigned tasks = e->shader->data.cs.apple_tgbar_tasks,
                  form = e->shader->data.cs.apple_tgbar_kick;
   const unsigned m = e->cs_scratch - 1;

   if (!e->cs || !e->cs_frame || !tasks || tasks > 32 ||
       (form != 1 && form != 2))
      return false;
   /* not reached (pco removes barriers of one task), but harmless: lanes of a
    * task run together */
   if (tasks == 1)
      return true;
   if (g4p_opt(TGBARPROBE)) {
      /*
       * 2026-12-02: a probe that cannot hang (no loop, no sleep): lane 0 of
       * each task makes one LL / SC arrival on the barrier word, then reads the
       * word back (plain 1516 load, as Apple's msread kernel), and stores what
       * it saw into the program's threadgroup memory at index lid (the LL
       * value), lid + 1 (the value read right after the SC) and lid + 2 (read
       * again after G4P_TGBARPROBE more reads: did the other task arrive
       * meanwhile?), lid = its local index (32 x task). The shader reads them
       * back after the "barrier" (cs-v3 bartrace.comp).
       */
      const unsigned pr = apple_new_scratch(e), ps = apple_new_scratch(e),
                     pq = apple_new_scratch(e), px = apple_new_scratch(e),
                     py = apple_new_scratch(e);
      const unsigned a = form == 2 ? 4 : 0;
      if (e->failed || py > APPLE_MAX_REG)
         return false;
      EMIT(e, A8_WAIT(0));
      EMIT(e, 0x0182, 0x0101, 0x0120, 0x0121, 0x0110, 0xa1bd, 0x00b0);
      EMIT(e, 0x21c8, REG(m), (uint16_t)(0x0100 | m << 2), 0x86d1);
      EMIT(e, 0x1516, (uint16_t)(0x0100 | 2 * pr), (uint16_t)(0x4000 | a));
      EMIT(e, A8_WAIT(0));
      apple_enc_alu2(e, REG(ps), pr, pr, ALU_OR);
      EMIT(e,
           0x1189,
           (uint16_t)(0x0300 | 2 * pr),
           (uint16_t)(0x0103 | pr << 10),
           0x0120,
           0x0ea1);
      EMIT(e, 0x1516, (uint16_t)(0x0100 | 2 * pr), (uint16_t)(0xc000 | a));
      EMIT(e, A8_WAIT(0));
      EMIT(e, 0x1516, (uint16_t)(0x0100 | 2 * pq), (uint16_t)a);
      EMIT(e, A8_WAIT(0));
      apple_enc_alu2(e, REG(px), CS_LID, CS_LID, ALU_OR);
      /* cs-v4: the shader's t[] starts after the reserved words
       * (pco_nir_sync.c) */
      if (!g4p_opt(TGBARNORESV)) {
         apple_enc_mov_imm(e, REG(py), form == 2 ? 4 : 2);
         apple_enc_alu2(e, REG(px), px, py, ALU_IADD);
      }
      for (unsigned k = 0; k < apple_shm_doublings(); k++)
         apple_enc_alu2(e, REG(px), px, px, ALU_IADD);
      EMIT(e,
           0x1514,
           (uint16_t)(0x0500 | 2 * ps),
           (uint16_t)(0x8000 | 2 * px),
           A8_WAIT(0));
      apple_enc_mov_imm(e, REG(py), 1u << apple_shm_doublings());
      apple_enc_alu2(e, REG(px), px, py, ALU_IADD);
      EMIT(e,
           0x1514,
           (uint16_t)(0x0500 | 2 * pq),
           (uint16_t)(0x8000 | 2 * px),
           A8_WAIT(0));
      /* then G4P_TGBARPROBE more plain reads in a row (no branch), the last one
       * stored at lid + 2 */
      const unsigned nrd = MIN2((unsigned)atoi(g4p_opt(TGBARPROBE)), 512);
      for (unsigned k = 0; k < nrd; k++) {
         EMIT(e, 0x1516, (uint16_t)(0x0100 | 2 * pq), (uint16_t)a);
         EMIT(e, A8_WAIT(0));
      }
      apple_enc_alu2(e, REG(px), px, py, ALU_IADD);
      EMIT(e,
           0x1514,
           (uint16_t)(0x0500 | 2 * pq),
           (uint16_t)(0x8000 | 2 * px),
           A8_WAIT(0));
      EMIT(e, 0x21c8, REG(m), (uint16_t)(0x0100 | m << 2), 0x86d2);
      e->kmask = 0;
      return !e->failed;
   }
   const unsigned rl = apple_new_scratch(e), tl = apple_new_scratch(e);
   if (e->failed || rl > APPLE_MAX_REG || tl > APPLE_MAX_REG)
      return false;
   const unsigned rem = e->tgbar_left ? e->tgbar_left-- : 1;
   const unsigned N = ((rem - 1) % 15) + 1;
   const unsigned T = 2 * tl, r = rl, a = form == 2 ? 4 : 0;

   EMIT(e, A8_WAIT(0));
   apple_enc_mov_imm(e, REG(tl), tasks - 1);
   EMIT(e, 0x1181, (uint16_t)(0x0101 | T << 9), 0x0120, 0xa5bd, 0x0070);
   const unsigned skip = apple_enc_halfwords(e);
   apple_enc_jump_word(e, 0x0120, 0);
   EMIT(e, 0x0182, 0x0101, 0x0120, 0x0121, 0x0110, 0xa1bd, 0x00b0);
   EMIT(e, 0x21c8, REG(m), (uint16_t)(0x0100 | m << 2), 0x86d1);
   const unsigned ll = apple_enc_halfwords(e);
   EMIT(e, 0x1516, (uint16_t)(0x0100 | 2 * r), (uint16_t)(0x4000 | a));
   EMIT(e, A8_WAIT(0));
   EMIT(e,
        0x398a,
        (uint16_t)(0x0300 | 2 * r),
        (uint16_t)(0x017f | T << 9),
        0x71fe,
        (uint16_t)(0x0100 | r << 2),
        0x3fbd,
        0x0058);
   EMIT(e,
        0x1189,
        (uint16_t)(0x0300 | 2 * r),
        (uint16_t)(0x0103 | r << 10),
        0x0120,
        0x0ea1);
   EMIT(e,
        0x21a8,
        (uint16_t)(0x0300 | (2 * r + 1)),
        (uint16_t)(0x0102 | r << 2),
        0x06c5);
   EMIT(e, 0x1516, (uint16_t)(0x0100 | 2 * r), (uint16_t)(0xc000 | a));
   EMIT(e, A8_WAIT(0));
   apple_enc_jump_word(e,
                       0x0161,
                       2 * ((int32_t)ll - (int32_t)apple_enc_halfwords(e)));
   EMIT(e, 0x1181, (uint16_t)(0x0101 | r << 10), 0x0120, 0xa5bd, 0x0070);
   EMIT(e, (uint16_t)(N << 11 | 0x042f));
   const unsigned last = apple_enc_halfwords(e);
   apple_enc_jump_word(e, 0x0120, 0);
   const unsigned spin = apple_enc_halfwords(e);
   EMIT(e, (uint16_t)(N << 11 | 0x000f));
   EMIT(e, 0x0d16, (uint16_t)(0x0100 | T), (uint16_t)(a + 1));
   EMIT(e, A8_WAIT(0));
   EMIT(e, 0x3181, (uint16_t)(0x0100 | T << 9 | (2 * r + 1) << 1), 0xacbd);
   apple_enc_jump_word(e,
                       0x0121,
                       2 * ((int32_t)spin - (int32_t)apple_enc_halfwords(e)));
   const unsigned pop = apple_enc_halfwords(e);
   apple_enc_jump_patch(e, last, 2 * ((int32_t)pop - (int32_t)last));
   EMIT(e, 0x21c8, REG(m), (uint16_t)(0x0100 | m << 2), 0x86d2);
   apple_enc_jump_patch(e,
                        skip,
                        2 * ((int32_t)apple_enc_halfwords(e) - (int32_t)skip));
   EMIT(e, A8_WAIT(0));
   e->kmask = 0;
   return !e->failed;
}
