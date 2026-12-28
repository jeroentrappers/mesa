/*
 * Copyright © 2026 Jeroen Trappers
 * SPDX-License-Identifier: MIT
 *
 * A8 encoder (pco_apple_priv.h): moves, immediates and arithmetic: the ALU
 * forms, integer operations, min / max and selects.
 */

#include "pco_apple_priv.h"

static __thread bool movc_ft_set[2];
static __thread pco_ref movc_ft_ref[2];

static unsigned
movc_reg(struct apple_enc *e, pco_ref ref, bool zero, unsigned sc);
static bool enc_movc_group_inner(struct apple_enc *e, pco_igrp *igrp);

/*
 * r = imm, 32-bit immediate form (8.52); @dst is the destination operand word
 * (0x0300 | 2r: temporary, 0x0100 | 2r: pixel output, 16-bit indexed).
 */

void apple_enc_mov_imm(struct apple_enc *e, uint16_t dst, uint32_t imm)
{
   uint16_t w[8];
   unsigned n = 0;

   if (g4p_opt(MOVALU) && (dst & 0xfe00) == 0 && (dst & 0xff) / 2 < 32) {
      /* experiment (9.64): the immediate through ALU forms only: d = d ^ d; d =
       * imm | d */
      const unsigned r = (dst & 0xff) / 2;
      EMIT(e,
           A8_ALU2_W0(e->b1),
           dst,
           (uint16_t)(r << 2 | (0x01 | r << 2) << 8),
           0x00c6);
      apple_enc_alu_lit(e, dst, imm, r, 0x00ce, false);
      return;
   }

   w[n++] = 0x0198 | ((imm >> 9) & 1) << 13;
   w[n++] = dst;
   w[n++] = 0x0101 | (imm & 0x3f) << 1;
   w[n++] = 0x0120 | ((imm >> 6) & 7) << 1 | ((imm >> 10) & 1) << 4 |
            ((imm >> 14) & 3) << 6 | ((imm >> 11) & 7) << 12;
   if (imm >= 0x10000) {
      w[n - 1] |= 1 | ((imm >> 24) & 1) << 15;
      w[n++] = 0x0100 | ((imm >> 16) & 0xff) | ((imm >> 25) & 0x7f) << 9;
   }
   w[n++] = 0x0154;
   w[n++] = 0x0038;
   /* experiment (9.64): a wait after each immediate move */
   if (g4p_opt(MOVWAIT))
      w[n++] = A8_WAIT(0);
   apple_emit(e, w, n);
}

/*
 * a two-source ALU operation with a 32-bit literal as source A (Apple's form,
 * as brkosebay's binary_literal writes it): the immediate move's
 * split-immediate layout (apple_enc_mov_imm) with B in the move's source byte,
 * then (code | 01 << 8 | negate B 0x8000) 0070; header 01 fragment / 11 vertex
 * (B in our bank; header bit 5 is immediate bit 9)
 */
void apple_enc_alu_lit(struct apple_enc *e,
                       uint16_t dst,
                       uint32_t imm,
                       unsigned rb,
                       uint16_t code,
                       bool negb)
{
   uint16_t w[8];
   unsigned n = 0;

   w[n++] = (e->b1 ? 0x0199 : 0x1199) | ((imm >> 9) & 1) << 13;
   w[n++] = dst;
   w[n++] = (uint16_t)(0x0001 | (imm & 0x3f) << 1 | (0x01 | rb << 2) << 8);
   w[n++] = 0x0120 | ((imm >> 6) & 7) << 1 | ((imm >> 10) & 1) << 4 |
            ((imm >> 14) & 3) << 6 | ((imm >> 11) & 7) << 12;
   if (imm >= 0x10000) {
      w[n - 1] |= 1 | ((imm >> 24) & 1) << 15;
      w[n++] = 0x0100 | ((imm >> 16) & 0xff) | ((imm >> 25) & 0x7f) << 9;
   }
   w[n++] = (uint16_t)(code | 0x0100 | (negb ? 0x8000 : 0));
   w[n++] = 0x0070;
   apple_emit(e, w, n);
}

void apple_enc_alu2(struct apple_enc *e,
                    uint16_t dst,
                    unsigned ra,
                    unsigned rb,
                    uint16_t op)
{
   /*
    * 2026-11-30: a source above r31 needs the extension word (5-bit fields: r35
    * read as r3). Callers' helpers (the shift-by-doubling of an address in a
    * home, and others) passed such registers here: tile-buffer stores of large
    * fragment programs went to wrong addresses (GLES3 fragment_out ivec4 > 128
    * bits).
    */
   if ((ra > APPLE_MAX_REG || rb > APPLE_MAX_REG) && ra < 256 && rb < 256) {
      EMIT(e,
           A8_ALU2_W0(e->b1),
           dst,
           (uint16_t)(0x0101 | (ra & 31) << 2 | (rb & 31) << 10),
           (uint16_t)(0x0100 | (ra >> 5) << 1 | (rb >> 5) << 9),
           op);
      return;
   }
   EMIT(e,
        A8_ALU2_W0(e->b1),
        dst,
        (uint16_t)(ra << 2 | (0x01 | rb << 2) << 8),
        op);
}

/*
 * a shared register move `0198 d ss (0x4100 | n >> 5 << 1) 0154 0038`, ss =
 * 0x0181 | (n & 31) << 2 (iOS: sh0..11; sh32..255: word 3 bits 3:1, g4pvk TRI=F
 * with the UBO at sh36 / 64 / 100 / 128 / 164 / 204, 9.60)
 */
bool apple_enc_shared_move(struct apple_enc *e, uint16_t dst, unsigned n)
{
   /*
    * 256 shareds per program (9.69, measured: tools/vk shared-limit sweep,
    * re/A8-GPU-MODEL.md): a uniform buffer DMA'd anywhere past sh255 reads the
    * register file's power-on pattern, every placement, no fault. G4P_SH512=1:
    * the probe's n up to 511 (n >> 5 in bits 4:1), for re-measuring only.
    */
   if (n >= (g4p_opt(SH512) ? 512u : 256u))
      return false;
   EMIT(e,
        0x0198,
        dst,
        (uint16_t)(0x0181 | (n & 31) << 2),
        (uint16_t)(0x4100 | (n >> 5) << 1),
        A8_MOV_TAIL);
   return true;
}

/*
 * a register above r31 into @dst: the two-source OR of it with itself, the
 * sources' bit 0 set and r >> 5 in an extension word (A at bit 1, B at bit 9),
 * as Apple's compiler and the A10 port write it (re/COMPARE-BRKOSEBAY-A8.md)
 */
/* d = a op b with either source above r31 (the extension word form); plain form
 * otherwise */
void apple_enc_alu2_wide(struct apple_enc *e,
                         uint16_t dst,
                         unsigned ra,
                         unsigned rb,
                         uint16_t op)
{
   if (ra < 32 && rb < 32) {
      apple_enc_alu2(e, dst, ra, rb, op);
      return;
   }
   EMIT(e,
        A8_ALU2_W0(e->b1),
        dst,
        (uint16_t)(0x0101 | (ra & 31) << 2 | (rb & 31) << 10),
        (uint16_t)(0x0100 | (ra >> 5) << 1 | (rb >> 5) << 9),
        op);
}

/* d = s: immediate, shared register or register move */

bool apple_enc_move(struct apple_enc *e, uint16_t dst, pco_ref src)
{
   uint32_t val;
   const unsigned r = apple_hw_reg(e, src);

   if (apple_ref_has_mods(src) || !pco_ref_is_reg(src))
      return false;
   if (apple_is_samp_num(e, src) && (dst & 0xff) / 2 <= APPLE_MAX_REG) {
      apple_enc_samp_num(e, dst);
      return true;
   }
   /*
    * 2026-12-19: the lane index (pco's INST_NUM: usclib's lane-serialised atomics, subgroup invocation IDs) is
    * special 16, read as the facing's special 24 below: the iOS corpus kernel mem.atomic_cas loops i over 0..31 and
    * runs the lanes where `1181 0d21 0110 a1bd 0070` (i == special 16) holds. G4P_NOLANEID=1: refused (old).
    */
   if (pco_ref_get_reg_class(src) == PCO_REG_CLASS_SPEC && pco_ref_get_reg_index(src) == PCO_SR_INST_NUM &&
       !g4p_opt(NOLANEID) && (dst & 0xff) / 2 <= APPLE_MAX_REG) {
      EMIT(e, 0x0198, dst, 0x0121, 0x0110, A8_MOV_TAIL);
      return true;
   }
   /*
    * 2026-12-02 (experiment, G4P_FACE=1): the facing (pco's sr44 FACE_ORIENT,
    * read as "counter-clockwise" by lower_front_face). Apple's A9 reads two
    * specials with one move form, the shaded sample (index 12, our
    * apple_enc_samp_num words exactly) and the primitive's facing (index 24:
    * brkosebay g5p_usc_ms_own_sample's note, MIT): `0198 d 0131 0110 0154
    * 0038`. Which facing is 1 is unknown: G4P_FACEINV=1 flips it (x ^ 1).
    */
   if (e->fs && pco_ref_get_reg_class(src) == PCO_REG_CLASS_SPEC &&
       pco_ref_get_reg_index(src) == PCO_SR_FACE_ORIENT &&
       (dst & 0xff) / 2 <= APPLE_MAX_REG) {
      /*
       * 2026-12-02 (iOS phase-B capture, fs_face): Apple reads the facing as a
       * one-component iterate with W3 0x0080
       * (`0918 (0100 | 2d) 0100 0080`, wait `004d`), then compares it with a
       * shared dword; special 24 gave a per-draw constant on Linux. The iterate
       * by default: Vulkan negative_viewport_height 32 / 32 pass on the phone
       * (special 24: 8 / 32; G4P_FACEINV fails 24, so the value's sense is
       * right as is). G4P_FACE=1: special 24;
       */
      if (!g4p_opt(FACE) || g4p_opt(FACE)[0] != '1') {
         EMIT(e, 0x0918, dst, 0x0100, 0x0080);
         EMIT(e, A8_WAIT(0));
      } else {
         EMIT(e, 0x0198, dst, 0x0131, 0x0110, A8_MOV_TAIL);
      }
      if (g4p_opt(FACEINV)) {
         const unsigned one = apple_new_scratch(e);
         if (e->failed)
            return false;
         apple_enc_mov_imm(e, apple_reg_word(e, one), 1);
         apple_enc_alu2(e, dst, (dst & 0xff) / 2, one, ALU_XOR);
      }
      return true;
   }
   if (r != ~0U) {
      e->max_temp = MAX2(e->max_temp, r + 1);
      if (r > APPLE_MAX_REG) {
         if (r >= 128)
            return false;
         apple_enc_home_read(e, dst, r); /* from a home above r31 */
      } else if (e->fs && (dst & 0xff) / 2 <= APPLE_MAX_REG) {
         /* bank-1 move (9.33) */
         EMIT(e, 0x0198, dst, (uint16_t)(0x0100 | r << 2), A8_MOV_TAIL);
      } else {
         /* also into a home above r31: the OR's destination reaches r127 */
         apple_enc_alu2(e, dst, r, r, ALU_OR);
      }
      return true;
   }
   if (pco_ref_get_reg_class(src) == PCO_REG_CLASS_CONST &&
       pco_const_reg_value(pco_ref_get_reg_index(src), &val)) {
      apple_enc_mov_imm(e, dst, val);
      return true;
   }
   if (e->fs && e->pos_reg &&
       pco_ref_get_reg_class(src) == PCO_REG_CLASS_SPEC &&
       (pco_ref_get_reg_index(src) == PCO_SR_X_P ||
        pco_ref_get_reg_index(src) == PCO_SR_Y_P)) {
      const unsigned r =
         e->pos_reg + (pco_ref_get_reg_index(src) == PCO_SR_Y_P);
      if (r > APPLE_MAX_REG)
         apple_enc_home_read(e, dst, r); /* the move's source field ends at r31 */
      else
         EMIT(e, 0x0198, dst, (uint16_t)(0x0100 | r << 2), A8_MOV_TAIL);
      return true;
   }
   if (e->fs && pco_ref_get_reg_class(src) == PCO_REG_CLASS_PIXOUT &&
       pco_ref_get_reg_index(src) < 8) {
      /*
       * a read of the pixel output (pco's blending / colour masks): iOS
       * blend-alpha first loads the tile's colour into the output registers
       * (`211c 2900 0200`, then a wait; the emit is `211c 0900 8200`), which
       * are bank-1 registers 0.. (9.60)
       */
      if (!e->tile_loaded) {
         /* the dword count as the emit's (9.69: a fixed 211c loaded half of a
          * 4-dword RGBA32F pixel for blending) */
         EMIT(e,
              e->emit_word && !g4p_opt(TILELD2)
                 ? (uint16_t)((e->emit_word & 0xf000) | 0x11c)
                 : 0x211c,
              0x2900,
              0x0200,
              A8_WAIT(0));
         e->tile_loaded = true;
      }
      EMIT(e,
           0x0198,
           dst,
           (uint16_t)(0x0100 | pco_ref_get_reg_index(src) << 2),
           A8_MOV_TAIL);
      return true;
   }
   if (pco_ref_get_reg_class(src) == PCO_REG_CLASS_SHARED)
      return apple_enc_shared_move(e, dst, pco_ref_get_reg_index(src));
   return false;
}

/* d = s << k, as k doublings (no shift encoding known yet) */
static void enc_shl(struct apple_enc *e, unsigned d, unsigned s, unsigned k)
{
   if (!k) {
      apple_enc_alu2(e, REG(d), s, s, ALU_OR);
      return;
   }
   /*
    * 2026-12-22: from 3 up, a multiply by 2^k (the constant move and the 32 x 32 multiply's low word, 00a2) instead
    * of k doublings (a shift by 16 was 16 instructions)
    */
   if (k >= 3 && !g4p_opt(SHLADD)) {
      const unsigned t = d != s ? d : apple_new_scratch(e);
      apple_enc_mov_imm(e, REG(t), 1u << k);
      apple_enc_alu2(e, REG(d), t, s, ALU_IMUL);
      return;
   }
   apple_enc_alu2(e, REG(d), s, s, ALU_IADD);
   for (unsigned i = 1; i < k; i++)
      apple_enc_alu2(e, REG(d), d, d, ALU_IADD);
}

/*
 * Integer operations of compute shaders from the ALU forms known on the
 * hardware (8.55: integer add; 8.52: the store): shifts by a constant and
 * multiplies by a constant as add chains, 64-bit address + 32-bit offset
 * without a carry into the high word (the user GPU range
 * 0x3_2000_0000..0x3_3c00_0000 never carries for buffer-sized offsets).
 */

/*
 * 2026-12-21: d = r + k as Apple's integer add with a literal (fma-1221 loop counter `1199 030a 9503 0120 01a1 0070`,
 * alu2i.a1 r5 = r5, #1; every iOS alu2i.a1 sets 0x80 in the register byte): apple_enc_alu_lit's layout. Only for
 * literals below 0x10000 (the longer form is unverified for the add). Was: the constant moved into scratch first.
 */
static bool apple_iadd_lit_ok(struct apple_enc *e, uint32_t k)
{
   return !e->fs && k < 0x10000 && !g4p_opt(NOFMALIT) && !g4p_opt(NOIADDLIT);
}

static bool apple_enc_iadd_lit(struct apple_enc *e, uint16_t dst, unsigned r, uint32_t k)
{
   if (r > APPLE_MAX_REG)
      return false;
   EMIT(e,
        (uint16_t)((e->b1 ? 0x0199 : 0x1199) | ((k >> 9) & 1) << 13), /* bank 1: iOS fma:8 `0199 0130 e103` */
        dst,
        /* register byte 0x01 | r << 2: Apple sets 0x80 on top only where the register dies there (its loop counter;
         * 'mem.while' reads one again later and has 0x01): 0x80 on a live register hung GLES3.1 geometry (12-21) */
        /* (Apple sets 0x80, "dies here", on its counter's r: no difference measured) */
        (uint16_t)(0x0001 | (k & 0x3f) << 1 | (0x01 | r << 2) << 8),
        (uint16_t)(0x0120 | ((k >> 6) & 7) << 1 | ((k >> 10) & 1) << 4 | ((k >> 14) & 3) << 6 | ((k >> 11) & 7) << 12),
        (uint16_t)(ALU_IADD | 0x0100),
        0x0070);
   return true;
}

bool apple_enc_int(struct apple_enc *e, pco_igrp *igrp, pco_instr *instr)
{
   uint32_t k;

   switch (instr->op) {
   case PCO_OP_SHIFT: {
      /* shift group (pco_map.py): value in s1 through bbyp0bm, amount = SRC(1)
       * in s4, result w0 */
      const uint16_t dst = apple_dst_word(e, igrp->dests.w[0]);
      const unsigned sop = pco_instr_get_mod(instr, PCO_OP_MOD_SHIFTOP);
      if (dst && (sop == PCO_SHIFTOP_SHR ||
                  (sop >= PCO_SHIFTOP_ASR_TWB && sop <= PCO_SHIFTOP_ASR_FTB))) {
         /* right shifts by a register (iOS uint.shr / int.shr): logical `199a d
          * (0x01 | (0x01 | v << 2) << 8) 0120 (0x0100 | n << 2) 04f4`,
          * arithmetic `3199 d [v n] 00fc` */
         const unsigned v = apple_int_src(e, igrp->srcs.s[1]);
         const unsigned n =
            apple_int_src(e, apple_group_src(igrp, instr->src[1]));
         if (v > APPLE_MAX_REG || n > APPLE_MAX_REG)
            return false;
         if (sop == PCO_SHIFTOP_SHR)
            EMIT(e,
                 e->b1 ? 0x019a : 0x199a,
                 dst,
                 (uint16_t)(0x01 | (0x01 | v << 2) << 8),
                 0x0120,
                 (uint16_t)(0x0100 | n << 2),
                 0x04f4); /* fragment: the bank bits cleared (9.59) [M: 9.67] */
         else
            apple_enc_alu2(e, dst, v, n, 0x00fc);
         return true;
      }
      if (sop != PCO_SHIFTOP_LSL || !dst ||
          !apple_ref_const(apple_group_src(igrp, instr->src[1]), &k) || k > 31)
         return false;
      const unsigned s = apple_int_src(e, igrp->srcs.s[1]);
      if (s == ~0U)
         return false;
      enc_shl(e, (dst & 0xff) / 2, s, k);
      return true;
   }
   case PCO_OP_IADD32: {
      const uint16_t dst = apple_dst_word(e, igrp->dests.w[0]);
      for (unsigned i = 0; dst && i < 2; i++) {
         /* one side a constant: the literal add */
         const pco_ref kr = apple_group_src(igrp, instr->src[i]), vr = apple_group_src(igrp, instr->src[!i]);
         uint32_t kv;
         if (apple_ref_known(e, vr, &kv) || !apple_ref_known(e, kr, &k) || !apple_iadd_lit_ok(e, k))
            continue;
         const unsigned r = apple_int_src(e, vr);
         if (r == ~0U)
            return false;
         return apple_enc_iadd_lit(e, dst, r, k);
      }
      const unsigned a = apple_int_src(e, apple_group_src(igrp, instr->src[0]));
      const unsigned b = apple_int_src(e, apple_group_src(igrp, instr->src[1]));
      if (!dst || a == ~0U || b == ~0U)
         return false;
      apple_enc_alu2(e, dst, a, b, ALU_IADD);
      return true;
   }
   case PCO_OP_IMADD32: {
      /* d = a * b + c, one of a / b constant */
      const uint16_t dst = apple_dst_word(e, igrp->dests.w[0]);
      pco_ref a = apple_group_src(igrp, instr->src[0]),
              b = apple_group_src(igrp, instr->src[1]);
      uint32_t m;
      if (!dst)
         return false;
      if (!apple_ref_known(e, b, &m)) {
         if (!apple_ref_known(e, a, &m)) {
            /* two variables: the integer multiply, then the add (9.69) */
            const unsigned ra = apple_int_src(e, a), rb = apple_int_src(e, b);
            const unsigned c =
               apple_int_src(e, apple_group_src(igrp, instr->src[2]));
            if (ra == ~0U || rb == ~0U || c == ~0U)
               return false;
            const unsigned t = apple_new_scratch(e);
            apple_enc_alu2(e, REG(t), ra, rb, ALU_IMUL);
            apple_enc_alu2(e, dst, t, c, ALU_IADD);
            return !e->failed;
         }
         a = b;
      }
      {
         uint32_t kc;
         if (m == 1 && apple_ref_known(e, apple_group_src(igrp, instr->src[2]), &kc) && apple_iadd_lit_ok(e, kc)) {
            const unsigned ra = apple_int_src(e, a);
            if (ra == ~0U)
               return false;
            return apple_enc_iadd_lit(e, dst, ra, kc);
         }
      }
      const unsigned c = apple_int_src(e, apple_group_src(igrp, instr->src[2]));
      if (c == ~0U)
         return false;
      if (!m) {
         apple_enc_alu2(e, dst, c, c, ALU_OR);
         return true;
      }
      const unsigned ra = apple_int_src(e, a);
      if (ra == ~0U)
         return false;
      /* 2026-11-28: a * 1 + c is an add, no scratch (pco's tile-buffer
       * component offsets) */
      if (m == 1) {
         apple_enc_alu2(e, dst, ra, c, ALU_IADD);
         return !e->failed;
      }
      const unsigned rd =
         apple_hw_reg(e, apple_group_src(igrp, igrp->dests.w[0]));
      if (!g4p_opt(IMADDCHAIN) && rd <= APPLE_MAX_REG && rd != ra && rd != c) {
         /* no scratch: the constant into the destination (a different register
          * from both sources) */
         apple_enc_mov_imm(e, REG(rd), m);
         apple_enc_alu2(e, REG(rd), rd, ra, ALU_IMUL);
         apple_enc_alu2(e, REG(rd), rd, c, ALU_IADD);
         return !e->failed;
      }
      if (!g4p_opt(IMADDCHAIN)) {
         /*
          * the constant into one scratch register and the full 32 x 32 multiply
          * (00a2, A8-GPU-MODEL 11: the low 32 bits), then the add: one scratch
          * register instead of the shift / add chain's two (fragment programs
          * with few registers left: GLES3.1 separate_shader.random refused for
          * scratch past r31 in imadd32)
          */
         const unsigned t = apple_new_scratch(e);
         apple_enc_mov_imm(e, REG(t), m);
         apple_enc_alu2(e, REG(t), t, ra, ALU_IMUL);
         apple_enc_alu2(e, dst, t, c, ALU_IADD);
         return !e->failed;
      }
      const unsigned pw = apple_new_scratch(e), acc = apple_new_scratch(e);
      bool have = false;
      apple_enc_alu2(e, REG(pw), ra, ra, ALU_OR);
      for (unsigned bit = 0; bit < 32 && (m >> bit); bit++) {
         if ((m >> bit) & 1) {
            apple_enc_alu2(e,
                           REG(acc),
                           have ? acc : pw,
                           pw,
                           have ? ALU_IADD : ALU_OR);
            have = true;
         }
         if (m >> (bit + 1))
            apple_enc_alu2(e, REG(pw), pw, pw, ALU_IADD);
      }
      apple_enc_alu2(e, dst, acc, c, ALU_IADD);
      return !e->failed;
   }
   case PCO_OP_ADD64_32: {
      /* (w0, w1) = (s0, s1) + s2 (srcs lo, hi, offset, carry-in) */
      const uint16_t d0 = apple_dst_word(e, igrp->dests.w[0]),
                     d1 = apple_dst_word(e, igrp->dests.w[1]);
      const unsigned lo =
         apple_int_src(e, apple_group_src(igrp, instr->src[0]));
      const unsigned hi =
         apple_int_src(e, apple_group_src(igrp, instr->src[1]));
      const unsigned x = apple_int_src(e, apple_group_src(igrp, instr->src[2]));
      /* 2026-11-28: the high word unused (no destination: robustness2 address
       * arithmetic): the low word only */
      if (d0 && !d1 && pco_ref_is_null(igrp->dests.w[1]) && lo != ~0U &&
          x != ~0U && pco_ref_is_null(instr->src[3])) {
         apple_enc_alu2(e, d0, lo, x, ALU_IADD);
         return !e->failed;
      }
      if (!d0 || !d1 || lo == ~0U || hi == ~0U || x == ~0U ||
          !pco_ref_is_null(instr->src[3])) {
         if (g4p_opt(WSIDBG))
            mesa_loge(
               "pco/apple: add64_32 refused: d %x %x lo %x hi %x x %x carry %d (x class %d index %u)",
               d0,
               d1,
               lo,
               hi,
               x,
               !pco_ref_is_null(instr->src[3]),
               pco_ref_is_reg(apple_group_src(igrp, instr->src[2]))
                  ? (int)pco_ref_get_reg_class(
                       apple_group_src(igrp, instr->src[2]))
                  : -1,
               pco_ref_is_reg(apple_group_src(igrp, instr->src[2]))
                  ? pco_ref_get_reg_index(apple_group_src(igrp, instr->src[2]))
                  : 0);
         return false;
      }
      /*
       * 2026-11-28: no scratch needed when the low destination is not the high
       * source: the low word first (the high destination may then overwrite lo
       * / x, both consumed)
       */
      const unsigned d0r = apple_hw_reg(e, igrp->dests.w[0]);
      if (d0r != hi && d0r <= APPLE_MAX_REG && !g4p_opt(ADD64SC)) {
         apple_enc_alu2(e, d0, lo, x, ALU_IADD);
         apple_enc_alu2(e, d1, hi, hi, ALU_OR);
         return !e->failed;
      }
      const unsigned t = apple_new_scratch(e);
      apple_enc_alu2(e, REG(t), lo, x, ALU_IADD);
      apple_enc_alu2(e, d1, hi, hi, ALU_OR);
      apple_enc_alu2(e, d0, t, t, ALU_OR);
      return !e->failed;
   }
   case PCO_OP_IMADD64: {
      /*
       * (w0, w1) = s0 * s1 + (s2, s3) (umad64_32: buffer addresses, 9.69): the
       * low word as an integer multiply and an add, the high word copied (no
       * carry, as add64_32: the user GPU range never carries for buffer
       * offsets)
       */
      if (pco_instr_get_mod(instr, PCO_OP_MOD_S) ||
          !pco_ref_is_null(instr->src[4]) ||
          pco_ref_is_null(igrp->dests.w[0]) ||
          pco_ref_is_null(igrp->dests.w[1])) {
         if (g4p_opt(WSIDBG))
            mesa_loge("pco/apple: imadd64 refused: s %u src4 %d d0 %d d1 %d",
                      pco_instr_get_mod(instr, PCO_OP_MOD_S),
                      !pco_ref_is_null(instr->src[4]),
                      pco_ref_is_null(igrp->dests.w[0]),
                      pco_ref_is_null(igrp->dests.w[1]));
         return false;
      }
      const uint16_t d0 = apple_dst_word(e, igrp->dests.w[0]),
                     d1 = apple_dst_word(e, igrp->dests.w[1]);
      const unsigned ra =
                        apple_int_src(e, apple_group_src(igrp, instr->src[0])),
                     rb =
                        apple_int_src(e, apple_group_src(igrp, instr->src[1]));
      const unsigned lo =
                        apple_int_src(e, apple_group_src(igrp, instr->src[2])),
                     hi =
                        apple_int_src(e, apple_group_src(igrp, instr->src[3]));
      if (!d0 || !d1 || ra == ~0U || rb == ~0U || lo == ~0U || hi == ~0U) {
         if (g4p_opt(WSIDBG))
            mesa_loge(
               "pco/apple: imadd64 refused: d %x %x a %x b %x c %x %x (classes %d %d %d %d)",
               d0,
               d1,
               ra,
               rb,
               lo,
               hi,
               pco_ref_is_reg(instr->src[0])
                  ? (int)pco_ref_get_reg_class(
                       apple_group_src(igrp, instr->src[0]))
                  : -1,
               pco_ref_is_reg(instr->src[1])
                  ? (int)pco_ref_get_reg_class(
                       apple_group_src(igrp, instr->src[1]))
                  : -1,
               pco_ref_is_reg(instr->src[2])
                  ? (int)pco_ref_get_reg_class(
                       apple_group_src(igrp, instr->src[2]))
                  : -1,
               pco_ref_is_reg(instr->src[3])
                  ? (int)pco_ref_get_reg_class(
                       apple_group_src(igrp, instr->src[3]))
                  : -1);
         return false;
      }
      const unsigned t = apple_new_scratch(e);
      apple_enc_alu2(e, REG(t), ra, rb, ALU_IMUL);
      apple_enc_alu2(e, REG(t), t, lo, ALU_IADD);
      apple_enc_alu2(e, d1, hi, hi, ALU_OR);
      apple_enc_alu2(e, d0, t, t, ALU_OR);
      return !e->failed;
   }
   case PCO_OP_BBYP0BM_IMM32: {
      /* w0 = immediate (src 1) */
      const uint16_t dst = apple_dst_word(e, igrp->dests.w[0]);
      if (!dst || igrp->instrs[PCO_OP_PHASE_2] ||
          !apple_ref_const(instr->src[1], &k))
         return false;
      apple_enc_mov_imm(e, dst, k);
      return true;
   }
   case PCO_OP_LOGICAL: {
      /* logical group (pco_map.py): w0 = s2 (through bbyp0s1 -> ft2) op s3 */
      const uint16_t dst = apple_dst_word(e, igrp->dests.w[0]);
      uint16_t op;
      switch (pco_instr_get_mod(instr, PCO_OP_MOD_LOGIOP)) {
      case PCO_LOGIOP_OR:
         op = ALU_OR;
         break;
      case PCO_LOGIOP_AND:
         op = ALU_AND;
         break;
      case PCO_LOGIOP_XOR:
      case PCO_LOGIOP_XNOR:
         op = ALU_XOR;
         break;
      default:
         return false;
      }
      if (!dst || !igrp->instrs[PCO_OP_PHASE_0] ||
          igrp->instrs[PCO_OP_PHASE_0]->op != PCO_OP_BBYP0S1 ||
          !pco_ref_is_null(instr->src[0]) || !pco_ref_is_null(instr->src[2]) ||
          !pco_ref_is_io(instr->src[1]) ||
          pco_ref_get_io(instr->src[1]) != PCO_IO_FT2)
         return false;
      const unsigned a = apple_int_src(e, igrp->srcs.s[2]);
      const unsigned b = apple_int_src(e, apple_group_src(igrp, instr->src[3]));
      if (a == ~0U || b == ~0U)
         return false;
      if (pco_instr_get_mod(instr, PCO_OP_MOD_LOGIOP) == PCO_LOGIOP_XNOR) {
         /* ~(a ^ b): xor into a scratch register, then xor with ~0 */
         const unsigned t = apple_new_scratch(e), ones = apple_new_scratch(e);
         if (e->failed)
            return false;
         apple_enc_alu2(e, REG(t), a, b, ALU_XOR);
         apple_enc_mov_imm(e, REG(ones), 0xffffffff);
         apple_enc_alu2(e, dst, t, ones, ALU_XOR);
         return true;
      }
      apple_enc_alu2(e, dst, a, b, op);
      return true;
   }
   case PCO_OP_LD:
      return apple_enc_load(e, igrp, instr);
   case PCO_OP_ATOMIC:
      return apple_enc_atomic(e, igrp, instr);
   case PCO_OP_ST:
      return apple_enc_store(e, igrp, instr);
   default:
      return false;
   }
}

/*
 * pco's min / max after legalisation: { p0 mbyp ft0 = s0; p1 mbyp ft1 = s3;
 * tst.<type>.<cond> ftt = ft0 <cond> ft1; movc w0 = ftt ? ft0 : ft1 } = s0
 * <cond> s3 ? s0 : s3: less (or equal) = min, greater (or equal) = max, encoded
 * with the iOS 5-word forms (uint/int/float.min/max of the corpus). True when
 * the group was this and was encoded.
 */
bool apple_enc_minmax_group(struct apple_enc *e, pco_igrp *igrp)
{
   const pco_instr *a = igrp->instrs[PCO_OP_PHASE_0],
                   *b = igrp->instrs[PCO_OP_PHASE_1];
   const pco_instr *t = igrp->instrs[PCO_OP_PHASE_2_TST],
                   *m = igrp->instrs[PCO_OP_PHASE_2_MOV];
   bool mx;
   uint16_t opw;

   if (!a || !b || !t || !m || a->op != PCO_OP_MBYP || b->op != PCO_OP_MBYP ||
       t->op != PCO_OP_TST || m->op != PCO_OP_MOVC ||
       igrp->instrs[PCO_OP_PHASE_2_PCK] || igrp->instrs[PCO_OP_PHASE_BACKEND])
      return false;
   if (!apple_is_io(igrp->iss.is[1], PCO_IO_FT0) ||
       !apple_is_io(igrp->iss.is[2], PCO_IO_FT1) ||
       !apple_is_io(igrp->iss.is[4], PCO_IO_FT1) ||
       !apple_is_io(m->src[1], PCO_IO_FT0) ||
       !apple_is_io(m->src[2], PCO_IO_IS4))
      return false;
   switch (pco_instr_get_mod(t, PCO_OP_MOD_TST_OP_MAIN)) {
   case PCO_TST_OP_MAIN_LESS:
   case PCO_TST_OP_MAIN_LEQUAL:
      mx = false;
      break;
   case PCO_TST_OP_MAIN_GREATER:
   case PCO_TST_OP_MAIN_GEQUAL:
      mx = true;
      break;
   default:
      return false;
   }
   switch (pco_instr_get_mod(t, PCO_OP_MOD_TST_TYPE_MAIN)) {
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
      return false;
   }
   const uint16_t dst = apple_dst_word(e, igrp->dests.w[0]);
   const unsigned sc = e->ring_blocks
                          ? e->ring_base + 3 * (e->ring_pos++ % e->ring_blocks)
                          : e->nscratch;
   const unsigned ra =
      apple_src_to_reg(e, apple_group_src(igrp, a->src[0]), sc);
   const unsigned rb =
      apple_src_to_reg(e, apple_group_src(igrp, b->src[0]), sc + 1);
   if (!dst || ra == ~0U || rb == ~0U || ra > APPLE_MAX_REG ||
       rb > APPLE_MAX_REG || igrp->hdr.end)
      return false;
   if (!e->ring_blocks)
      e->nscratch = MAX2(e->nscratch, sc + 2);
   EMIT(e,
        A8_ALU2_W0(e->b1),
        dst,
        (uint16_t)(ra << 2 | (0x01 | rb << 2) << 8),
        opw,
        0x0008);
   return true;
}

/* an operand of a group's tst / movc as a register-file reference (S, IS, FT0/1
 * via the main moves); zero for pck.zero */
/* 9.69: ft0 / ft1 produced by a phase-0 / 1 ALU operation, encoded first into a
 * register (apple_enc_movc_group) */

bool apple_movc_operand(pco_igrp *igrp,
                        pco_ref ref,
                        pco_ref *out,
                        bool *zero,
                        unsigned depth)
{
   *zero = false;
   *out = pco_ref_null(); /* the pck.zero path sets only *zero (an uninitialised
                             ref read as an immediate asserted) */
   if (depth > 4)
      return false;
   if (!pco_ref_is_io(ref)) {
      *out = ref;
      return true;
   }
   const enum pco_io io = pco_ref_get_io(ref);
   if (io >= PCO_IO_S0 && io < PCO_IO_S0 + 6) {
      *out = igrp->srcs.s[io - PCO_IO_S0];
      /*
       * modifiers on the io reference (a phase-0 `mbyp ft0, s0.abs`) carry over
       * to the register (9.64: glmark2 terrain's step(1 - |x| - |y|, 0), folded
       * by pco into a compare of |x|, compared x)
       */
      if (ref.abs) {
         out->abs = true;
         out->neg = false;
      }
      out->neg ^= ref.neg;
      out->flr |= ref.flr;
      return true;
   }
   if (io >= PCO_IO_IS0 && io < PCO_IO_IS0 + 6)
      return apple_movc_operand(igrp,
                                igrp->iss.is[io - PCO_IO_IS0],
                                out,
                                zero,
                                depth + 1);
   if (io == PCO_IO_FTE)
      return apple_movc_operand(igrp, igrp->iss.is[0], out, zero, depth + 1);
   if ((io == PCO_IO_FT0 || io == PCO_IO_FT1) &&
       movc_ft_set[io == PCO_IO_FT1]) {
      *out = movc_ft_ref[io == PCO_IO_FT1];
      return true;
   }
   if (io == PCO_IO_FT0 || io == PCO_IO_FT1) {
      const pco_instr *mv =
         igrp->instrs[io == PCO_IO_FT0 ? PCO_OP_PHASE_0 : PCO_OP_PHASE_1];
      if (!mv || mv->op != PCO_OP_MBYP)
         return false;
      return apple_movc_operand(igrp, mv->src[0], out, zero, depth + 1);
   }
   if (io == PCO_IO_FT2) {
      const pco_instr *pk = igrp->instrs[PCO_OP_PHASE_2_PCK];
      if (pk && pk->op == PCO_OP_PCK &&
          pco_instr_get_mod(pk, PCO_OP_MOD_PCK_FMT) == PCO_PCK_FMT_ZERO) {
         *zero = true;
         return true;
      }
      if (pk && pk->op == PCO_OP_PCK &&
          pco_instr_get_mod(pk, PCO_OP_MOD_PCK_FMT) == PCO_PCK_FMT_ONE) {
         /* pck.one: 1.0f (materialised by movc_reg) */
         *out = pco_ref_imm32(0x3f800000);
         return true;
      }
   }
   return false;
}

/* an operand in a register: zero / constants / shared registers through a
 * scratch register */
static unsigned
movc_reg(struct apple_enc *e, pco_ref ref, bool zero, unsigned sc)
{
   if (!zero && pco_ref_is_imm(ref) && sc <= APPLE_MAX_REG) {
      e->max_temp = MAX2(e->max_temp, sc + 1);
      apple_enc_mov_imm(e, apple_reg_word(e, sc), pco_ref_get_imm(ref));
      return sc;
   }
   if (zero) {
      if (sc > APPLE_MAX_REG)
         return ~0U;
      e->max_temp = MAX2(e->max_temp, sc + 1);
      apple_enc_mov_imm(e, apple_reg_word(e, sc), 0);
      return sc;
   }
   return apple_src_to_reg(e, ref, sc);
}

/*
 * pco's compare / select groups { mbyp ft0 = s0; mbyp ft1 = s3; [pck.zero ft2];
 * tst.<type>.<cond> ftt = ..; movc w0 = ftt ? X : Y } (booleans: X = ~0, Y = 0;
 * selects: tst.z / gez on a value): d = cond ? X : Y as t = X; compare (sets
 * the predicate: 9.41, the compare writes a or 0); `21f8 t = Y` (moves when the
 * compare was false); d = t. Compares known: f32 lt 6159 / le 615d / eq 6155,
 * u32 lt 61b6, s32 lt 61be (others: swaps and inversions).
 */

/*
 * 9.69: a select whose phase-0 / 1 instruction is an ALU operation (fmul.sat in
 * GLES2's acos / asin) rather than a move: the operation is encoded first into
 * a scratch register past the select's own scratch, which the select then reads
 * as ft0 / ft1
 */
bool apple_enc_movc_group(struct apple_enc *e, pco_igrp *igrp)
{
   const unsigned saved = e->nscratch;
   movc_ft_set[0] = movc_ft_set[1] = false;
   for (unsigned ph = 0; ph < 2; ph++) {
      const pco_instr *a = igrp->instrs[ph ? PCO_OP_PHASE_1 : PCO_OP_PHASE_0];
      /*
       * 2026-11-28: also a 64-bit address add's low word (add64_32 without
       * carry-in, phase 0: robustness2 address selects), the integer add of s0
       * and s2 (the high word goes nowhere in such a group).
       */
      const bool add64 = a && a->op == PCO_OP_ADD64_32 && ph == 0 &&
                         pco_ref_is_null(a->src[3]);
      if (!a || (a->op != PCO_OP_FADD && a->op != PCO_OP_FMUL && !add64))
         continue;
      if (!igrp->instrs[PCO_OP_PHASE_2_TST] ||
          !igrp->instrs[PCO_OP_PHASE_2_MOV])
         return false;
      /* the result register first (kept), then the operands' scratch (reused)
       */
      const unsigned t = e->nscratch;
      if (t + 3 > APPLE_MAX_REG)
         return false;
      e->nscratch = t + 1;
      const unsigned ra =
         add64 ? apple_int_src(e, apple_group_src(igrp, a->src[0]))
               : apple_src_to_reg(e, apple_group_src(igrp, a->src[0]), t + 1);
      const unsigned rb =
         add64 ? apple_int_src(e, apple_group_src(igrp, a->src[2]))
               : apple_src_to_reg(e, apple_group_src(igrp, a->src[1]), t + 2);
      if (ra > APPLE_MAX_REG || rb > APPLE_MAX_REG) {
         e->nscratch = saved;
         return false;
      }
      const uint16_t sat = pco_instr_has_mod(a, PCO_OP_MOD_SAT) &&
                                 pco_instr_get_mod(a, PCO_OP_MOD_SAT)
                              ? 2
                              : 0;
      e->max_temp = MAX2(e->max_temp, t + 3);
      apple_enc_alu2(
         e,
         apple_reg_word(e, t),
         ra,
         rb,
         add64 ? ALU_IADD : (a->op == PCO_OP_FADD ? ALU_FADD : ALU_FMUL) | sat);
      movc_ft_set[ph] = true;
      movc_ft_ref[ph] = pco_ref_hwreg(t - e->nvtx, PCO_REG_CLASS_TEMP);
      e->nscratch = t + 1;
   }
   e->in_sel = true;
   const bool ok = enc_movc_group_inner(e, igrp);
   e->in_sel = false;
   movc_ft_set[0] = movc_ft_set[1] = false;
   e->nscratch = saved;
   return ok;
}

static bool enc_movc_group_inner(struct apple_enc *e, pco_igrp *igrp)
{
   const pco_instr *t = igrp->instrs[PCO_OP_PHASE_2_TST],
                   *m = igrp->instrs[PCO_OP_PHASE_2_MOV];
   pco_ref ra, rb, rx, ry;
   bool za = false, zb = false, zx, zy, swap = false, inv = false, xr = false;
   uint16_t op;

   if (!t || !m || t->op != PCO_OP_TST || m->op != PCO_OP_MOVC ||
       igrp->instrs[PCO_OP_PHASE_BACKEND] || igrp->hdr.end)
      return false;
   if (!apple_movc_operand(igrp, m->src[1], &rx, &zx, 0) ||
       !apple_movc_operand(igrp, m->src[2], &ry, &zy, 0) ||
       !apple_movc_operand(igrp, t->src[0], &ra, &za, 0))
      return false;
   const bool unary = pco_ref_is_null(t->src[1]);
   if (unary) {
      zb = true;
      rb = pco_ref_null();
   } else if (!apple_movc_operand(igrp, t->src[1], &rb, &zb, 0)) {
      return false;
   }
   {
      uint32_t kv;
      if (!zb && apple_ref_const(rb, &kv) && !kv)
         zb = true; /* a constant 0 (sc0) */
   }
   const unsigned type = pco_instr_get_mod(t, PCO_OP_MOD_TST_TYPE_MAIN);
   const unsigned cond = pco_instr_get_mod(t, PCO_OP_MOD_TST_OP_MAIN);
   /* unary conditions against zero as binary ones */
   unsigned c = cond;
   switch (cond) {
   case PCO_TST_OP_MAIN_ZERO:
      c = PCO_TST_OP_MAIN_EQUAL;
      break;
   case PCO_TST_OP_MAIN_GZERO:
      c = PCO_TST_OP_MAIN_GREATER;
      break;
   case PCO_TST_OP_MAIN_GEZERO:
      c = PCO_TST_OP_MAIN_GEQUAL;
      break;
   default:
      break;
   }
   if (unary && c == cond)
      return false;
   if (type == PCO_TST_TYPE_MAIN_F32) {
      switch (c) {
      /* 6159 = a < b, 615d = a >= b (g4pvar 9.59; the corpus's float.le has
       * swapped operands) */
      case PCO_TST_OP_MAIN_LESS:
         op = 0x6159;
         break;
      case PCO_TST_OP_MAIN_LEQUAL:
         op = 0x615d;
         swap = true;
         break;
      case PCO_TST_OP_MAIN_GREATER:
         op = 0x6159;
         swap = true;
         break;
      case PCO_TST_OP_MAIN_GEQUAL:
         op = 0x615d;
         break;
      case PCO_TST_OP_MAIN_EQUAL:
         op = 0x6155;
         break;
      case PCO_TST_OP_MAIN_NOTEQUAL:
         op = 0x6155;
         inv = true;
         break;
      default:
         return false;
      }
      /*
       * 2026-11-29: outside the fragment pair (which takes 5d as a > b,
       * strict, 9.63), 615d is not a >= b at equality either: vertex if (in0
       * >= 1.0) with in0 = 1.0 took the else branch (GLES3
       * conditionals.if.*_vertex). a >= b as
       * !(a < b), a <= b as !(b < a), as OrchardLinux/mesa 3c323a553 does for
       * the A8 (MIT).
       */
      if (op == 0x615d && !e->fs) {
         op = 0x6159;
         inv = !inv;
      }
   } else if (type == PCO_TST_TYPE_MAIN_U32 || type == PCO_TST_TYPE_MAIN_S32) {
      op = type == PCO_TST_TYPE_MAIN_U32 ? 0x61b6 : 0x61be;
      switch (c) {
      case PCO_TST_OP_MAIN_LESS:
         break;
      case PCO_TST_OP_MAIN_GREATER:
         swap = true;
         break;
      case PCO_TST_OP_MAIN_GEQUAL:
         inv = true;
         break;
      case PCO_TST_OP_MAIN_LEQUAL:
         swap = true;
         inv = true;
         break;
      case PCO_TST_OP_MAIN_EQUAL:
      case PCO_TST_OP_MAIN_NOTEQUAL:
         /* a bit test, the same for s32: a == 0 <=> !(0 <u a); against b != 0:
          * a ^ b (9.50) */
         xr = !zb;
         op = 0x61b6;
         swap = true;
         inv = c == PCO_TST_OP_MAIN_EQUAL;
         break;
      default:
         return false;
      }
   } else {
      return false;
   }
   const uint16_t dst = apple_dst_word(e, igrp->dests.w[0]);
   if (!dst)
      return false;
   /*
    * scratch (9.60: registers are scarce): t always, then x / y / a / b only
    * when they have to be materialised (constants, modifiers), the compare's
    * destination reusing a materialised operand when there is one
    */
   const unsigned sc = e->nscratch;
   unsigned nxt = sc;
   /* scratch below r32, else a free reload register (homes in use, 9.63:
    * glmark2 terrain) */
#define MOVC_SCRATCH() (nxt <= APPLE_MAX_REG ? nxt++ : apple_reload_scratch(e))
   /* t: the select's scratch register; the fragment pair writes the destination
    * directly when it can (below) */
   const unsigned dhw = apple_hw_reg(e, igrp->dests.w[0]);
   const bool pair = e->fs;
   unsigned tt = pair ? ~0U : MOVC_SCRATCH();
   if (!pair && tt > APPLE_MAX_REG)
      return false;
#define MOVC_TAKE(var, ref, zero)                                         \
   do {                                                                   \
      unsigned _s = nxt <= APPLE_MAX_REG ? nxt : apple_reload_scratch(e); \
      if (_s > APPLE_MAX_REG)                                             \
         return false;                                                    \
      var = movc_reg(e, ref, zero, _s);                                   \
      if (var == _s && _s == nxt)                                         \
         nxt++;                                                           \
      else if (var != _s && _s != nxt)                                    \
         apple_reload_release(e, _s);                                     \
   } while (0)
   unsigned regx, regy, rega, regb;
   MOVC_TAKE(regx, rx, zx);
   MOVC_TAKE(regy, ry, zy);
   /* 9.69: an operand copied into a borrowed compute register (r0..r4) is ours
    * too: the compare may write it */
   const unsigned low0 = e->reload_taken;
   MOVC_TAKE(rega, ra, za);
   const bool a_low = e->cs && rega < 5 &&
                      (e->reload_taken & ~low0 & (1u << (16 + rega)));
   const unsigned low1 = e->reload_taken;
   MOVC_TAKE(regb, rb, zb);
   const bool b_low = e->cs && regb < 5 &&
                      (e->reload_taken & ~low1 & (1u << (16 + regb)));
#undef MOVC_TAKE
   if (regx > APPLE_MAX_REG || regy > APPLE_MAX_REG || rega > APPLE_MAX_REG ||
       regb > APPLE_MAX_REG)
      return false;
   if (xr) { /* a == b <=> (a ^ b) == 0 */
      /* two scratch registers, not necessarily adjacent (9.69: from r31 the
       * pair did not fit: compute selects) */
      /* in place over our own copies of a / b when they are borrowed registers
       * (the xor reads b before the zero) */
      unsigned ra2 = a_low                  ? rega
                     : nxt <= APPLE_MAX_REG ? nxt++
                                            : apple_reload_scratch(e);
      unsigned rb2 = b_low                  ? regb
                     : nxt <= APPLE_MAX_REG ? nxt++
                                            : apple_reload_scratch(e);
      /*
       * out of scratch (vertex programs from r26, GLES3 textureprojlod shadow
       * vertex cases): the destination register, written only at the end, when
       * the select's values are not in it
       */
      const bool dfree = dhw <= APPLE_MAX_REG && dhw != regx && dhw != regy &&
                         dhw != rega && dhw != regb;
      if (ra2 > APPLE_MAX_REG && dfree)
         ra2 = dhw;
      else if (rb2 > APPLE_MAX_REG && dfree)
         rb2 = dhw;
      if (ra2 > APPLE_MAX_REG || rb2 > APPLE_MAX_REG)
         return false;
      apple_enc_alu2(e, apple_reg_word(e, ra2), rega, regb, ALU_XOR);
      apple_enc_mov_imm(e, apple_reg_word(e, rb2), 0);
      rega = ra2;
      regb = rb2;
   }
   unsigned cmpd;
   if (rega >= sc + 1 && rega < nxt)
      cmpd = rega;
   else if (regb >= sc + 1 && regb < nxt)
      cmpd = regb;
   else if (xr)
      cmpd = regb; /* the xor pair's zero: the compare's result is not used */
   else if (a_low)
      cmpd = rega;
   else if (b_low)
      cmpd = regb;
   else if (pair)
      cmpd = 0; /* unused by the pair */
   else if ((cmpd = MOVC_SCRATCH()) > APPLE_MAX_REG)
      return false;
#undef MOVC_SCRATCH
   e->nscratch = MAX2(e->nscratch, nxt);
   e->max_temp =
      MAX2(e->max_temp, MAX2(nxt, MAX2(tt == ~0U ? 0 : tt, cmpd) + 1));
   const unsigned first = inv ? regy : regx, second = inv ? regx : regy;
   const unsigned ca = swap ? regb : rega, cb = swap ? rega : regb;
   if (g4p_opt(SELDBG))
      mesa_loge(
         "pco/apple: select type %u cond %u (as %u) unary %d za %d zb %d op %04x swap %d inv %d a r%u b r%u x r%u "
         "y r%u",
         type,
         cond,
         c,
         unary,
         za,
         zb,
         op,
         swap,
         inv,
         rega,
         regb,
         regx,
         regy);
   if (e->fs) {
      /*
       * fragment select as Apple's A8 compiler writes it (brkosebay's
       * compare_write / predicated_move): 9a 01 D 01 a b c 01 code 60 (D = c
       * where a <rel> b, and the predicate), then f8 01 D 01 s 01 54 01 38 00
       * (D = s on the other pixels). D is a scratch register (the move reads s
       * after the compare-write wrote D), then copied to the destination.
       */
      const unsigned code = op & 0xff;
      if (g4p_opt(WSIDBG))
         mesa_logi("pco/apple: fragment select pair code %02x", code);
      /*
       * in this form code 5d is a > b, strict (brkosebay's FGT): glmark2
       * terrain's step() was wrong where the operands were equal (9.63). a >= b
       * as !(b > a): the operands and the two values exchanged (their
       * relation-control form 61 59 00 10 came out wrong here)
       */
      unsigned pa = ca, pb = cb, pt = first, pf = second;
      if (op == 0x615d) {
         pa = cb, pb = ca;
         pt = second, pf = first;
      }
      const uint16_t cw = (uint16_t)(0x6000 | code);
      /* straight into the destination when it is none of the operands (9.63),
       * else through t */
      if (dhw != ~0U && dhw < 128 && dhw != ca && dhw != cb && dhw != first &&
          dhw != second) {
         EMIT(e,
              0x019a,
              dst,
              (uint16_t)(pa << 2 | (0x01 | pb << 2) << 8),
              (uint16_t)(0x0100 | pt << 2),
              cw);
         EMIT(e, 0x01f8, dst, (uint16_t)(0x0100 | pf << 2), A8_MOV_TAIL);
         return true;
      }
      if (tt == ~0U &&
          (tt = nxt <= APPLE_MAX_REG ? nxt : apple_reload_scratch(e)) >
             APPLE_MAX_REG)
         return false;
      e->max_temp = MAX2(e->max_temp, tt + 1);
      EMIT(e,
           0x019a,
           apple_reg_word(e, tt),
           (uint16_t)(pa << 2 | (0x01 | pb << 2) << 8),
           (uint16_t)(0x0100 | pt << 2),
           cw);
      EMIT(e,
           0x01f8,
           apple_reg_word(e, tt),
           (uint16_t)(0x0100 | pf << 2),
           A8_MOV_TAIL);
      EMIT(e, 0x0198, dst, (uint16_t)(0x0100 | tt << 2), A8_MOV_TAIL);
      return true;
   }
   if (e->fs || (!e->cs && g4p_opt(VSMASK))) {
      /*
       * fragment: the predicated move does not take in fragment programs
       * (9.47); the mask does: t = second; compare; push (the predicate lanes);
       * t = first; pop
       */
      if (!e->fs_mask)
         return false;
      if (e->fs)
         EMIT(e,
              0x0198,
              apple_reg_word(e, tt),
              (uint16_t)(0x0100 | second << 2),
              A8_MOV_TAIL);
      else
         apple_enc_alu2(e, apple_reg_word(e, tt), second, second, ALU_OR);
      EMIT(e,
           A8_ALU2_W0(e->b1),
           apple_reg_word(e, cmpd),
           (uint16_t)(ca << 2 | (0x01 | cb << 2) << 8),
           op,
           0x0008);
      apple_fs_mask_op(e, 0x46d1, e->fs_depth == 0, false);
      if (e->fs)
         EMIT(e,
              0x0198,
              apple_reg_word(e, tt),
              (uint16_t)(0x0100 | first << 2),
              A8_MOV_TAIL);
      else
         apple_enc_alu2(e, apple_reg_word(e, tt), first, first, ALU_OR);
      apple_fs_mask_op(e, 0x46d2, false, e->fs_depth == 0);
      if (e->fs)
         EMIT(e, 0x0198, dst, (uint16_t)(0x0100 | tt << 2), A8_MOV_TAIL);
      else
         apple_enc_alu2(e, dst, tt, tt, ALU_OR);
      return true;
   }
   /*
    * 2026-11-28: the fragment pair's compare-write with the vertex / compute
    * header (199a ... 60xx, then 21f8) was tried (G4P_CSPAIR): a8emu agreed,
    * the phone did not (g4pcsprobe 14 / 14 kernels wrong, GLES3.1 trunc / round
    * / ceil / ssbo compute Pass -> Fail): that word is not a compare-write in
    * these stages. Removed.
    */
   /* t = first; compare (into a scratch register); t = second if the compare
    * was false; d = t */
   apple_enc_alu2(e, apple_reg_word(e, tt), first, first, ALU_OR);
   EMIT(e,
        A8_ALU2_W0(e->b1),
        apple_reg_word(e, cmpd),
        (uint16_t)(ca << 2 | (0x01 | cb << 2) << 8),
        op,
        0x0008);
   EMIT(e,
        e->b1 ? 0x01f8 : 0x21f8, /* bank 1 (G4P_CSBANK1): the source's bank bit (13) clear */
        apple_reg_word(e, tt),
        (uint16_t)(0x0100 | second << 2),
        A8_MOV_TAIL);
   if (e->fs)
      EMIT(e, 0x0198, dst, (uint16_t)(0x0100 | tt << 2), A8_MOV_TAIL);
   else
      apple_enc_alu2(e, dst, tt, tt, ALU_OR);
   return true;
}

/*
 * 9.69: a group of two moves (p0: mbyp ft0 = s0; p1: mbyp ft1 = s3; w0, w1
 * routed from is4 / is5, default ft0 / ft1): both moves, each into its own
 * destination, both sources read before either write (a swap: the second source
 * through a scratch register). The generic move path used w0 for both and
 * dropped the second as a move onto itself (found by tools/g4pisa/a8diff.py:
 * GLES3 shaders.random.basic_expression.combined.42 r2 <-> r3).
 */
bool apple_enc_dual_move_group(struct apple_enc *e, pco_igrp *igrp)
{
   const pco_instr *m0 = igrp->instrs[PCO_OP_PHASE_0],
                   *m1 = igrp->instrs[PCO_OP_PHASE_1];
   if (!m0 || !m1 || m0->op != PCO_OP_MBYP || m1->op != PCO_OP_MBYP ||
       igrp->hdr.end || igrp->hdr.rpt > 1)
      return false;
   for (unsigned p = PCO_OP_PHASE_1 + 1; p < _PCO_OP_PHASE_COUNT; p++)
      if (igrp->instrs[p])
         return false;
   pco_ref src[2];
   for (unsigned w = 0; w < 2; w++) {
      if (pco_ref_is_null(igrp->dests.w[w]))
         return false;
      pco_ref sel = igrp->iss.is[4 + w];
      const enum pco_io ft = pco_ref_is_io(sel) ? pco_ref_get_io(sel)
                                                : (w ? PCO_IO_FT1 : PCO_IO_FT0);
      if (ft == PCO_IO_FT0)
         src[w] = apple_group_src(igrp, m0->src[0]);
      else if (ft == PCO_IO_FT1)
         src[w] = apple_group_src(igrp, m1->src[0]);
      else
         return false;
   }
   const uint16_t d0 = apple_dst_word(e, igrp->dests.w[0]),
                  d1 = apple_dst_word(e, igrp->dests.w[1]);
   if (!d0 || !d1)
      return false;
   /* the second source is overwritten by the first move: read it first */
   if (pco_ref_is_reg(src[1]) && pco_ref_is_reg(igrp->dests.w[0]) &&
       pco_ref_get_reg_class(src[1]) ==
          pco_ref_get_reg_class(igrp->dests.w[0]) &&
       apple_hw_reg(e, src[1]) != ~0U &&
       apple_hw_reg(e, src[1]) == apple_hw_reg(e, igrp->dests.w[0])) {
      const unsigned t = apple_new_scratch(e);
      if (e->failed || !apple_enc_move(e, apple_reg_word(e, t), src[1]) ||
          !apple_enc_move(e, d0, src[0]))
         return false;
      apple_enc_alu2(e, d1, t, t, ALU_OR); /* d1 = the saved second source */
      return !e->failed;
   }
   return apple_enc_move(e, d0, src[0]) && apple_enc_move(e, d1, src[1]);
}

/* an unpack (unpck): narrow formats to 32-bit values */
bool apple_enc_unpack(struct apple_enc *e, pco_igrp *igrp, pco_instr *instr)
{
   /* u32 / s32 -> f32 (iOS conv.u2f / i2f): `1199 d (0x15 / 0x17 | (0x01 | s
    * << 2) << 8) 0120 0468` */
   const uint16_t dst = apple_dst_word(e, igrp->dests.w[0]);
   unsigned rs = apple_int_src(e, apple_group_src(igrp, instr->src[0]));
   const unsigned fmt = pco_instr_get_mod(instr, PCO_OP_MOD_PCK_FMT);
   const unsigned shs = apple_shared_base(apple_group_src(igrp, instr->src[0]));
   /* a scratch register below r32: the next one, or with homes in use reload
    * register r0 (pco_ra.c) */
   const unsigned lsc = e->nscratch <= APPLE_MAX_REG ? e->nscratch
                                                     : apple_reload_scratch(e);
   if (rs == ~0U && shs != ~0U && lsc != ~0U &&
       apple_enc_shared_move(e, apple_reg_word(e, lsc), shs)) {
      /* a shared register (a uniform converted in place): into a scratch
       * register first */
      e->max_temp = MAX2(e->max_temp, lsc + 1);
      rs = lsc;
   } else if (rs > APPLE_MAX_REG && rs < 128 && lsc != ~0U) {
      /* a home above r31: into a scratch register first */
      apple_enc_home_read(e, apple_reg_word(e, lsc), rs);
      e->max_temp = MAX2(e->max_temp, lsc + 1);
      rs = lsc;
   }
   if (g4p_opt(WSIDBG) && (rs > APPLE_MAX_REG || !dst))
      mesa_loge("pco/apple: unpck source r%u (shared %u, scratch %u) dst %04x",
                rs,
                shs,
                e->nscratch,
                dst);
   if (fmt == PCO_PCK_FMT_F16F16 && dst && rs <= APPLE_MAX_REG &&
       igrp->hdr.rpt <= 2 && !pco_instr_get_mod(instr, PCO_OP_MOD_SCALE)) {
      /*
       * f16 pair -> f32 (iOS conv.h2f / blend-alpha, g4pvar 9.60): the f32
       * move with word 4 0d44; the source byte 0x01 | s << 2 reads the low
       * half, | 2 the high half
       */
      const unsigned d =
         apple_hw_reg(e, apple_group_src(igrp, igrp->dests.w[0]));
      for (unsigned h = 0; h < igrp->hdr.rpt && d != ~0U; h++) {
         e->max_temp = MAX2(e->max_temp, d + h + 1);
         EMIT(e,
              e->b1 ? 0x0199 : 0x1199,
              apple_reg_word(e, d + h),
              (uint16_t)(0x01 | (0x01 | rs << 2 | h << 1) << 8),
              0x01a0,
              0x0d44,
              0x0070);
      }
      return d != ~0U;
   }
   if (!dst || rs > APPLE_MAX_REG ||
       (fmt != PCO_PCK_FMT_U32 && fmt != PCO_PCK_FMT_S32) || igrp->hdr.rpt > 1)
      SMP_FAIL();
   EMIT(e,
        e->b1 ? 0x0199 : 0x1199,
        dst,
        (uint16_t)((fmt == PCO_PCK_FMT_U32 ? 0x15 : 0x17) | (0x01 | rs << 2)
                                                               << 8),
        0x0120,
        0x0468);
   return true;
}

/* a pack (pck): 32-bit values to narrow formats, with the conversions */
bool apple_enc_pack(struct apple_enc *e, pco_igrp *igrp, pco_instr *instr)
{
   const uint16_t dst = apple_dst_word(e, igrp->dests.w[0]);
   unsigned rs = apple_hw_reg(e, igrp->srcs.s[2]);
   const unsigned fmt = pco_instr_get_mod(instr, PCO_OP_MOD_PCK_FMT);
   /* 9.69: the pixel position (int(gl_FragCoord.xy)): its registers, as
    * apple_enc_move's */
   const pco_ref ps = igrp->srcs.s[2];
   if (rs == ~0U && e->fs && e->pos_reg && pco_ref_is_reg(ps) &&
       pco_ref_get_reg_class(ps) == PCO_REG_CLASS_SPEC &&
       (pco_ref_get_reg_index(ps) == PCO_SR_X_P ||
        pco_ref_get_reg_index(ps) == PCO_SR_Y_P))
      rs = e->pos_reg + (pco_ref_get_reg_index(ps) == PCO_SR_Y_P);
   if (g4p_opt(WSIDBG))
      mesa_loge(
         "pco/apple: pck fmt %u rpt %u dst %04x class %d chans %u roundzero %u scale %u src class %d index %u",
         fmt,
         igrp->hdr.rpt,
         dst,
         pco_ref_is_reg(igrp->dests.w[0])
            ? (int)pco_ref_get_reg_class(igrp->dests.w[0])
            : -1,
         pco_ref_get_chans(igrp->srcs.s[2]),
         pco_instr_get_mod(instr, PCO_OP_MOD_ROUNDZERO),
         pco_instr_get_mod(instr, PCO_OP_MOD_SCALE),
         pco_ref_is_reg(ps) ? (int)pco_ref_get_reg_class(ps) : -1,
         pco_ref_is_reg(ps) ? pco_ref_get_reg_index(ps) : 0);
   /* 9.69: the ZERO format writes 0 (pco: zeroed components; GLES3.1
    * program_interface_query / ssbo.layout) */
   if (fmt == PCO_PCK_FMT_ZERO && dst && igrp->hdr.rpt <= 1) {
      apple_enc_mov_imm(e, dst, 0);
      return !e->failed;
   }
   /* 2026-11-28: ONE writes 1.0 (the shader executor's padded outputs, GLES3
    * precision.transpose) */
   if (fmt == PCO_PCK_FMT_ONE && dst && igrp->hdr.rpt <= 1) {
      apple_enc_mov_imm(e, dst, 0x3f800000);
      return !e->failed;
   }
   if ((fmt == PCO_PCK_FMT_U32 || fmt == PCO_PCK_FMT_S32) &&
       !pco_instr_get_mod(instr, PCO_OP_MOD_ROUNDZERO) && igrp->hdr.rpt <= 1 &&
       dst && rs > 31 && rs < 128 &&
       !pco_instr_get_mod(instr, PCO_OP_MOD_SCALE)) {
      /* 2026-12-22: the rounding forms below too: a source above r31 copied (an array layer from a relocated vertex
       * input: GLES31 opaque_type_indexing.sampler.dynamically_uniform.vertex.*2darray) */
      const unsigned lsc = e->nscratch <= APPLE_MAX_REG ? apple_new_scratch(e) : apple_reload_scratch(e);
      if (lsc != ~0U && lsc <= APPLE_MAX_REG && !e->failed) {
         apple_enc_home_read(e, apple_reg_word(e, lsc), rs);
         e->max_temp = MAX2(e->max_temp, MAX2(lsc, rs) + 1);
         rs = lsc;
      }
   }
   if ((fmt == PCO_PCK_FMT_U32 || fmt == PCO_PCK_FMT_S32) &&
       !pco_instr_get_mod(instr, PCO_OP_MOD_ROUNDZERO) && igrp->hdr.rpt <= 1 &&
       dst && rs <= 31 && !pco_instr_get_mod(instr, PCO_OP_MOD_SCALE) &&
       e->nscratch + 1 <= APPLE_MAX_REG) {
      /* 9.69: rounding to nearest (array layers): floor(x + 0.5), then the
       * truncating conversion */
      const unsigned h = apple_new_scratch(e), t = apple_new_scratch(e);
      apple_enc_mov_imm(e, REG(h), 0x3f000000u);
      apple_enc_alu2(e, REG(t), rs, h, ALU_FADD);
      EMIT(e,
           e->b1 ? 0x019c : 0x219c,
           REG(h),
           (uint16_t)(0x0100 | t << 2),
           0x0040);
      EMIT(e,
           e->b1 ? 0x0199 : 0x1199,
           dst,
           (uint16_t)((fmt == PCO_PCK_FMT_U32 ? 0x11 : 0x13) | (0x01 | h << 2)
                                                                  << 8),
           0x0120,
           0x0460);
      return !e->failed;
   }
   if ((fmt == PCO_PCK_FMT_U32 || fmt == PCO_PCK_FMT_S32) &&
       !pco_instr_get_mod(instr, PCO_OP_MOD_ROUNDZERO) && igrp->hdr.rpt <= 1 &&
       dst && rs <= 31 && !pco_instr_get_mod(instr, PCO_OP_MOD_SCALE)) {
      /*
       * 2026-12-01: the same rounding with one scratch register (no two free
       * below r32: GLES3.1
       * opaque_type_indexing.sampler.const_literal.compute.isampler2darray,
       * 14 values in homes, the conversion in place): t = 0.5, t = x + t, t
       * = floor(t), dst = conv(t).
       */
      const unsigned t = e->nscratch <= APPLE_MAX_REG ? apple_new_scratch(e)
                                                      : apple_reload_scratch(e);
      if (t != ~0U && t <= APPLE_MAX_REG && t != rs && !e->failed) {
         apple_enc_mov_imm(e, REG(t), 0x3f000000u);
         apple_enc_alu2(e, REG(t), rs, t, ALU_FADD);
         EMIT(e,
              e->b1 ? 0x019c : 0x219c,
              REG(t),
              (uint16_t)(0x0100 | t << 2),
              0x0040);
         EMIT(e,
              e->b1 ? 0x0199 : 0x1199,
              dst,
              (uint16_t)((fmt == PCO_PCK_FMT_U32 ? 0x11 : 0x13) |
                         (0x01 | t << 2) << 8),
              0x0120,
              0x0460);
         e->max_temp = MAX2(e->max_temp, t + 1);
         return !e->failed;
      }
   }
   if ((fmt == PCO_PCK_FMT_U32 || fmt == PCO_PCK_FMT_S32) &&
       pco_instr_get_mod(instr, PCO_OP_MOD_ROUNDZERO) && igrp->hdr.rpt <= 1 &&
       dst && rs > 31 && rs < 128 &&
       !pco_instr_get_mod(instr, PCO_OP_MOD_SCALE)) {
      /* a source above r31 (a relocated vertex input / home: GLES3
       * shaders.random.all_features.vertex.80): copied */
      const unsigned lsc =
         e->nscratch <= APPLE_MAX_REG ? e->nscratch : apple_reload_scratch(e);
      if (lsc != ~0U) {
         apple_enc_home_read(e, apple_reg_word(e, lsc), rs);
         e->max_temp = MAX2(e->max_temp, lsc + 1);
         rs = lsc;
      }
   }
   if ((fmt == PCO_PCK_FMT_U32 || fmt == PCO_PCK_FMT_S32) &&
       pco_instr_get_mod(instr, PCO_OP_MOD_ROUNDZERO) && igrp->hdr.rpt <= 1 &&
       dst && rs <= 31 && !pco_instr_get_mod(instr, PCO_OP_MOD_SCALE)) {
      /* f32 -> u32 / s32, truncating (conv.f2u / f2i): `1199 d (0x11 / 0x13
       * | (0x01 | s << 2) << 8) 0120 0460` */
      EMIT(e,
           e->b1 ? 0x0199 : 0x1199,
           dst,
           (uint16_t)((fmt == PCO_PCK_FMT_U32 ? 0x11 : 0x13) | (0x01 | rs << 2)
                                                                  << 8),
           0x0120,
           0x0460);
      return true;
   }
   /*
    * 2026-12-06: rpt 1 (a single f2f16, shaderFloat16 in 32 bits): the low
    * half only, the same form. With G4P_F16, pco's round-toward-zero f2f16
    * takes it too (the form rounds to nearest: Vulkan leaves f2f16's
    * rounding to the implementation)
    */
   const unsigned nh = MAX2(igrp->hdr.rpt, 1u);
   if (pco_instr_get_mod(instr, PCO_OP_MOD_PCK_FMT) != PCO_PCK_FMT_F16F16 ||
       nh > 2 ||
       (pco_instr_get_mod(instr, PCO_OP_MOD_ROUNDZERO) && !g4p_opt(F16)) ||
       pco_instr_get_mod(instr, PCO_OP_MOD_SCALE) || !dst ||
       rs + nh - 1 > APPLE_MAX_REG || pco_ref_get_chans(igrp->srcs.s[2]) < nh)
      return false;
   /* halves: dest word 0x?3xx | 2d (+1 for the high half), the 16-bit index
    * of the 32-bit register d */
   if (g4p_opt(PCKDELAY) && e->nscratch <= APPLE_MAX_REG) {
      /* experiment (9.64): one unrelated instruction between the producer
       * and the pack */
      apple_enc_mov_imm(e, apple_reg_word(e, e->nscratch), 0);
      e->max_temp = MAX2(e->max_temp, e->nscratch + 1);
   }
   for (unsigned h = 0; h < nh; h++)
      EMIT(e,
           e->b1 ? 0x0189 : 0x1189,
           (uint16_t)(dst + h),
           (uint16_t)(0x01 | (0x01 | (rs + h) << 2) << 8),
           0x01a0,
           0x0b44,
           0x0070);
   return true;
}
