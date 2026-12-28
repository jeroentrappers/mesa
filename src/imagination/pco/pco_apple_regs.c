/*
 * Copyright © 2026 Jeroen Trappers
 * SPDX-License-Identifier: MIT
 *
 * A8 encoder (pco_apple_priv.h): operands and registers: register words,
 * scratch registers, borrowing and the reload registers.
 */

#include "pco_apple_priv.h"

static bool cs_group_owns_low(const pco_igrp *g);

/* a register's destination word in the stage's register bank */
uint16_t apple_reg_word(struct apple_enc *e, unsigned r)
{
   return (e->b1 ? 0x0100 : 0x0300) | 2 * r;
}

/* the A8 register of a pco vertex input / temporary, ~0 for anything else */
/* a home of a bank-1 compute program with G4P_CSB3HOMES: its bank-3 register, else ~0 */
unsigned apple_b3_home(struct apple_enc *e, pco_ref ref)
{
   if (!e->b3homes || !pco_ref_is_reg(ref) || pco_ref_get_reg_class(ref) != PCO_REG_CLASS_TEMP ||
       pco_ref_get_reg_index(ref) < PCO_APPLE_HOME_BASE || apple_ref_has_mods(ref) || (ref.elem && ref.elem != 0xf))
      return ~0U;
   const unsigned h = pco_ref_get_reg_index(ref) - PCO_APPLE_HOME_BASE;
   const unsigned m = e->home_mapped && h < ARRAY_SIZE(e->home_map) ? e->home_map[h] : h;
   return m < CS_B3HOMES_MAX ? CS_B3HOME + m : ~0U;
}

unsigned apple_hw_reg(struct apple_enc *e, pco_ref ref)
{
   if (!pco_ref_is_reg(ref))
      return ~0U;
   switch (pco_ref_get_reg_class(ref)) {
   case PCO_REG_CLASS_VTXIN:
      if (e->cs) /* vi0: the local invocation index */
         return pco_ref_get_reg_index(ref) == 0 ? e->cs_lid : ~0U;
      /* relocated above r31 at program start */
      if (e->vin_home && pco_ref_get_reg_index(ref) >= pco_apple_vin_keep)
         return e->vin_home + pco_ref_get_reg_index(ref) - pco_apple_vin_keep;
      return pco_ref_get_reg_index(ref);
   case PCO_REG_CLASS_TEMP:
      /* a home above r31 (pco_ra's spills) */
      if (pco_ref_get_reg_index(ref) >= PCO_APPLE_HOME_BASE) {
         const unsigned h = pco_ref_get_reg_index(ref) - PCO_APPLE_HOME_BASE;
         if (e->b3homes) /* in bank 3: only the moves and the fused FMA know them (apple_b3_home) */
            return ~0U;
         if (e->home_mapped && h < ARRAY_SIZE(e->home_map))
            return e->home_mem[h] ? ~0U
                                  /* in memory: only the mbyp form */
                                  : 32 + e->home_skip + e->home_map[h];
         /* unmapped: one register per home, r32..r127 only */
         return h < PCO_APPLE_MAX_HOMES ? 32 + e->home_skip + h : ~0U;
      }
      return e->nvtx + pco_ref_get_reg_index(ref);
   case PCO_REG_CLASS_COEFF:
      if (e->cs) {
         /*
          * the workgroup ID, where pco placed it (sys_vals; cf0..2 when unset).
          * Shared memory in the coefficient registers is not the workgroup ID
          * even at cf0..2 (the emulator sweep 2026-11-27:
          * shared_var.basic_type.* read the group id): refused here, encoded by
          * the mbyp path.
          */
         const pco_range *w =
            &e->shader->data.common.sys_vals[SYSTEM_VALUE_WORKGROUP_ID];
         const pco_range *m = &e->shader->data.cs.shmem;
         const unsigned i = pco_ref_get_reg_index(ref),
                        w0 = w->count ? w->start : 0,
                        wn = w->count ? MIN2(w->count, 3) : 3;
         if (m->count && i >= m->start && i < m->start + m->count)
            return ~0U;
         if (i >= w0 && i < w0 + wn)
            return e->cs_lid + 1 + i - w0;
      }
      return ~0U;
   default:
      return ~0U;
   }
}

bool apple_ref_has_mods(pco_ref ref)
{
   return ref.oneminus || ref.clamp || ref.flr || ref.abs || ref.neg ||
          (ref.elem && ref.elem != 0xf);
}

/* a group source s0..s5 named by an instruction source */
pco_ref apple_group_src(pco_igrp *igrp, pco_ref ref)
{
   if (pco_ref_is_io(ref) && pco_ref_get_io(ref) >= PCO_IO_S0 &&
       pco_ref_get_io(ref) < PCO_IO_S0 + 6) {
      /* the source modifiers sit on the instruction's operand (s0.flr), not on
       * the group's register (9.55) */
      pco_ref r = igrp->srcs.s[pco_ref_get_io(ref) - PCO_IO_S0];
      r.flr |= ref.flr;
      r.abs |= ref.abs;
      r.neg ^= ref.neg;
      r.oneminus |= ref.oneminus;
      r.clamp |= ref.clamp;
      return r;
   }
   return ref;
}

/*
 * A source as an A8 register: vertex inputs / temporaries directly, constants
 * and shared registers moved into scratch register @scratch first. ~0 when not
 * encodable.
 */

/*
 * Float source modifiers (iOS corpus float.neg / abs, bank 3: compute and
 * vertex programs, 9.53): into a scratch register with the f32 move `1199 t
 * (0x01 | (0x01 | s << 2) << 8) 01a0 0944 0070` (word 4 bit 15 negate, word 5
 * bit 15 abs).
 */
static unsigned
src_mods_to_reg(struct apple_enc *e, pco_ref ref, unsigned scratch)
{
   pco_ref base = ref;

   if (ref.oneminus || ref.clamp || (ref.elem && ref.elem != 0xf) ||
       scratch > APPLE_MAX_REG)
      return ~0U;
   base.flr = base.abs = base.neg = false;
   unsigned r = apple_src_to_reg(e, base, scratch);
   if (r == ~0U)
      return ~0U;
   e->max_temp = MAX2(e->max_temp, scratch + 1);
   /* fragment programs: the same forms with the bank bits cleared (019c, 0199;
    * g4pvar 9.59) */
   /* floor (iOS float.floor; g4psel FLOATIN: exact on -1.48 .. 1.11, 9.55) */
   if (ref.flr) {
      EMIT(e,
           e->b1 ? 0x019c : 0x219c,
           apple_reg_word(e, scratch),
           (uint16_t)(0x0100 | r << 2),
           0x0040);
      r = scratch;
   }
   if (ref.abs || ref.neg) {
      EMIT(e,
           e->b1 ? 0x0199 : 0x1199,
           apple_reg_word(e, scratch),
           (uint16_t)(0x01 | (0x01 | r << 2) << 8),
           0x01a0,
           (uint16_t)(0x0944 | (ref.neg ? 0x8000 : 0)),
           (uint16_t)(0x0070 | (ref.abs ? 0x8000 : 0)));
      r = scratch;
   }
   return r;
}

/* the first register above the homes pco_ra made: scratch reachable only
 * through the wide forms */
unsigned apple_high_scratch(struct apple_enc *e)
{
   const unsigned h =
      32 + e->home_skip +
      (e->b3homes ? 0 : e->home_mapped
          ? e->nhomes
          : MIN2(e->shader->data.common.spilled_temps, PCO_APPLE_MAX_HOMES)) +
      /* 2026-12-22: above the relocated vertex inputs too (they follow the homes) */
      (e->vin_home ? e->vin_total - pco_apple_vin_keep : 0);
   e->max_temp = MAX2(e->max_temp, h + 1);
   return h;
}

/*
 * no scratch register below r32 left (9.63: glmark2 terrain): with homes in use
 * r0..r2 are the RA's reload registers (pco_ra.c); one that no source of this
 * group reads is free for its duration
 */
/*
 * 2026-11-28: no scratch below r32 left (vertex / fragment): a register the
 * current group neither reads nor writes (nor the pixel position or the mask
 * half), saved above the homes and restored after the group (apple_enc_igrp).
 * GLES3 shader executor fragment selects with the tile-buffer stores: "tst (22)
 * not encodable". G4P_NOBORROW=1: off.
 */
/* 2026-11-28: a vector operand covers r .. r + chans - 1 (a 4-word load into
 * r28 writes r31 too) */
static bool ref_covers(struct apple_enc *e, pco_ref ref, unsigned r)
{
   if (!pco_ref_is_reg(ref))
      return false;
   const unsigned b = apple_hw_reg(e, ref);
   return b != ~0U && r >= b && r < b + MAX2(pco_ref_get_chans(ref), 1);
}

static bool group_uses_reg(struct apple_enc *e, const pco_igrp *g, unsigned r)
{
   for (unsigned i = 0; i < ARRAY_SIZE(g->srcs.s); i++)
      if (ref_covers(e, g->srcs.s[i], r))
         return true;
   for (unsigned i = 0; i < ARRAY_SIZE(g->iss.is); i++)
      if (ref_covers(e, g->iss.is[i], r))
         return true;
   for (unsigned i = 0; i < ARRAY_SIZE(g->dests.w); i++)
      if (ref_covers(e, g->dests.w[i], r))
         return true;
   for (unsigned p = 0; p < ARRAY_SIZE(g->instrs); p++) {
      if (!g->instrs[p])
         continue;
      pco_foreach_instr_dest (pd, g->instrs[p])
         if (ref_covers(e, *pd, r))
            return true;
      pco_foreach_instr_src (ps, g->instrs[p])
         if (ref_covers(e, *ps, r))
            return true;
   }
   return false;
}

/*
 * 2026-12-02: where this group's scratch starts: compute groups restart at
 * cs_scratch (below grp_scratch), so a register handed out earlier in the group
 * (ld's address pair at r30) was borrowed again (Vulkan ssbo.layout: "ld
 * scratch: base r30 four r31").
 */
static unsigned grp_lo(struct apple_enc *e)
{
   return e->cs ? MIN2(e->cs_scratch, e->grp_scratch) : e->grp_scratch;
}

/*
 * 2026-12-02: how many registers one group may borrow: 4 in compute (8 gave
 * a8diff mismatches there, 2026-11-28), 6 in vertex / fragment programs: a
 * multi-word load needs two pairs and its step (5; GLES3 texture.units.*.5 with
 * 30 temporaries: "scratch registers (35)"). G4P_BORROW4=1: 4 everywhere.
 */
static unsigned borrow_max(struct apple_enc *e)
{
   return e->cs || g4p_opt(BORROW4) ? 4 : 6;
}

/*
 * registers the encoder keeps for the whole program: the pixel position, the fragment mask, the stores' coverage pair.
 * 2026-12-27: the coverage pair was missing in both functions below: a fragment store that borrowed it for its address
 * lost the high word to the store's own guard and wrote to a wild address (spirv_assembly.type.vec2.i64.div_frag).
 */
bool apple_reg_kept(const struct apple_enc *e, unsigned r)
{
   return (e->pos_reg && (r == e->pos_reg || r == e->pos_reg + 1)) || (e->fs_mask && r == e->fs_mask) ||
          (e->cov_reg && (r == e->cov_reg || r == e->cov_reg + 1));
}

unsigned apple_borrow_scratch(struct apple_enc *e)
{
   /*
    * 2026-11-28: compute only with G4P_CSBORROW=1 (GLES3.1 quick sample with it
    * and low scratch off: 5 ssbo.layout Pass -> Fail). 2026-12-01: compute too
    * by default: those losses were the restores' wide reads (apple_enc_alu2
    * read a home above r31 as the register 32 lower); GLES3.1 ssbo.layout open
    * cases 6 -> Pass, 857 compute / SSBO sample cases none lost
    */
   if (!e->cur_igrp || e->borrow_n >= borrow_max(e) || g4p_opt(NOBORROW))
      return ~0U;
   for (unsigned r = APPLE_MAX_REG + 1; r-- > 0;) {
      /* 2026-11-28: nor a scratch register this group already has (r >=
       * grp_scratch, below nscratch) */
      bool skip = group_uses_reg(e, e->cur_igrp, r) || apple_reg_kept(e, r) ||
                  (r >= grp_lo(e) && r < e->nscratch) ||
                  (e->cs && r < 5) || /* compute: r0..r4 are the stores' /
                                         reload scratch */
                  /*
                   * 2026-12-01: nor any register of the group-scratch range:
                   * callers hand out scratch below nscratch's count too (a
                   * source with a modifier copied into the group's first
                   * scratch register), so with one scratch register left (r31)
                   * a constant of the same group borrowed r31 over the floor it
                   * held: fadd(floor(a), c) became c + c (a8diff, GLES3
                   * precision.transpose.lowp_fragment .mat2x4: the flat
                   * varyings' round_even, every tile-buffer output wrong).
                   * Vertex / fragment (compute borrows from a group that owns
                   * r0..r2 with free scratch left, where r31 is free).
                   */
                  (!e->cs && r >= e->grp_scratch);
      for (unsigned b = 0; b < e->borrow_n && !skip; b++)
         skip = e->borrow_reg[b] == r;
      if (skip)
         continue;
      const unsigned h = apple_high_scratch(e) + 1 + e->borrow_n;
      e->max_temp = MAX2(e->max_temp, h + 1);
      if (g4p_opt(BORROWDBG))
         mesa_loge(
            "pco/apple: borrow r%u -> home r%u (cs %d, grp_scratch %u, nscratch %u, at %u)",
            r,
            h,
            e->cs,
            e->grp_scratch,
            e->nscratch,
            (unsigned)e->buf->size);
      apple_enc_alu2(e, apple_reg_word(e, h), r, r, ALU_OR);
      e->borrow_reg[e->borrow_n] = r;
      e->borrow_home[e->borrow_n++] = h;
      return r;
   }
   return ~0U;
}

/* two adjacent registers below r32: scratch if two are left, else borrowed
 * (both saved and restored) */
unsigned apple_scratch_pair(struct apple_enc *e)
{
   if (e->nscratch + 1 <= APPLE_MAX_REG) {
      const unsigned p = e->nscratch;
      e->nscratch += 2;
      e->max_temp = MAX2(e->max_temp, p + 2);
      return p;
   }
   if (!e->cur_igrp || e->borrow_n + 2 > borrow_max(e) || g4p_opt(NOBORROW))
      return ~0U;
   for (unsigned r = APPLE_MAX_REG; r-- > 0;) {
      bool skip = false;
      for (unsigned q = r; q <= r + 1 && !skip; q++) {
         skip = group_uses_reg(e, e->cur_igrp, q) || apple_reg_kept(e, q) ||
                (q >= grp_lo(e) && q < e->nscratch) || (e->cs && q < 5) ||
                /* 2026-12-01: as apple_borrow_scratch */
                (!e->cs && q >= e->grp_scratch);
         for (unsigned b = 0; b < e->borrow_n && !skip; b++)
            skip = e->borrow_reg[b] == q;
      }
      if (skip)
         continue;
      for (unsigned q = r; q <= r + 1; q++) {
         const unsigned h = apple_high_scratch(e) + 1 + e->borrow_n;
         e->max_temp = MAX2(e->max_temp, h + 1);
         apple_enc_alu2(e, apple_reg_word(e, h), q, q, ALU_OR);
         e->borrow_reg[e->borrow_n] = q;
         e->borrow_home[e->borrow_n++] = h;
      }
      return r;
   }
   return ~0U;
}

unsigned apple_reload_scratch(struct apple_enc *e)
{
   /*
    * 9.69: compute: r0..r4 are the encoder's (the store's address / data, the
    * prologue's group ID loads; pco's temporaries start at CS_TEMPS): free
    * within any group that is not a store, so a select out of scratch below r32
    * takes them (GLES3.1 ssbo.layout / program_interface_query: "select not
    * encoded", scratch from r31). reload_taken bits 16..20. 2026-11-28: never
    * in a group that owns r0..r2 (its store / atomic) and never r0 (below): the
    * probe's kernels hung or wrote garbage with r0 as scratch, likely also the
    * a8diff-identical compute failures (G4P_CSBORROW's select, trunc.vec4 with
    * G4P_CEIL).
    */
   if (e->cs && e->cur_igrp) {
      /* 2026-11-28: not in a group whose store / atomic uses r0..r2 itself
       * (pack / select scratch called this directly, without
       * apple_new_scratch's check: they clobbered the store's address / data)
       */
      if (cs_group_owns_low(e->cur_igrp) && !g4p_opt(CSLOWSCALL))
         return apple_borrow_scratch(e);
      /*
       * 2026-11-28: not r0 (r1..r4 only). tools/gl/g4pcsprobe on the phone:
       * with r0 among the scratch, fract hung the GPU and the sign-bit kernels
       * wrote garbage; without r0 every kernel computes right, and the
       * in-select exclusion does not help. r0 is the invocation index at entry
       * (copied to r5 by the prologue); a write to it later is not safe (cause
       * unknown). G4P_CSLOWMASK=m: the registers of m's bits.
       */
      const unsigned lowmask =
         g4p_opt(CSLOWMASK) ? strtoul(g4p_opt(CSLOWMASK), NULL, 0) : 0x1e;
      /*
       * 2026-12-02: nor a register the group itself reads or writes (Vulkan
       * ssbo.layout: a 16-word load into r0..r15 from r1:r2 was handed r1 as
       * its address step).
       */
      for (unsigned r = 0; r < 5; r++)
         if (((lowmask >> r) & 1) && !((e->reload_taken >> (16 + r)) & 1) &&
             !group_uses_reg(e, e->cur_igrp, r)) {
            e->reload_taken |= 1u << (16 + r);
            return r;
         }
      /* 2026-11-28 test: r1..r4 taken: a borrowed register (saved above the
       * homes for the group), G4P_CSBORROW=1 */
      return apple_borrow_scratch(e);
   }
   if (!e->shader->data.common.spilled_temps || !e->cur_igrp)
      return apple_borrow_scratch(e);
   if (g4p_opt(RELOADDBG))
      mesa_loge("pco/apple: reload scratch in a group of op %u (taken %x)",
                e->cur_igrp->instrs[0] ? e->cur_igrp->instrs[0]->op : 999,
                e->reload_taken);
   for (unsigned k = 0; k < 3; k++) {
      /* temporaries 0..2 are hardware registers nvtx + 0..2 (after the vertex
       * inputs / pixel outputs) */
      const unsigned hk = e->nvtx + k;
      bool used = ((e->reload_taken >> k) & 1) || hk > APPLE_MAX_REG;
      for (unsigned i = 0; i < ARRAY_SIZE(e->cur_igrp->srcs.s) && !used; i++) {
         const pco_ref q = e->cur_igrp->srcs.s[i];
         used = pco_ref_is_reg(q) &&
                pco_ref_get_reg_class(q) == PCO_REG_CLASS_TEMP &&
                apple_hw_reg(e, q) == hk;
      }
      for (unsigned i = 0; i < ARRAY_SIZE(e->cur_igrp->iss.is) && !used; i++) {
         const pco_ref q = e->cur_igrp->iss.is[i];
         used = pco_ref_is_reg(q) &&
                pco_ref_get_reg_class(q) == PCO_REG_CLASS_TEMP &&
                apple_hw_reg(e, q) == hk;
      }
      /* nor the group's destinations: scratch written after a destination would
       * overwrite it (9.65) */
      for (unsigned i = 0; i < ARRAY_SIZE(e->cur_igrp->dests.w) && !used; i++) {
         const pco_ref q = e->cur_igrp->dests.w[i];
         used = pco_ref_is_reg(q) &&
                pco_ref_get_reg_class(q) == PCO_REG_CLASS_TEMP &&
                apple_hw_reg(e, q) == hk;
      }
      for (unsigned p = 0; p < ARRAY_SIZE(e->cur_igrp->instrs) && !used; p++) {
         if (!e->cur_igrp->instrs[p])
            continue;
         pco_foreach_instr_dest (pd, e->cur_igrp->instrs[p]) {
            if (pco_ref_is_reg(*pd) &&
                pco_ref_get_reg_class(*pd) == PCO_REG_CLASS_TEMP &&
                apple_hw_reg(e, *pd) == hk)
               used = true;
         }
      }
      if (!used) {
         e->reload_taken |= 1u << k;
         return hk;
      }
   }
   return apple_borrow_scratch(e);
}

/*
 * a register of apple_reload_scratch() not needed after all. A borrowed one (apple_borrow_scratch) has no bit and stays
 * borrowed until the group's end. 2026-12-26: it cleared bit r - nvtx, another register's: with 10 inputs r30 freed r4
 * (bit 20), handed out twice, and the integer compare of the group was 0 < 0 (KHR-GLES31
 * geometry_shader.rendering.points_input_*: every vertex after the first got the second one's colour).
 */
void apple_reload_release(struct apple_enc *e, unsigned r)
{
   for (unsigned b = 0; b < e->borrow_n; b++)
      if (e->borrow_reg[b] == r)
         return;
   if (e->cs && r < 5)
      e->reload_taken &= ~(1u << (16 + r));
   else if (r >= e->nvtx && r < e->nvtx + 3)
      e->reload_taken &= ~(1u << (r - e->nvtx));
}

unsigned apple_src_to_reg(struct apple_enc *e, pco_ref ref, unsigned scratch)
{
   uint32_t val;
   const unsigned r = apple_hw_reg(e, ref);

   if (scratch > APPLE_MAX_REG &&
       (r == ~0U || r > APPLE_MAX_REG || apple_ref_has_mods(ref))) {
      const unsigned k = apple_reload_scratch(e);
      if (k != ~0U)
         scratch = k;
   }

   /* 9.69: the pixel position (the prologue's two registers, e->pos_reg) as an
    * ALU operand too */
   if (e->fs && e->pos_reg && pco_ref_is_reg(ref) &&
       pco_ref_get_reg_class(ref) == PCO_REG_CLASS_SPEC &&
       (pco_ref_get_reg_index(ref) == PCO_SR_X_P ||
        pco_ref_get_reg_index(ref) == PCO_SR_Y_P) &&
       !apple_ref_has_mods(ref) && scratch <= APPLE_MAX_REG) {
      /* the prologue's registers are bank 1 (the move path's `0198` form):
       * copied into the scratch register */
      const unsigned pr =
         e->pos_reg + (pco_ref_get_reg_index(ref) == PCO_SR_Y_P);
      e->max_temp = MAX2(e->max_temp, scratch + 1);
      if (pr > APPLE_MAX_REG)
         apple_enc_home_read(e, apple_reg_word(e, scratch), pr); /* the move's source field ends at r31 */
      else
         EMIT(e,
              0x0198,
              apple_reg_word(e, scratch),
              (uint16_t)(0x0100 | pr << 2),
              A8_MOV_TAIL);
      return scratch;
   }

   if (apple_is_samp_num(e, ref) && scratch <= APPLE_MAX_REG) {
      e->max_temp = MAX2(e->max_temp, scratch + 1);
      apple_enc_samp_num(e, apple_reg_word(e, scratch));
      return scratch;
   }

   if (pco_ref_is_reg(ref) && (ref.flr || ref.abs || ref.neg))
      return src_mods_to_reg(e, ref, scratch);

   if (r != ~0U && r > APPLE_MAX_REG && r < 128 && !apple_ref_has_mods(ref) &&
       scratch <= APPLE_MAX_REG) {
      /* a home above r31: moved into the scratch register for this use */
      e->max_temp = MAX2(e->max_temp, MAX2(r, scratch) + 1);
      apple_enc_home_read(e, apple_reg_word(e, scratch), r);
      return scratch;
   }
   if (r != ~0U && !apple_ref_has_mods(ref)) {
      e->max_temp = MAX2(e->max_temp, r + 1);
      return r;
   }
   if (!pco_ref_is_reg(ref) || apple_ref_has_mods(ref) ||
       scratch > APPLE_MAX_REG)
      return ~0U;
   e->max_temp = MAX2(e->max_temp, scratch + 1);
   if (pco_ref_get_reg_class(ref) == PCO_REG_CLASS_CONST &&
       pco_const_reg_value(pco_ref_get_reg_index(ref), &val)) {
      apple_enc_mov_imm(e, apple_reg_word(e, scratch), val);
      return scratch;
   }
   if (pco_ref_get_reg_class(ref) == PCO_REG_CLASS_SHARED &&
       apple_enc_shared_move(e,
                             apple_reg_word(e, scratch),
                             pco_ref_get_reg_index(ref)))
      return scratch;
   return ~0U;
}

/* destination operand word: temporaries 0x0300 | 2r, pixel outputs 0x0100 | 2i
 * (9.08); 0 when not encodable */
uint16_t apple_dst_word(struct apple_enc *e, pco_ref ref)
{
   const unsigned r = apple_hw_reg(e, ref);

   if (apple_ref_has_mods(ref))
      return 0;
   if (r != ~0U && r < 128) {
      e->max_temp = MAX2(e->max_temp, r + 1);
      return apple_reg_word(e, r);
   }
   /* G4P_POOFF=n (limit probe P4): pixel outputs n registers further up (the
    * end of tile reads them via G4P_PB20) */
   if (pco_ref_is_reg(ref) &&
       pco_ref_get_reg_class(ref) == PCO_REG_CLASS_PIXOUT &&
       pco_ref_get_reg_index(ref) < 64)
      return 0x0100 | 2 * (pco_ref_get_reg_index(ref) +
                           (g4p_opt(POOFF) ? atoi(g4p_opt(POOFF)) : 0));
   return 0;
}

/*
 * A source of a vertex output write as a register number of the vertex shader's
 * register file (vertex inputs and temporaries are the same registers on the
 * A8, 8.99). Constants are loaded into a temporary above the inputs first.
 * Returns ~0 when not encodable.
 */

unsigned
apple_vertex_src_reg(struct apple_enc *e, pco_ref ref, unsigned scratch)
{
   uint32_t val;

   if (scratch > APPLE_MAX_REG) {
      const unsigned k = apple_reload_scratch(e);
      if (k != ~0U)
         scratch = k;
   }

   switch (pco_ref_get_reg_class(ref)) {
   case PCO_REG_CLASS_VTXIN:
   case PCO_REG_CLASS_TEMP:
      if (apple_hw_reg(e, ref) > APPLE_MAX_REG) {
         /* a home above r31 (9.63): into the scratch register */
         if (apple_hw_reg(e, ref) >= 128 || scratch > APPLE_MAX_REG)
            break;
         apple_enc_home_read(e, 0x0300 | 2 * scratch, apple_hw_reg(e, ref));
         e->max_temp = MAX2(e->max_temp, scratch + 1);
         return scratch;
      }
      e->max_temp = MAX2(e->max_temp, apple_hw_reg(e, ref) + 1);
      return apple_hw_reg(e, ref);
   case PCO_REG_CLASS_SHARED:
      /* a uniform written straight to an output (9.63: glmark2 terrain): into
       * the scratch register */
      if (scratch > APPLE_MAX_REG ||
          !apple_enc_shared_move(e,
                                 0x0300 | 2 * scratch,
                                 pco_ref_get_reg_index(ref)))
         break;
      e->max_temp = MAX2(e->max_temp, scratch + 1);
      return scratch;
   case PCO_REG_CLASS_CONST:
      if (scratch > APPLE_MAX_REG ||
          !pco_const_reg_value(pco_ref_get_reg_index(ref), &val))
         break;
      apple_enc_mov_imm(e, 0x0300 | 2 * scratch, val);
      e->max_temp = MAX2(e->max_temp, scratch + 1);
      return scratch;
   default:
      break;
   }
   apple_unsupported(e,
                     "vertex output source register class",
                     pco_ref_get_reg_class(ref));
   return ~0U;
}

/* the value of a constant source (immediate or constant register) */
bool apple_ref_const(pco_ref ref, uint32_t *val)
{
   if (apple_ref_has_mods(ref))
      return false;
   if (pco_ref_is_imm(ref)) {
      *val = pco_ref_get_imm(ref);
      return true;
   }
   return pco_ref_is_reg(ref) &&
          pco_ref_get_reg_class(ref) == PCO_REG_CLASS_CONST &&
          pco_const_reg_value(pco_ref_get_reg_index(ref), val);
}

/* a constant source, or a register holding a known constant (kval) */
bool apple_ref_known(struct apple_enc *e, pco_ref ref, uint32_t *val)
{
   const unsigned r = apple_hw_reg(e, ref);

   if (apple_ref_const(ref, val))
      return true;
   /*
    * 2026-12-21: not in fragment programs: some writers there leave the tracking stale (GLES31 texture.gather
    * 2d_array rgba8i: a register read as the FMA's C was taken for the constant 1.5 a group had left in it)
    */
   if (r < 64 && !e->fs && !apple_ref_has_mods(ref) && (e->kmask >> r) & 1) {
      *val = e->kval[r];
      return true;
   }
   return false;
}

/* a group whose compute store / atomic uses r0..r2 itself (no borrowing there)
 */
static bool cs_group_owns_low(const pco_igrp *g)
{
   for (unsigned p = 0; p < ARRAY_SIZE(g->instrs); p++)
      if (g->instrs[p] &&
          (g->instrs[p]->op == PCO_OP_ST || g->instrs[p]->op == PCO_OP_ATOMIC))
         return true;
   return false;
}

unsigned apple_new_scratch(struct apple_enc *e)
{
   unsigned r = e->nscratch++;

   /*
    * 2026-12-02: not a register this group borrowed (apple_scratch_pair borrows
    * without moving nscratch: a 16-word load's address pair borrowed r30..r31,
    * then its step constant got r31: "ld scratch: base r30 four r31").
    */
   for (unsigned b = 0; b < e->borrow_n; b++) {
      if (e->borrow_reg[b] == r) {
         r = e->nscratch++;
         b = ~0U; /* rescan */
      }
   }

   /* 9.69: compute, past r31: r0..r4 (apple_reload_scratch) in a group that
    * does not store (GLES3.1 builtin precision) */
   if (r > APPLE_MAX_REG && e->cs && e->cur_igrp &&
       !cs_group_owns_low(e->cur_igrp)) {
      const unsigned b = apple_reload_scratch(e);
      if (b <= APPLE_MAX_REG)
         return b;
   }
   /* 2026-11-28: vertex / fragment (compute after the low reload scratch), past
    * r31: a borrowed register (saved and restored around the group) */
   if (r > APPLE_MAX_REG && e->cur_igrp) {
      const unsigned b = apple_borrow_scratch(e);
      if (b <= APPLE_MAX_REG) {
         e->nscratch--;
         return b;
      }
   }
   if (r > APPLE_MAX_REG && g4p_opt(WSIDBG) && e->cur_igrp) {
      char ops[160] = "";
      for (unsigned p = 0; p < ARRAY_SIZE(e->cur_igrp->instrs); p++)
         if (e->cur_igrp->instrs[p] && strlen(ops) + 24 < sizeof(ops))
            snprintf(ops + strlen(ops),
                     sizeof(ops) - strlen(ops),
                     " %s",
                     pco_op_info[e->cur_igrp->instrs[p]->op].str);
      mesa_loge("pco/apple: scratch r%u in group:%s (group scratch from r%u)",
                r,
                ops,
                e->grp_scratch);
   }
   if (r > APPLE_MAX_REG)
      apple_unsupported(e, "scratch registers", r);
   e->max_temp = MAX2(e->max_temp, r + 1);
   return r;
}

/* a source in a register (a fresh scratch one for constants / shared
 * registers), ~0 when not encodable */
unsigned apple_int_src(struct apple_enc *e, pco_ref ref)
{
   /*
    * 9.69: an integer source's negate is two's complement, (x ^ ~0) + 1
    * (apple_src_to_reg's modifiers are the float ones: the f32 move flipped bit
    * 31, so a - b gave a | 0x80000000); an integer abs is not supported
    */
   /*
    * 9.69: an integer abs: max(x, -x) with the signed max (`x199 d a|b 21bb
    * 0008`, apple_enc_minmax_group's form); pco writes iabs as imadd32 |x| * 1
    * + 0 (GLES3 builtin_functions.common.abs.int*: the shaders were refused)
    */
   if (pco_ref_is_reg(ref) && ref.abs && !ref.oneminus && !ref.clamp &&
       !ref.flr) {
      pco_ref base = ref;
      base.abs = false;
      const bool neg = base.neg;
      base.neg = false;
      const unsigned r = apple_int_src(e, base);
      if (r == ~0U)
         return ~0U;
      const unsigned n = apple_new_scratch(e), one = apple_new_scratch(e),
                     t = apple_new_scratch(e);
      apple_enc_mov_imm(e, apple_reg_word(e, n), 0xffffffffu);
      apple_enc_alu2(e, apple_reg_word(e, n), r, n, ALU_XOR);
      apple_enc_mov_imm(e, apple_reg_word(e, one), 1);
      apple_enc_alu2(e, apple_reg_word(e, n), n, one, ALU_IADD);
      EMIT(e,
           A8_ALU2_W0(e->b1),
           apple_reg_word(e, t),
           (uint16_t)(r << 2 | (0x01 | n << 2) << 8),
           0x21bb,
           0x0008);
      if (neg) { /* -|x| */
         apple_enc_mov_imm(e, apple_reg_word(e, n), 0xffffffffu);
         apple_enc_alu2(e, apple_reg_word(e, t), t, n, ALU_XOR);
         apple_enc_alu2(e, apple_reg_word(e, t), t, one, ALU_IADD);
      }
      return e->failed ? ~0U : t;
   }
   if (pco_ref_is_reg(ref) && (ref.neg || ref.abs)) {
      if (ref.abs || ref.oneminus || ref.clamp || ref.flr)
         return ~0U;
      pco_ref base = ref;
      base.neg = false;
      const unsigned r = apple_int_src(e, base);
      if (r == ~0U)
         return ~0U;
      const unsigned t = apple_new_scratch(e), one = apple_new_scratch(e);
      apple_enc_mov_imm(e, apple_reg_word(e, t), 0xffffffffu);
      apple_enc_alu2(e, apple_reg_word(e, t), r, t, ALU_XOR);
      apple_enc_mov_imm(e, apple_reg_word(e, one), 1);
      apple_enc_alu2(e, apple_reg_word(e, t), t, one, ALU_IADD);
      return e->failed ? ~0U : t;
   }
   const unsigned sc = e->nscratch;
   const unsigned r = apple_src_to_reg(e, ref, sc);

   if (r == sc)
      e->nscratch++;
   return r;
}
