/*
 * Copyright © 2026 Jeroen Trappers
 * SPDX-License-Identifier: MIT
 *
 * A8 encoder (pco_apple_priv.h): fragment specifics: the execution mask, store
 * guards, discard and depth output.
 */

#include "pco_apple_priv.h"

/*
 * 2026-12-01, experimental (G4P_FSSTGUARD=n): a fragment store only from the
 * lanes the primitive covers. The tile-buffer stores of the GLES shader
 * executor's points (one pixel each) also run in the other three lanes of the
 * pixel's 2x2 quad and write the point's data into those pixels' slots (phone,
 * G4P_TBDBG scan of precision.transpose.lowp_fragment.mat2x4: 20 pixels written
 * below the 8192 x 3 target, every written 2x2 quad one value). Our store `2110
 * d 8100|p 4020` (cf065b45ec7) writes from every lane. Apple's A9 and A10
 * compilers store from a fragment function as the compare `0182 0101 0120 0129
 * 0110 a1bd 00b0` then the two-word store `(size << 11 | 0x0370 | 1) (pair <<
 * 10 | 0x80 | data << 1)` (mesa-orchard g5p_usc_fs_store_predicate /
 * g5p_usc_fs_store and g9p's fragment store, MIT: "its compare first, without
 * which the store writes nothing"). The A8's own iOS compute code has the same
 * compare with 0121 for 0129, followed by a mask push `86d1` (tgmem,
 * mem.barrier_dev: `0182 0101 0120 0121 0110 a1bd 00b0`, `01c8 0101 0102
 * 86d1`). 1: the compare, then a push `46d1` around our store (phone: changes
 * which lanes store, does not fix) 2: the compare, then a push `86d1` (the A8
 * iOS idiom after this compare) around our store 3: the compare, then Apple's
 * two-word store (no push) 4: the compare, a push `86d1`, Apple's two-word
 * store 5: no compare: the coverage read `8104 half` + wait (Orchard's A10
 * notes: Apple's [[sample_mask]] input) once in the prologue into two reserved
 * registers, then our proven fragment if (u32 compare 0 < coverage `61b6`, push
 *      `46d1`) around each store. Phone (2026-12-01, the per-store form, now
 * 7): fixes the executor's tile-buffer stores (transpose.lowp_fragment.mat2x4
 * Pass, nothing written outside the target), but three shaders with homes hung
 * the render: the read into r31 / r28 overwrote r32 (a home) / r29 (the store's
 * address), so the read writes two registers (taken as such: the register after
 * the coverage is reserved too). 7: 5's first form: the read before each store
 * into a borrowed register (hangs, kept for comparison) 6: the A8 iOS compute
 * idiom verbatim: the compare with 0121, a push `86d1`, our store Unset: no
 * change. None of these words has run in an A8 fragment program before (5: only
 * the 8104 read is new).
 */
unsigned apple_fsst_variant(struct apple_enc *e)
{
   const char *g = g4p_opt(FSSTGUARD);
   if (!e->fs)
      return 0;
   /* FSST_DEFAULT: the variant without the variable (5 since 2026-12-02:
    * measured on the phone); G4P_FSSTGUARD=0: none */
   const unsigned v = g ? (unsigned)atoi(g) : FSST_DEFAULT;
   return v <= 7 ? v : 0;
}

bool apple_shader_has_fs_store(pco_shader *shader)
{
   pco_foreach_func_in_shader (f, shader)
      pco_foreach_block_in_func (blk, f)
         pco_foreach_igrp_in_block (g, blk)
            for (unsigned p = 0; p < ARRAY_SIZE(g->instrs); p++)
               if (g->instrs[p] && (g->instrs[p]->op == PCO_OP_ST || g->instrs[p]->op == PCO_OP_ATOMIC))
                  return true;
   return false;
}

/*
 * Whether a store at the current fragment if depth can take its guard (one more
 * mask level). 2026-12-09: the limit was a fixed 6, from when ifs nested 7 deep;
 * when the if limit went to 12 (4707b3df113) the stores at depth 7..12 were left
 * unguarded, and the invalid lanes of a partly filled task (stale copies of a
 * finished pixel) wrote them after that pixel's guarded last store
 * (tools/vk/g4pvkfs G4PVKFS_NEST=12: 3..8 of 4096 words held an inner store's
 * value, along one diagonal). The guard may go one past the if limit.
 */
static bool apple_fsst_guard_depth_ok(const struct apple_enc *e)
{
   return e->fs_depth <= apple_if_depth_max(false);
}

bool apple_fsst_guard_begin(struct apple_enc *e)
{
   const unsigned v = apple_fsst_variant(e);
   if (!v)
      return false;
   if (v == 5) {
      /*
       * the coverage the prologue read into cov_reg (`8104` there, once): p = 0
       * < coverage, then our fragment if. cov_reg + 1 is ours too (the read is
       * taken to write two registers, see the prologue): zero there, and the
       * compare's destination.
       */
      /*
       * no guard, no store: without it helper and invalid lanes write memory. The refusal gets the shader compiled
       * again with fewer registers (pvr_arch_pipeline.c).
       */
      if (!e->fs_mask || !apple_fsst_guard_depth_ok(e)) {
         apple_unsupported(e, "fragment store below the deepest mask level", e->fs_depth);
         return false;
      }
      unsigned c = e->cov_reg;
      if (!c) {
         /* no room for it in the prologue: read before this store, into a pair
          * of this group (scratch or borrowed) */
         c = apple_scratch_pair(e);
         if (c == ~0U || c + 1 > APPLE_MAX_REG) {
            apple_unsupported(e, "no register pair for a fragment store's coverage", e->nscratch);
            return false;
         }
         EMIT(e, 0x8104, (uint16_t)(2 * c), A8_WAIT(0));
      }
      apple_enc_mov_imm(e, apple_reg_word(e, c + 1), 0);
      EMIT(e,
           0x0199,
           apple_reg_word(e, c + 1),
           (uint16_t)((c + 1) << 2 | (0x01 | c << 2) << 8),
           0x61b6,
           0x0008); /* p = 0 < cov */
      /*
       * the mask: outside any if, in the high half of c + 1 (ours until the
       * pop): the program's own mask register can sit above r31 (r36 in the
       * executor's 28-temporary fragment shaders), where the pop's source field
       * (0x0100 | 4 m + 2, bit 7 the last-read flag) reads another register:
       * the three hangs of 2026-12-01. Inside an if, the program's mask
       * (nested), below r32 only.
       */
      if (e->fs_depth == 0 && !g4p_opt(FSSTGUARDOLDMASK)) {
         e->fsst_mask = c + 1;
         EMIT(e,
              0x01c8,
              (uint16_t)(0x0100 | (2 * (c + 1) + 1)),
              0x0101,
              0x0120,
              0x46d1);
      } else {
         if (e->fs_mask > APPLE_MAX_REG && !g4p_opt(FSSTGUARDOLDMASK)) {
            apple_unsupported(e, "fragment store in an if with its mask register past r31", e->fs_mask);
            return false;
         }
         apple_fs_mask_op(e, 0x46d1, e->fs_depth == 0, false);
      }
      e->fs_depth++;
      return true;
   }
   if (v == 7) {
      /* the first form of 5 (2026-12-01): `8104` into a borrowed register
       * before each store, three borrowed */
      if (!e->fs_mask || !apple_fsst_guard_depth_ok(e))
         return false;
      const unsigned cov = apple_borrow_scratch(e),
                     zero = apple_borrow_scratch(e),
                     t = apple_borrow_scratch(e);
      if (cov == ~0U || zero == ~0U || t == ~0U) {
         if (g4p_opt(WSIDBG))
            mesa_loge(
               "pco/apple: G4P_FSSTGUARD=7: no registers to borrow, store unguarded");
         return false;
      }
      EMIT(e, 0x8104, (uint16_t)(2 * cov));
      EMIT(e, A8_WAIT(0));
      apple_enc_mov_imm(e, apple_reg_word(e, zero), 0);
      EMIT(e,
           0x0199,
           apple_reg_word(e, t),
           (uint16_t)(zero << 2 | (0x01 | cov << 2) << 8),
           0x61b6,
           0x0008); /* p = 0 < cov */
      apple_fs_mask_op(e, 0x46d1, e->fs_depth == 0, false);
      e->fs_depth++;
      return true;
   }
   EMIT(e,
        0x0182,
        0x0101,
        0x0120,
        v == 6 ? 0x0121 : 0x0129,
        0x0110,
        0xa1bd,
        0x00b0);
   if (v == 3 || !e->fs_mask || !apple_fsst_guard_depth_ok(e))
      return false;
   apple_fs_mask_op(e, v == 1 ? 0x46d1 : 0x86d1, e->fs_depth == 0, false);
   e->fs_depth++;
   return true;
}

void apple_fsst_guard_end(struct apple_enc *e, bool guard)
{
   if (!guard)
      return;
   e->fs_depth--;
   if (e->fsst_mask) {
      const unsigned h = 2 * e->fsst_mask + 1;
      EMIT(e,
           0x01c8,
           (uint16_t)(0x0100 | h),
           (uint16_t)(0x0100 | 2 * h | 0x80),
           0x46d2); /* the last read of it */
      e->fsst_mask = 0;
      return;
   }
   apple_fs_mask_op(e, 0x46d2, false, e->fs_depth == 0);
}

/* G4P_FSSTGUARD=3 / 4: Apple's two-word fragment store of one dword (data <=
 * r31, an even address pair <= r62) */
bool apple_fsst_apple_form(struct apple_enc *e, unsigned data, unsigned pair)
{
   const unsigned v = apple_fsst_variant(e);
   if (v != 3 && v != 4)
      return false;
   if (data > APPLE_MAX_REG || (pair & 1) || pair > 62) {
      if (g4p_opt(WSIDBG))
         mesa_loge(
            "pco/apple: Apple fragment store form: data r%u pair r%u out of its fields, the 2110 form",
            data,
            pair);
      return false;
   }
   EMIT(e,
        (uint16_t)(4u << 11 | 0x0370 | 1),
        (uint16_t)(pair << 10 | 0x80 | data << 1));
   return true;
}

/*
 * Discard (9.48): pco's ISP feedback is { tst.u32.z p0 = (cond == 0) } then {
 * if (p0) alphaf }. The A8's `6004` keeps the pixel when bit 0 of r0 is set and
 * drops it otherwise (g4pvar; iOS fs-discard2, fast punch-through pass): r0 =
 * cond ^ 1 (NIR booleans are 0 / ~0), 6004, r0 restored. True when the group
 * was one of these.
 */
bool apple_enc_discard_group(struct apple_enc *e, pco_igrp *igrp)
{
   const pco_instr *t = igrp->instrs[PCO_OP_PHASE_2_TST],
                   *be = igrp->instrs[PCO_OP_PHASE_BACKEND];

   if (!e->fs)
      return false;
   if (t && t->op == PCO_OP_TST && pco_ref_is_pred(t->dest[1]) &&
       pco_ref_is_null(igrp->dests.w[0]) &&
       pco_instr_get_mod(t, PCO_OP_MOD_TST_OP_MAIN) == PCO_TST_OP_MAIN_ZERO) {
      pco_ref cr;
      bool z;
      if (!apple_movc_operand(igrp, t->src[0], &cr, &z, 0) || z ||
          apple_ref_has_mods(cr)) {
         apple_unsupported(e, "discard condition", 0);
         return true;
      }
      e->disc_src = apple_hw_reg(e, cr);
      uint32_t k;
      e->disc_const_ok = e->disc_src == ~0U && pco_ref_is_reg(cr) &&
                         pco_ref_get_reg_class(cr) == PCO_REG_CLASS_CONST &&
                         pco_const_reg_value(pco_ref_get_reg_index(cr), &k);
      e->disc_const = e->disc_const_ok ? k : 0;
      if (e->disc_src == ~0U && !e->disc_const_ok) {
         apple_unsupported(e, "discard condition register", 0);
         return true;
      }
      return true;
   }
   if (!be || be->op != PCO_OP_ALPHAF)
      return false;
   const unsigned sc = e->ring_blocks ? e->ring_base : e->nscratch;
   if (sc + 2 > APPLE_MAX_REG + 1) {
      apple_unsupported(e, "discard scratch", sc);
      return true;
   }
   e->max_temp = MAX2(e->max_temp, sc + 2);
   EMIT(e, 0x0198, apple_reg_word(e, sc), 0x0100, A8_MOV_TAIL); /* t = r0 */
   /*
    * predicated on the preceding tst (the group's condition). 2026-12-15: 6004 keeps the samples whose bits are set
    * in r0 (probed on the phone at 4x: r0 = 1 / 2 / 4 / 8 one sample each, 3 / 5 two, f all, 0 none), so r0 =
    * ~cond: the condition is a drop mask (pco_nir_pvfio.c lower_isp_fb: ~0 when discarded, plus the samples the
    * sample masks and alpha to coverage drop). cond ^ 1 kept only sample 0 of a kept 4x pixel and samples 1..3 of a
    * discarded one. G4P_NOCOVMASK=1: as before.
    */
   const uint32_t flip = g4p_opt(NOCOVMASK) ? 1u : ~0u;
   if (e->disc_src != ~0U) {
      apple_enc_mov_imm(e, apple_reg_word(e, sc + 1), flip);
      apple_enc_alu2(e,
                     apple_reg_word(e, 0),
                     e->disc_src == 0 ? sc : e->disc_src,
                     sc + 1,
                     ALU_XOR);
   } else if (e->disc_const_ok) {
      /* a constant condition: the same rule, folded */
      apple_enc_mov_imm(e, apple_reg_word(e, 0), e->disc_const ^ flip);
   } else {
      apple_enc_mov_imm(e, apple_reg_word(e, 0), flip);
   }
   EMIT(e, 0x6004);
   EMIT(e,
        0x0198,
        apple_reg_word(e, 0),
        (uint16_t)(0x0100 | sc << 2),
        A8_MOV_TAIL); /* r0 = t */
   e->disc_src = ~0U;
   e->disc_const_ok = false;
   return true;
}

/*
 * 2026-12-02: fragment depth feedback (gl_FragDepth; Confirmed 2026-12-07 in
 * the A8 corpus (var/gpu-cap/gfx-usc.jsonl, Apple's B-depthout fragment
 * program: `04 21 04 00` = `2104 0004`, the depth from r2). Originally not seen
 * in an A8 capture; the A8's discard is `6004` (bytes 04 60, r0 implied),
 * Apple's A9 discard with a source `04 61 h 00` and its depth feedback `04 21 h
 * 00` (h = the source's half index: brkosebay's g5p_usc_depth_feedback /
 * g5p_usc_discard, MIT). Taken here as the same word on the A8: `2104 00h`.
 * With a discard in the same program: refused (one feedback only). On the phone
 * (2026-12-02) GLES3 shaders.fragdepth 3 -> 15 / 17 (left: compare.const,
 * write.const).
 */
bool apple_enc_depthf_group(struct apple_enc *e, pco_igrp *igrp)
{
   const pco_instr *be = igrp->instrs[PCO_OP_PHASE_BACKEND];
   if (!e->fs || !be || be->op != PCO_OP_DEPTHF)
      return false;
   /* the depth arrives routed through the group's s0 (`s0 = rN, is0 = s0 ...
    * depthf drc0, w0`) */
   unsigned r = apple_hw_reg(e, apple_group_src(igrp, be->src[1]));
   if (r == ~0U)
      r = apple_hw_reg(e, igrp->srcs.s[0]);
   /*
    * 2026-12-07: a constant depth (`s0 = sc64`: gl_FragDepth = 1.0 / 0.0,
    * Vulkan depth.out_of_range and the renderpass depth / stencil resolve
    * passes, GLES3 fragdepth write.const / compare.const): into a scratch
    * register first. G4P_NODEPTHFCONST=1: refused as before.
    */
   uint32_t kv;
   if (r == ~0U && !g4p_opt(NODEPTHFCONST)) {
      const pco_ref ks = pco_ref_is_reg(apple_group_src(igrp, be->src[1]))
                            ? apple_group_src(igrp, be->src[1])
                            : igrp->srcs.s[0];
      if (pco_ref_is_reg(ks) &&
          pco_ref_get_reg_class(ks) == PCO_REG_CLASS_CONST &&
          !apple_ref_has_mods(ks) &&
          pco_const_reg_value(pco_ref_get_reg_index(ks), &kv)) {
         const unsigned t = apple_new_scratch(e);
         if (t <= APPLE_MAX_REG) {
            apple_enc_mov_imm(e, apple_reg_word(e, t), kv);
            e->max_temp = MAX2(e->max_temp, t + 1);
            r = t;
         }
      }
   }
   if (r > APPLE_MAX_REG || e->disc_src != ~0U || e->disc_const_ok ||
       pco_instr_get_exec_cnd(be) != PCO_EXEC_CND_E1_ZX) {
      apple_unsupported(e, "depthf", PCO_OP_DEPTHF);
      return true;
   }
   EMIT(e, 0x2104, (uint16_t)(2 * r));
   return true;
}

/*
 * An if (9.42): p = 0 < cond (u32 compare 61b6 into a scratch register: p is
 * the compare's truth); `21c8 m m 46d1` leaves the p lanes active, then-body,
 * `46d4` the other lanes, else-body, `46d2` restores. The prologue, interlogue
 * and epilogue hold Rogue's predicated-execution bookkeeping (cndst / cndef /
 * cndend / br): not encoded. One level deep (the frame's mask register m).
 */
/*
 * Fragment programs (9.47, iOS fs-loop + g4pvar): mask ops are `01c8` (bank 1)
 * on a 16-bit half register h (inside the register window): destination byte h,
 * source byte 2h; no frame, so the outermost push takes an immediate source
 * (`01c8 h 0101 0120 op`).
 */
void apple_fs_mask_op(struct apple_enc *e, uint16_t op, bool imm_src, bool last)
{
   const unsigned h = 2 * e->fs_mask + 1;

   /* 2026-12-22: the source byte holds 2h in 7 bits, bit 7 is the last pop: a mask above r31 ran as another op */
   if (e->fs_mask > APPLE_MAX_REG) {
      apple_unsupported(e, "mask register", e->fs_mask);
      e->shader->data.common.apple_cf_scratch_refusal = true;
      return;
   }
   if (imm_src)
      EMIT(e, 0x01c8, (uint16_t)(0x0100 | h), 0x0101, 0x0120, op);
   else
      EMIT(e,
           0x01c8,
           (uint16_t)(0x0100 | h),
           (uint16_t)(0x0100 | 2 * h | (last ? 0x80 : 0)),
           op);
}
