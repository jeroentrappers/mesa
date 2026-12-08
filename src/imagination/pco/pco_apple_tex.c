/*
 * Copyright © 2026 Jeroen Trappers
 * SPDX-License-Identifier: MIT
 *
 * A8 encoder (pco_apple_priv.h): texture sampling and varying iteration.
 */

#include "pco_apple_priv.h"

/*
 * 2026-12-01 (experiment, G4P_PERSAMPLE=1): the running sample's index (pco's
 * SAMP_NUM special register), read as Apple's 4x end of tile reads it before
 * its multisample fetch: `0198 d 0119 0110 0154 0038` (re/MSAA-A8.md section 3;
 * Apple then forms sample << 16 with alu3.f0 #0, r, #0x10). The source words
 * are a guess from that one capture: G4P_SAMPIDSRC=w2:w3 (hex) tries others on
 * the phone. Not encodable (as before) without the switch.
 */
bool apple_is_samp_num(struct apple_enc *e, pco_ref ref)
{
   return e->fs && g4p_opt(PERSAMPLE) && pco_ref_is_reg(ref) &&
          pco_ref_get_reg_class(ref) == PCO_REG_CLASS_SPEC &&
          pco_ref_get_reg_index(ref) == PCO_SR_SAMP_NUM &&
          !apple_ref_has_mods(ref);
}

void apple_enc_samp_num(struct apple_enc *e, uint16_t dst)
{
   unsigned w2 = 0x0119, w3 = 0x0110;
   const char *v = g4p_opt(SAMPIDSRC);
   if (v)
      sscanf(v, "%x:%x", &w2, &w3);
   EMIT(e, 0x0198, dst, (uint16_t)w2, (uint16_t)w3, A8_MOV_TAIL);
}

/* a shared-register vector's first register, ~0 if @ref is not one */
static unsigned shared_base(pco_ref ref)
{
   if (!pco_ref_is_reg(ref) ||
       pco_ref_get_reg_class(ref) != PCO_REG_CLASS_SHARED ||
       apple_ref_has_mods(ref))
      return ~0U;
   return pco_ref_get_reg_index(ref);
}

/*
 * Fragment varyings and textures (re/GPU-BRINGUP.md 9.13, 9.33):
 * - iterate components into registers d..: `1118 (0x8100 | 2d) <coefficient
 * index>` per pair of components (each component has 4 coefficients), then a
 * wait;
 * - sample: `W0 W1 W2 W3 W4 W5` + wait. W0 = 0x191a | sampler shared offset / 4
 * << 14 | f32 result (4 registers)
 *   << 13; W1 = 0x4100 | 2 x destination; W2 = 0x0100 | 2 x image state shared
 * offset; W3 = 0x0188 (2D, normalised); W4 = 0x0100 | 2 x coordinate register;
 * W5 = 0x8000;
 * - pack two f32 into an f16 pair: per half `1189 (0x0300 | 2d + half) (0x01 |
 * (0x01 | rs << 2) << 8) 01a0 0b44 0070` (f32 -> f16 add of 0, the iOS
 * pack_half2 kernel; source byte 0x01 | r << 2).
 */
bool apple_enc_tex(struct apple_enc *e, pco_igrp *igrp, pco_instr *instr)
{
   uint32_t k;

   switch (instr->op) {
   case PCO_OP_FITR:
   case PCO_OP_FITRP: {
      /*
       * fitr (no perspective: Zink's blit / clear shaders) iterated as fitrp:
       * the same for w = 1 (the blitter's quads) [M: noperspective varyings of
       * 3D geometry]
       */
      const bool persp = instr->op == PCO_OP_FITRP;
      const pco_ref d = apple_group_src(igrp, instr->dest[0]),
                    cf = apple_group_src(igrp, instr->src[1]);
      const pco_ref w = persp ? apple_group_src(igrp, instr->src[2])
                              : pco_ref_hwreg(0, PCO_REG_CLASS_COEFF);
      const unsigned r = apple_hw_reg(e, d);
      if (e->shader->stage != MESA_SHADER_FRAGMENT ||
          !apple_ref_const(instr->src[persp ? 3 : 2], &k) || !k || k > 4 ||
          r + k > 128 ||
          /* centroid / sample: the pixel centre, as the A8 renders
             single-sampled only (9.69) */
          (pco_instr_get_mod(instr, PCO_OP_MOD_ITR_MODE) !=
              PCO_ITR_MODE_PIXEL &&
           ((pco_instr_get_mod(instr, PCO_OP_MOD_ITR_MODE) !=
                PCO_ITR_MODE_CENTROID &&
             pco_instr_get_mod(instr, PCO_OP_MOD_ITR_MODE) !=
                PCO_ITR_MODE_SAMPLE))) ||
          pco_instr_get_mod(instr, PCO_OP_MOD_SAT) || !pco_ref_is_reg(cf) ||
          pco_ref_get_reg_class(cf) != PCO_REG_CLASS_COEFF ||
          !pco_ref_is_reg(w) ||
          pco_ref_get_reg_class(w) != PCO_REG_CLASS_COEFF ||
          pco_ref_get_reg_index(w) != 0 || pco_ref_get_reg_index(cf) > 0xff) {
         if (g4p_opt(WSIDBG))
            mesa_loge(
               "pco/apple: fitr refused: stage %d k %u r %u mode %u sat %u cf %u",
               e->shader->stage,
               k,
               r,
               pco_instr_get_mod(instr, PCO_OP_MOD_ITR_MODE),
               pco_instr_get_mod(instr, PCO_OP_MOD_SAT),
               pco_ref_is_reg(cf) ? pco_ref_get_reg_index(cf) : ~0u);
         return false;
      }
      const unsigned c0 = pco_ref_get_reg_index(cf);
      /*
       * gl_FragCoord.z / .w (2026-11-29): the position sets (pco: Z at set 0, W
       * after it) read screen-linear, one component: `0918 2d` (Apple's A8
       * form, in OrchardLinux/mesa 80aea79a2, MIT), `0918 (0x0100 | 2d) cf` for
       * a later set (their inference). The perspective pair iterate divided Z
       * by set 0, itself (z / z = 1).
       */
      if (!persp && k == 1 && r <= APPLE_MAX_REG && !(c0 & 3) &&
          c0 < 4u * (e->shader->data.fs.uses.z + e->shader->data.fs.uses.w)) {
         e->max_temp = MAX2(e->max_temp, r + 1);
         if (c0)
            EMIT(e, 0x0918, (uint16_t)(0x0100 | 2 * r), (uint16_t)c0);
         else
            EMIT(e, 0x0918, (uint16_t)(2 * r));
         EMIT(e, A8_WAIT(0));
         return true;
      }
      /*
       * pairs of components (9.35: coefficients 4 apart per component,
       * 2-component f32 iterates): an odd last component goes through a scratch
       * pair and a move
       */
      if (r + k > APPLE_MAX_REG + 1 && r < 128) {
         /* a destination past r31: iterate into scratch pairs, then move each
          * component into place */
         unsigned base = e->nscratch;
         /*
          * no scratch pair below r32: with homes in use r0..r2 are the RA's
          * reload registers (pco_ra.c), free at an iterate (its sources are
          * coefficients); a pair of components at a time
          */
         if (base + ((k + 1) & ~1u) > APPLE_MAX_REG + 1 &&
             e->shader->data.common.spilled_temps && k <= 2)
            base = e->nvtx; /* temporaries 0, 1 (reload registers) */
         else if (base + ((k + 1) & ~1u) > APPLE_MAX_REG + 1 &&
                  e->shader->data.common.spilled_temps) {
            /*
             * 9.69: three / four components through the two reload registers, a
             * pair at a time (iterate, wait, the moves into place): GLES3
             * transform_feedback.random* fragment shaders (r31..r33, scratch at
             * r35)
             */
            const unsigned rb = e->nvtx;
            e->max_temp = MAX2(e->max_temp, rb + 2);
            for (unsigned c = 0; c < k; c += 2) {
               EMIT(e,
                    0x1118,
                    (uint16_t)(0x8100 | 2 * rb),
                    (uint16_t)(c0 + 4 * c));
               EMIT(e, A8_WAIT(0));
               for (unsigned u = c; u < MIN2(c + 2, k); u++) {
                  e->max_temp = MAX2(e->max_temp, r + u + 1);
                  apple_enc_alu2(e,
                                 apple_reg_word(e, r + u),
                                 rb + (u - c),
                                 rb + (u - c),
                                 ALU_OR);
               }
            }
            return !e->failed;
         }
         if (base + ((k + 1) & ~1u) > APPLE_MAX_REG + 1) {
            if (g4p_opt(WSIDBG))
               mesa_loge(
                  "pco/apple: fitr past r31: no scratch pair (r %u k %u scratch %u)",
                  r,
                  k,
                  base);
            return false;
         }
         e->max_temp = MAX2(e->max_temp, base + ((k + 1) & ~1u));
         for (unsigned c = 0; c < k; c += 2)
            EMIT(e,
                 0x1118,
                 (uint16_t)(0x8100 | 2 * (base + c)),
                 (uint16_t)(c0 + 4 * c));
         EMIT(e, A8_WAIT(0));
         for (unsigned c = 0; c < k; c++) {
            e->max_temp = MAX2(e->max_temp, r + c + 1);
            apple_enc_alu2(e,
                           apple_reg_word(e, r + c),
                           base + c,
                           base + c,
                           ALU_OR);
         }
         return true;
      }
      for (unsigned c = 0; c < k; c += 2) {
         if (c + 1 < k) {
            e->max_temp = MAX2(e->max_temp, r + c + 2);
            EMIT(e,
                 0x1118,
                 (uint16_t)(0x8100 | 2 * (r + c)),
                 (uint16_t)(c0 + 4 * c));
         } else if (r + c + 1 <= APPLE_MAX_REG && r + c + 1 >= e->nscratch &&
                    !(e->kmask & (1ull << (r + c + 1)))) {
            /*
             * odd last component: a pair iterate into (r + c, r + c + 1): the
             * register after the varying is written too; safe when that one is
             * a scratch register (iterates come first; through a far scratch
             * pair the component came out wrong, 9.59)
             */
            e->max_temp = MAX2(e->max_temp, r + c + 2);
            EMIT(e,
                 0x1118,
                 (uint16_t)(0x8100 | 2 * (r + c)),
                 (uint16_t)(c0 + 4 * c));
         } else if (r + c + 1 <= APPLE_MAX_REG &&
                    e->nscratch <= APPLE_MAX_REG && e->nscratch != r + c &&
                    e->nscratch != r + c + 1) {
            /*
             * odd last component with a temporary in the next register: kept in
             * a scratch register across the pair iterate. kmask (known
             * constants) is no liveness: a pair iterate of one component
             * clobbered the component iterated just before into that register
             * (GLES3.1 separate_shader.random.11: r5 / r6), the
             * layout-dependent failures of the flat splits
             */
            const unsigned sv = apple_new_scratch(e);
            apple_enc_alu2(e,
                           apple_reg_word(e, sv),
                           r + c + 1,
                           r + c + 1,
                           ALU_OR);
            e->max_temp = MAX2(e->max_temp, r + c + 2);
            EMIT(e,
                 0x1118,
                 (uint16_t)(0x8100 | 2 * (r + c)),
                 (uint16_t)(c0 + 4 * c));
            EMIT(e, A8_WAIT(0));
            apple_enc_alu2(e, apple_reg_word(e, r + c + 1), sv, sv, ALU_OR);
         } else if (r + c + 1 <= APPLE_MAX_REG) {
            /* the same with no scratch below r32 (2026-11-28): kept above the
             * homes (wide forms) */
            const unsigned hv = apple_high_scratch(e);
            apple_enc_alu2(e,
                           apple_reg_word(e, hv),
                           r + c + 1,
                           r + c + 1,
                           ALU_OR);
            e->max_temp = MAX2(e->max_temp, r + c + 2);
            EMIT(e,
                 0x1118,
                 (uint16_t)(0x8100 | 2 * (r + c)),
                 (uint16_t)(c0 + 4 * c));
            EMIT(e, A8_WAIT(0));
            apple_enc_home_read(e, apple_reg_word(e, r + c + 1), hv);
         } else {
            if (g4p_opt(WSIDBG))
               mesa_loge(
                  "pco/apple: fitr odd component: r %u c %u k %u kmask %d scratch %u",
                  r,
                  c,
                  k,
                  r + c + 1 <= 63 ? (int)((e->kmask >> (r + c + 1)) & 1) : -1,
                  e->nscratch);
            return false;
         }
      }
      EMIT(e, A8_WAIT(0));
      return true;
   }
   case PCO_OP_SMP: {
      const pco_ref d = apple_group_src(igrp, instr->dest[0]);
      const unsigned tex = shared_base(apple_group_src(igrp, instr->src[1]));
      const unsigned coords =
         apple_hw_reg(e, apple_group_src(igrp, instr->src[2]));
      const unsigned smp = shared_base(apple_group_src(igrp, instr->src[3]));
      const unsigned r = apple_hw_reg(e, d);
      /*
       * Zink samples GL 2D textures as `smp.3d` (u, v, layer, bias) with LOD
       * bias / per-pixel LOD: sampled as 2D from (u, v): exact for layer 0 and
       * a zero bias, the cases seen so far (glmark2 texture, 9.59) [M: arrays,
       * 3D textures, bias]
       */
      const unsigned dim = pco_instr_get_mod(instr, PCO_OP_MOD_DIM),
                     lod = pco_instr_get_mod(instr, PCO_OP_MOD_LOD_MODE);
      /*
       * 9.69 (probe P1): the array form, iOS's B-tex-2darray: W1 bit 15 and W3
       * 0x0810 on the 2D sample (`591a c100 0100 0998 0100 8000`), the layer
       * after u, v in the coordinate vector; implicit level, fragment only
       * (captured form)
       */
      const bool arr = pco_instr_get_mod(instr, PCO_OP_MOD_ARRAY);
      if (arr && (e->shader->stage != MESA_SHADER_FRAGMENT ||
                  dim != PCO_DIM_2D || lod != PCO_LOD_MODE_NORMAL)) {
         if (g4p_opt(SMPDBG))
            mesa_loge("smp arr refused: stage %d dim %u lod %u",
                      e->shader->stage,
                      dim,
                      lod);
         SMP_FAIL();
      }
      /*
       * 9.69 (probe P1): texture address override, iOS's B-tex-2darray form: W1
       * bit 15 with the bias-level form W3 0x0998; coordinate vector u, v,
       * bias, address low, address high (iOS: r2 = 0, the address = the state's
       * base + layer x the layer size from a DMA'd block; Rogue's .tao takes
       * the same vector)
       */
      const bool tao = pco_instr_get_mod(instr, PCO_OP_MOD_TAO);
      /* the explicit-level form (W3 0x09a8, u, v, level, address): not in the
       * captures, works (GLES3 cube mipmap sizes) */
      /*
       * 9.69: compute too (Vulkan binding_model / robustness2 / synchronization
       * array samples): the fragment form at an explicit level; a bias is the
       * level in compute (no derivatives: the implicit level is the base), same
       * vector u, v, level, address. On by default since compute samples take
       * the vertex form; with the fragment form all 11 newly encoded Vulkan
       * compute cases crashed (binding_model shader_access 1d/2d/cube arrays,
       * robustness2 null-descriptor 2d_array): the compute form is not this one
       * yet
       */
      const bool cs_tao = tao && e->shader->stage == MESA_SHADER_COMPUTE;
      /*
       * 2026-11-28: the native cube sample (pco_nir_tex.c apple_cube, carried
       * as .schedswap): iOS's `591a 4100 0100 01c8 0100 8000`, W3 bit 6 over
       * the 2D 0188: three coordinates, the raw direction (x, y, z), implicit
       * level; fragment only (the captured form), on a twiddled CUBE state
       * (pvr_arch_tex_state.c)
       */
      const bool cube = pco_instr_get_mod(instr, PCO_OP_MOD_SCHEDSWAP);
      /*
       * iOS phase-B capture 2026-12-02 (B3, fragment texture3d / texturecube):
       * W3 bit 6 is the three-coordinate form for 3D and cube alike; bits 5:4
       * the level mode (0x10 bias, 0x20 explicit level, 0x30 gradients); bit 11
       * the value per lane in the register after the coordinates (without it: a
       * shared dword, the tail's low bits, 0x8010). Captured: 01c8 implicit,
       * 01e8 / 09e8 level (shared / per pixel), 01d8 bias (shared), 01f8
       * gradients with the vector (x, y, z, dPdx.x, dPdy.x, dPdx.y, dPdy.y,
       * dPdx.z, dPdy.z): the gradients interleaved as pco emits them (the
       * captured gradient3d((0.25, 0, 0), (0, 0.25, 0)) sat in r3..r8 as 0.25 0
       * 0 0.25 0 0). fragment 3D / cube bias as the per-lane 09d8 (inferred:
       * 01d8 + bit 11, as 2D's 0998), default since 2026-12-03 (phone: GLES3 3D
       * / cube texture cases 78 -> 87 / 87, Vulkan 24 -> 52 / 52);
       *   G4P_SMPBIAS2D=1: fragment 2D bias as the per-lane 0998 (the address
       * override's bias form without W1 bit 15; the plain 0188 drops the bias:
       * GLES3 mipmap.2d.bias). fragment 3D / cube textureGrad as 01f8
       * (captured), default. G4P_SMPGRAD2D=1: 2D as 01b8 (inferred, vector u,
       * v, dPdx.x, dPdy.x, dPdx.y, dPdy.y). Off: the gradients become a level
       * (pco_nir.c), as before.
       */
      const bool fs_stage = e->shader->stage == MESA_SHADER_FRAGMENT;
      const bool xbias = fs_stage && lod == PCO_LOD_MODE_BIAS && !tao && !arr &&
                         (cube || g4p_opt(SMPBIAS2D));
      const bool xgrad = fs_stage && lod == PCO_LOD_MODE_GRADIENTS && !tao &&
                         !arr && (cube || g4p_opt(SMPGRAD2D));
      if (cube && ((e->shader->stage != MESA_SHADER_FRAGMENT &&
                    e->shader->stage != MESA_SHADER_VERTEX) ||
                   (e->shader->stage == MESA_SHADER_FRAGMENT &&
                    lod != PCO_LOD_MODE_NORMAL && lod != PCO_LOD_MODE_REPLACE &&
                    !xbias && !xgrad) ||
                   (lod != PCO_LOD_MODE_NORMAL && lod != PCO_LOD_MODE_REPLACE &&
                    !xbias && !xgrad) ||
                   tao || arr || dim != PCO_DIM_3D)) {
         if (g4p_opt(SMPDBG))
            mesa_loge("smp cube refused: stage %d dim %u lod %u tao %d arr %d",
                      e->shader->stage,
                      dim,
                      lod,
                      tao,
                      arr);
         SMP_FAIL();
      }
      if (tao && ((e->shader->stage != MESA_SHADER_FRAGMENT &&
                   e->shader->stage != MESA_SHADER_VERTEX && !cs_tao) ||
                  dim != PCO_DIM_2D ||
                  (lod != PCO_LOD_MODE_BIAS && lod != PCO_LOD_MODE_REPLACE) ||
                  coords + 5 > APPLE_MAX_REG + 1)) {
         if (g4p_opt(SMPDBG))
            mesa_loge("smp tao refused: stage %d dim %u lod %u coords r%u",
                      e->shader->stage,
                      dim,
                      lod,
                      coords);
         SMP_FAIL();
      }
      if (tao)
         e->max_temp = MAX2(e->max_temp, coords + 5);
      if (!apple_ref_const(instr->src[5], &k) || !k || k > 4 || tex == ~0U ||
          tex % 4 || tex > 0x7c || smp == ~0U || smp % 4 ||
          smp > (g4p_opt(SMP44) ? 44u : 60u) || coords > APPLE_MAX_REG ||
          r + 4 > APPLE_MAX_REG + 1 ||
          (!pco_ref_is_null(apple_group_src(igrp, instr->src[4])) &&
           lod != PCO_LOD_MODE_BIAS) ||
          (dim != PCO_DIM_2D && dim != PCO_DIM_3D) ||
          (lod != PCO_LOD_MODE_NORMAL && lod != PCO_LOD_MODE_BIAS &&
           lod != PCO_LOD_MODE_REPLACE && !xgrad) ||
          (xgrad &&
           coords + (cube || dim == PCO_DIM_3D ? 9 : 6) > APPLE_MAX_REG + 1) ||
          pco_instr_get_mod(instr, PCO_OP_MOD_PROJ) ||
          pco_instr_get_mod(instr, PCO_OP_MOD_INTEGER) ||
          pco_instr_get_mod(instr, PCO_OP_MOD_F16)) {
         if (g4p_opt(WSIDBG))
            mesa_loge(
               "pco/apple: smp refused: stage %d chans %u tex sh%u smp sh%u coords r%u dst r%u dim %u lod %u "
               "lod src %d proj %u int %u f16 %u",
               e->shader->stage,
               apple_ref_const(instr->src[5], &k) ? k : 99,
               tex,
               smp,
               coords,
               r,
               dim,
               lod,
               !pco_ref_is_null(apple_group_src(igrp, instr->src[4])),
               pco_instr_get_mod(instr, PCO_OP_MOD_PROJ),
               pco_instr_get_mod(instr, PCO_OP_MOD_INTEGER),
               pco_instr_get_mod(instr, PCO_OP_MOD_F16));
         SMP_FAIL();
      }
      e->max_temp = MAX2(e->max_temp, MAX2(r + 4, coords + 3));
      if (xgrad)
         e->max_temp =
            MAX2(e->max_temp, coords + (cube || dim == PCO_DIM_3D ? 9 : 6));
      /* crn: the scratch registers a copied vector takes (the result after
       * them) */
      unsigned cr = coords, crn = 3;
      /*
       * Apple's forms (brkosebay's sample_g4p(), from AGXMetalA8 captures):
       * vertex samples `3d1a … 05a8 … 801c` (Apple's constant level); a
       * fragment sample at an explicit level W3 `09a8` with the level in the
       * register after the coordinate (2D: coordinate vector u, v, level;
       * Zink's 3D-as-2D u, v, layer, level: the level copied next to u, v in
       * scratch registers)
       */
      /*
       * compute samples take the vertex form too: with the fragment one they
       * wrote nothing (the result read back as the coordinates: Vulkan
       * binding_model.shader_access *.compute.*), like vertex programs they
       * keep their temporaries in bank 3.
       */
      /*
       * ... except plain texel fetches (nncoords without an address override:
       * texel buffers lost the job in that form); array fetches (robustness2
       * 2d_array) need it
       */
      const bool vtx =
                    e->shader->stage == MESA_SHADER_VERTEX ||
                    (e->shader->stage == MESA_SHADER_COMPUTE &&
                     (!pco_instr_get_mod(instr, PCO_OP_MOD_NNCOORDS) || tao)),
                 xlod = !vtx && (lod == PCO_LOD_MODE_REPLACE ||
                                 (cs_tao && lod == PCO_LOD_MODE_BIAS));
      /*
       * 9.69 (iOS capture 2026-11-27, re/A8-GPU-MODEL.md section 3): the vertex
       * / compute sample at a per-lane level, W3 0x0da8 (the constant-level
       * 05a8 + bit 11) with the tail 0x8000 (the constant form's 801c names the
       * shared dword holding the level), the level in the register after u, v:
       * pco's own vector (u, v, level, address for the override), so nothing is
       * copied. A bias in compute is the level (no derivatives).
       */
      const bool vlod = vtx && (lod == PCO_LOD_MODE_REPLACE ||
                                (e->shader->stage == MESA_SHADER_COMPUTE &&
                                 lod == PCO_LOD_MODE_BIAS));
      /*
       * 9.69: a vertex address-override sample takes the address right after u,
       * v (the vertex form's level is not in its vector: ISA.md "Sampling");
       * with the level there it read the level as the address (MMU fault). u, v
       * and the address are copied together into scratch registers (GLES3
       * texture_functions.texture.*2darray*_vertex, isamplercube_vertex pass)
       */
      /*
       * opt-in (G4P_TAOINPLACE=1): the cases it encoded (robustness2
       * null-descriptor 2d_array.comp) then sampled a null descriptor and lost
       * the job, where refused they failed
       */
      if (vtx && tao && e->nscratch + 4 > APPLE_MAX_REG + 1 &&
          e->shader->stage == MESA_SHADER_COMPUTE && g4p_opt(TAOINPLACE)) {
         /*
          * no four scratch registers (compute programs short of registers:
          * Vulkan robustness2 2d_array.comp): the address moved down over the
          * level in the coordinate vector itself (built for the sample, dead
          * after)
          */
         apple_enc_alu2(e,
                        apple_reg_word(e, coords + 2),
                        coords + 3,
                        coords + 3,
                        ALU_OR);
         apple_enc_alu2(e,
                        apple_reg_word(e, coords + 3),
                        coords + 4,
                        coords + 4,
                        ALU_OR);
      } else if (vtx && tao && !vlod) {
         const unsigned sc = e->nscratch;
         if (sc + 4 > APPLE_MAX_REG + 1)
            SMP_FAIL();
         apple_enc_alu2(e, apple_reg_word(e, sc), coords, coords, ALU_OR);
         apple_enc_alu2(e,
                        apple_reg_word(e, sc + 1),
                        coords + 1,
                        coords + 1,
                        ALU_OR);
         apple_enc_alu2(e,
                        apple_reg_word(e, sc + 2),
                        coords + 3,
                        coords + 3,
                        ALU_OR);
         apple_enc_alu2(e,
                        apple_reg_word(e, sc + 3),
                        coords + 4,
                        coords + 4,
                        ALU_OR);
         e->max_temp = MAX2(e->max_temp, sc + 4);
         cr = sc;
      }
      /*
       * a 2D gradient sample on a 2D view of a 3D slice (Zink's GL 2D textures:
       * u, v, slice, then the gradients padded to three, dPdx.x, dPdy.x,
       * dPdx.y, dPdy.y, 0, 0): u, v and the four gradients copied together
       */
      if (xgrad && dim == PCO_DIM_3D && !cube) {
         const unsigned sc = e->nscratch;
         if (sc + 6 > APPLE_MAX_REG + 1 || coords + 7 > APPLE_MAX_REG + 1)
            SMP_FAIL();
         for (unsigned c = 0; c < 6; c++)
            apple_enc_alu2(e,
                           apple_reg_word(e, sc + c),
                           coords + c + (c >= 2),
                           coords + c + (c >= 2),
                           ALU_OR);
         e->max_temp = MAX2(e->max_temp, sc + 6);
         cr = sc;
         crn = 6;
      }
      /* (a 2D view of a 3D slice, u, v, slice, bias: the bias moved next to u,
       * v as the level is) */
      if ((xlod || vlod || xbias) && dim == PCO_DIM_3D && !cube) {
         const unsigned sc = e->nscratch;
         if (sc + 3 > APPLE_MAX_REG + 1)
            SMP_FAIL();
         apple_enc_alu2(e, apple_reg_word(e, sc), coords, coords, ALU_OR);
         apple_enc_alu2(e,
                        apple_reg_word(e, sc + 1),
                        coords + 1,
                        coords + 1,
                        ALU_OR);
         apple_enc_alu2(e,
                        apple_reg_word(e, sc + 2),
                        coords + 3,
                        coords + 3,
                        ALU_OR);
         e->max_temp = MAX2(e->max_temp, sc + 3);
         cr = sc;
      }
      /*
       * fewer than four channels (9.63): the sample writes four registers; into
       * scratch registers, then the channels wanted are moved (the registers
       * after the destination may be live)
       */
      unsigned sd = r, save = 0;
      if (k < 4) {
         sd = cr == e->nscratch ? e->nscratch + crn : e->nscratch;
         if (sd + 4 > APPLE_MAX_REG + 1) {
            /*
             * no four scratch registers below r32 (vertex programs with the
             * scratch at r29, GLES3 texturegrad / textureprojlod vertex cases):
             * the registers after the destination are saved above the homes,
             * the sample writes r..r+3, then they are restored.
             */
            if (r + 4 > APPLE_MAX_REG + 1)
               SMP_FAIL();
            save = apple_high_scratch(e);
            e->max_temp = MAX2(e->max_temp, save + 4 - k);
            for (unsigned c = k; c < 4; c++)
               apple_enc_alu2(e,
                              apple_reg_word(e, save + c - k),
                              r + c,
                              r + c,
                              ALU_OR);
            sd = r;
         } else {
            e->max_temp = MAX2(e->max_temp, sd + 4);
         }
      }
      /* the sampler field is absolute: shared offset / 4, 0..12 (g4pvk
       * TRI=4, 9.60); pipeline puts them there */
      /*
       * the sampler's four-dword slot: W0 bits 15:14 and W2 bits 10:9
       * (brkosebay's multi-image form), four bits: slots 0..15, shared
       * registers up to 60 (9.69: was 0..11; Vulkan compute layouts put
       * samplers at sh52 / sh56)
       */
      const unsigned slot = smp / 4;
      /* the address override's bits: W1 bit 15 (.tao) with the bias-level W3
       * 0x0998 (re/A8-GPU-MODEL.md P1) */
      const bool arrbits = tao;
      EMIT(e,
           (uint16_t)((vtx ? 0x3d1a : 0x391a) | (slot & 3) << 14),
           (uint16_t)((arrbits ? 0xc100 : 0x4100) | 2 * sd),
           (uint16_t)(0x0100 | (slot >> 2) << 9 | 2 * tex),
           /*
            * 2026-11-28: a multisample fetch (pco .sno: the lookup word after
            * u, v holds the sample << 16, as Rogue's): W3 bit 0 (iOS's 4x end
            * of tile: 0188 -> 0189 with r2 = sample << 16, re/MSAA-A8.md
            * section 3)
            */
           (uint16_t)((vlod               ? 0x0da8
                       : vtx              ? 0x05a8
                       : xlod             ? 0x09a8
                       : arrbits || xbias ? 0x0998
                       : xgrad            ? 0x01b8
                                          : 0x0188) |
                      (cube ? 0x0040 : 0) |
                      (pco_instr_get_mod(instr, PCO_OP_MOD_SNO) && !vtx ? 0x0001
                                                                        : 0) |
                      /*
                       * 2026-12-01: Apple's multisample read
                       * (`texture2d_ms.read`, iOS cap1130, confirmed in the
                       * 2026-12-02 phase-B capture) is mode 018d, W3 bit 2 over
                       * the end of tile's 0189, same vector (u, v, sample <<
                       * 16). Default since 2026-12-02 (GLES3.1 multisample
                       * cases 19 -> 20 / 31, none lost);
                       */
                      (pco_instr_get_mod(instr, PCO_OP_MOD_SNO) && !vtx ? 0x0004
                                                                        : 0)),
           (uint16_t)(0x0100 | 2 * cr),
           vlod  ? 0x8000
           : vtx ? 0x801c
                 : 0x8000,
           A8_WAIT(0));
      for (unsigned c = 0; sd != r && c < k; c++)
         apple_enc_alu2(e, apple_reg_word(e, r + c), sd + c, sd + c, ALU_OR);
      for (unsigned c = k; save && c < 4; c++)
         apple_enc_home_read(e, apple_reg_word(e, r + c), save + c - k);
      return true;
   }
   case PCO_OP_UNPCK: {
      /* u32 / s32 -> f32 (iOS conv.u2f / i2f): `1199 d (0x15 / 0x17 | (0x01 | s
       * << 2) << 8) 0120 0468` */
      const uint16_t dst = apple_dst_word(e, igrp->dests.w[0]);
      unsigned rs = apple_int_src(e, apple_group_src(igrp, instr->src[0]));
      const unsigned fmt = pco_instr_get_mod(instr, PCO_OP_MOD_PCK_FMT);
      const unsigned shs = shared_base(apple_group_src(igrp, instr->src[0]));
      /* a scratch register below r32: the next one, or with homes in use reload
       * register r0 (pco_ra.c) */
      const unsigned lsc =
         e->nscratch <= APPLE_MAX_REG ? e->nscratch : apple_reload_scratch(e);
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
         mesa_loge(
            "pco/apple: unpck source r%u (shared %u, scratch %u) dst %04x",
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
                 e->fs ? 0x0199 : 0x1199,
                 apple_reg_word(e, d + h),
                 (uint16_t)(0x01 | (0x01 | rs << 2 | h << 1) << 8),
                 0x01a0,
                 0x0d44,
                 0x0070);
         }
         return d != ~0U;
      }
      if (!dst || rs > APPLE_MAX_REG ||
          (fmt != PCO_PCK_FMT_U32 && fmt != PCO_PCK_FMT_S32) ||
          igrp->hdr.rpt > 1)
         SMP_FAIL();
      EMIT(e,
           e->fs ? 0x0199 : 0x1199,
           dst,
           (uint16_t)((fmt == PCO_PCK_FMT_U32 ? 0x15 : 0x17) | (0x01 | rs << 2)
                                                                  << 8),
           0x0120,
           0x0468);
      return true;
   }
   case PCO_OP_PCK: {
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
          !pco_instr_get_mod(instr, PCO_OP_MOD_ROUNDZERO) &&
          igrp->hdr.rpt <= 1 && dst && rs <= 31 &&
          !pco_instr_get_mod(instr, PCO_OP_MOD_SCALE) &&
          e->nscratch + 1 <= APPLE_MAX_REG) {
         /* 9.69: rounding to nearest (array layers): floor(x + 0.5), then the
          * truncating conversion */
         const unsigned h = apple_new_scratch(e), t = apple_new_scratch(e);
         apple_enc_mov_imm(e, REG(h), 0x3f000000u);
         apple_enc_alu2(e, REG(t), rs, h, ALU_FADD);
         EMIT(e,
              e->fs ? 0x019c : 0x219c,
              REG(h),
              (uint16_t)(0x0100 | t << 2),
              0x0040);
         EMIT(e,
              e->fs ? 0x0199 : 0x1199,
              dst,
              (uint16_t)((fmt == PCO_PCK_FMT_U32 ? 0x11 : 0x13) |
                         (0x01 | h << 2) << 8),
              0x0120,
              0x0460);
         return !e->failed;
      }
      if ((fmt == PCO_PCK_FMT_U32 || fmt == PCO_PCK_FMT_S32) &&
          !pco_instr_get_mod(instr, PCO_OP_MOD_ROUNDZERO) &&
          igrp->hdr.rpt <= 1 && dst && rs <= 31 &&
          !pco_instr_get_mod(instr, PCO_OP_MOD_SCALE)) {
         /*
          * 2026-12-01: the same rounding with one scratch register (no two free
          * below r32: GLES3.1
          * opaque_type_indexing.sampler.const_literal.compute.isampler2darray,
          * 14 values in homes, the conversion in place): t = 0.5, t = x + t, t
          * = floor(t), dst = conv(t).
          */
         const unsigned t = e->nscratch <= APPLE_MAX_REG
                               ? apple_new_scratch(e)
                               : apple_reload_scratch(e);
         if (t != ~0U && t <= APPLE_MAX_REG && t != rs && !e->failed) {
            apple_enc_mov_imm(e, REG(t), 0x3f000000u);
            apple_enc_alu2(e, REG(t), rs, t, ALU_FADD);
            EMIT(e,
                 e->fs ? 0x019c : 0x219c,
                 REG(t),
                 (uint16_t)(0x0100 | t << 2),
                 0x0040);
            EMIT(e,
                 e->fs ? 0x0199 : 0x1199,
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
          pco_instr_get_mod(instr, PCO_OP_MOD_ROUNDZERO) &&
          igrp->hdr.rpt <= 1 && dst && rs > 31 && rs < 128 &&
          !pco_instr_get_mod(instr, PCO_OP_MOD_SCALE)) {
         /* a source above r31 (a relocated vertex input / home: GLES3
          * shaders.random.all_features.vertex.80): copied */
         const unsigned lsc = e->nscratch <= APPLE_MAX_REG
                                 ? e->nscratch
                                 : apple_reload_scratch(e);
         if (lsc != ~0U) {
            apple_enc_home_read(e, apple_reg_word(e, lsc), rs);
            e->max_temp = MAX2(e->max_temp, lsc + 1);
            rs = lsc;
         }
      }
      if ((fmt == PCO_PCK_FMT_U32 || fmt == PCO_PCK_FMT_S32) &&
          pco_instr_get_mod(instr, PCO_OP_MOD_ROUNDZERO) &&
          igrp->hdr.rpt <= 1 && dst && rs <= 31 &&
          !pco_instr_get_mod(instr, PCO_OP_MOD_SCALE)) {
         /* f32 -> u32 / s32, truncating (conv.f2u / f2i): `1199 d (0x11 / 0x13
          * | (0x01 | s << 2) << 8) 0120 0460` */
         EMIT(e,
              e->fs ? 0x0199 : 0x1199,
              dst,
              (uint16_t)((fmt == PCO_PCK_FMT_U32 ? 0x11 : 0x13) |
                         (0x01 | rs << 2) << 8),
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
          rs + nh - 1 > APPLE_MAX_REG ||
          pco_ref_get_chans(igrp->srcs.s[2]) < nh)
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
              e->fs ? 0x0189 : 0x1189,
              (uint16_t)(dst + h),
              (uint16_t)(0x01 | (0x01 | (rs + h) << 2) << 8),
              0x01a0,
              0x0b44,
              0x0070);
      return true;
   }
   default:
      return false;
   }
}

/*
 * A fragment shader that writes one perspective-interpolated vec4 varying to an
 * f16-pair colour output: pco's fitrp (4 components from coefficients cf4.., W
 * from cf0..3) into temporaries, f16 packs, moves to po0 / po1. Apple's iterate
 * writes the output registers directly (iOS B-varying, 9.13): `0118 a100 0104
 * 0004`, wait, emit. Only this exact shape is accepted until the iterate's
 * fields are decoded.
 */
bool apple_enc_varying_passthrough(struct apple_enc *e, pco_shader *shader)
{
   unsigned n_itr = 0, n_pck = 0, n_po = 0, n_other = 0, po_mask = 0;
   bool end_on_po = false;
   /*
    * 9.69: the identity shape only (found by tools/g4pisa/a8diff.py: a swizzled
    * pass-through, po0 = pack(v.y, v.z), was emitted as the plain iterate): the
    * iterate's base register, each pack's source and result, each output's
    * source; checked below
    */
   unsigned itr_base = ~0u, pck_src[2] = { ~0u, ~0u },
            pck_dst[2] = { ~0u, ~0u }, po_src[2] = { ~0u, ~0u };
   bool mods = false;

   pco_foreach_func_in_shader (func, shader) {
      if (func->type != PCO_FUNC_TYPE_ENTRYPOINT)
         return false;
      pco_foreach_block_in_func (block, func) {
         pco_foreach_igrp_in_block (igrp, block) {
            for (unsigned p = 0; p < _PCO_OP_PHASE_COUNT; p++) {
               pco_instr *instr = igrp->instrs[p];
               if (!instr)
                  continue;
               switch (instr->op) {
               case PCO_OP_FITRP:
                  if (pco_ref_get_imm(instr->src[3]) != 4 ||
                      pco_ref_get_reg_class(igrp->srcs.s[0]) !=
                         PCO_REG_CLASS_COEFF ||
                      pco_ref_get_reg_index(igrp->srcs.s[0]) != 4)
                     return false;
                  if (pco_ref_is_reg(igrp->srcs.s[3]))
                     itr_base = pco_ref_get_reg_index(igrp->srcs.s[3]);
                  n_itr++;
                  break;
               case PCO_OP_WDF:
                  break;
               case PCO_OP_PCK:
                  if (n_pck < 2) {
                     const pco_ref ps = igrp->srcs.s[2], pd = igrp->dests.w[0];
                     mods |= apple_ref_has_mods(ps) || igrp->hdr.rpt != 2;
                     pck_src[n_pck] = pco_ref_is_reg(ps) &&
                                            pco_ref_get_reg_class(ps) ==
                                               PCO_REG_CLASS_TEMP
                                         ? pco_ref_get_reg_index(ps)
                                         : ~0u;
                     pck_dst[n_pck] = pco_ref_is_reg(pd) &&
                                            pco_ref_get_reg_class(pd) ==
                                               PCO_REG_CLASS_TEMP
                                         ? pco_ref_get_reg_index(pd)
                                         : ~0u;
                  }
                  n_pck++;
                  break;
               case PCO_OP_MBYP: {
                  const pco_ref d = igrp->dests.w[0];
                  if (pco_ref_is_reg(d) &&
                      pco_ref_get_reg_class(d) == PCO_REG_CLASS_PIXOUT) {
                     const pco_ref ms = igrp->srcs.s[0];
                     mods |= apple_ref_has_mods(ms);
                     if (pco_ref_get_reg_index(d) < 2)
                        po_src[pco_ref_get_reg_index(d)] =
                           pco_ref_is_reg(ms) &&
                                 pco_ref_get_reg_class(ms) == PCO_REG_CLASS_TEMP
                              ? pco_ref_get_reg_index(ms)
                              : ~0u;
                     po_mask |= 1u << pco_ref_get_reg_index(d);
                     n_po++;
                     end_on_po = igrp->hdr.end;
                  }
                  break;
               }
               default:
                  n_other++;
                  break;
               }
            }
         }
      }
   }
   if (n_itr != 1 || n_pck != 2 || n_po != 2 || po_mask != 3 || !end_on_po ||
       n_other || mods)
      return false;
   /* po0 = pack(v.x, v.y), po1 = pack(v.z, v.w): whichever pack comes first */
   for (unsigned k = 0; k < 2; k++) {
      unsigned j = 2;
      for (unsigned i = 0; i < 2; i++)
         if (pck_dst[i] != ~0u && pck_dst[i] == po_src[k])
            j = i;
      if (j == 2 || itr_base == ~0u || pck_src[j] != itr_base + 2 * k)
         return false;
   }

   /* iterate the vec4 varying into the output registers (f16) */
   EMIT(e, 0x0118, 0xa100, 0x0104, 0x0004);
   EMIT(e, A8_WAIT(0)); /* wait for the iteration */
   EMIT(e, e->emit_word, 0x0900, 0x8200, A8_END); /* emit, end */
   return true;
}
