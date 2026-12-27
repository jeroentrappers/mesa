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
   return e->fs && e->shader->data.fs.uses.apple_persample && pco_ref_is_reg(ref) &&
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
unsigned apple_shared_base(pco_ref ref)
{
   if (!pco_ref_is_reg(ref) ||
       pco_ref_get_reg_class(ref) != PCO_REG_CLASS_SHARED ||
       apple_ref_has_mods(ref))
      return ~0U;
   return pco_ref_get_reg_index(ref);
}

/* varying iteration (fitr / fitrp): the coefficients into registers,
 * perspective-corrected for fitrp */
static bool enc_iterate(struct apple_enc *e, pco_igrp *igrp, pco_instr *instr)
{
   uint32_t k;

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
       (pco_instr_get_mod(instr, PCO_OP_MOD_ITR_MODE) != PCO_ITR_MODE_PIXEL &&
        ((pco_instr_get_mod(instr, PCO_OP_MOD_ITR_MODE) !=
             PCO_ITR_MODE_CENTROID &&
          pco_instr_get_mod(instr, PCO_OP_MOD_ITR_MODE) !=
             PCO_ITR_MODE_SAMPLE))) ||
       pco_instr_get_mod(instr, PCO_OP_MOD_SAT) || !pco_ref_is_reg(cf) ||
       pco_ref_get_reg_class(cf) != PCO_REG_CLASS_COEFF || !pco_ref_is_reg(w) ||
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
            EMIT(e, 0x1118, (uint16_t)(0x8100 | 2 * rb), (uint16_t)(c0 + 4 * c));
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
         apple_enc_alu2(e, apple_reg_word(e, r + c), base + c, base + c, ALU_OR);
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
      } else if (r + c + 1 <= APPLE_MAX_REG && e->nscratch <= APPLE_MAX_REG &&
                 e->nscratch != r + c && e->nscratch != r + c + 1) {
         /*
          * odd last component with a temporary in the next register: kept in
          * a scratch register across the pair iterate. kmask (known
          * constants) is no liveness: a pair iterate of one component
          * clobbered the component iterated just before into that register
          * (GLES3.1 separate_shader.random.11: r5 / r6), the
          * layout-dependent failures of the flat splits
          */
         const unsigned sv = apple_new_scratch(e);
         apple_enc_alu2(e, apple_reg_word(e, sv), r + c + 1, r + c + 1, ALU_OR);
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
         apple_enc_alu2(e, apple_reg_word(e, hv), r + c + 1, r + c + 1, ALU_OR);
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

/* a sample writes r..r + 3: r + @k .. r + 3 kept above the homes; the first register there */
static unsigned apple_save_after(struct apple_enc *e, unsigned r, unsigned k)
{
   const unsigned save = apple_high_scratch(e);

   e->max_temp = MAX2(e->max_temp, save + 4 - k);
   for (unsigned c = k; c < 4; c++)
      apple_enc_alu2(e, apple_reg_word(e, save + c - k), r + c, r + c, ALU_OR);
   return save;
}

/* a texture sample (smp): the implicit-level, level, bias and gradient forms of
 * vertex, fragment and compute programs */
static bool enc_sample(struct apple_enc *e, pco_igrp *igrp, pco_instr *instr)
{
   uint32_t k;

   const pco_ref d = apple_group_src(igrp, instr->dest[0]);
   const unsigned tex = apple_shared_base(apple_group_src(igrp, instr->src[1]));
   const unsigned coords =
      apple_hw_reg(e, apple_group_src(igrp, instr->src[2]));
   const unsigned smp = apple_shared_base(apple_group_src(igrp, instr->src[3]));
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
   if (arr && (e->shader->stage != MESA_SHADER_FRAGMENT || dim != PCO_DIM_2D ||
               lod != PCO_LOD_MODE_NORMAL)) {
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
    *   fragment 2D bias as the per-lane 0998 (the address override's bias
    * form without W1 bit 15; the plain 0188 drops the bias: GLES3
    * mipmap.2d.bias), default since 2026-12-16 (phone: GLES3
    * texture.mipmap.2d.bias.nearest_nearest Fail -> Pass, 136 texture /
    * mipmap cases otherwise unchanged); G4P_NOSMPBIAS2D=1: the plain form. fragment 3D / cube textureGrad as 01f8
    * (captured), default. G4P_SMPGRAD2D=1: 2D as 01b8 (inferred, vector u,
    * v, dPdx.x, dPdy.x, dPdx.y, dPdy.y). Off: the gradients become a level
    * (pco_nir.c), as before.
    */
   const bool fs_stage = e->shader->stage == MESA_SHADER_FRAGMENT;
   const bool xbias = fs_stage && lod == PCO_LOD_MODE_BIAS && !tao && !arr &&
                      (cube || !g4p_opt(NOSMPBIAS2D));
   const bool xgrad = fs_stage && lod == PCO_LOD_MODE_GRADIENTS && !tao &&
                      !arr && (cube || g4p_opt(SMPGRAD2D));
   if (cube && ((e->shader->stage != MESA_SHADER_FRAGMENT &&
                 e->shader->stage != MESA_SHADER_VERTEX &&
                 e->shader->stage != MESA_SHADER_COMPUTE) ||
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
   const bool vtx = e->shader->stage == MESA_SHADER_VERTEX ||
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
   unsigned save = 0;
   if ((xlod || vlod || xbias) && dim == PCO_DIM_3D && !cube) {
      unsigned sc = e->nscratch;
      if (sc + 3 <= APPLE_MAX_REG + 1) {
         e->max_temp = MAX2(e->max_temp, sc + 3);
      } else if (coords + 2 >= r && coords + 2 < r + 4) {
         /*
          * 2026-12-23: no scratch registers (large compute programs: GLES3.1
          * opaque_type_indexing in tessellation stages): the sample's own
          * destination registers are free until it writes them. The slice's
          * register is one of them: the level moves there
          */
         sc = coords;
      } else {
         sc = r; /* the vector built in the destination */
      }
      /* fewer than four channels: the registers after the destination may be live (below) */
      if (e->nscratch + 3 > APPLE_MAX_REG + 1 && k < 4)
         save = apple_save_after(e, r, k);
      if (sc > coords) /* the level first: the destination may start on it */
         apple_enc_alu2(e, apple_reg_word(e, sc + 2), coords + 3, coords + 3, ALU_OR);
      if (sc != coords) {
         apple_enc_alu2(e, apple_reg_word(e, sc), coords, coords, ALU_OR);
         apple_enc_alu2(e, apple_reg_word(e, sc + 1), coords + 1, coords + 1, ALU_OR);
      }
      if (sc <= coords)
         apple_enc_alu2(e, apple_reg_word(e, sc + 2), coords + 3, coords + 3, ALU_OR);
      cr = sc;
   }
   /*
    * fewer than four channels (9.63): the sample writes four registers; into
    * scratch registers, then the channels wanted are moved (the registers
    * after the destination may be live)
    */
   unsigned sd = r;
   if (k < 4 && !save) {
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
         save = apple_save_after(e, r, k);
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
   /*
    * the sample index of a multisample fetch: the same two bits in the vertex form, 05ad (2026-12-26, measured: each of
    * the 4 samples read on its own; without them every index read one sample, KHR-GLES31 texture_storage_multisample
    * verify_sample_masking_for_non_integer). The fragment form gave garbage in a vertex program. Not the vertex form
    * with an address override (2D multisample arrays): its copied vector has no sample word [M]. G4P_NOMSVTX=1: old.
    */
   const bool sno = pco_instr_get_mod(instr, PCO_OP_MOD_SNO) &&
                    (!vtx || (!tao && !g4p_opt(NOMSVTX)));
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
                   (sno ? 0x0001 : 0) |
                   /*
                    * 2026-12-01: Apple's multisample read
                    * (`texture2d_ms.read`, iOS cap1130, confirmed in the
                    * 2026-12-02 phase-B capture) is mode 018d, W3 bit 2 over
                    * the end of tile's 0189, same vector (u, v, sample <<
                    * 16). Default since 2026-12-02 (GLES3.1 multisample
                    * cases 19 -> 20 / 31, none lost);
                    */
                   (sno ? 0x0004 : 0)),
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
   /* G4P_CSBANK1: the compute sample / image forms are not known in bank 1 (refused: the bank-3 encoding instead) */
   if (e->cs && e->b1 && instr->op != PCO_OP_UNPCK && instr->op != PCO_OP_PCK)
      return false;
   switch (instr->op) {
   case PCO_OP_FITR:
   case PCO_OP_FITRP:
      return enc_iterate(e, igrp, instr);
   case PCO_OP_SMP:
      return enc_sample(e, igrp, instr);
   case PCO_OP_UNPCK:
      return apple_enc_unpack(e, igrp, instr);
   case PCO_OP_PCK:
      return apple_enc_pack(e, igrp, instr);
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
