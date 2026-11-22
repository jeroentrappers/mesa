/*
 * Copyright © 2026 Jeroen Trappers
 * SPDX-License-Identifier: MIT
 *
 * Encoder for Apple's USC (the A8 / "G4P", a PowerVR 6XT derivative behind apple-g4p). pco's IR, after all of its
 * passes and register allocation, is encoded per instruction in Apple's format instead of Rogue's instruction
 * groups. Only encodings checked on the hardware are used (linux-on-iphone6 re/GPU-BRINGUP.md: 8.52 moves and
 * immediates, 8.99 vertex output writes and the program frame, 9.08 pixel outputs). A shader with anything else
 * is left unencoded here (pco_encode_ir() then falls back to Rogue, which does not run on the A8) and the
 * unsupported operation is logged.
 */

#include "pco.h"
#include "pco_internal.h"
#include "util/log.h"
#include "util/u_dynarray.h"

#include <stdbool.h>
#include <stdint.h>

/*
 * Highest register number of the vertex-output-write operand forms known to work: r8 as the source of the final
 * write hangs the TA while r4 runs (9.27), so the register field is taken as r0..r7 until more is known.
 */
#define APPLE_MAX_REG 7

struct apple_enc {
   struct util_dynarray *buf;
   pco_shader *shader;
   unsigned max_temp; /* highest temporary register used + 1 */
   bool failed;
};

static unsigned enc_halfwords(struct apple_enc *e)
{
   return e->buf->size / 2;
}

static void emit(struct apple_enc *e, const uint16_t *w, unsigned n)
{
   for (unsigned i = 0; i < n; i++)
      util_dynarray_append_typed(e->buf, uint16_t, w[i]);
}

#define EMIT(e, ...)                                         \
   do {                                                      \
      const uint16_t _w[] = { __VA_ARGS__ };                 \
      emit(e, _w, sizeof(_w) / sizeof(_w[0]));               \
   } while (0)

static void unsupported(struct apple_enc *e, const char *what, unsigned arg)
{
   if (!e->failed)
      mesa_logd("pco/apple: %s (%u) not encodable yet: shader left in Rogue encoding", what, arg);
   e->failed = true;
}

/*
 * r = imm, 32-bit immediate form (8.52); @dst is the destination operand word (0x0300 | 2r: temporary,
 * 0x0100 | 2r: pixel output, 16-bit indexed).
 */
static void enc_mov_imm(struct apple_enc *e, uint16_t dst, uint32_t imm)
{
   uint16_t w[7];
   unsigned n = 0;

   w[n++] = 0x0198 | ((imm >> 9) & 1) << 13;
   w[n++] = dst;
   w[n++] = 0x0101 | (imm & 0x3f) << 1;
   w[n++] = 0x0120 | ((imm >> 6) & 7) << 1 | ((imm >> 10) & 1) << 4 | ((imm >> 14) & 3) << 6 |
            ((imm >> 11) & 7) << 12;
   if (imm >= 0x10000) {
      w[n - 1] |= 1 | ((imm >> 24) & 1) << 15;
      w[n++] = 0x0100 | ((imm >> 16) & 0xff) | ((imm >> 25) & 0x7f) << 9;
   }
   w[n++] = 0x0154;
   w[n++] = 0x0038;
   emit(e, w, n);
}

/*
 * A source of a vertex output write as a register number of the vertex shader's register file (vertex inputs and
 * temporaries are the same registers on the A8, 8.99). Constants are loaded into a temporary above the inputs
 * first. Returns ~0 when not encodable.
 */
static unsigned vertex_src_reg(struct apple_enc *e, pco_ref ref, unsigned scratch)
{
   uint32_t val;

   switch (pco_ref_get_reg_class(ref)) {
   case PCO_REG_CLASS_VTXIN:
   case PCO_REG_CLASS_TEMP:
      if (pco_ref_get_reg_index(ref) > APPLE_MAX_REG)
         break;
      e->max_temp = MAX2(e->max_temp, pco_ref_get_reg_index(ref) + 1);
      return pco_ref_get_reg_index(ref);
   case PCO_REG_CLASS_CONST:
      if (scratch > APPLE_MAX_REG || !pco_const_reg_value(pco_ref_get_reg_index(ref), &val))
         break;
      enc_mov_imm(e, 0x0300 | 2 * scratch, val);
      e->max_temp = MAX2(e->max_temp, scratch + 1);
      return scratch;
   default:
      break;
   }
   unsupported(e, "vertex output source register class", pco_ref_get_reg_class(ref));
   return ~0U;
}

/* the last instruction of a program, with the end flag, starts a 64-byte block: jump there, pad (8.99) */
static void enc_jump_to_block_end(struct apple_enc *e)
{
   const unsigned at = 2 * enc_halfwords(e);
   unsigned target = (at + 6 + 63) & ~63U;

   EMIT(e, 0x0100, 0x0100 | (target - at), 0x0000);
   while (2 * enc_halfwords(e) < target)
      EMIT(e, 0xc000);
}

static void enc_igrp(struct apple_enc *e, pco_igrp *igrp, unsigned scratch)
{
   for (unsigned p = 0; p < _PCO_OP_PHASE_COUNT && !e->failed; p++) {
      pco_instr *instr = igrp->instrs[p];
      if (!instr)
         continue;

      switch (instr->op) {
      case PCO_OP_UVSW_WRITE:
      case PCO_OP_UVSW_WRITE_EMIT_ENDTASK: {
         /* data: the group's source s0 (the instruction reads it through the internal source path) */
         const bool last = instr->op == PCO_OP_UVSW_WRITE_EMIT_ENDTASK;
         const unsigned out = pco_ref_get_imm(instr->src[1]);
         /*
          * not r0 for a constant at the final write: the output writes read their register late, overwriting
          * an already written one changes that output (9.27)
          */
         const unsigned r = vertex_src_reg(e, igrp->srcs.s[0], scratch);
         if (r == ~0U)
            return;
         if (last) {
            enc_jump_to_block_end(e);
            EMIT(e, 0x155e, 0xc100 | 2 * r, out, 0x0000); /* write r -> out, end of program */
         } else if (r == 0 && out == 0) {
            EMIT(e, 0x141e); /* r0 -> output 0: the short form iOS always uses (8.99) */
         } else {
            EMIT(e, 0x151e, 0x0100 | 2 * r, out); /* write r -> out */
         }
         break;
      }
      case PCO_OP_MBYP: {
         /* constant -> pixel output (fragment shaders, 9.08: 16-bit indexed output registers) */
         const pco_ref src = igrp->srcs.s[0], dst = igrp->dests.w[0];
         uint32_t val;
         if (e->shader->stage != MESA_SHADER_FRAGMENT || !pco_ref_is_reg(dst) ||
             pco_ref_get_reg_class(dst) != PCO_REG_CLASS_PIXOUT || !pco_ref_is_reg(src) ||
             pco_ref_get_reg_class(src) != PCO_REG_CLASS_CONST ||
             !pco_const_reg_value(pco_ref_get_reg_index(src), &val)) {
            unsupported(e, "mbyp form", instr->op);
            return;
         }
         enc_mov_imm(e, 0x0100 | 2 * pco_ref_get_reg_index(dst), val);
         if (igrp->hdr.end)
            EMIT(e, 0x211c, 0x0900, 0x8200, 0x8000); /* emit the pixel, end of program (9.08) */
         break;
      }
      default:
         unsupported(e, pco_op_info[instr->op].str, instr->op);
         return;
      }
   }
}

/* one past the highest vertex input / temporary register the shader names */
static unsigned regs_used(pco_shader *shader)
{
   unsigned n = 0;

   pco_foreach_func_in_shader (func, shader) {
      pco_foreach_block_in_func (block, func) {
         pco_foreach_igrp_in_block (igrp, block) {
            for (unsigned i = 0; i < ARRAY_SIZE(igrp->srcs.s); i++) {
               const pco_ref r = igrp->srcs.s[i];
               if (pco_ref_is_reg(r) && (pco_ref_get_reg_class(r) == PCO_REG_CLASS_VTXIN ||
                                         pco_ref_get_reg_class(r) == PCO_REG_CLASS_TEMP))
                  n = MAX2(n, pco_ref_get_reg_index(r) + pco_ref_get_chans(r));
            }
            for (unsigned i = 0; i < ARRAY_SIZE(igrp->dests.w); i++) {
               const pco_ref r = igrp->dests.w[i];
               if (pco_ref_is_reg(r) && (pco_ref_get_reg_class(r) == PCO_REG_CLASS_VTXIN ||
                                         pco_ref_get_reg_class(r) == PCO_REG_CLASS_TEMP))
                  n = MAX2(n, pco_ref_get_reg_index(r) + pco_ref_get_chans(r));
            }
         }
      }
   }
   return n;
}

/*
 * A fragment shader that writes one perspective-interpolated vec4 varying to an f16-pair colour output: pco's
 * fitrp (4 components from coefficients cf4.., W from cf0..3) into temporaries, f16 packs, moves to po0 / po1.
 * Apple's iterate writes the output registers directly (iOS B-varying, 9.13): `0118 a100 0104 0004`, wait,
 * emit. Only this exact shape is accepted until the iterate's fields are decoded.
 */
static bool enc_varying_passthrough(struct apple_enc *e, pco_shader *shader)
{
   unsigned n_itr = 0, n_pck = 0, n_po = 0, n_other = 0, po_mask = 0;
   bool end_on_po = false;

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
                      pco_ref_get_reg_class(igrp->srcs.s[0]) != PCO_REG_CLASS_COEFF ||
                      pco_ref_get_reg_index(igrp->srcs.s[0]) != 4)
                     return false;
                  n_itr++;
                  break;
               case PCO_OP_WDF:
                  break;
               case PCO_OP_PCK:
                  n_pck++;
                  break;
               case PCO_OP_MBYP: {
                  const pco_ref d = igrp->dests.w[0];
                  if (pco_ref_is_reg(d) && pco_ref_get_reg_class(d) == PCO_REG_CLASS_PIXOUT) {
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
   if (n_itr != 1 || n_pck != 2 || n_po != 2 || po_mask != 3 || !end_on_po || n_other)
      return false;

   EMIT(e, 0x0118, 0xa100, 0x0104, 0x0004); /* iterate the vec4 varying into the output registers (f16) */
   EMIT(e, 0x004d);                         /* wait for the iteration */
   EMIT(e, 0x211c, 0x0900, 0x8200, 0x8000); /* emit, end */
   return true;
}

void pco_encode_ir_apple(pco_ctx *ctx, pco_shader *shader)
{
   struct apple_enc e = { .buf = &shader->binary, .shader = shader };
   /* a scratch register for constants: the first one the shader does not use */
   const unsigned scratch = regs_used(shader);

   util_dynarray_init(&shader->binary, shader);
   if (shader->stage == MESA_SHADER_FRAGMENT && enc_varying_passthrough(&e, shader)) {
      /* done */
   } else if (shader->stage != MESA_SHADER_VERTEX && shader->stage != MESA_SHADER_FRAGMENT) {
      e.failed = true; /* other stages: not yet (quietly) */
   } else {
      pco_foreach_func_in_shader (func, shader) {
         if (func->type != PCO_FUNC_TYPE_ENTRYPOINT) {
            unsupported(&e, "function type", func->type);
            break;
         }
         shader->data.common.entry_offset = 0;
         func->enc_offset = 0;
         pco_foreach_block_in_func (block, func) {
            pco_foreach_igrp_in_block (igrp, block) {
               enc_igrp(&e, igrp, scratch);
               if (e.failed)
                  break;
            }
         }
      }
   }
   if (e.failed) {
      util_dynarray_fini(&shader->binary);
      util_dynarray_init(&shader->binary, shader);
      return;
   }
   /* the registers the program uses, for the USC allocation */
   shader->data.common.temps = MAX2(shader->data.common.temps, e.max_temp);
   /* fragment shaders: with 0 temporaries the pixel task does not run; iOS's kicks allocate 8 (9.27) */
   if (shader->stage == MESA_SHADER_FRAGMENT)
      shader->data.common.temps = MAX2(shader->data.common.temps, 8);
   while (shader->binary.size % 64)
      util_dynarray_append_typed(&shader->binary, uint16_t, 0x0000);

   if (pco_should_print_binary(shader))
      pco_print_binary(shader, stdout, "after Apple encoding");
}
