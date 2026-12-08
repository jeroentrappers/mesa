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
#include "pco_builder.h"
#include "pco_internal.h"
#include "common/pvr_apple_mrt.h"
#include "util/log.h"
#include "util/u_atomic.h"
#include "util/u_dynarray.h"

#include <fcntl.h>
#include <unistd.h>
#include <string.h>
#include <stdbool.h>
#include <stdint.h>

/*
 * Highest register for the operand forms used here. (The r8 hang of 9.27 was the vertex register window, sized by
 * VDM_STATE5 vs_usc_unified_size, not the operand field: 9.28.)
 */
#define APPLE_MAX_REG 31 /* 5-bit register fields: operand bit 7 is a flag (iOS 0x80 / 0x188 forms), r32+ read as r0 (9.58) */

struct apple_enc {
   struct util_dynarray *buf;
   pco_shader *shader;
   unsigned max_temp; /* highest temporary register used + 1 */
   unsigned nvtx;     /* vertex input registers: they come first in the A8's register window, pco's temps after */
   unsigned nscratch; /* first scratch register (above everything the shader uses) */
   /*
    * vertex / fragment ALU ops take their scratch registers (constants, shared registers, the fmad product) from a
    * ring of blocks of 3 above the shader's registers, reused every ring_blocks ops
    */
   unsigned ring_base, ring_blocks, ring_pos;
   unsigned cs_scratch; /* compute: scratch registers are live within one group only; reset to this per group */
   bool cs_frame;       /* compute: the program starts with iOS's frame (mask register cs_scratch - 1) */
   bool in_loop;        /* encoding a loop body (ifs that only break are breaks) */
   bool skip_cndsm;     /* encoding the body of an if that also breaks (enc_cf_list): its cndsm is the break after */
   unsigned cf_borrow;  /* G4P_CFBORROW: the borrowed pair of a control-flow compare (fs_cmp_scratch), 0 = none */
   unsigned cf_home;    /* its first home (the saved values) */
   unsigned fs_mask;    /* fragment: the register whose high half holds the mask (9.47), 0 = none */
   unsigned fs_depth;   /* fragment: mask pushes open (0: the next push takes an immediate source) */
   unsigned grp_scratch; /* vertex / fragment: the first per-group scratch register (after the ring) */
   pco_igrp *cur_igrp;     /* the group being encoded */
   bool home_mapped;       /* home indices remapped by lifetime (apple_map_homes) */
   uint16_t emit_word;     /* fragment: the pixel emit's first word, N << 12 | 0x11c for N output registers (9.67) */
   uint8_t home_map[PCO_APPLE_HOME_INDICES]; /* home index - PCO_APPLE_HOME_BASE -> register above r31 - 32 */
   unsigned nhomes;        /* registers above r31 the map uses */
   /*
    * 2026-12-01: compute homes in memory when more than fit r32..r127 are live at once (apple_map_homes): per home
    * index its slot + 1 (0: a register); mem_slots words per invocation; the invocation's slot-0 address (lo, hi) is
    * kept in the two registers from mem_base (set in the prologue)
    */
   uint16_t home_mem[PCO_APPLE_HOME_INDICES];
   unsigned mem_slots, mem_base;
   unsigned mem_regmax; /* 2026-12-02: memory homes: the program's registers stay below this (0: no ceiling) */
   unsigned home_skip;     /* experiment: homes start this far above r32 (G4P_HOMESKIP) */
   unsigned vin_total;     /* vertex: the shader's input registers when some are relocated above r31, else 0 */
   unsigned vin_home;      /* vertex: where input PCO_APPLE_VIN_KEEP lives once relocated (0: not relocated) */
   unsigned reload_taken;  /* reload registers r0..r2 taken as scratch in it (homes in use, 9.63) */
   /* 2026-11-28: registers borrowed as scratch for one group (saved above the homes, restored after it) */
   unsigned borrow_n, borrow_reg[6], borrow_home[6]; /* 8 gave a8diff mismatches in compute (2026-11-28): borrow_max */
   unsigned disc_src;
   bool in_sel; /* encoding a select group (enc_movc_group) */
   bool disc_const_ok; /* the discard condition is a constant (9.69: discard.basic_always kept its pixels) */
   uint32_t disc_const;
   unsigned idx_val[2]; /* compute: the register holding index register 0 / 1's value, +1 (0: none; 9.69) */
   bool tile_loaded;    /* fragment: the tile's colour is in the output registers (211c 2900 0200, 9.60) */
   bool fs_noout;       /* fragment: the program writes no colour output (all writes masked, depth only) */
   unsigned pos_reg;    /* fragment: the pixel position x (y in the next), loaded in the prologue; 0 = unused */
   unsigned cov_reg;    /* fragment (G4P_FSSTGUARD=5): the coverage, read in the prologue (two registers); 0 = unused */
   unsigned fsst_mask;  /* the open store guard's mask register (its high half), 0: fs_mask */   /* fragment: the register tested into p0 for the discard feedback (~0: none) */
   bool cs;           /* compute: fixed register layout (CS_*) */
   bool fs;           /* fragment: every register in bank 1 (FS_TEMPS) */
   bool failed;
   unsigned tgbar_left; /* compute: Apple barriers still to encode (their N counts down, enc_tgbarrier) */
   /* pco registers (A8 numbering) whose value is a known constant, set by an immediate move in this block */
   uint64_t kmask;
   uint32_t kval[64];
};

/* ALU forms (8.55): rd = a op b, 32-bit; sources r << 2 (bit 7 = last use: left clear, 8.74) */
#define ALU_FADD 0x0044
#define ALU_FMUL 0x0048
#define ALU_OR 0x00ce
#define ALU_IADD 0x00a1
#define ALU_IMUL 0x00a2 /* the low 32 bits (brkosebay g5p binop_code: iadd a1, imul a2), 9.69 */
#define ALU_AND 0x00c8
#define ALU_XOR 0x00c6

/*
 * Compute register layout. At entry r0 = the instance's index in its workgroup (8.74); the prologue copies it to
 * CS_LID and loads the workgroup ID (`1516 0004` + wait: r2..r4) into CS_WGID..+2. The store (8.52) takes its
 * address from r0:r1 and its data from r2, so r0..r4 stay free for that; pco's temporaries start at CS_TEMPS.
 */
#define CS_LID 5
#define CS_WGID 6
#define CS_TEMPS 9

/*
 * Fragment register layout (9.33): iOS's fragment programs keep everything in register bank 1 (operand words
 * 0x01xx: the iterate's and the sample's registers, the output registers 0.. that the emit reads); bank 3 (0x03xx) is
 * another file. pco's temporaries go to bank 1 above the output registers; moves are `0198 d (0x0100 | s << 2) 0154
 * 0038`, two-source ALU ops the bank-1 form (W0 bit 12 clear: 0x0199) and packs `0189`.
 */
#define FS_TEMPS 8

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

/* apple-g4p (2026-12-07): G4P_SMPDBG=1 names the sample encoder's refusing line */
#define SMP_FAIL()                                                                     \
   do {                                                                                \
      if (getenv("G4P_SMPDBG"))                                                        \
         mesa_loge("pco/apple: smp refused at pco_apple.c:%d", __LINE__);              \
      return false;                                                                    \
   } while (0)

static pco_igrp *cur_igrp; /* the group being encoded, for unsupported() */

/* apple-g4p (2026-12-02): the first refusal of a compile, for G4P_POLYCHECK / G4P_POLYPIPE (the caller clears it) */
__thread char pco_apple_refusal[96];

static void unsupported(struct apple_enc *e, const char *what, unsigned arg)
{
   if (!e->failed && !pco_apple_refusal[0])
      snprintf(pco_apple_refusal, sizeof(pco_apple_refusal), "%s (%u)", what, arg);
   /* Mesa's internal shaders (clears, copies, ...) are not all encodable yet: only the application's are errors */
   if (!e->failed && !e->shader->is_internal) {
      mesa_loge("pco/apple: %s (%u) not encodable yet: %s shader '%s' left in Rogue encoding (does not run on the A8)",
                what, arg, _mesa_shader_stage_to_abbrev(e->shader->stage), e->shader->name ? e->shader->name : "");
      if (cur_igrp && getenv("G4P_WSIDBG")) {
         fflush(stdout);
         pco_print_igrp(e->shader, cur_igrp);
         fflush(stdout);
      }
   }
   else if (!e->failed)
      mesa_logd("pco/apple: internal shader: %s (%u) not encodable yet", what, arg);
   /*
    * G4P_FORMGATE=1: no recompile with fewer temporaries after a form refusal other than tst / ld. Off: a retry
    * also fixes smp refusals (opaque_type_indexing uniform.compute.sampler2dshadow: smp, then encoded at 8 fewer).
    */
   if (!e->failed && strcmp(what, "tst") && strcmp(what, "ld") && getenv("G4P_FORMGATE"))
      e->shader->data.common.apple_form_refusal = true;
   e->failed = true;
}

/*
 * r = imm, 32-bit immediate form (8.52); @dst is the destination operand word (0x0300 | 2r: temporary,
 * 0x0100 | 2r: pixel output, 16-bit indexed).
 */
static void enc_alu_lit(struct apple_enc *e, uint16_t dst, uint32_t imm, unsigned rb, uint16_t code, bool negb);

static void enc_mov_imm(struct apple_enc *e, uint16_t dst, uint32_t imm)
{
   uint16_t w[8];
   unsigned n = 0;

   if (getenv("G4P_MOVALU") && (dst & 0xfe00) == 0 && (dst & 0xff) / 2 < 32) {
      /* experiment (9.64): the immediate through ALU forms only: d = d ^ d; d = imm | d */
      const unsigned r = (dst & 0xff) / 2;
      EMIT(e, e->fs ? 0x0199 : 0x3199, dst, (uint16_t)(r << 2 | (0x01 | r << 2) << 8), 0x00c6);
      enc_alu_lit(e, dst, imm, r, 0x00ce, false);
      return;
   }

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
   if (getenv("G4P_MOVWAIT")) /* experiment (9.64): a wait after each immediate move */
      w[n++] = 0x004d;
   emit(e, w, n);
}

/*
 * a two-source ALU operation with a 32-bit literal as source A (Apple's form, as brkosebay's binary_literal writes
 * it): the immediate move's split-immediate layout (enc_mov_imm) with B in the move's source byte, then
 * (code | 01 << 8 | negate B 0x8000) 0070; header 01 fragment / 11 vertex (B in our bank; header bit 5 is
 * immediate bit 9)
 */
static void enc_alu_lit(struct apple_enc *e, uint16_t dst, uint32_t imm, unsigned rb, uint16_t code, bool negb)
{
   uint16_t w[8];
   unsigned n = 0;

   w[n++] = (e->fs ? 0x0199 : 0x1199) | ((imm >> 9) & 1) << 13;
   w[n++] = dst;
   w[n++] = (uint16_t)(0x0001 | (imm & 0x3f) << 1 | (0x01 | rb << 2) << 8);
   w[n++] = 0x0120 | ((imm >> 6) & 7) << 1 | ((imm >> 10) & 1) << 4 | ((imm >> 14) & 3) << 6 |
            ((imm >> 11) & 7) << 12;
   if (imm >= 0x10000) {
      w[n - 1] |= 1 | ((imm >> 24) & 1) << 15;
      w[n++] = 0x0100 | ((imm >> 16) & 0xff) | ((imm >> 25) & 0x7f) << 9;
   }
   w[n++] = (uint16_t)(code | 0x0100 | (negb ? 0x8000 : 0));
   w[n++] = 0x0070;
   emit(e, w, n);
}

static void enc_alu2(struct apple_enc *e, uint16_t dst, unsigned ra, unsigned rb, uint16_t op)
{
   /*
    * 2026-11-30: a source above r31 needs the extension word (5-bit fields: r35 read as r3). Callers' helpers (the
    * shift-by-doubling of an address in a home, and others) passed such registers here: tile-buffer stores of
    * large fragment programs went to wrong addresses (GLES3 fragment_out ivec4 > 128 bits). G4P_NOALU2WIDE=1: as before.
    */
   if ((ra > APPLE_MAX_REG || rb > APPLE_MAX_REG) && ra < 256 && rb < 256 && !getenv("G4P_NOALU2WIDE")) {
      EMIT(e, e->fs ? 0x0199 : 0x3199, dst, (uint16_t)(0x0101 | (ra & 31) << 2 | (rb & 31) << 10),
           (uint16_t)(0x0100 | (ra >> 5) << 1 | (rb >> 5) << 9), op);
      return;
   }
   EMIT(e, e->fs ? 0x0199 : 0x3199, dst, (uint16_t)(ra << 2 | (0x01 | rb << 2) << 8), op);
}

/* a register's destination word in the stage's register bank */
static uint16_t reg_word(struct apple_enc *e, unsigned r)
{
   return (e->fs ? 0x0100 : 0x0300) | 2 * r;
}

/* the A8 register of a pco vertex input / temporary, ~0 for anything else */
static unsigned hw_reg(struct apple_enc *e, pco_ref ref)
{
   if (!pco_ref_is_reg(ref))
      return ~0U;
   switch (pco_ref_get_reg_class(ref)) {
   case PCO_REG_CLASS_VTXIN:
      if (e->cs) /* vi0: the local invocation index */
         return pco_ref_get_reg_index(ref) == 0 ? CS_LID : ~0U;
      if (e->vin_home && pco_ref_get_reg_index(ref) >= PCO_APPLE_VIN_KEEP) /* relocated above r31 at program start */
         return e->vin_home + pco_ref_get_reg_index(ref) - PCO_APPLE_VIN_KEEP;
      return pco_ref_get_reg_index(ref);
   case PCO_REG_CLASS_TEMP:
      if ((!e->cs || !getenv("G4P_NOCSHOMES")) && pco_ref_get_reg_index(ref) >= PCO_APPLE_HOME_BASE) { /* a home above r31 (pco_ra's spills) */
         const unsigned h = pco_ref_get_reg_index(ref) - PCO_APPLE_HOME_BASE;
         if (e->home_mapped && h < ARRAY_SIZE(e->home_map))
            return e->home_mem[h] ? ~0U : 32 + e->home_skip + e->home_map[h]; /* in memory: only the mbyp form */
         /* unmapped: one register per home, r32..r127 only */
         return h < PCO_APPLE_MAX_HOMES ? 32 + e->home_skip + h : ~0U;
      }
      return e->nvtx + pco_ref_get_reg_index(ref);
   case PCO_REG_CLASS_COEFF:
      if (e->cs) {
         /*
          * the workgroup ID, where pco placed it (sys_vals; cf0..2 when unset). Shared memory in the coefficient
          * registers is not the workgroup ID even at cf0..2 (the emulator sweep 2026-11-27: shared_var.basic_type.*
          * read the group id): refused here, encoded by the mbyp path.
          */
         const pco_range *w = &e->shader->data.common.sys_vals[SYSTEM_VALUE_WORKGROUP_ID];
         const pco_range *m = &e->shader->data.cs.shmem;
         const unsigned i = pco_ref_get_reg_index(ref), w0 = w->count ? w->start : 0, wn = w->count ? MIN2(w->count, 3) : 3;
         if (m->count && i >= m->start && i < m->start + m->count)
            return ~0U;
         if (i >= w0 && i < w0 + wn)
            return CS_WGID + i - w0;
      }
      return ~0U;
   default:
      return ~0U;
   }
}

static bool ref_has_mods(pco_ref ref)
{
   return ref.oneminus || ref.clamp || ref.flr || ref.abs || ref.neg || (ref.elem && ref.elem != 0xf);
}

/* a group source s0..s5 named by an instruction source */
static pco_ref group_src(pco_igrp *igrp, pco_ref ref)
{
   if (pco_ref_is_io(ref) && pco_ref_get_io(ref) >= PCO_IO_S0 && pco_ref_get_io(ref) < PCO_IO_S0 + 6) {
      /* the source modifiers sit on the instruction's operand (s0.flr), not on the group's register (9.55) */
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
 * A source as an A8 register: vertex inputs / temporaries directly, constants and shared registers moved into
 * scratch register @scratch first. ~0 when not encodable.
 */
static unsigned src_to_reg(struct apple_enc *e, pco_ref ref, unsigned scratch);

/*
 * Float source modifiers (iOS corpus float.neg / abs, bank 3: compute and vertex programs, 9.53): into a scratch
 * register with the f32 move `1199 t (0x01 | (0x01 | s << 2) << 8) 01a0 0944 0070` (word 4 bit 15 negate, word 5
 * bit 15 abs).
 */
static unsigned src_mods_to_reg(struct apple_enc *e, pco_ref ref, unsigned scratch)
{
   pco_ref base = ref;

   if (ref.oneminus || ref.clamp || (ref.elem && ref.elem != 0xf) || scratch > APPLE_MAX_REG)
      return ~0U;
   base.flr = base.abs = base.neg = false;
   unsigned r = src_to_reg(e, base, scratch);
   if (r == ~0U)
      return ~0U;
   e->max_temp = MAX2(e->max_temp, scratch + 1);
   /* fragment programs: the same forms with the bank bits cleared (019c, 0199; g4pvar 9.59) */
   if (ref.flr) { /* floor (iOS float.floor; g4psel FLOATIN: exact on -1.48 .. 1.11, 9.55) */
      EMIT(e, e->fs ? 0x019c : 0x219c, reg_word(e, scratch), (uint16_t)(0x0100 | r << 2), 0x0040);
      r = scratch;
   }
   if (ref.abs || ref.neg) {
      EMIT(e, e->fs ? 0x0199 : 0x1199, reg_word(e, scratch), (uint16_t)(0x01 | (0x01 | r << 2) << 8), 0x01a0,
           (uint16_t)(0x0944 | (ref.neg ? 0x8000 : 0)), (uint16_t)(0x0070 | (ref.abs ? 0x8000 : 0)));
      r = scratch;
   }
   return r;
}

/*
 * a shared register move `0198 d ss (0x4100 | n >> 5 << 1) 0154 0038`, ss = 0x0181 | (n & 31) << 2 (iOS: sh0..11;
 * sh32..255: word 3 bits 3:1, g4pvk TRI=F with the UBO at sh36 / 64 / 100 / 128 / 164 / 204, 9.60)
 */
/*
 * 2026-11-30: fragment stores in the fragment bank-1 form `2110 (0x0100 | 2 data) (0x8100 | 2 pair) 4020` + wait,
 * as the fragment load (iOS 8110): the 2510 form's fragment stores did not land (Vulkan 'frag' cases on the phone:
 * 27 Fail -> Pass, none lost). G4P_NOFSST1=1: the 2510 form.
 */
static bool apple_fsst1(void)
{
   return !getenv("G4P_NOFSST1");
}

static bool enc_shared_move(struct apple_enc *e, uint16_t dst, unsigned n)
{
   /*
    * 256 shareds per program (9.69, measured: tools/vk shared-limit sweep, re/A8-GPU-MODEL.md): a uniform buffer
    * DMA'd anywhere past sh255 reads the register file's power-on pattern, every placement, no fault. G4P_SH512=1:
    * the probe's n up to 511 (n >> 5 in bits 4:1), for re-measuring only.
    */
   if (n >= (getenv("G4P_SH512") ? 512u : 256u))
      return false;
   EMIT(e, 0x0198, dst, (uint16_t)(0x0181 | (n & 31) << 2), (uint16_t)(0x4100 | (n >> 5) << 1), 0x0154, 0x0038);
   return true;
}

/*
 * a register above r31 into @dst: the two-source OR of it with itself, the sources' bit 0 set and r >> 5 in an
 * extension word (A at bit 1, B at bit 9), as Apple's compiler and the A10 port write it (re/COMPARE-BRKOSEBAY-A8.md)
 */
/* d = a op b with either source above r31 (the extension word form); plain form otherwise */
static void enc_alu2_wide(struct apple_enc *e, uint16_t dst, unsigned ra, unsigned rb, uint16_t op)
{
   if (ra < 32 && rb < 32) {
      enc_alu2(e, dst, ra, rb, op);
      return;
   }
   EMIT(e, e->fs ? 0x0199 : 0x3199, dst, (uint16_t)(0x0101 | (ra & 31) << 2 | (rb & 31) << 10),
        (uint16_t)(0x0100 | (ra >> 5) << 1 | (rb >> 5) << 9), op);
}

/* the first register above the homes pco_ra made: scratch reachable only through the wide forms */
static unsigned high_scratch(struct apple_enc *e)
{
   const unsigned h = 32 + e->home_skip + (e->home_mapped ? e->nhomes : MIN2(e->shader->data.common.spilled_temps, PCO_APPLE_MAX_HOMES));
   e->max_temp = MAX2(e->max_temp, h + 1);
   return h;
}

static void enc_home_read(struct apple_enc *e, uint16_t dst, unsigned r)
{
   EMIT(e, e->fs ? 0x0199 : 0x3199, dst, (uint16_t)(0x0101 | (r & 31) << 2 | (r & 31) << 10),
        (uint16_t)(0x0100 | (r >> 5) << 1 | (r >> 5) << 9), ALU_OR);
}

/*
 * no scratch register below r32 left (9.63: glmark2 terrain): with homes in use r0..r2 are the RA's reload registers
 * (pco_ra.c); one that no source of this group reads is free for its duration
 */
/*
 * 2026-11-28: no scratch below r32 left (vertex / fragment): a register the current group neither reads nor writes
 * (nor the pixel position or the mask half), saved above the homes and restored after the group (enc_igrp).
 * GLES3 shader executor fragment selects with the tile-buffer stores: "tst (22) not encodable". G4P_NOBORROW=1: off.
 */
/* 2026-11-28: a vector operand covers r .. r + chans - 1 (a 4-word load into r28 writes r31 too) */
static bool ref_covers(struct apple_enc *e, pco_ref ref, unsigned r)
{
   if (!pco_ref_is_reg(ref))
      return false;
   const unsigned b = hw_reg(e, ref);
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

static unsigned high_scratch(struct apple_enc *e);

/*
 * 2026-12-02: where this group's scratch starts: compute groups restart at cs_scratch (below grp_scratch), so a
 * register handed out earlier in the group (ld's address pair at r30) was borrowed again (Vulkan ssbo.layout: "ld
 * scratch: base r30 four r31"). G4P_GRPLOOLD=1: grp_scratch as before.
 */
static unsigned grp_lo(struct apple_enc *e)
{
   return e->cs && !getenv("G4P_GRPLOOLD") ? MIN2(e->cs_scratch, e->grp_scratch) : e->grp_scratch;
}

/*
 * 2026-12-02: how many registers one group may borrow: 4 in compute (8 gave a8diff mismatches there, 2026-11-28), 6 in
 * vertex / fragment programs: a multi-word load needs two pairs and its step (5; GLES3 texture.units.*.5 with 30
 * temporaries: "scratch registers (35)"). G4P_BORROW4=1: 4 everywhere.
 */
static unsigned borrow_max(struct apple_enc *e)
{
   return e->cs || getenv("G4P_BORROW4") ? 4 : 6;
}

static unsigned borrow_scratch(struct apple_enc *e)
{
   /*
    * 2026-11-28: compute only with G4P_CSBORROW=1 (GLES3.1 quick sample with it and low scratch off: 5 ssbo.layout
    * Pass -> Fail). 2026-12-01: compute too by default (G4P_NOCSBORROW=1: not): those losses were the restores' wide
    * reads (enc_alu2 read a home above r31 as the register 32 lower); GLES3.1 ssbo.layout open cases 6 -> Pass,
    * 857 compute / SSBO sample cases none lost
    */
   if ((e->cs && getenv("G4P_NOCSBORROW")) || !e->cur_igrp || e->borrow_n >= borrow_max(e) ||
       getenv("G4P_NOBORROW"))
      return ~0U;
   for (unsigned r = APPLE_MAX_REG + 1; r-- > 0;) {
      /* 2026-11-28: nor a scratch register this group already has (r >= grp_scratch, below nscratch) */
      bool skip = group_uses_reg(e, e->cur_igrp, r) || (e->pos_reg && (r == e->pos_reg || r == e->pos_reg + 1)) ||
                  (e->fs_mask && r == e->fs_mask) || (r >= grp_lo(e) && r < e->nscratch) ||
                  (e->cs && r < 5) || /* compute: r0..r4 are the stores' / reload scratch */
                  /*
                   * 2026-12-01: nor any register of the group-scratch range: callers hand out scratch below
                   * nscratch's count too (a source with a modifier copied into the group's first scratch register),
                   * so with one scratch register left (r31) a constant of the same group borrowed r31 over the
                   * floor it held: fadd(floor(a), c) became c + c (a8diff, GLES3 precision.transpose.lowp_fragment
                   * .mat2x4: the flat varyings' round_even, every tile-buffer output wrong). Vertex / fragment (compute borrows from a group that owns r0..r2 with
                   * free scratch left, where r31 is free). G4P_BORROWOLD=1: as before.
                   */
                  (!e->cs && r >= e->grp_scratch && !getenv("G4P_BORROWOLD"));
      for (unsigned b = 0; b < e->borrow_n && !skip; b++)
         skip = e->borrow_reg[b] == r;
      if (skip)
         continue;
      const unsigned h = high_scratch(e) + 1 + e->borrow_n;
      e->max_temp = MAX2(e->max_temp, h + 1);
      if (getenv("G4P_BORROWDBG"))
         mesa_loge("pco/apple: borrow r%u -> home r%u (cs %d, grp_scratch %u, nscratch %u, at %u)", r, h, e->cs,
                   e->grp_scratch, e->nscratch, (unsigned)e->buf->size);
      enc_alu2(e, reg_word(e, h), r, r, ALU_OR);
      e->borrow_reg[e->borrow_n] = r;
      e->borrow_home[e->borrow_n++] = h;
      return r;
   }
   return ~0U;
}

static void enc_home_read(struct apple_enc *e, uint16_t dst, unsigned r);

/*
 * 2026-12-01, experimental (G4P_FSSTGUARD=n): a fragment store only from the lanes the primitive covers. The
 * tile-buffer stores of the GLES shader executor's points (one pixel each) also run in the other three lanes of the
 * pixel's 2x2 quad and write the point's data into those pixels' slots (phone, G4P_TBDBG scan of
 * precision.transpose.lowp_fragment.mat2x4: 20 pixels written below the 8192 x 3 target, every written 2x2 quad
 * one value). Our store `2110 d 8100|p 4020` (cf065b45ec7) writes from every lane.
 * Apple's A9 and A10 compilers store from a fragment function as the compare `0182 0101 0120 0129 0110 a1bd 00b0`
 * then the two-word store `(size << 11 | 0x0370 | 1) (pair << 10 | 0x80 | data << 1)` (mesa-orchard
 * g5p_usc_fs_store_predicate / g5p_usc_fs_store and g9p's fragment store, MIT: "its compare first, without which the
 * store writes nothing"). The A8's own iOS compute code has the same compare with 0121 for 0129, followed by a mask
 * push `86d1` (tgmem, mem.barrier_dev: `0182 0101 0120 0121 0110 a1bd 00b0`, `01c8 0101 0102 86d1`).
 *   1: the compare, then a push `46d1` around our store (phone: changes which lanes store, does not fix)
 *   2: the compare, then a push `86d1` (the A8 iOS idiom after this compare) around our store
 *   3: the compare, then Apple's two-word store (no push)
 *   4: the compare, a push `86d1`, Apple's two-word store
 *   5: no compare: the coverage read `8104 half` + wait (Orchard's A10 notes: Apple's [[sample_mask]] input) once in
 *      the prologue into two reserved registers, then our proven fragment if (u32 compare 0 < coverage `61b6`, push
 *      `46d1`) around each store. Phone (2026-12-01, the per-store form, now 7): fixes the executor's tile-buffer
 *      stores (transpose.lowp_fragment.mat2x4 Pass, nothing written outside the target), but three shaders with
 *      homes hung the render: the read into r31 / r28 overwrote r32 (a home) / r29 (the store's address), so the
 *      read writes two registers (taken as such: the register after the coverage is reserved too).
 *   7: 5's first form: the read before each store into a borrowed register (hangs, kept for comparison)
 *   6: the A8 iOS compute idiom verbatim: the compare with 0121, a push `86d1`, our store
 * Unset: no change. None of these words has run in an A8 fragment program before (5: only the 8104 read is new).
 */
#define FSST_DEFAULT 5u
static void fs_mask_op(struct apple_enc *e, uint16_t op, bool imm_src, bool last);
static unsigned fsst_variant(struct apple_enc *e)
{
   const char *g = getenv("G4P_FSSTGUARD");
   if (!e->fs || !apple_fsst1())
      return 0;
   /* FSST_DEFAULT: the variant without the variable (5 since 2026-12-02: measured on the phone); G4P_FSSTGUARD=0: none */
   const unsigned v = g ? (unsigned)atoi(g) : FSST_DEFAULT;
   return v <= 7 ? v : 0;
}

static unsigned borrow_scratch(struct apple_enc *e);
static unsigned scratch_pair(struct apple_enc *e);
static bool shader_has_fs_store(pco_shader *shader)
{
   pco_foreach_func_in_shader (f, shader)
      pco_foreach_block_in_func (blk, f)
         pco_foreach_igrp_in_block (g, blk)
            for (unsigned p = 0; p < ARRAY_SIZE(g->instrs); p++)
               if (g->instrs[p] && g->instrs[p]->op == PCO_OP_ST)
                  return true;
   return false;
}

static bool fsst_guard_begin(struct apple_enc *e)
{
   const unsigned v = fsst_variant(e);
   if (!v)
      return false;
   if (v == 5) {
      /*
       * the coverage the prologue read into cov_reg (`8104` there, once): p = 0 < coverage, then our fragment if.
       * cov_reg + 1 is ours too (the read is taken to write two registers, see the prologue): zero there, and the
       * compare's destination.
       */
      if (!e->fs_mask || e->fs_depth > 6)
         return false;
      unsigned c = e->cov_reg;
      if (!c) {
         /* no room for it in the prologue: read before this store, into a pair of this group (scratch or borrowed) */
         c = scratch_pair(e);
         if (c == ~0U || c + 1 > APPLE_MAX_REG) {
            if (getenv("G4P_WSIDBG"))
               mesa_loge("pco/apple: G4P_FSSTGUARD=5: no register pair for the coverage, store unguarded");
            return false;
         }
         EMIT(e, 0x8104, (uint16_t)(2 * c), 0x004d);
      }
      enc_mov_imm(e, reg_word(e, c + 1), 0);
      EMIT(e, 0x0199, reg_word(e, c + 1), (uint16_t)((c + 1) << 2 | (0x01 | c << 2) << 8), 0x61b6, 0x0008); /* p = 0 < cov */
      /*
       * the mask: outside any if, in the high half of c + 1 (ours until the pop): the program's own mask register
       * can sit above r31 (r36 in the executor's 28-temporary fragment shaders), where the pop's source field
       * (0x0100 | 4 m + 2, bit 7 the last-read flag) reads another register: the three hangs of 2026-12-01.
       * Inside an if, the program's mask (nested), below r32 only.
       */
      if (e->fs_depth == 0 && !getenv("G4P_FSSTGUARDOLDMASK")) {
         e->fsst_mask = c + 1;
         EMIT(e, 0x01c8, (uint16_t)(0x0100 | (2 * (c + 1) + 1)), 0x0101, 0x0120, 0x46d1);
      } else {
         if (e->fs_mask > APPLE_MAX_REG && !getenv("G4P_FSSTGUARDOLDMASK"))
            return false;
         fs_mask_op(e, 0x46d1, e->fs_depth == 0, false);
      }
      e->fs_depth++;
      return true;
   }
   if (v == 7) {
      /* the first form of 5 (2026-12-01): `8104` into a borrowed register before each store, three borrowed */
      if (!e->fs_mask || e->fs_depth > 6)
         return false;
      const unsigned cov = borrow_scratch(e), zero = borrow_scratch(e), t = borrow_scratch(e);
      if (cov == ~0U || zero == ~0U || t == ~0U) {
         if (getenv("G4P_WSIDBG"))
            mesa_loge("pco/apple: G4P_FSSTGUARD=7: no registers to borrow, store unguarded");
         return false;
      }
      EMIT(e, 0x8104, (uint16_t)(2 * cov));
      EMIT(e, 0x004d);
      enc_mov_imm(e, reg_word(e, zero), 0);
      EMIT(e, 0x0199, reg_word(e, t), (uint16_t)(zero << 2 | (0x01 | cov << 2) << 8), 0x61b6, 0x0008); /* p = 0 < cov */
      fs_mask_op(e, 0x46d1, e->fs_depth == 0, false);
      e->fs_depth++;
      return true;
   }
   EMIT(e, 0x0182, 0x0101, 0x0120, v == 6 ? 0x0121 : 0x0129, 0x0110, 0xa1bd, 0x00b0);
   if (v == 3 || !e->fs_mask || e->fs_depth > 6)
      return false;
   fs_mask_op(e, v == 1 ? 0x46d1 : 0x86d1, e->fs_depth == 0, false);
   e->fs_depth++;
   return true;
}

static void fsst_guard_end(struct apple_enc *e, bool guard)
{
   if (!guard)
      return;
   e->fs_depth--;
   if (e->fsst_mask) {
      const unsigned h = 2 * e->fsst_mask + 1;
      EMIT(e, 0x01c8, (uint16_t)(0x0100 | h), (uint16_t)(0x0100 | 2 * h | 0x80), 0x46d2); /* the last read of it */
      e->fsst_mask = 0;
      return;
   }
   fs_mask_op(e, 0x46d2, false, e->fs_depth == 0);
}

/* G4P_FSSTGUARD=3 / 4: Apple's two-word fragment store of one dword (data <= r31, an even address pair <= r62) */
static bool fsst_apple_form(struct apple_enc *e, unsigned data, unsigned pair)
{
   const unsigned v = fsst_variant(e);
   if (v != 3 && v != 4)
      return false;
   if (data > APPLE_MAX_REG || (pair & 1) || pair > 62) {
      if (getenv("G4P_WSIDBG"))
         mesa_loge("pco/apple: Apple fragment store form: data r%u pair r%u out of its fields, the 2110 form", data,
                   pair);
      return false;
   }
   EMIT(e, (uint16_t)(4u << 11 | 0x0370 | 1), (uint16_t)(pair << 10 | 0x80 | data << 1));
   return true;
}

/* two adjacent registers below r32: scratch if two are left, else borrowed (both saved and restored) */
static unsigned scratch_pair(struct apple_enc *e)
{
   if (e->nscratch + 1 <= APPLE_MAX_REG) {
      const unsigned p = e->nscratch;
      e->nscratch += 2;
      e->max_temp = MAX2(e->max_temp, p + 2);
      return p;
   }
   if ((e->cs && getenv("G4P_NOCSBORROW")) || !e->cur_igrp || e->borrow_n + 2 > borrow_max(e) ||
       getenv("G4P_NOBORROW"))
      return ~0U;
   for (unsigned r = APPLE_MAX_REG; r-- > 0;) {
      bool skip = false;
      for (unsigned q = r; q <= r + 1 && !skip; q++) {
         skip = group_uses_reg(e, e->cur_igrp, q) || (e->pos_reg && (q == e->pos_reg || q == e->pos_reg + 1)) ||
                (e->fs_mask && q == e->fs_mask) || (q >= grp_lo(e) && q < e->nscratch) || (e->cs && q < 5) ||
                (!e->cs && q >= e->grp_scratch && !getenv("G4P_BORROWOLD")); /* 2026-12-01: as borrow_scratch */
         for (unsigned b = 0; b < e->borrow_n && !skip; b++)
            skip = e->borrow_reg[b] == q;
      }
      if (skip)
         continue;
      for (unsigned q = r; q <= r + 1; q++) {
         const unsigned h = high_scratch(e) + 1 + e->borrow_n;
         e->max_temp = MAX2(e->max_temp, h + 1);
         enc_alu2(e, reg_word(e, h), q, q, ALU_OR);
         e->borrow_reg[e->borrow_n] = q;
         e->borrow_home[e->borrow_n++] = h;
      }
      return r;
   }
   return ~0U;
}

static bool cs_group_owns_low(const pco_igrp *g);

static unsigned reload_scratch(struct apple_enc *e)
{
   /*
    * 9.69: compute: r0..r4 are the encoder's (the store's address / data, the prologue's group ID loads; pco's
    * temporaries start at CS_TEMPS): free within any group that is not a store, so a select out of scratch below r32
    * takes them (GLES3.1 ssbo.layout / program_interface_query: "select not encoded", scratch from r31).
    * reload_taken bits 16..20.
    * G4P_NOCSLOWSC=1: off. 2026-11-28: never in a group that owns r0..r2 (its store / atomic) and never r0 (below):
    * the probe's kernels hung or wrote garbage with r0 as scratch, likely also the a8diff-identical compute failures
    * (G4P_CSBORROW's select, trunc.vec4 with G4P_CEIL).
    */
   if (e->cs && e->cur_igrp && !getenv("G4P_NOCSLOWSC")) {
      /* 2026-11-28: not in a group whose store / atomic uses r0..r2 itself (pack / select scratch called this
       * directly, without new_scratch's check: they clobbered the store's address / data) */
      if (cs_group_owns_low(e->cur_igrp) && !getenv("G4P_CSLOWSCALL"))
         return !getenv("G4P_NOCSBORROW") ? borrow_scratch(e) : ~0U;
      /*
       * 2026-11-28: not r0 (r1..r4 only). tools/gl/g4pcsprobe on the phone: with r0 among the scratch, fract hung
       * the GPU and the sign-bit kernels wrote garbage; without r0 every kernel computes right, and the in-select
       * exclusion (G4P_CSLOWNOSEL=1) does not help. r0 is the invocation index at entry (copied to r5 by the
       * prologue); a write to it later is not safe (cause unknown). G4P_CSLOWMASK=m: the registers of m's bits.
       */
      if (e->in_sel && getenv("G4P_CSLOWNOSEL"))
         return ~0U;
      const unsigned lowmask = getenv("G4P_CSLOWMASK") ? strtoul(getenv("G4P_CSLOWMASK"), NULL, 0) : 0x1e;
      /*
       * 2026-12-02: nor a register the group itself reads or writes (Vulkan ssbo.layout: a 16-word load into r0..r15
       * from r1:r2 was handed r1 as its address step). G4P_CSLOWOLD=1: as before.
       */
      const bool low_check = !getenv("G4P_CSLOWOLD");
      for (unsigned r = 0; r < 5; r++)
         if (((lowmask >> r) & 1) && !((e->reload_taken >> (16 + r)) & 1) &&
             !(low_check && group_uses_reg(e, e->cur_igrp, r))) {
            e->reload_taken |= 1u << (16 + r);
            return r;
         }
      /* 2026-11-28 test: r1..r4 taken: a borrowed register (saved above the homes for the group), G4P_CSBORROW=1 */
      return !getenv("G4P_NOCSBORROW") ? borrow_scratch(e) : ~0U;
   }
   if (!e->shader->data.common.spilled_temps || !e->cur_igrp || getenv("G4P_NORELOADSC"))
      return borrow_scratch(e);
   if (getenv("G4P_RELOADDBG"))
      mesa_loge("pco/apple: reload scratch in a group of op %u (taken %x)", e->cur_igrp->instrs[0] ?
                e->cur_igrp->instrs[0]->op : 999, e->reload_taken);
   for (unsigned k = 0; k < 3; k++) {
      /* temporaries 0..2 are hardware registers nvtx + 0..2 (after the vertex inputs / pixel outputs) */
      const unsigned hk = e->nvtx + k;
      bool used = ((e->reload_taken >> k) & 1) || hk > APPLE_MAX_REG;
      for (unsigned i = 0; i < ARRAY_SIZE(e->cur_igrp->srcs.s) && !used; i++) {
         const pco_ref q = e->cur_igrp->srcs.s[i];
         used = pco_ref_is_reg(q) && pco_ref_get_reg_class(q) == PCO_REG_CLASS_TEMP && hw_reg(e, q) == hk;
      }
      for (unsigned i = 0; i < ARRAY_SIZE(e->cur_igrp->iss.is) && !used; i++) {
         const pco_ref q = e->cur_igrp->iss.is[i];
         used = pco_ref_is_reg(q) && pco_ref_get_reg_class(q) == PCO_REG_CLASS_TEMP && hw_reg(e, q) == hk;
      }
      /* nor the group's destinations: scratch written after a destination would overwrite it (9.65) */
      for (unsigned i = 0; i < ARRAY_SIZE(e->cur_igrp->dests.w) && !used; i++) {
         const pco_ref q = e->cur_igrp->dests.w[i];
         used = pco_ref_is_reg(q) && pco_ref_get_reg_class(q) == PCO_REG_CLASS_TEMP && hw_reg(e, q) == hk;
      }
      for (unsigned p = 0; p < ARRAY_SIZE(e->cur_igrp->instrs) && !used; p++) {
         if (!e->cur_igrp->instrs[p])
            continue;
         pco_foreach_instr_dest (pd, e->cur_igrp->instrs[p]) {
            if (pco_ref_is_reg(*pd) && pco_ref_get_reg_class(*pd) == PCO_REG_CLASS_TEMP && hw_reg(e, *pd) == hk)
               used = true;
         }
      }
      if (!used) {
         e->reload_taken |= 1u << k;
         return hk;
      }
   }
   return borrow_scratch(e);
}

/*
 * 2026-12-01 (experiment, G4P_PERSAMPLE=1): the running sample's index (pco's SAMP_NUM special register), read as
 * Apple's 4x end of tile reads it before its multisample fetch: `0198 d 0119 0110 0154 0038` (re/MSAA-A8.md section
 * 3; Apple then forms sample << 16 with alu3.f0 #0, r, #0x10). The source words are a guess from that one capture:
 * G4P_SAMPIDSRC=w2:w3 (hex) tries others on the phone. Not encodable (as before) without the switch.
 */
static bool is_samp_num(struct apple_enc *e, pco_ref ref)
{
   return e->fs && getenv("G4P_PERSAMPLE") && pco_ref_is_reg(ref) && pco_ref_get_reg_class(ref) == PCO_REG_CLASS_SPEC &&
          pco_ref_get_reg_index(ref) == PCO_SR_SAMP_NUM && !ref_has_mods(ref);
}

static void enc_samp_num(struct apple_enc *e, uint16_t dst)
{
   unsigned w2 = 0x0119, w3 = 0x0110;
   const char *v = getenv("G4P_SAMPIDSRC");
   if (v)
      sscanf(v, "%x:%x", &w2, &w3);
   EMIT(e, 0x0198, dst, (uint16_t)w2, (uint16_t)w3, 0x0154, 0x0038);
}

static unsigned src_to_reg(struct apple_enc *e, pco_ref ref, unsigned scratch)
{
   uint32_t val;
   const unsigned r = hw_reg(e, ref);

   if (scratch > APPLE_MAX_REG && (r == ~0U || r > APPLE_MAX_REG || ref_has_mods(ref))) {
      const unsigned k = reload_scratch(e);
      if (k != ~0U)
         scratch = k;
   }

   /* 9.69: the pixel position (the prologue's two registers, e->pos_reg) as an ALU operand too */
   if (e->fs && e->pos_reg && pco_ref_is_reg(ref) && pco_ref_get_reg_class(ref) == PCO_REG_CLASS_SPEC &&
       (pco_ref_get_reg_index(ref) == PCO_SR_X_P || pco_ref_get_reg_index(ref) == PCO_SR_Y_P) && !ref_has_mods(ref) &&
       scratch <= APPLE_MAX_REG) {
      /* the prologue's registers are bank 1 (the move path's `0198` form): copied into the scratch register */
      const unsigned pr = e->pos_reg + (pco_ref_get_reg_index(ref) == PCO_SR_Y_P);
      e->max_temp = MAX2(e->max_temp, scratch + 1);
      EMIT(e, 0x0198, reg_word(e, scratch), (uint16_t)(0x0100 | pr << 2), 0x0154, 0x0038);
      return scratch;
   }

   if (is_samp_num(e, ref) && scratch <= APPLE_MAX_REG) {
      e->max_temp = MAX2(e->max_temp, scratch + 1);
      enc_samp_num(e, reg_word(e, scratch));
      return scratch;
   }

   if (pco_ref_is_reg(ref) && (ref.flr || ref.abs || ref.neg))
      return src_mods_to_reg(e, ref, scratch);

   if (r != ~0U && r > APPLE_MAX_REG && r < 128 && !ref_has_mods(ref) && scratch <= APPLE_MAX_REG) {
      /* a home above r31: moved into the scratch register for this use */
      e->max_temp = MAX2(e->max_temp, MAX2(r, scratch) + 1);
      enc_home_read(e, reg_word(e, scratch), r);
      return scratch;
   }
   if (r != ~0U && !ref_has_mods(ref)) {
      e->max_temp = MAX2(e->max_temp, r + 1);
      return r;
   }
   if (!pco_ref_is_reg(ref) || ref_has_mods(ref) || scratch > APPLE_MAX_REG)
      return ~0U;
   e->max_temp = MAX2(e->max_temp, scratch + 1);
   if (pco_ref_get_reg_class(ref) == PCO_REG_CLASS_CONST &&
       pco_const_reg_value(pco_ref_get_reg_index(ref), &val)) {
      enc_mov_imm(e, reg_word(e, scratch), val);
      return scratch;
   }
   if (pco_ref_get_reg_class(ref) == PCO_REG_CLASS_SHARED &&
       enc_shared_move(e, reg_word(e, scratch), pco_ref_get_reg_index(ref)))
      return scratch;
   return ~0U;
}

/* destination operand word: temporaries 0x0300 | 2r, pixel outputs 0x0100 | 2i (9.08); 0 when not encodable */
static uint16_t dst_word(struct apple_enc *e, pco_ref ref)
{
   const unsigned r = hw_reg(e, ref);

   if (ref_has_mods(ref))
      return 0;
   if (r != ~0U && r < 128) {
      e->max_temp = MAX2(e->max_temp, r + 1);
      return reg_word(e, r);
   }
   /* G4P_POOFF=n (limit probe P4): pixel outputs n registers further up (the end of tile reads them via G4P_PB20) */
   if (pco_ref_is_reg(ref) && pco_ref_get_reg_class(ref) == PCO_REG_CLASS_PIXOUT && pco_ref_get_reg_index(ref) < 64)
      return 0x0100 | 2 * (pco_ref_get_reg_index(ref) + (getenv("G4P_POOFF") ? atoi(getenv("G4P_POOFF")) : 0));
   return 0;
}

/* d = s: immediate, shared register or register move */
static unsigned new_scratch(struct apple_enc *e);

static bool enc_move(struct apple_enc *e, uint16_t dst, pco_ref src)
{
   uint32_t val;
   const unsigned r = hw_reg(e, src);

   if (ref_has_mods(src) || !pco_ref_is_reg(src))
      return false;
   if (is_samp_num(e, src) && (dst & 0xff) / 2 <= APPLE_MAX_REG) {
      enc_samp_num(e, dst);
      return true;
   }
   /*
    * 2026-12-02 (experiment, G4P_FACE=1): the facing (pco's sr44 FACE_ORIENT, read as "counter-clockwise" by
    * lower_front_face). Apple's A9 reads two specials with one move form, the shaded sample (index 12, our
    * enc_samp_num words exactly) and the primitive's facing (index 24: brkosebay g5p_usc_ms_own_sample's note, MIT):
    * `0198 d 0131 0110 0154 0038`. Which facing is 1 is unknown: G4P_FACEINV=1 flips it (x ^ 1).
    */
   if (e->fs && !getenv("G4P_NOFACE") && pco_ref_get_reg_class(src) == PCO_REG_CLASS_SPEC &&
       pco_ref_get_reg_index(src) == PCO_SR_FACE_ORIENT && (dst & 0xff) / 2 <= APPLE_MAX_REG) {
      /*
       * 2026-12-02 (iOS phase-B capture, fs_face): Apple reads the facing as a one-component iterate with W3 0x0080
       * (`0918 (0100 | 2d) 0100 0080`, wait `004d`), then compares it with a shared dword; special 24 gave a per-draw
       * constant on Linux. The iterate by default: Vulkan negative_viewport_height 32 / 32 pass on the phone (special 24:
       * 8 / 32; G4P_FACEINV fails 24, so the value's sense is right as is). G4P_FACE=1: special 24; G4P_NOFACE=1: refused
       * as before.
       */
      if (!getenv("G4P_FACE") || getenv("G4P_FACE")[0] != '1') {
         EMIT(e, 0x0918, dst, 0x0100, 0x0080);
         EMIT(e, 0x004d);
      } else {
         EMIT(e, 0x0198, dst, 0x0131, 0x0110, 0x0154, 0x0038);
      }
      if (getenv("G4P_FACEINV")) {
         const unsigned one = new_scratch(e);
         if (e->failed)
            return false;
         enc_mov_imm(e, reg_word(e, one), 1);
         enc_alu2(e, dst, (dst & 0xff) / 2, one, ALU_XOR);
      }
      return true;
   }
   if (r != ~0U) {
      e->max_temp = MAX2(e->max_temp, r + 1);
      if (r > APPLE_MAX_REG) {
         if (r >= 128)
            return false;
         enc_home_read(e, dst, r); /* from a home above r31 */
      } else if (e->fs && (dst & 0xff) / 2 <= APPLE_MAX_REG) {
         EMIT(e, 0x0198, dst, (uint16_t)(0x0100 | r << 2), 0x0154, 0x0038); /* bank-1 move (9.33) */
      } else {
         enc_alu2(e, dst, r, r, ALU_OR); /* also into a home above r31: the OR's destination reaches r127 */
      }
      return true;
   }
   if (pco_ref_get_reg_class(src) == PCO_REG_CLASS_CONST && pco_const_reg_value(pco_ref_get_reg_index(src), &val)) {
      enc_mov_imm(e, dst, val);
      return true;
   }
   if (e->fs && e->pos_reg && pco_ref_get_reg_class(src) == PCO_REG_CLASS_SPEC &&
       (pco_ref_get_reg_index(src) == PCO_SR_X_P || pco_ref_get_reg_index(src) == PCO_SR_Y_P)) {
      const unsigned r = e->pos_reg + (pco_ref_get_reg_index(src) == PCO_SR_Y_P);
      EMIT(e, 0x0198, dst, (uint16_t)(0x0100 | r << 2), 0x0154, 0x0038);
      return true;
   }
   if (e->fs && pco_ref_get_reg_class(src) == PCO_REG_CLASS_PIXOUT && pco_ref_get_reg_index(src) < 8) {
      /*
       * a read of the pixel output (pco's blending / colour masks): iOS blend-alpha first loads the tile's colour
       * into the output registers (`211c 2900 0200`, then a wait; the emit is `211c 0900 8200`), which are bank-1
       * registers 0.. (9.60)
       */
      if (!e->tile_loaded) {
         /* the dword count as the emit's (9.69: a fixed 211c loaded half of a 4-dword RGBA32F pixel for blending) */
         EMIT(e, e->emit_word && !getenv("G4P_TILELD2") ? (uint16_t)((e->emit_word & 0xf000) | 0x11c) : 0x211c,
              0x2900, 0x0200, 0x004d);
         e->tile_loaded = true;
      }
      EMIT(e, 0x0198, dst, (uint16_t)(0x0100 | pco_ref_get_reg_index(src) << 2), 0x0154, 0x0038);
      return true;
   }
   if (pco_ref_get_reg_class(src) == PCO_REG_CLASS_SHARED)
      return enc_shared_move(e, dst, pco_ref_get_reg_index(src));
   return false;
}

/*
 * A source of a vertex output write as a register number of the vertex shader's register file (vertex inputs and
 * temporaries are the same registers on the A8, 8.99). Constants are loaded into a temporary above the inputs
 * first. Returns ~0 when not encodable.
 */
static unsigned reload_scratch(struct apple_enc *e);

static unsigned vertex_src_reg(struct apple_enc *e, pco_ref ref, unsigned scratch)
{
   uint32_t val;

   if (scratch > APPLE_MAX_REG) {
      const unsigned k = reload_scratch(e);
      if (k != ~0U)
         scratch = k;
   }

   switch (pco_ref_get_reg_class(ref)) {
   case PCO_REG_CLASS_VTXIN:
   case PCO_REG_CLASS_TEMP:
      if (hw_reg(e, ref) > APPLE_MAX_REG) {
         /* a home above r31 (9.63): into the scratch register */
         if (hw_reg(e, ref) >= 128 || scratch > APPLE_MAX_REG)
            break;
         enc_home_read(e, 0x0300 | 2 * scratch, hw_reg(e, ref));
         e->max_temp = MAX2(e->max_temp, scratch + 1);
         return scratch;
      }
      e->max_temp = MAX2(e->max_temp, hw_reg(e, ref) + 1);
      return hw_reg(e, ref);
   case PCO_REG_CLASS_SHARED:
      /* a uniform written straight to an output (9.63: glmark2 terrain): into the scratch register */
      if (scratch > APPLE_MAX_REG || !enc_shared_move(e, 0x0300 | 2 * scratch, pco_ref_get_reg_index(ref)))
         break;
      e->max_temp = MAX2(e->max_temp, scratch + 1);
      return scratch;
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

/* the value of a constant source (immediate or constant register) */
static bool ref_const(pco_ref ref, uint32_t *val)
{
   if (ref_has_mods(ref))
      return false;
   if (pco_ref_is_imm(ref)) {
      *val = pco_ref_get_imm(ref);
      return true;
   }
   return pco_ref_is_reg(ref) && pco_ref_get_reg_class(ref) == PCO_REG_CLASS_CONST &&
          pco_const_reg_value(pco_ref_get_reg_index(ref), val);
}

/* a constant source, or a register holding a known constant (kval) */
static bool ref_known(struct apple_enc *e, pco_ref ref, uint32_t *val)
{
   const unsigned r = hw_reg(e, ref);

   if (ref_const(ref, val))
      return true;
   if (r < 64 && !ref_has_mods(ref) && (e->kmask >> r) & 1) {
      *val = e->kval[r];
      return true;
   }
   return false;
}

static unsigned reload_scratch(struct apple_enc *e);

/* a group whose compute store / atomic uses r0..r2 itself (no borrowing there) */
static bool cs_group_owns_low(const pco_igrp *g)
{
   for (unsigned p = 0; p < ARRAY_SIZE(g->instrs); p++)
      if (g->instrs[p] && (g->instrs[p]->op == PCO_OP_ST || g->instrs[p]->op == PCO_OP_ATOMIC))
         return true;
   return false;
}

static unsigned new_scratch(struct apple_enc *e)
{
   unsigned r = e->nscratch++;

   /*
    * 2026-12-02: not a register this group borrowed (scratch_pair borrows without moving nscratch: a 16-word load's
    * address pair borrowed r30..r31, then its step constant got r31: "ld scratch: base r30 four r31").
    * G4P_GRPLOOLD=1: as before.
    */
   for (unsigned b = 0; b < e->borrow_n && !getenv("G4P_GRPLOOLD"); b++) {
      if (e->borrow_reg[b] == r) {
         r = e->nscratch++;
         b = ~0U; /* rescan */
      }
   }

   /* 9.69: compute, past r31: r0..r4 (reload_scratch) in a group that does not store (GLES3.1 builtin precision) */
   if (r > APPLE_MAX_REG && e->cs && e->cur_igrp && !cs_group_owns_low(e->cur_igrp) && !getenv("G4P_NOCSLOWSC")) {
      const unsigned b = reload_scratch(e);
      if (b <= APPLE_MAX_REG)
         return b;
   }
   /* 2026-11-28: vertex / fragment (compute after the low reload scratch), past r31: a borrowed register (saved and
    * restored around the group) */
   if (r > APPLE_MAX_REG && e->cur_igrp) {
      const unsigned b = borrow_scratch(e);
      if (b <= APPLE_MAX_REG) {
         e->nscratch--;
         return b;
      }
   }
   if (r > APPLE_MAX_REG && getenv("G4P_WSIDBG") && cur_igrp) {
      char ops[160] = "";
      for (unsigned p = 0; p < ARRAY_SIZE(cur_igrp->instrs); p++)
         if (cur_igrp->instrs[p] && strlen(ops) + 24 < sizeof(ops))
            snprintf(ops + strlen(ops), sizeof(ops) - strlen(ops), " %s", pco_op_info[cur_igrp->instrs[p]->op].str);
      mesa_loge("pco/apple: scratch r%u in group:%s (group scratch from r%u)", r, ops, e->grp_scratch);
   }
   if (r > APPLE_MAX_REG)
      unsupported(e, "scratch registers", r);
   e->max_temp = MAX2(e->max_temp, r + 1);
   return r;
}

/* a source in a register (a fresh scratch one for constants / shared registers), ~0 when not encodable */
static unsigned int_src(struct apple_enc *e, pco_ref ref)
{
   /*
    * 9.69: an integer source's negate is two's complement, (x ^ ~0) + 1 (src_to_reg's modifiers are the float ones:
    * the f32 move flipped bit 31, so a - b gave a | 0x80000000); an integer abs is not supported
    */
   /*
    * 9.69: an integer abs: max(x, -x) with the signed max (`x199 d a|b 21bb 0008`, enc_minmax_group's form); pco
    * writes iabs as imadd32 |x| * 1 + 0 (GLES3 builtin_functions.common.abs.int*: the shaders were refused)
    */
   if (pco_ref_is_reg(ref) && ref.abs && !ref.oneminus && !ref.clamp && !ref.flr && !getenv("G4P_NOIABS")) {
      pco_ref base = ref;
      base.abs = false;
      const bool neg = base.neg;
      base.neg = false;
      const unsigned r = int_src(e, base);
      if (r == ~0U)
         return ~0U;
      const unsigned n = new_scratch(e), one = new_scratch(e), t = new_scratch(e);
      enc_mov_imm(e, reg_word(e, n), 0xffffffffu);
      enc_alu2(e, reg_word(e, n), r, n, ALU_XOR);
      enc_mov_imm(e, reg_word(e, one), 1);
      enc_alu2(e, reg_word(e, n), n, one, ALU_IADD);
      EMIT(e, e->fs ? 0x0199 : 0x3199, reg_word(e, t), (uint16_t)(r << 2 | (0x01 | n << 2) << 8), 0x21bb, 0x0008);
      if (neg) { /* -|x| */
         enc_mov_imm(e, reg_word(e, n), 0xffffffffu);
         enc_alu2(e, reg_word(e, t), t, n, ALU_XOR);
         enc_alu2(e, reg_word(e, t), t, one, ALU_IADD);
      }
      return e->failed ? ~0U : t;
   }
   if (pco_ref_is_reg(ref) && (ref.neg || ref.abs)) {
      if (ref.abs || ref.oneminus || ref.clamp || ref.flr)
         return ~0U;
      pco_ref base = ref;
      base.neg = false;
      const unsigned r = int_src(e, base);
      if (r == ~0U)
         return ~0U;
      const unsigned t = new_scratch(e), one = new_scratch(e);
      enc_mov_imm(e, reg_word(e, t), 0xffffffffu);
      enc_alu2(e, reg_word(e, t), r, t, ALU_XOR);
      enc_mov_imm(e, reg_word(e, one), 1);
      enc_alu2(e, reg_word(e, t), t, one, ALU_IADD);
      return e->failed ? ~0U : t;
   }
   const unsigned sc = e->nscratch;
   const unsigned r = src_to_reg(e, ref, sc);

   if (r == sc)
      e->nscratch++;
   return r;
}

/* a register in the program's bank (fragment programs: bank 1, 9.27); REG3: compute's bank 3 */
#define REG(r)  reg_word(e, r)
#define REG3(r) (uint16_t)(0x0300 | 2 * (r))

/* d = s << k, as k doublings (no shift encoding known yet) */
static void enc_shl(struct apple_enc *e, unsigned d, unsigned s, unsigned k)
{
   if (!k) {
      enc_alu2(e, REG(d), s, s, ALU_OR);
      return;
   }
   enc_alu2(e, REG(d), s, s, ALU_IADD);
   for (unsigned i = 1; i < k; i++)
      enc_alu2(e, REG(d), d, d, ALU_IADD);
}

/*
 * Integer operations of compute shaders from the ALU forms known on the hardware (8.55: integer add; 8.52: the
 * store): shifts by a constant and multiplies by a constant as add chains, 64-bit address + 32-bit offset without a
 * carry into the high word (the user GPU range 0x3_2000_0000..0x3_3c00_0000 never carries for buffer-sized offsets).
 */
static bool enc_int(struct apple_enc *e, pco_igrp *igrp, pco_instr *instr)
{
   uint32_t k;

   switch (instr->op) {
   case PCO_OP_SHIFT: {
      /* shift group (pco_map.py): value in s1 through bbyp0bm, amount = SRC(1) in s4, result w0 */
      const uint16_t dst = dst_word(e, igrp->dests.w[0]);
      const unsigned sop = pco_instr_get_mod(instr, PCO_OP_MOD_SHIFTOP);
      if (dst && (sop == PCO_SHIFTOP_SHR || (sop >= PCO_SHIFTOP_ASR_TWB && sop <= PCO_SHIFTOP_ASR_FTB))) {
         /* right shifts by a register (iOS uint.shr / int.shr): logical `199a d (0x01 | (0x01 | v << 2) << 8) 0120
          * (0x0100 | n << 2) 04f4`, arithmetic `3199 d [v n] 00fc` */
         const unsigned v = int_src(e, igrp->srcs.s[1]);
         const unsigned n = int_src(e, group_src(igrp, instr->src[1]));
         if (v > APPLE_MAX_REG || n > APPLE_MAX_REG)
            return false;
         if (sop == PCO_SHIFTOP_SHR)
            EMIT(e, e->cs ? 0x199a : e->fs ? 0x019a : 0x199a, dst, (uint16_t)(0x01 | (0x01 | v << 2) << 8), 0x0120,
                 (uint16_t)(0x0100 | n << 2), 0x04f4); /* fragment: the bank bits cleared (9.59) [M: 9.67] */
         else
            enc_alu2(e, dst, v, n, 0x00fc);
         return true;
      }
      if (sop != PCO_SHIFTOP_LSL || !dst ||
          !ref_const(group_src(igrp, instr->src[1]), &k) || k > 31)
         return false;
      const unsigned s = int_src(e, igrp->srcs.s[1]);
      if (s == ~0U)
         return false;
      enc_shl(e, (dst & 0xff) / 2, s, k);
      return true;
   }
   case PCO_OP_IADD32: {
      const uint16_t dst = dst_word(e, igrp->dests.w[0]);
      const unsigned a = int_src(e, group_src(igrp, instr->src[0]));
      const unsigned b = int_src(e, group_src(igrp, instr->src[1]));
      if (!dst || a == ~0U || b == ~0U)
         return false;
      enc_alu2(e, dst, a, b, ALU_IADD);
      return true;
   }
   case PCO_OP_IMADD32: {
      /* d = a * b + c, one of a / b constant */
      const uint16_t dst = dst_word(e, igrp->dests.w[0]);
      pco_ref a = group_src(igrp, instr->src[0]), b = group_src(igrp, instr->src[1]);
      uint32_t m;
      if (!dst)
         return false;
      if (!ref_known(e, b, &m)) {
         if (!ref_known(e, a, &m)) {
            /* two variables: the integer multiply, then the add (9.69; G4P_NOIMUL=1: refuse as before) */
            if (getenv("G4P_NOIMUL"))
               return false;
            const unsigned ra = int_src(e, a), rb = int_src(e, b);
            const unsigned c = int_src(e, group_src(igrp, instr->src[2]));
            if (ra == ~0U || rb == ~0U || c == ~0U)
               return false;
            const unsigned t = new_scratch(e);
            enc_alu2(e, REG(t), ra, rb, ALU_IMUL);
            enc_alu2(e, dst, t, c, ALU_IADD);
            return !e->failed;
         }
         a = b;
      }
      const unsigned c = int_src(e, group_src(igrp, instr->src[2]));
      if (c == ~0U)
         return false;
      if (!m) {
         enc_alu2(e, dst, c, c, ALU_OR);
         return true;
      }
      const unsigned ra = int_src(e, a);
      if (ra == ~0U)
         return false;
      /* 2026-11-28: a * 1 + c is an add, no scratch (pco's tile-buffer component offsets) */
      if (m == 1) {
         enc_alu2(e, dst, ra, c, ALU_IADD);
         return !e->failed;
      }
      const unsigned rd = hw_reg(e, group_src(igrp, igrp->dests.w[0]));
      if (!getenv("G4P_IMADDCHAIN") && rd <= APPLE_MAX_REG && rd != ra && rd != c) {
         /* no scratch: the constant into the destination (a different register from both sources) */
         enc_mov_imm(e, REG(rd), m);
         enc_alu2(e, REG(rd), rd, ra, ALU_IMUL);
         enc_alu2(e, REG(rd), rd, c, ALU_IADD);
         return !e->failed;
      }
      if (!getenv("G4P_IMADDCHAIN")) {
         /*
          * the constant into one scratch register and the full 32 x 32 multiply (00a2, A8-GPU-MODEL 11: the low 32
          * bits), then the add: one scratch register instead of the shift / add chain's two (fragment programs with
          * few registers left: GLES3.1 separate_shader.random refused for scratch past r31 in imadd32)
          */
         const unsigned t = new_scratch(e);
         enc_mov_imm(e, REG(t), m);
         enc_alu2(e, REG(t), t, ra, ALU_IMUL);
         enc_alu2(e, dst, t, c, ALU_IADD);
         return !e->failed;
      }
      const unsigned pw = new_scratch(e), acc = new_scratch(e);
      bool have = false;
      enc_alu2(e, REG(pw), ra, ra, ALU_OR);
      for (unsigned bit = 0; bit < 32 && (m >> bit); bit++) {
         if ((m >> bit) & 1) {
            enc_alu2(e, REG(acc), have ? acc : pw, pw, have ? ALU_IADD : ALU_OR);
            have = true;
         }
         if (m >> (bit + 1))
            enc_alu2(e, REG(pw), pw, pw, ALU_IADD);
      }
      enc_alu2(e, dst, acc, c, ALU_IADD);
      return !e->failed;
   }
   case PCO_OP_ADD64_32: {
      /* (w0, w1) = (s0, s1) + s2 (srcs lo, hi, offset, carry-in) */
      const uint16_t d0 = dst_word(e, igrp->dests.w[0]), d1 = dst_word(e, igrp->dests.w[1]);
      const unsigned lo = int_src(e, group_src(igrp, instr->src[0]));
      const unsigned hi = int_src(e, group_src(igrp, instr->src[1]));
      const unsigned x = int_src(e, group_src(igrp, instr->src[2]));
      /* 2026-11-28: the high word unused (no destination: robustness2 address arithmetic): the low word only */
      if (d0 && !d1 && pco_ref_is_null(igrp->dests.w[1]) && lo != ~0U && x != ~0U && pco_ref_is_null(instr->src[3]) &&
          !getenv("G4P_NOADD64LO")) {
         enc_alu2(e, d0, lo, x, ALU_IADD);
         return !e->failed;
      }
      if (!d0 || !d1 || lo == ~0U || hi == ~0U || x == ~0U || !pco_ref_is_null(instr->src[3])) {
         if (getenv("G4P_WSIDBG"))
            mesa_loge("pco/apple: add64_32 refused: d %x %x lo %x hi %x x %x carry %d (x class %d index %u)", d0, d1, lo, hi,
                      x, !pco_ref_is_null(instr->src[3]),
                      pco_ref_is_reg(group_src(igrp, instr->src[2])) ? (int)pco_ref_get_reg_class(group_src(igrp, instr->src[2])) : -1,
                      pco_ref_is_reg(group_src(igrp, instr->src[2])) ? pco_ref_get_reg_index(group_src(igrp, instr->src[2])) : 0);
         return false;
      }
      /*
       * 2026-11-28: no scratch needed when the low destination is not the high source: the low word first (the high
       * destination may then overwrite lo / x, both consumed)
       */
      const unsigned d0r = hw_reg(e, igrp->dests.w[0]);
      if (d0r != hi && d0r <= APPLE_MAX_REG && !getenv("G4P_ADD64SC")) {
         enc_alu2(e, d0, lo, x, ALU_IADD);
         enc_alu2(e, d1, hi, hi, ALU_OR);
         return !e->failed;
      }
      const unsigned t = new_scratch(e);
      enc_alu2(e, REG(t), lo, x, ALU_IADD);
      enc_alu2(e, d1, hi, hi, ALU_OR);
      enc_alu2(e, d0, t, t, ALU_OR);
      return !e->failed;
   }
   case PCO_OP_IMADD64: {
      /*
       * (w0, w1) = s0 * s1 + (s2, s3) (umad64_32: buffer addresses, 9.69): the low word as an integer multiply and an
       * add, the high word copied (no carry, as add64_32: the user GPU range never carries for buffer offsets)
       */
      if (getenv("G4P_NOIMUL") || pco_instr_get_mod(instr, PCO_OP_MOD_S) || !pco_ref_is_null(instr->src[4]) ||
          pco_ref_is_null(igrp->dests.w[0]) || pco_ref_is_null(igrp->dests.w[1])) {
         if (getenv("G4P_WSIDBG"))
            mesa_loge("pco/apple: imadd64 refused: s %u src4 %d d0 %d d1 %d", pco_instr_get_mod(instr, PCO_OP_MOD_S),
                      !pco_ref_is_null(instr->src[4]), pco_ref_is_null(igrp->dests.w[0]),
                      pco_ref_is_null(igrp->dests.w[1]));
         return false;
      }
      const uint16_t d0 = dst_word(e, igrp->dests.w[0]), d1 = dst_word(e, igrp->dests.w[1]);
      const unsigned ra = int_src(e, group_src(igrp, instr->src[0])), rb = int_src(e, group_src(igrp, instr->src[1]));
      const unsigned lo = int_src(e, group_src(igrp, instr->src[2])), hi = int_src(e, group_src(igrp, instr->src[3]));
      if (!d0 || !d1 || ra == ~0U || rb == ~0U || lo == ~0U || hi == ~0U) {
         if (getenv("G4P_WSIDBG"))
            mesa_loge("pco/apple: imadd64 refused: d %x %x a %x b %x c %x %x (classes %d %d %d %d)", d0, d1, ra, rb, lo, hi,
                      pco_ref_is_reg(instr->src[0]) ? (int)pco_ref_get_reg_class(group_src(igrp, instr->src[0])) : -1,
                      pco_ref_is_reg(instr->src[1]) ? (int)pco_ref_get_reg_class(group_src(igrp, instr->src[1])) : -1,
                      pco_ref_is_reg(instr->src[2]) ? (int)pco_ref_get_reg_class(group_src(igrp, instr->src[2])) : -1,
                      pco_ref_is_reg(instr->src[3]) ? (int)pco_ref_get_reg_class(group_src(igrp, instr->src[3])) : -1);
         return false;
      }
      const unsigned t = new_scratch(e);
      enc_alu2(e, REG(t), ra, rb, ALU_IMUL);
      enc_alu2(e, REG(t), t, lo, ALU_IADD);
      enc_alu2(e, d1, hi, hi, ALU_OR);
      enc_alu2(e, d0, t, t, ALU_OR);
      return !e->failed;
   }
   case PCO_OP_BBYP0BM_IMM32: {
      /* w0 = immediate (src 1) */
      const uint16_t dst = dst_word(e, igrp->dests.w[0]);
      if (!dst || igrp->instrs[PCO_OP_PHASE_2] || !ref_const(instr->src[1], &k))
         return false;
      enc_mov_imm(e, dst, k);
      return true;
   }
   case PCO_OP_LOGICAL: {
      /* logical group (pco_map.py): w0 = s2 (through bbyp0s1 -> ft2) op s3 */
      const uint16_t dst = dst_word(e, igrp->dests.w[0]);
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
      if (!dst || !igrp->instrs[PCO_OP_PHASE_0] || igrp->instrs[PCO_OP_PHASE_0]->op != PCO_OP_BBYP0S1 ||
          !pco_ref_is_null(instr->src[0]) || !pco_ref_is_null(instr->src[2]) || !pco_ref_is_io(instr->src[1]) ||
          pco_ref_get_io(instr->src[1]) != PCO_IO_FT2)
         return false;
      const unsigned a = int_src(e, igrp->srcs.s[2]);
      const unsigned b = int_src(e, group_src(igrp, instr->src[3]));
      if (a == ~0U || b == ~0U)
         return false;
      if (pco_instr_get_mod(instr, PCO_OP_MOD_LOGIOP) == PCO_LOGIOP_XNOR) {
         /* ~(a ^ b): xor into a scratch register, then xor with ~0 */
         const unsigned t = new_scratch(e), ones = new_scratch(e);
         if (e->failed)
            return false;
         enc_alu2(e, REG(t), a, b, ALU_XOR);
         enc_mov_imm(e, REG(ones), 0xffffffff);
         enc_alu2(e, dst, t, ones, ALU_XOR);
         return true;
      }
      enc_alu2(e, dst, a, b, op);
      return true;
   }
   case PCO_OP_LD: {
      /*
       * ld dest, drc, count, address vector (9.53): per word `2510 (0x0500 | 2d) (0x0100 | 2a) 0020` (iOS corpus:
       * any destination / address pair), address + 4i for word i (no carry), one wait for all of them at the end
       * (the wdf after is dropped). Not through r0..r2 any more: vertex programs keep values there.
       */
      const pco_ref addr = group_src(igrp, instr->src[2]);
      const pco_ref dref = group_src(igrp, instr->dest[0]);
      const unsigned d = hw_reg(e, dref);
      const unsigned lo = hw_reg(e, addr);
      /* 9.69: up to 16 words (UBO matrix arrays load 8; each word is its own load, so no hardware limit at 4) */
      if (!ref_const(instr->src[1], &k) || !k || k > 16 || d == ~0U || d + k > APPLE_MAX_REG + 1 ||
          ref_has_mods(addr) || lo == ~0U || lo + 1 > APPLE_MAX_REG) {
         if (getenv("G4P_WSIDBG"))
            mesa_loge("pco/apple: ld refused: count %u dest r%d (class %d) addr r%d (class %d)", k, (int)d,
                      pco_ref_is_reg(dref) ? (int)pco_ref_get_reg_class(dref) : -1, (int)lo,
                      pco_ref_is_reg(addr) ? (int)pco_ref_get_reg_class(addr) : -1);
         return false;
      }
      e->max_temp = MAX2(e->max_temp, MAX2(lo + 2, d + k));
      /* the address may be among the destinations (ld r0..3 <- [r1:r2]): word i's address comes from a copy */
      unsigned base = lo, t = ~0U, four = ~0U;
      if (k > 1) {
         /*
          * 2026-11-28: two register pairs and one more, borrowed (saved and restored around the group) when the
          * scratch runs short (GLES3.1 ubo 3_level_array row_major_mat4 fragment: three scratch left, the pairs
          * overlapped: refused). G4P_NOLDPAIR=1: separate scratch registers as before.
          */
         if (getenv("G4P_NOLDPAIR")) {
            base = new_scratch(e);
            const unsigned b1 = new_scratch(e);
            t = new_scratch(e);
            const unsigned t1 = new_scratch(e);
            four = new_scratch(e);
            if (e->failed || b1 != base + 1 || t1 != t + 1)
               return false;
         } else {
            base = scratch_pair(e);
            t = scratch_pair(e);
            four = new_scratch(e);
            if (e->failed || base == ~0U || t == ~0U || four == ~0U || four == base || four == base + 1 ||
                four == t || four == t + 1) {
               if (getenv("G4P_WSIDBG"))
                  mesa_loge("pco/apple: ld scratch: failed %d base r%u t r%u four r%u", e->failed, base, t, four);
               return false;
            }
         }
         enc_alu2(e, REG(base), lo, lo, ALU_OR);
         enc_alu2(e, REG(base + 1), lo + 1, lo + 1, ALU_OR);
         enc_alu2(e, REG(t + 1), lo + 1, lo + 1, ALU_OR);
      }
      for (unsigned i = 0; i < k; i++) {
         unsigned a = base;
         if (i) {
            enc_mov_imm(e, REG(four), 4 * i);
            enc_alu2(e, REG(t), base, four, ALU_IADD);
            a = t;
         }
         /*
          * 9.69 (iOS capture 2026-11-27, xtra-fs-cbuf-dyn: `8110 0100 0100 0020`, a 16-byte fragment load): fragment
          * programs take the bank-1 form, bit 10 clear in W0 and in the destination word (`2110 (0100 | 2 d) ...`);
          * with the vertex / compute bank-3 bits the fragment load returned nothing (BRINGUP 9.60). G4P_NOFSLD=1: the old form.
          */
         const bool fsld = e->fs && !getenv("G4P_NOFSLD");
         EMIT(e, fsld ? 0x2110 : 0x2510, (uint16_t)((fsld ? 0x0100 : 0x0500) | 2 * (d + i)), (uint16_t)(0x0100 | 2 * a),
              0x0020);
         if (d + i < 64)
            e->kmask &= ~(1ull << (d + i));
      }
      EMIT(e, 0x004d);
      return true;
   }
   case PCO_OP_ATOMIC: {
      /*
       * 9.69: a 32-bit device atomic (compute), from the iOS A8 corpus (mem.atomic_add / max / and / xchg):
       * `W0 (0x0500 | 2 d) (0x6000 | ext << 8 | 2 a) [op << 9]` + wait: a..a+2 = address lo, hi, value (pco's
       * address/data vector), d = the old value, the extension word = pco's atom_op (add needs none: `2510 0500
       * 6000`; xchg `4510 0504 6104 0400`, imax `0e00`, and `1000`). Not cmpxchg (two values).
       */
      const unsigned aop = pco_instr_get_mod(instr, PCO_OP_MOD_ATOM_OP);
      const pco_ref ad = group_src(igrp, instr->src[1]);
      const unsigned d = hw_reg(e, group_src(igrp, instr->dest[0])), lo = hw_reg(e, ad);
      /*
       * 2026-11-28 (G4P_FSATOM=1, probe): fragment programs, whose r0..r2 are live: the address / value in three
       * scratch registers named by the address field (0x6000 | 2 a), the fragment bank-1 words (W0 bit 10 and the
       * destination's bit 10 clear: as the fragment load, iOS 8110)
       */
      if (e->fs && getenv("G4P_FSATOM") && aop != PCO_ATOM_OP_CMPXCHG && aop <= PCO_ATOM_OP_XOR && d <= APPLE_MAX_REG &&
          lo + 2 <= APPLE_MAX_REG && !ref_has_mods(ad)) {
         const unsigned a3 = e->nscratch;
         if (a3 + 3 > APPLE_MAX_REG + 1)
            return false;
         e->max_temp = MAX2(e->max_temp, MAX2(a3 + 3, d + 1));
         for (unsigned c = 0; c < 3; c++)
            enc_alu2(e, reg_word(e, a3 + c), lo + c, lo + c, ALU_OR);
         if (aop)
            EMIT(e, 0x2110, (uint16_t)(0x0100 | 2 * d), (uint16_t)(0x6100 | 2 * a3), (uint16_t)(aop << 9));
         else
            EMIT(e, 0x2110, (uint16_t)(0x0100 | 2 * d), (uint16_t)(0x6000 | 2 * a3));
         EMIT(e, 0x004d);
         return true;
      }
      /*
       * 2026-12-02 (G4P_VSATOM=1, untested on the device): vertex programs (the TES as VS / GS rast VS of the
       * geometry / tessellation emulation, application SSBO atomics). Vertex loads and stores take the compute words
       * (W0 2510, destination 0x0500 | 2 d, bank 3), so the compute atomic as is, the address / value copied to three
       * scratch registers named by the address field (0x6000 | 2 a, as the fragment probe above): r0..r2 are not the
       * encoder's in vertex programs.
       */
      if (e->shader->stage == MESA_SHADER_VERTEX && getenv("G4P_VSATOM") && aop != PCO_ATOM_OP_CMPXCHG &&
          aop <= PCO_ATOM_OP_XOR && d <= APPLE_MAX_REG && lo + 2 <= APPLE_MAX_REG && !ref_has_mods(ad)) {
         const unsigned a3 = e->nscratch;
         if (a3 + 3 > APPLE_MAX_REG + 1)
            return false;
         e->max_temp = MAX2(e->max_temp, MAX2(a3 + 3, d + 1));
         for (unsigned c = 0; c < 3; c++)
            enc_alu2(e, reg_word(e, a3 + c), lo + c, lo + c, ALU_OR);
         if (aop)
            EMIT(e, 0x2510, (uint16_t)(0x0500 | 2 * d), (uint16_t)(0x6100 | 2 * a3), (uint16_t)(aop << 9));
         else
            EMIT(e, 0x2510, (uint16_t)(0x0500 | 2 * d), (uint16_t)(0x6000 | 2 * a3));
         EMIT(e, 0x004d);
         if (d < 64)
            e->kmask &= ~(1ull << d);
         return true;
      }
      if (!e->cs || getenv("G4P_NOATOMIC") || aop == PCO_ATOM_OP_CMPXCHG || aop > PCO_ATOM_OP_XOR || d == ~0U ||
          d > APPLE_MAX_REG || lo == ~0U || lo + 2 > APPLE_MAX_REG || ref_has_mods(ad))
         return false;
      enc_alu2(e, REG(0), lo, lo, ALU_OR);
      enc_alu2(e, REG(1), lo + 1, lo + 1, ALU_OR);
      enc_alu2(e, REG(2), lo + 2, lo + 2, ALU_OR);
      e->max_temp = MAX2(e->max_temp, d + 1);
      /*
       * W0 2510 for every op (9.69: GLES3.1 ssbo.atomic add / min / max / and / or / xor / exchange and the atomic
       * counters pass with it, all failed with 4510, the old value included). G4P_ATOM4510=1: the 4510 form.
       */
      const uint16_t w0 = getenv("G4P_ATOM4510") ? 0x4510 : 0x2510;
      if (aop)
         EMIT(e, w0, (uint16_t)(0x0500 | 2 * d), 0x6100, (uint16_t)(aop << 9));
      else
         EMIT(e, w0, (uint16_t)(0x0500 | 2 * d), 0x6000);
      EMIT(e, 0x004d);
      return true;
   }
   case PCO_OP_ST: {
      /* st data (s0), size, drc, count 1, address vector (lo, hi, ...): r2 -> [r0:r1] (8.52) */
      const pco_ref addr = group_src(igrp, instr->src[4]);
      uint32_t count = 0, size = 0;
      /*
       * 9.69: up to 16 words (vector stores, unrolled loops: an 8-word vertex store was refused, g4pvk VL=1), one store
       * per word at address + 4 c (no carry, as add64_32)
       */
      if (!ref_const(instr->src[3], &count) || !count || count > 16 || !ref_const(instr->src[1], &size) || size != 2) {
         if (getenv("G4P_WSIDBG"))
            mesa_loge("pco/apple: st refused: count %u size %u", count, size);
         return false;
      }
      const unsigned lo = hw_reg(e, addr);
      pco_ref dref = group_src(igrp, instr->src[0]);
      /*
       * 2026-12-05: the data from the address vector's tail when it carries it (Rogue's st form: address, then
       * data): pco_ra's vector spilling rebuilds each reader of a spilled vector separately, and the rebuild of src[0]
       * was dead to Rogue's encoding (it reads the address vector), so src[0] named registers nothing wrote (a
       * TES-as-compute's gl_Position: x right, y / z / w stale; tessellation.user_defined_io black).
       * G4P_STDATAS0=1: src[0] as before.
       */
      if (pco_ref_is_reg(addr) && pco_ref_get_chans(addr) >= 2 + count && !ref_has_mods(addr) && !getenv("G4P_STDATAS0"))
         dref = pco_ref_chans(pco_ref_offset(addr, 2), count);
      /*
       * 2026-11-28: vertex / fragment, the address pair at or past r31 (fragment tile-buffer stores in large
       * programs): copied into a pair below r32 (scratch or borrowed), stepped by 4 a word
       */
      /* 2026-11-28: compute too, from free scratch (no borrowing there): GLES3.1 modf vec4 compute. G4P_NOCSSTPAIR=1: not */
      if ((!e->cs || !getenv("G4P_NOCSSTPAIR")) && lo != ~0U && lo + 1 > APPLE_MAX_REG && lo + 1 < 128 &&
          !ref_has_mods(addr) && !getenv("G4P_NOSTPAIR")) {
         const unsigned p = scratch_pair(e);
         if (p == ~0U) {
            if (getenv("G4P_WSIDBG"))
               mesa_loge("pco/apple: st pair: no scratch pair (address r%u, nscratch %u)", lo, e->nscratch);
            return false;
         }
         for (unsigned h = 0; h < 2; h++) {
            if (lo + h <= APPLE_MAX_REG)
               enc_alu2(e, REG(p + h), lo + h, lo + h, ALU_OR);
            else
               enc_home_read(e, REG(p + h), lo + h);
         }
         unsigned four = ~0U;
         if (count > 1) {
            four = new_scratch(e);
            if (four > APPLE_MAX_REG)
               return false;
            enc_mov_imm(e, REG(four), 4);
         }
         for (unsigned c = 0; c < count; c++) {
            const unsigned data =
               int_src(e, count > 1 && pco_ref_is_reg(dref) ? pco_ref_offset(pco_ref_chans(dref, 1), c) : dref);
            if (data == ~0U || data == p || data == p + 1) {
               if (getenv("G4P_WSIDBG"))
                  mesa_loge("pco/apple: st pair: data word %u r%d (pair r%u)", c, (int)data, p);
               return false;
            }
            if (c)
               enc_alu2(e, REG(p), p, four, ALU_IADD);
            const bool guard = fsst_guard_begin(e);
            if (!fsst_apple_form(e, data, p))
               EMIT(e, e->fs && apple_fsst1() ? 0x2110 : 0x2510, (uint16_t)((e->fs && apple_fsst1() ? 0x0100 : 0x0500) | 2 * data), (uint16_t)(0x8100 | 2 * p), 0x4020);
            if (e->fs && apple_fsst1() && !getenv("G4P_FSSTNOWAIT"))
               EMIT(e, 0x004d); /* the store done before anything else (a 3D job hung without, 2026-11-28) */
            fsst_guard_end(e, guard);
         }
         return !e->failed;
      }
      if (lo == ~0U || lo + 1 > APPLE_MAX_REG || ref_has_mods(addr)) {
         if (getenv("G4P_WSIDBG"))
            mesa_loge("pco/apple: st refused: address class %d index %u",
                      pco_ref_is_reg(addr) ? (int)pco_ref_get_reg_class(addr) : -1,
                      pco_ref_is_reg(addr) ? pco_ref_get_reg_index(addr) : 0);
         return false;
      }
      e->max_temp = MAX2(e->max_temp, lo + 2);
      /*
       * 9.69: vertex / fragment programs (transform feedback, image stores) keep live values in r0..r2, so not the
       * compute form below: Apple's general store, `2510 (0x0500 | 2 data) (0x8100 | 2 pair) 4020` (iOS corpus: in
       * all ~460 stores address-word bit 15 and the last word 4020 come together, loads have neither; data and pair
       * registers vary), per word at address + 4c from a copied pair. G4P_NOGFXST=1: stores refused outside compute.
       */
      if (!e->cs) {
         /* word c at the pair (t, hi) = (lo + 4c, lo + 1); a store writes no register, so lo:lo+1 stays valid */
         const unsigned base = lo;
         unsigned t = ~0U, four = ~0U;
         if (count > 1) {
            /*
             * 2026-12-07: an ascending pair (scratch_pair: free scratch, else two borrowed); two new_scratch() calls
             * borrowed downwards (r31, r30) once the scratch ran out and the store was refused (spirv_assembly
             * type.vec4.*.frag 16-word stores). G4P_STPAIROLD=1: the two calls as before.
             */
            if (getenv("G4P_STPAIROLD")) {
               t = new_scratch(e);
               const unsigned t1 = new_scratch(e);
               if (t1 != t + 1)
                  t = ~0U;
            } else {
               t = scratch_pair(e);
            }
            four = t == ~0U ? ~0U : new_scratch(e);
            if (e->failed || t == ~0U || t + 1 > APPLE_MAX_REG || four > APPLE_MAX_REG) {
               if (getenv("G4P_WSIDBG"))
                  mesa_loge("pco/apple: st refused: scratch pair r%d, four r%d (failed %d)", (int)t, (int)four,
                            e->failed);
               return false;
            }
            enc_alu2(e, REG(t + 1), lo + 1, lo + 1, ALU_OR);
         }
         for (unsigned c = 0; c < count; c++) {
            const unsigned data =
               int_src(e, count > 1 && pco_ref_is_reg(dref) ? pco_ref_offset(pco_ref_chans(dref, 1), c) : dref);
            if (data == ~0U) {
               if (getenv("G4P_WSIDBG"))
                  mesa_loge("pco/apple: st refused: data word %u", c);
               return false;
            }
            unsigned a = base;
            if (c) {
               enc_mov_imm(e, REG(four), 4 * c);
               enc_alu2(e, REG(t), base, four, ALU_IADD);
               a = t;
            }
            const bool guard = fsst_guard_begin(e);
            if (!fsst_apple_form(e, data, a))
               EMIT(e, e->fs && apple_fsst1() ? 0x2110 : 0x2510, (uint16_t)((e->fs && apple_fsst1() ? 0x0100 : 0x0500) | 2 * data), (uint16_t)(0x8100 | 2 * a), 0x4020);
            if (e->fs && apple_fsst1() && !getenv("G4P_FSSTNOWAIT"))
               EMIT(e, 0x004d);
            fsst_guard_end(e, guard);
         }
         return !e->failed;
      }
      /* compute: the one store form verified first, r2 -> [r0:r1] (8.52); the encoder owns r0..r2 there */
      const unsigned four = count > 1 ? new_scratch(e) : ~0U;
      if (e->failed)
         return false;
      for (unsigned c = 0; c < count; c++) {
         const unsigned data =
            int_src(e, count > 1 && pco_ref_is_reg(dref) ? pco_ref_offset(pco_ref_chans(dref, 1), c) : dref);
         if (data == ~0U) {
            if (getenv("G4P_WSIDBG"))
               mesa_loge("pco/apple: st refused: data class %d", pco_ref_is_reg(dref) ? (int)pco_ref_get_reg_class(dref) : -1);
            return false;
         }
         if (c) {
            enc_mov_imm(e, REG(four), 4 * c);
            enc_alu2(e, REG(0), lo, four, ALU_IADD);
         } else {
            enc_alu2(e, REG(0), lo, lo, ALU_OR);
         }
         enc_alu2(e, REG(1), lo + 1, lo + 1, ALU_OR);
         enc_alu2(e, REG(2), data, data, ALU_OR);
         EMIT(e, 0x2510, 0x0504, 0x8100, 0x4020);
      }
      return !e->failed;
   }
   default:
      return false;
   }
}

/* a shared-register vector's first register, ~0 if @ref is not one */
static unsigned shared_base(pco_ref ref)
{
   if (!pco_ref_is_reg(ref) || pco_ref_get_reg_class(ref) != PCO_REG_CLASS_SHARED || ref_has_mods(ref))
      return ~0U;
   return pco_ref_get_reg_index(ref);
}

/*
 * Fragment varyings and textures (re/GPU-BRINGUP.md 9.13, 9.33):
 * - iterate components into registers d..: `1118 (0x8100 | 2d) <coefficient index>` per pair of components (each
 *   component has 4 coefficients), then a wait;
 * - sample: `W0 W1 W2 W3 W4 W5` + wait. W0 = 0x191a | sampler shared offset / 4 << 14 | f32 result (4 registers)
 *   << 13; W1 = 0x4100 | 2 x destination; W2 = 0x0100 | 2 x image state shared offset; W3 = 0x0188 (2D, normalised);
 *   W4 = 0x0100 | 2 x coordinate register; W5 = 0x8000;
 * - pack two f32 into an f16 pair: per half `1189 (0x0300 | 2d + half) (0x01 | (0x01 | rs << 2) << 8) 01a0 0b44 0070` (f32 -> f16
 *   add of 0, the iOS pack_half2 kernel; source byte 0x01 | r << 2).
 */
static bool enc_tex(struct apple_enc *e, pco_igrp *igrp, pco_instr *instr)
{
   uint32_t k;

   switch (instr->op) {
   case PCO_OP_FITR:
   case PCO_OP_FITRP: {
      /*
       * fitr (no perspective: Zink's blit / clear shaders) iterated as fitrp: the same for w = 1 (the blitter's
       * quads) [M: noperspective varyings of 3D geometry]
       */
      const bool persp = instr->op == PCO_OP_FITRP;
      const pco_ref d = group_src(igrp, instr->dest[0]), cf = group_src(igrp, instr->src[1]);
      const pco_ref w = persp ? group_src(igrp, instr->src[2]) : pco_ref_hwreg(0, PCO_REG_CLASS_COEFF);
      const unsigned r = hw_reg(e, d);
      if (e->shader->stage != MESA_SHADER_FRAGMENT || !ref_const(instr->src[persp ? 3 : 2], &k) || !k || k > 4 ||
          r + k > 128 ||
          /* centroid / sample: the pixel centre, as the A8 renders single-sampled only (9.69) */
          (pco_instr_get_mod(instr, PCO_OP_MOD_ITR_MODE) != PCO_ITR_MODE_PIXEL &&
           (getenv("G4P_NOCENTROID") || (pco_instr_get_mod(instr, PCO_OP_MOD_ITR_MODE) != PCO_ITR_MODE_CENTROID &&
                                         pco_instr_get_mod(instr, PCO_OP_MOD_ITR_MODE) != PCO_ITR_MODE_SAMPLE))) ||
          pco_instr_get_mod(instr, PCO_OP_MOD_SAT) || !pco_ref_is_reg(cf) ||
          pco_ref_get_reg_class(cf) != PCO_REG_CLASS_COEFF || !pco_ref_is_reg(w) ||
          pco_ref_get_reg_class(w) != PCO_REG_CLASS_COEFF || pco_ref_get_reg_index(w) != 0 ||
          pco_ref_get_reg_index(cf) > 0xff) {
         if (getenv("G4P_WSIDBG"))
            mesa_loge("pco/apple: fitr refused: stage %d k %u r %u mode %u sat %u cf %u", e->shader->stage, k, r,
                      pco_instr_get_mod(instr, PCO_OP_MOD_ITR_MODE), pco_instr_get_mod(instr, PCO_OP_MOD_SAT),
                      pco_ref_is_reg(cf) ? pco_ref_get_reg_index(cf) : ~0u);
         return false;
      }
      const unsigned c0 = pco_ref_get_reg_index(cf);
      /*
       * gl_FragCoord.z / .w (2026-11-29): the position sets (pco: Z at set 0, W after it) read screen-linear, one
       * component: `0918 2d` (Apple's A8 form, in OrchardLinux/mesa 80aea79a2, MIT), `0918 (0x0100 | 2d) cf` for a
       * later set (their inference). The perspective pair iterate divided Z by set 0, itself (z / z = 1).
       * G4P_NOPOSITR=1: off.
       */
      if (!persp && k == 1 && r <= APPLE_MAX_REG && !(c0 & 3) &&
          c0 < 4u * (e->shader->data.fs.uses.z + e->shader->data.fs.uses.w) && !getenv("G4P_NOPOSITR")) {
         e->max_temp = MAX2(e->max_temp, r + 1);
         if (c0)
            EMIT(e, 0x0918, (uint16_t)(0x0100 | 2 * r), (uint16_t)c0);
         else
            EMIT(e, 0x0918, (uint16_t)(2 * r));
         EMIT(e, 0x004d);
         return true;
      }
      /*
       * pairs of components (9.35: coefficients 4 apart per component, 2-component f32 iterates): an odd last
       * component goes through a scratch pair and a move
       */
      if (r + k > APPLE_MAX_REG + 1 && r < 128) {
         /* a destination past r31: iterate into scratch pairs, then move each component into place */
         unsigned base = e->nscratch;
         /*
          * no scratch pair below r32: with homes in use r0..r2 are the RA's reload registers (pco_ra.c), free at an
          * iterate (its sources are coefficients); a pair of components at a time
          */
         if (base + ((k + 1) & ~1u) > APPLE_MAX_REG + 1 && e->shader->data.common.spilled_temps && k <= 2)
            base = e->nvtx; /* temporaries 0, 1 (reload registers) */
         else if (base + ((k + 1) & ~1u) > APPLE_MAX_REG + 1 && e->shader->data.common.spilled_temps &&
                  !getenv("G4P_NOFITRCHUNK")) {
            /*
             * 9.69: three / four components through the two reload registers, a pair at a time (iterate, wait,
             * the moves into place): GLES3 transform_feedback.random* fragment shaders (r31..r33, scratch at r35)
             */
            const unsigned rb = e->nvtx;
            e->max_temp = MAX2(e->max_temp, rb + 2);
            for (unsigned c = 0; c < k; c += 2) {
               EMIT(e, 0x1118, (uint16_t)(0x8100 | 2 * rb), (uint16_t)(c0 + 4 * c));
               EMIT(e, 0x004d);
               for (unsigned u = c; u < MIN2(c + 2, k); u++) {
                  e->max_temp = MAX2(e->max_temp, r + u + 1);
                  enc_alu2(e, reg_word(e, r + u), rb + (u - c), rb + (u - c), ALU_OR);
               }
            }
            return !e->failed;
         }
         if (base + ((k + 1) & ~1u) > APPLE_MAX_REG + 1) {
            if (getenv("G4P_WSIDBG"))
               mesa_loge("pco/apple: fitr past r31: no scratch pair (r %u k %u scratch %u)", r, k, base);
            return false;
         }
         e->max_temp = MAX2(e->max_temp, base + ((k + 1) & ~1u));
         for (unsigned c = 0; c < k; c += 2)
            EMIT(e, 0x1118, (uint16_t)(0x8100 | 2 * (base + c)), (uint16_t)(c0 + 4 * c));
         EMIT(e, 0x004d);
         for (unsigned c = 0; c < k; c++) {
            e->max_temp = MAX2(e->max_temp, r + c + 1);
            enc_alu2(e, reg_word(e, r + c), base + c, base + c, ALU_OR);
         }
         return true;
      }
      for (unsigned c = 0; c < k; c += 2) {
         if (c + 1 < k) {
            e->max_temp = MAX2(e->max_temp, r + c + 2);
            EMIT(e, 0x1118, (uint16_t)(0x8100 | 2 * (r + c)), (uint16_t)(c0 + 4 * c));
         } else if (r + c + 1 <= APPLE_MAX_REG && r + c + 1 >= e->nscratch && !(e->kmask & (1ull << (r + c + 1)))) {
            /*
             * odd last component: a pair iterate into (r + c, r + c + 1): the register after the varying is written
             * too; safe when that one is a scratch register (iterates come first; through a far scratch pair the
             * component came out wrong, 9.59)
             */
            e->max_temp = MAX2(e->max_temp, r + c + 2);
            EMIT(e, 0x1118, (uint16_t)(0x8100 | 2 * (r + c)), (uint16_t)(c0 + 4 * c));
         } else if (r + c + 1 <= APPLE_MAX_REG && e->nscratch <= APPLE_MAX_REG && e->nscratch != r + c &&
                    e->nscratch != r + c + 1 && !getenv("G4P_NOFITRSAVE")) {
            /*
             * odd last component with a temporary in the next register: kept in a scratch register across the pair
             * iterate. kmask (known constants) is no liveness: a pair iterate of one component clobbered the
             * component iterated just before into that register (GLES3.1 separate_shader.random.11: r5 / r6), the
             * layout-dependent failures of the flat splits
             */
            const unsigned sv = new_scratch(e);
            enc_alu2(e, reg_word(e, sv), r + c + 1, r + c + 1, ALU_OR);
            e->max_temp = MAX2(e->max_temp, r + c + 2);
            EMIT(e, 0x1118, (uint16_t)(0x8100 | 2 * (r + c)), (uint16_t)(c0 + 4 * c));
            EMIT(e, 0x004d);
            enc_alu2(e, reg_word(e, r + c + 1), sv, sv, ALU_OR);
         } else if (r + c + 1 <= APPLE_MAX_REG && !getenv("G4P_NOFITRSAVE")) {
            /* the same with no scratch below r32 (2026-11-28): kept above the homes (wide forms) */
            const unsigned hv = high_scratch(e);
            enc_alu2(e, reg_word(e, hv), r + c + 1, r + c + 1, ALU_OR);
            e->max_temp = MAX2(e->max_temp, r + c + 2);
            EMIT(e, 0x1118, (uint16_t)(0x8100 | 2 * (r + c)), (uint16_t)(c0 + 4 * c));
            EMIT(e, 0x004d);
            enc_home_read(e, reg_word(e, r + c + 1), hv);
         } else {
            if (getenv("G4P_WSIDBG"))
               mesa_loge("pco/apple: fitr odd component: r %u c %u k %u kmask %d scratch %u", r, c, k,
                         r + c + 1 <= 63 ? (int)((e->kmask >> (r + c + 1)) & 1) : -1, e->nscratch);
            return false;
         }
      }
      EMIT(e, 0x004d);
      return true;
   }
   case PCO_OP_SMP: {
      const pco_ref d = group_src(igrp, instr->dest[0]);
      const unsigned tex = shared_base(group_src(igrp, instr->src[1]));
      const unsigned coords = hw_reg(e, group_src(igrp, instr->src[2]));
      const unsigned smp = shared_base(group_src(igrp, instr->src[3]));
      const unsigned r = hw_reg(e, d);
      /*
       * Zink samples GL 2D textures as `smp.3d` (u, v, layer, bias) with LOD bias / per-pixel LOD: sampled as 2D
       * from (u, v): exact for layer 0 and a zero bias, the cases seen so far (glmark2 texture, 9.59) [M: arrays,
       * 3D textures, bias]
       */
      const unsigned dim = pco_instr_get_mod(instr, PCO_OP_MOD_DIM), lod = pco_instr_get_mod(instr, PCO_OP_MOD_LOD_MODE);
      /*
       * 9.69 (probe P1): the array form, iOS's B-tex-2darray: W1 bit 15 and W3 0x0810 on the 2D sample (`591a c100 0100
       * 0998 0100 8000`), the layer after u, v in the coordinate vector; implicit level, fragment only (captured form)
       */
      const bool arr = pco_instr_get_mod(instr, PCO_OP_MOD_ARRAY);
      if (arr && (e->shader->stage != MESA_SHADER_FRAGMENT || dim != PCO_DIM_2D || lod != PCO_LOD_MODE_NORMAL)) {
         if (getenv("G4P_SMPDBG"))
            mesa_loge("smp arr refused: stage %d dim %u lod %u", e->shader->stage, dim, lod);
         SMP_FAIL();
      }
      /*
       * 9.69 (probe P1): texture address override, iOS's B-tex-2darray form: W1 bit 15 with the bias-level form W3
       * 0x0998; coordinate vector u, v, bias, address low, address high (iOS: r2 = 0, the address = the state's
       * base + layer x the layer size from a DMA'd block; Rogue's .tao takes the same vector)
       */
      const bool tao = pco_instr_get_mod(instr, PCO_OP_MOD_TAO);
      /* the explicit-level form (W3 0x09a8, u, v, level, address): not in the captures, works (GLES3 cube mipmap sizes) */
      /*
       * 9.69: compute too (Vulkan binding_model / robustness2 / synchronization array samples): the fragment form at an
       * explicit level; a bias is the level in compute (no derivatives: the implicit level is the base), same vector
       * u, v, level, address. On by default since compute samples take the vertex form (G4P_NOCSTAO=1: off); with the fragment form all 11 newly encoded Vulkan compute cases crashed
       * (binding_model shader_access 1d/2d/cube arrays, robustness2 null-descriptor 2d_array): the compute form is not
       * this one yet
       */
      const bool cs_tao = tao && e->shader->stage == MESA_SHADER_COMPUTE && !getenv("G4P_NOCSTAO");
      /*
       * 2026-11-28: the native cube sample (pco_nir_tex.c apple_cube, carried as .schedswap): iOS's `591a 4100 0100
       * 01c8 0100 8000`, W3 bit 6 over the 2D 0188: three coordinates, the raw direction (x, y, z), implicit level;
       * fragment only (the captured form), on a twiddled CUBE state (pvr_arch_tex_state.c)
       */
      const bool cube = pco_instr_get_mod(instr, PCO_OP_MOD_SCHEDSWAP);
      /*
       * iOS phase-B capture 2026-12-02 (B3, fragment texture3d / texturecube): W3 bit 6 is the three-coordinate
       * form for 3D and cube alike; bits 5:4 the level mode (0x10 bias, 0x20 explicit level, 0x30 gradients); bit 11
       * the value per lane in the register after the coordinates (without it: a shared dword, the tail's low bits,
       * 0x8010). Captured: 01c8 implicit, 01e8 / 09e8 level (shared / per pixel), 01d8 bias (shared), 01f8 gradients
       * with the vector (x, y, z, dPdx.x, dPdy.x, dPdx.y, dPdy.y, dPdx.z, dPdy.z): the gradients interleaved as pco
       * emits them (the captured gradient3d((0.25, 0, 0), (0, 0.25, 0)) sat in r3..r8 as 0.25 0 0 0.25 0 0).
       *   fragment 3D / cube bias as the per-lane 09d8 (inferred: 01d8 + bit 11, as 2D's 0998), default since
       *   2026-12-03 (phone: GLES3 3D / cube texture cases 78 -> 87 / 87, Vulkan 24 -> 52 / 52); G4P_NOSMPBIAS=1 off.
       *   G4P_SMPBIAS2D=1: fragment 2D bias as the per-lane 0998 (the address override's bias form without W1 bit
       *   15; the plain 0188 drops the bias: GLES3 mipmap.2d.bias).
       *   fragment 3D / cube textureGrad as 01f8 (captured), default (G4P_NOSMPGRAD=1 off). G4P_SMPGRAD2D=1: 2D as 01b8 (inferred,
       *   vector u, v, dPdx.x, dPdy.x, dPdx.y, dPdy.y). Off: the gradients become a level (pco_nir.c), as before.
       */
      const bool fs_stage = e->shader->stage == MESA_SHADER_FRAGMENT;
      const bool xbias = fs_stage && lod == PCO_LOD_MODE_BIAS && !tao && !arr &&
                         (cube ? !getenv("G4P_NOSMPBIAS") : !!getenv("G4P_SMPBIAS2D"));
      const bool xgrad = fs_stage && lod == PCO_LOD_MODE_GRADIENTS && !tao && !arr &&
                         (cube ? !getenv("G4P_NOSMPGRAD") : !!getenv("G4P_SMPGRAD2D"));
      if (cube && ((e->shader->stage != MESA_SHADER_FRAGMENT && e->shader->stage != MESA_SHADER_VERTEX) ||
                   (e->shader->stage == MESA_SHADER_FRAGMENT && lod != PCO_LOD_MODE_NORMAL &&
                    !(lod == PCO_LOD_MODE_REPLACE && !getenv("G4P_NOFSCUBELOD")) && !xbias && !xgrad) ||
                   (lod != PCO_LOD_MODE_NORMAL && lod != PCO_LOD_MODE_REPLACE && !xbias && !xgrad) || tao || arr ||
                   dim != PCO_DIM_3D)) {
         if (getenv("G4P_SMPDBG"))
            mesa_loge("smp cube refused: stage %d dim %u lod %u tao %d arr %d", e->shader->stage, dim, lod, tao, arr);
         SMP_FAIL();
      }
      if (tao && ((e->shader->stage != MESA_SHADER_FRAGMENT && e->shader->stage != MESA_SHADER_VERTEX && !cs_tao) ||
                  dim != PCO_DIM_2D ||
                  (lod != PCO_LOD_MODE_BIAS && lod != PCO_LOD_MODE_REPLACE) ||
                  coords + 5 > APPLE_MAX_REG + 1)) {
         if (getenv("G4P_SMPDBG"))
            mesa_loge("smp tao refused: stage %d dim %u lod %u coords r%u", e->shader->stage, dim, lod, coords);
         SMP_FAIL();
      }
      if (tao)
         e->max_temp = MAX2(e->max_temp, coords + 5);
      if (!ref_const(instr->src[5], &k) || !k || k > 4 || tex == ~0U || tex % 4 || tex > 0x7c || smp == ~0U ||
          smp % 4 || smp > (getenv("G4P_SMP44") ? 44u : 60u) || coords > APPLE_MAX_REG || r + 4 > APPLE_MAX_REG + 1 ||
          (!pco_ref_is_null(group_src(igrp, instr->src[4])) && lod != PCO_LOD_MODE_BIAS) ||
          (dim != PCO_DIM_2D && dim != PCO_DIM_3D) ||
          (lod != PCO_LOD_MODE_NORMAL && lod != PCO_LOD_MODE_BIAS && lod != PCO_LOD_MODE_REPLACE && !xgrad) ||
          (xgrad && coords + (cube || dim == PCO_DIM_3D ? 9 : 6) > APPLE_MAX_REG + 1) ||
          pco_instr_get_mod(instr, PCO_OP_MOD_PROJ) ||
          pco_instr_get_mod(instr, PCO_OP_MOD_INTEGER) || pco_instr_get_mod(instr, PCO_OP_MOD_F16)) {
         if (getenv("G4P_WSIDBG"))
            mesa_loge("pco/apple: smp refused: stage %d chans %u tex sh%u smp sh%u coords r%u dst r%u dim %u lod %u "
                      "lod src %d proj %u int %u f16 %u", e->shader->stage, ref_const(instr->src[5], &k) ? k : 99, tex,
                      smp, coords, r, dim, lod, !pco_ref_is_null(group_src(igrp, instr->src[4])),
                      pco_instr_get_mod(instr, PCO_OP_MOD_PROJ), pco_instr_get_mod(instr, PCO_OP_MOD_INTEGER),
                      pco_instr_get_mod(instr, PCO_OP_MOD_F16));
         SMP_FAIL();
      }
      e->max_temp = MAX2(e->max_temp, MAX2(r + 4, coords + 3));
      if (xgrad)
         e->max_temp = MAX2(e->max_temp, coords + (cube || dim == PCO_DIM_3D ? 9 : 6));
      unsigned cr = coords, crn = 3; /* crn: the scratch registers a copied vector takes (the result after them) */
      /*
       * Apple's forms (brkosebay's sample_g4p(), from AGXMetalA8 captures): vertex samples `3d1a … 05a8 … 801c`
       * (Apple's constant level); a fragment sample at an explicit level W3 `09a8` with the level in the register
       * after the coordinate (2D: coordinate vector u, v, level; Zink's 3D-as-2D u, v, layer, level: the level
       * copied next to u, v in scratch registers)
       */
      /*
       * compute samples take the vertex form too: with the fragment one they wrote nothing (the result read back as
       * the coordinates: Vulkan binding_model.shader_access *.compute.*), like vertex programs they keep their
       * temporaries in bank 3. G4P_NOCSVTXSMP=1: the fragment form, as before
       */
      /*
       * ... except plain texel fetches (nncoords without an address override: texel buffers lost the job in that
       * form); array fetches (robustness2 2d_array) need it
       */
      const bool vtx = e->shader->stage == MESA_SHADER_VERTEX ||
                       (e->shader->stage == MESA_SHADER_COMPUTE && !getenv("G4P_NOCSVTXSMP") &&
                        (!pco_instr_get_mod(instr, PCO_OP_MOD_NNCOORDS) || tao)),
                 xlod = !vtx && (lod == PCO_LOD_MODE_REPLACE || (cs_tao && lod == PCO_LOD_MODE_BIAS));
      /*
       * 9.69 (iOS capture 2026-11-27, re/A8-GPU-MODEL.md section 3): the vertex / compute sample at a per-lane level,
       * W3 0x0da8 (the constant-level 05a8 + bit 11) with the tail 0x8000 (the constant form's 801c names the shared
       * dword holding the level), the level in the register after u, v: pco's own vector (u, v, level, address for
       * the override), so nothing is copied. A bias in compute is the level (no derivatives). G4P_NOVLOD=1: the
       * constant-level form, as before.
       */
      const bool vlod = vtx && !getenv("G4P_NOVLOD") &&
                        (lod == PCO_LOD_MODE_REPLACE || (e->shader->stage == MESA_SHADER_COMPUTE && lod == PCO_LOD_MODE_BIAS));
      /*
       * 9.69: a vertex address-override sample takes the address right after u, v (the vertex form's level is not in
       * its vector: ISA.md "Sampling"); with the level there it read the level as the address (MMU fault). u, v and
       * the address are copied together into scratch registers (GLES3 texture_functions.texture.*2darray*_vertex,
       * isamplercube_vertex pass)
       */
      /*
       * opt-in (G4P_TAOINPLACE=1): the cases it encoded (robustness2 null-descriptor 2d_array.comp) then sampled a
       * null descriptor and lost the job, where refused they failed
       */
      if (vtx && tao && e->nscratch + 4 > APPLE_MAX_REG + 1 && e->shader->stage == MESA_SHADER_COMPUTE &&
          getenv("G4P_TAOINPLACE")) {
         /*
          * no four scratch registers (compute programs short of registers: Vulkan robustness2 2d_array.comp): the
          * address moved down over the level in the coordinate vector itself (built for the sample, dead after)
          */
         enc_alu2(e, reg_word(e, coords + 2), coords + 3, coords + 3, ALU_OR);
         enc_alu2(e, reg_word(e, coords + 3), coords + 4, coords + 4, ALU_OR);
      } else if (vtx && tao && !vlod) {
         const unsigned sc = e->nscratch;
         if (sc + 4 > APPLE_MAX_REG + 1)
            SMP_FAIL();
         enc_alu2(e, reg_word(e, sc), coords, coords, ALU_OR);
         enc_alu2(e, reg_word(e, sc + 1), coords + 1, coords + 1, ALU_OR);
         enc_alu2(e, reg_word(e, sc + 2), coords + 3, coords + 3, ALU_OR);
         enc_alu2(e, reg_word(e, sc + 3), coords + 4, coords + 4, ALU_OR);
         e->max_temp = MAX2(e->max_temp, sc + 4);
         cr = sc;
      }
      /*
       * a 2D gradient sample on a 2D view of a 3D slice (Zink's GL 2D textures: u, v, slice, then the gradients padded
       * to three, dPdx.x, dPdy.x, dPdx.y, dPdy.y, 0, 0): u, v and the four gradients copied together
       */
      if (xgrad && dim == PCO_DIM_3D && !cube) {
         const unsigned sc = e->nscratch;
         if (sc + 6 > APPLE_MAX_REG + 1 || coords + 7 > APPLE_MAX_REG + 1)
            SMP_FAIL();
         for (unsigned c = 0; c < 6; c++)
            enc_alu2(e, reg_word(e, sc + c), coords + c + (c >= 2), coords + c + (c >= 2), ALU_OR);
         e->max_temp = MAX2(e->max_temp, sc + 6);
         cr = sc;
         crn = 6;
      }
      /* (a 2D view of a 3D slice, u, v, slice, bias: the bias moved next to u, v as the level is) */
      if ((xlod || vlod || xbias) && dim == PCO_DIM_3D && !cube) {
         const unsigned sc = e->nscratch;
         if (sc + 3 > APPLE_MAX_REG + 1)
            SMP_FAIL();
         enc_alu2(e, reg_word(e, sc), coords, coords, ALU_OR);
         enc_alu2(e, reg_word(e, sc + 1), coords + 1, coords + 1, ALU_OR);
         enc_alu2(e, reg_word(e, sc + 2), coords + 3, coords + 3, ALU_OR);
         e->max_temp = MAX2(e->max_temp, sc + 3);
         cr = sc;
      }
      /*
       * fewer than four channels (9.63): the sample writes four registers; into scratch registers, then the channels
       * wanted are moved (the registers after the destination may be live)
       */
      unsigned sd = r, save = 0;
      if (k < 4) {
         sd = cr == e->nscratch ? e->nscratch + crn : e->nscratch;
         if (sd + 4 > APPLE_MAX_REG + 1) {
            /*
             * no four scratch registers below r32 (vertex programs with the scratch at r29, GLES3 texturegrad /
             * textureprojlod vertex cases): the registers after the destination are saved above the homes, the
             * sample writes r..r+3, then they are restored. G4P_NOSMPSAVE=1: refused as before.
             */
            if (getenv("G4P_NOSMPSAVE") || r + 4 > APPLE_MAX_REG + 1)
               SMP_FAIL();
            save = high_scratch(e);
            e->max_temp = MAX2(e->max_temp, save + 4 - k);
            for (unsigned c = k; c < 4; c++)
               enc_alu2(e, reg_word(e, save + c - k), r + c, r + c, ALU_OR);
            sd = r;
         } else {
            e->max_temp = MAX2(e->max_temp, sd + 4);
         }
      }
      /* the sampler field is absolute: shared offset / 4, 0..12 (g4pvk TRI=4, 9.60); pipeline puts them there */
      /*
       * the sampler's four-dword slot: W0 bits 15:14 and W2 bits 10:9 (brkosebay's multi-image form), four bits: slots
       * 0..15, shared registers up to 60 (9.69: was 0..11; Vulkan compute layouts put samplers at sh52 / sh56)
       */
      const unsigned slot = smp / 4;
      /* the address override's bits: W1 bit 15 (.tao) with the bias-level W3 0x0998 (re/A8-GPU-MODEL.md P1) */
      const bool arrbits = tao;
      EMIT(e, (uint16_t)((vtx ? 0x3d1a : 0x391a) | (slot & 3) << 14), (uint16_t)((arrbits ? 0xc100 : 0x4100) | 2 * sd),
           (uint16_t)(0x0100 | (slot >> 2) << 9 | 2 * tex),
           /*
            * 2026-11-28: a multisample fetch (pco .sno: the lookup word after u, v holds the sample << 16, as Rogue's):
            * W3 bit 0 (iOS's 4x end of tile: 0188 -> 0189 with r2 = sample << 16, re/MSAA-A8.md section 3)
            */
           (uint16_t)((vlod ? 0x0da8 : vtx ? 0x05a8 : xlod ? 0x09a8 : arrbits || xbias ? 0x0998 : xgrad ? 0x01b8 : 0x0188) |
                      (cube ? 0x0040 : 0) |
                      (pco_instr_get_mod(instr, PCO_OP_MOD_SNO) && !vtx ? 0x0001 : 0) |
                      /*
                       * 2026-12-01: Apple's multisample read (`texture2d_ms.read`, iOS cap1130, confirmed in the
                       * 2026-12-02 phase-B capture) is mode 018d, W3 bit 2 over the end of tile's 0189, same vector
                       * (u, v, sample << 16). Default since 2026-12-02 (GLES3.1 multisample cases 19 -> 20 / 31, none
                       * lost); G4P_NOMS018D=1: 0189 as before.
                       */
                      (pco_instr_get_mod(instr, PCO_OP_MOD_SNO) && !vtx && !getenv("G4P_NOMS018D") ? 0x0004 : 0)),
           (uint16_t)(0x0100 | 2 * cr), vlod ? 0x8000 : vtx ? 0x801c : 0x8000, 0x004d);
      for (unsigned c = 0; sd != r && c < k; c++)
         enc_alu2(e, reg_word(e, r + c), sd + c, sd + c, ALU_OR);
      for (unsigned c = k; save && c < 4; c++)
         enc_home_read(e, reg_word(e, r + c), save + c - k);
      return true;
   }
   case PCO_OP_UNPCK: {
      /* u32 / s32 -> f32 (iOS conv.u2f / i2f): `1199 d (0x15 / 0x17 | (0x01 | s << 2) << 8) 0120 0468` */
      const uint16_t dst = dst_word(e, igrp->dests.w[0]);
      unsigned rs = int_src(e, group_src(igrp, instr->src[0]));
      const unsigned fmt = pco_instr_get_mod(instr, PCO_OP_MOD_PCK_FMT);
      const unsigned shs = shared_base(group_src(igrp, instr->src[0]));
      /* a scratch register below r32: the next one, or with homes in use reload register r0 (pco_ra.c) */
      const unsigned lsc = e->nscratch <= APPLE_MAX_REG ? e->nscratch : reload_scratch(e);
      if (rs == ~0U && shs != ~0U && lsc != ~0U && enc_shared_move(e, reg_word(e, lsc), shs)) {
         /* a shared register (a uniform converted in place): into a scratch register first */
         e->max_temp = MAX2(e->max_temp, lsc + 1);
         rs = lsc;
      } else if (rs > APPLE_MAX_REG && rs < 128 && lsc != ~0U) {
         /* a home above r31: into a scratch register first */
         enc_home_read(e, reg_word(e, lsc), rs);
         e->max_temp = MAX2(e->max_temp, lsc + 1);
         rs = lsc;
      }
      if (getenv("G4P_WSIDBG") && (rs > APPLE_MAX_REG || !dst))
         mesa_loge("pco/apple: unpck source r%u (shared %u, scratch %u) dst %04x", rs, shs, e->nscratch, dst);
      if (fmt == PCO_PCK_FMT_F16F16 && dst && rs <= APPLE_MAX_REG && igrp->hdr.rpt <= 2 &&
          !pco_instr_get_mod(instr, PCO_OP_MOD_SCALE)) {
         /*
          * f16 pair -> f32 (iOS conv.h2f / blend-alpha, g4pvar 9.60): the f32 move with word 4 0d44; the source byte
          * 0x01 | s << 2 reads the low half, | 2 the high half
          */
         const unsigned d = hw_reg(e, group_src(igrp, igrp->dests.w[0]));
         for (unsigned h = 0; h < igrp->hdr.rpt && d != ~0U; h++) {
            e->max_temp = MAX2(e->max_temp, d + h + 1);
            EMIT(e, e->fs ? 0x0199 : 0x1199, reg_word(e, d + h), (uint16_t)(0x01 | (0x01 | rs << 2 | h << 1) << 8),
                 0x01a0, 0x0d44, 0x0070);
         }
         return d != ~0U;
      }
      if (!dst || rs > APPLE_MAX_REG || (fmt != PCO_PCK_FMT_U32 && fmt != PCO_PCK_FMT_S32) || igrp->hdr.rpt > 1)
         SMP_FAIL();
      EMIT(e, e->fs ? 0x0199 : 0x1199, dst, (uint16_t)((fmt == PCO_PCK_FMT_U32 ? 0x15 : 0x17) | (0x01 | rs << 2) << 8),
           0x0120, 0x0468);
      return true;
   }
   case PCO_OP_PCK: {
      const uint16_t dst = dst_word(e, igrp->dests.w[0]);
      unsigned rs = hw_reg(e, igrp->srcs.s[2]);
      const unsigned fmt = pco_instr_get_mod(instr, PCO_OP_MOD_PCK_FMT);
      /* 9.69: the pixel position (int(gl_FragCoord.xy)): its registers, as enc_move's */
      const pco_ref ps = igrp->srcs.s[2];
      if (rs == ~0U && e->fs && e->pos_reg && pco_ref_is_reg(ps) && pco_ref_get_reg_class(ps) == PCO_REG_CLASS_SPEC &&
          (pco_ref_get_reg_index(ps) == PCO_SR_X_P || pco_ref_get_reg_index(ps) == PCO_SR_Y_P))
         rs = e->pos_reg + (pco_ref_get_reg_index(ps) == PCO_SR_Y_P);
      if (getenv("G4P_WSIDBG"))
         mesa_loge("pco/apple: pck fmt %u rpt %u dst %04x class %d chans %u roundzero %u scale %u src class %d index %u", fmt,
                   igrp->hdr.rpt, dst, pco_ref_is_reg(igrp->dests.w[0]) ? (int)pco_ref_get_reg_class(igrp->dests.w[0]) : -1,
                   pco_ref_get_chans(igrp->srcs.s[2]),
                   pco_instr_get_mod(instr, PCO_OP_MOD_ROUNDZERO), pco_instr_get_mod(instr, PCO_OP_MOD_SCALE),
                   pco_ref_is_reg(ps) ? (int)pco_ref_get_reg_class(ps) : -1, pco_ref_is_reg(ps) ? pco_ref_get_reg_index(ps) : 0);
      /* 9.69: the ZERO format writes 0 (pco: zeroed components; GLES3.1 program_interface_query / ssbo.layout) */
      if (fmt == PCO_PCK_FMT_ZERO && dst && igrp->hdr.rpt <= 1) {
         enc_mov_imm(e, dst, 0);
         return !e->failed;
      }
      /* 2026-11-28: ONE writes 1.0 (the shader executor's padded outputs, GLES3 precision.transpose) */
      if (fmt == PCO_PCK_FMT_ONE && dst && igrp->hdr.rpt <= 1) {
         enc_mov_imm(e, dst, 0x3f800000);
         return !e->failed;
      }
      if ((fmt == PCO_PCK_FMT_U32 || fmt == PCO_PCK_FMT_S32) && !pco_instr_get_mod(instr, PCO_OP_MOD_ROUNDZERO) &&
          igrp->hdr.rpt <= 1 && dst && rs <= 31 && !pco_instr_get_mod(instr, PCO_OP_MOD_SCALE) &&
          e->nscratch + 1 <= APPLE_MAX_REG && !getenv("G4P_NOPCKRN")) {
         /* 9.69: rounding to nearest (array layers): floor(x + 0.5), then the truncating conversion */
         const unsigned h = new_scratch(e), t = new_scratch(e);
         enc_mov_imm(e, REG(h), 0x3f000000u);
         enc_alu2(e, REG(t), rs, h, ALU_FADD);
         EMIT(e, e->fs ? 0x019c : 0x219c, REG(h), (uint16_t)(0x0100 | t << 2), 0x0040);
         EMIT(e, e->fs ? 0x0199 : 0x1199, dst,
              (uint16_t)((fmt == PCO_PCK_FMT_U32 ? 0x11 : 0x13) | (0x01 | h << 2) << 8), 0x0120, 0x0460);
         return !e->failed;
      }
      if ((fmt == PCO_PCK_FMT_U32 || fmt == PCO_PCK_FMT_S32) && !pco_instr_get_mod(instr, PCO_OP_MOD_ROUNDZERO) &&
          igrp->hdr.rpt <= 1 && dst && rs <= 31 && !pco_instr_get_mod(instr, PCO_OP_MOD_SCALE) &&
          !getenv("G4P_NOPCKRN") && !getenv("G4P_NOPCKRN1")) {
         /*
          * 2026-12-01: the same rounding with one scratch register (no two free below r32: GLES3.1
          * opaque_type_indexing.sampler.const_literal.compute.isampler2darray, 14 values in homes, the conversion in
          * place): t = 0.5, t = x + t, t = floor(t), dst = conv(t). G4P_NOPCKRN1=1: refused as before.
          */
         const unsigned t = e->nscratch <= APPLE_MAX_REG ? new_scratch(e) : reload_scratch(e);
         if (t != ~0U && t <= APPLE_MAX_REG && t != rs && !e->failed) {
            enc_mov_imm(e, REG(t), 0x3f000000u);
            enc_alu2(e, REG(t), rs, t, ALU_FADD);
            EMIT(e, e->fs ? 0x019c : 0x219c, REG(t), (uint16_t)(0x0100 | t << 2), 0x0040);
            EMIT(e, e->fs ? 0x0199 : 0x1199, dst,
                 (uint16_t)((fmt == PCO_PCK_FMT_U32 ? 0x11 : 0x13) | (0x01 | t << 2) << 8), 0x0120, 0x0460);
            e->max_temp = MAX2(e->max_temp, t + 1);
            return !e->failed;
         }
      }
      if ((fmt == PCO_PCK_FMT_U32 || fmt == PCO_PCK_FMT_S32) && pco_instr_get_mod(instr, PCO_OP_MOD_ROUNDZERO) &&
          igrp->hdr.rpt <= 1 && dst && rs > 31 && rs < 128 && !pco_instr_get_mod(instr, PCO_OP_MOD_SCALE) &&
          !getenv("G4P_NOPCKHOME")) {
         /* a source above r31 (a relocated vertex input / home: GLES3 shaders.random.all_features.vertex.80): copied */
         const unsigned lsc = e->nscratch <= APPLE_MAX_REG ? e->nscratch : reload_scratch(e);
         if (lsc != ~0U) {
            enc_home_read(e, reg_word(e, lsc), rs);
            e->max_temp = MAX2(e->max_temp, lsc + 1);
            rs = lsc;
         }
      }
      if ((fmt == PCO_PCK_FMT_U32 || fmt == PCO_PCK_FMT_S32) && pco_instr_get_mod(instr, PCO_OP_MOD_ROUNDZERO) &&
          igrp->hdr.rpt <= 1 && dst && rs <= 31 && !pco_instr_get_mod(instr, PCO_OP_MOD_SCALE)) {
         /* f32 -> u32 / s32, truncating (conv.f2u / f2i): `1199 d (0x11 / 0x13 | (0x01 | s << 2) << 8) 0120 0460` */
         EMIT(e, e->fs ? 0x0199 : 0x1199, dst,
              (uint16_t)((fmt == PCO_PCK_FMT_U32 ? 0x11 : 0x13) | (0x01 | rs << 2) << 8), 0x0120, 0x0460);
         return true;
      }
      /*
       * 2026-12-06: rpt 1 (a single f2f16, shaderFloat16 in 32 bits): the low half only, the same form. With
       * G4P_F16, pco's round-toward-zero f2f16 takes it too (the form rounds to nearest: Vulkan leaves f2f16's
       * rounding to the implementation)
       */
      const unsigned nh = MAX2(igrp->hdr.rpt, 1u);
      if (pco_instr_get_mod(instr, PCO_OP_MOD_PCK_FMT) != PCO_PCK_FMT_F16F16 ||
          nh > 2 || (pco_instr_get_mod(instr, PCO_OP_MOD_ROUNDZERO) && !getenv("G4P_F16")) ||
          pco_instr_get_mod(instr, PCO_OP_MOD_SCALE) || !dst || rs + nh - 1 > APPLE_MAX_REG ||
          pco_ref_get_chans(igrp->srcs.s[2]) < nh)
         return false;
      /* halves: dest word 0x?3xx | 2d (+1 for the high half), the 16-bit index of the 32-bit register d */
      if (getenv("G4P_PCKDELAY") && e->nscratch <= APPLE_MAX_REG) {
         /* experiment (9.64): one unrelated instruction between the producer and the pack */
         enc_mov_imm(e, reg_word(e, e->nscratch), 0);
         e->max_temp = MAX2(e->max_temp, e->nscratch + 1);
      }
      for (unsigned h = 0; h < nh; h++)
         EMIT(e, e->fs ? 0x0189 : 0x1189, (uint16_t)(dst + h), (uint16_t)(0x01 | (0x01 | (rs + h) << 2) << 8), 0x01a0,
              0x0b44, 0x0070);
      return true;
   }
   default:
      return false;
   }
}

static void enc_igrp_ops(struct apple_enc *e, pco_igrp *igrp, unsigned scratch);

static unsigned ref_home(pco_ref ref);

/* 2026-12-01: the memory word (slot) of a compute home in memory (apple_map_homes), ~0 for anything else */
static unsigned mem_home(struct apple_enc *e, pco_ref ref)
{
   if (!e->home_mapped || !e->mem_slots)
      return ~0U;
   const unsigned h = ref_home(ref);
   return h != ~0U && e->home_mem[h] ? e->home_mem[h] - 1u : ~0U;
}

/*
 * 2026-12-01: pco_ra's move to (spill) or from (reload) a compute home that lives in memory: the invocation's word
 * at mem_base's address + 4 slot, through the verified compute store (r2 -> [r0:r1], 8.52) and load (`2510 (0500 |
 * 2 d) (0100 | 2 pair) 0020`) with a wait after each (a reload must see the spill's word). The address registers
 * r0..r2 are the encoder's in compute (CS_TEMPS); the move's register is one of pco_ra's reload temporaries.
 * Per-invocation addresses as in Apple's compute spill (iOS capture c30-a7-spill-*: ld.groupid, the local index,
 * a buffer address in shared registers): set up once in the prologue.
 */
static bool enc_mem_home(struct apple_enc *e, pco_igrp *igrp, unsigned ms, unsigned md, pco_ref sr, pco_ref dr)
{
   const unsigned v = hw_reg(e, ms != ~0U ? dr : sr);
   bool ok = (ms == ~0U) != (md == ~0U) && igrp->hdr.rpt <= 1 && !igrp->hdr.end && !ref_has_mods(sr) &&
             !ref_has_mods(dr) && v != ~0U && v >= 3 && v <= APPLE_MAX_REG && e->mem_base + 1 < 128;
   for (unsigned k = 0; k < 2; k++) /* an index register's copy in r0..r2 would be overwritten */
      ok &= !(e->idx_val[k] && e->idx_val[k] - 1 < 3);
   if (!ok) {
      if (getenv("G4P_WSIDBG"))
         mesa_loge("pco/apple: memory home move refused: slot %d / %d, register r%d, rpt %u", (int)ms, (int)md, (int)v,
                   igrp->hdr.rpt);
      unsupported(e, "memory home move", 0);
      return false;
   }
   const unsigned slot = ms != ~0U ? ms : md;
   enc_home_read(e, REG(0), e->mem_base);
   enc_home_read(e, REG(1), e->mem_base + 1);
   if (slot) {
      enc_mov_imm(e, REG(2), 4 * slot);
      enc_alu2(e, REG(0), 0, 2, ALU_IADD); /* no carry: the user range is 0x3_2000_0000..0x3_3c00_0000 */
   }
   if (md != ~0U) {
      enc_alu2(e, REG(2), v, v, ALU_OR);
      EMIT(e, 0x2510, 0x0504, 0x8100, 0x4020);
   } else {
      EMIT(e, 0x2510, (uint16_t)(0x0500 | 2 * v), 0x0100, 0x0020);
      if (v < 64)
         e->kmask &= ~(1ull << v);
   }
   EMIT(e, 0x004d);
   /* G4P_MHWAITALL=1 (experiment, 2026-12-05): every wait group after a memory home move (store ordering) */
   for (unsigned g = 1; g < 8 && getenv("G4P_MHWAITALL"); g++)
      EMIT(e, (uint16_t)(0x004d | g << 9));
   e->kmask &= ~7ull;
   e->max_temp = MAX2(e->max_temp, MAX2(e->mem_base + 2, v + 1));
   return !e->failed;
}

/* encode a group, then update the known-constant registers from its destinations */
static void enc_igrp(struct apple_enc *e, pco_igrp *igrp, unsigned scratch)
{
   uint32_t k;

   cur_igrp = igrp;
   e->borrow_n = 0;
   enc_igrp_ops(e, igrp, scratch);
   /* the registers borrowed as scratch (borrow_scratch) back */
   for (unsigned b = 0; b < e->borrow_n; b++)
      enc_home_read(e, reg_word(e, e->borrow_reg[b]), e->borrow_home[b]);
   e->borrow_n = 0;
   for (unsigned i = 0; i < ARRAY_SIZE(igrp->dests.w); i++) {
      const unsigned r = hw_reg(e, igrp->dests.w[i]);
      if (r < 64)
         e->kmask &= ~(1ull << r);
   }
   const pco_instr *p0 = igrp->instrs[PCO_OP_PHASE_0];
   const unsigned r = hw_reg(e, igrp->dests.w[0]);
   if (p0 && p0->op == PCO_OP_BBYP0BM_IMM32 && !igrp->instrs[PCO_OP_PHASE_2] && r < 64 &&
       ref_const(p0->src[1], &k)) {
      e->kmask |= 1ull << r;
      e->kval[r] = k;
   }
}

static bool is_io(pco_ref ref, enum pco_io io)
{
   return pco_ref_is_io(ref) && pco_ref_get_io(ref) == io;
}

/*
 * pco's min / max after legalisation: { p0 mbyp ft0 = s0; p1 mbyp ft1 = s3; tst.<type>.<cond> ftt = ft0 <cond> ft1;
 * movc w0 = ftt ? ft0 : ft1 } = s0 <cond> s3 ? s0 : s3: less (or equal) = min, greater (or equal) = max, encoded with
 * the iOS 5-word forms (uint/int/float.min/max of the corpus). True when the group was this and was encoded.
 */
static bool enc_minmax_group(struct apple_enc *e, pco_igrp *igrp)
{
   const pco_instr *a = igrp->instrs[PCO_OP_PHASE_0], *b = igrp->instrs[PCO_OP_PHASE_1];
   const pco_instr *t = igrp->instrs[PCO_OP_PHASE_2_TST], *m = igrp->instrs[PCO_OP_PHASE_2_MOV];
   bool mx;
   uint16_t opw;

   if (!a || !b || !t || !m || a->op != PCO_OP_MBYP || b->op != PCO_OP_MBYP || t->op != PCO_OP_TST ||
       m->op != PCO_OP_MOVC || igrp->instrs[PCO_OP_PHASE_2_PCK] || igrp->instrs[PCO_OP_PHASE_BACKEND])
      return false;
   if (!is_io(igrp->iss.is[1], PCO_IO_FT0) || !is_io(igrp->iss.is[2], PCO_IO_FT1) ||
       !is_io(igrp->iss.is[4], PCO_IO_FT1) || !is_io(m->src[1], PCO_IO_FT0) || !is_io(m->src[2], PCO_IO_IS4))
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
   const uint16_t dst = dst_word(e, igrp->dests.w[0]);
   const unsigned sc = e->ring_blocks ? e->ring_base + 3 * (e->ring_pos++ % e->ring_blocks) : e->nscratch;
   const unsigned ra = src_to_reg(e, group_src(igrp, a->src[0]), sc);
   const unsigned rb = src_to_reg(e, group_src(igrp, b->src[0]), sc + 1);
   if (!dst || ra == ~0U || rb == ~0U || ra > APPLE_MAX_REG || rb > APPLE_MAX_REG || igrp->hdr.end)
      return false;
   if (!e->ring_blocks)
      e->nscratch = MAX2(e->nscratch, sc + 2);
   EMIT(e, e->fs ? 0x0199 : 0x3199, dst, (uint16_t)(ra << 2 | (0x01 | rb << 2) << 8), opw, 0x0008);
   return true;
}

/* an operand of a group's tst / movc as a register-file reference (S, IS, FT0/1 via the main moves); zero for pck.zero */
/* 9.69: ft0 / ft1 produced by a phase-0 / 1 ALU operation, encoded first into a register (enc_movc_group) */
static __thread bool movc_ft_set[2];
static __thread pco_ref movc_ft_ref[2];

static bool movc_operand(pco_igrp *igrp, pco_ref ref, pco_ref *out, bool *zero, unsigned depth)
{
   *zero = false;
   *out = pco_ref_null(); /* the pck.zero path sets only *zero (an uninitialised ref read as an immediate asserted) */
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
       * modifiers on the io reference (a phase-0 `mbyp ft0, s0.abs`) carry over to the register (9.64: glmark2
       * terrain's step(1 - |x| - |y|, 0), folded by pco into a compare of |x|, compared x)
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
      return movc_operand(igrp, igrp->iss.is[io - PCO_IO_IS0], out, zero, depth + 1);
   if (io == PCO_IO_FTE)
      return movc_operand(igrp, igrp->iss.is[0], out, zero, depth + 1);
   if ((io == PCO_IO_FT0 || io == PCO_IO_FT1) && movc_ft_set[io == PCO_IO_FT1]) {
      *out = movc_ft_ref[io == PCO_IO_FT1];
      return true;
   }
   if (io == PCO_IO_FT0 || io == PCO_IO_FT1) {
      const pco_instr *mv = igrp->instrs[io == PCO_IO_FT0 ? PCO_OP_PHASE_0 : PCO_OP_PHASE_1];
      if (!mv || mv->op != PCO_OP_MBYP)
         return false;
      return movc_operand(igrp, mv->src[0], out, zero, depth + 1);
   }
   if (io == PCO_IO_FT2) {
      const pco_instr *pk = igrp->instrs[PCO_OP_PHASE_2_PCK];
      if (pk && pk->op == PCO_OP_PCK && pco_instr_get_mod(pk, PCO_OP_MOD_PCK_FMT) == PCO_PCK_FMT_ZERO) {
         *zero = true;
         return true;
      }
      if (pk && pk->op == PCO_OP_PCK && pco_instr_get_mod(pk, PCO_OP_MOD_PCK_FMT) == PCO_PCK_FMT_ONE) {
         *out = pco_ref_imm32(0x3f800000); /* pck.one: 1.0f (materialised by movc_reg) */
         return true;
      }
   }
   return false;
}

/* an operand in a register: zero / constants / shared registers through a scratch register */
static unsigned movc_reg(struct apple_enc *e, pco_ref ref, bool zero, unsigned sc)
{
   if (!zero && pco_ref_is_imm(ref) && sc <= APPLE_MAX_REG) {
      e->max_temp = MAX2(e->max_temp, sc + 1);
      enc_mov_imm(e, reg_word(e, sc), pco_ref_get_imm(ref));
      return sc;
   }
   if (zero) {
      if (sc > APPLE_MAX_REG)
         return ~0U;
      e->max_temp = MAX2(e->max_temp, sc + 1);
      enc_mov_imm(e, reg_word(e, sc), 0);
      return sc;
   }
   return src_to_reg(e, ref, sc);
}

/*
 * pco's compare / select groups { mbyp ft0 = s0; mbyp ft1 = s3; [pck.zero ft2]; tst.<type>.<cond> ftt = ..;
 * movc w0 = ftt ? X : Y } (booleans: X = ~0, Y = 0; selects: tst.z / gez on a value): d = cond ? X : Y as
 * t = X; compare (sets the predicate: 9.41, the compare writes a or 0); `21f8 t = Y` (moves when the compare was
 * false); d = t. Compares known: f32 lt 6159 / le 615d / eq 6155, u32 lt 61b6, s32 lt 61be (others: swaps and
 * inversions).
 */
static void fs_mask_op(struct apple_enc *e, uint16_t op, bool imm_src, bool last);

static bool enc_movc_group_inner(struct apple_enc *e, pco_igrp *igrp);

/*
 * 9.69: a select whose phase-0 / 1 instruction is an ALU operation (fmul.sat in GLES2's acos / asin) rather than a
 * move: the operation is encoded first into a scratch register past the select's own scratch, which the select then
 * reads as ft0 / ft1
 */
static bool enc_movc_group(struct apple_enc *e, pco_igrp *igrp)
{
   const unsigned saved = e->nscratch;
   movc_ft_set[0] = movc_ft_set[1] = false;
   for (unsigned ph = 0; ph < 2 && !getenv("G4P_NOMOVCALU"); ph++) {
      const pco_instr *a = igrp->instrs[ph ? PCO_OP_PHASE_1 : PCO_OP_PHASE_0];
      /*
       * 2026-11-28: also a 64-bit address add's low word (add64_32 without carry-in, phase 0: robustness2 address
       * selects), the integer add of s0 and s2 (the high word goes nowhere in such a group). G4P_NOMOVCADD64=1: refused.
       */
      const bool add64 = a && a->op == PCO_OP_ADD64_32 && ph == 0 && pco_ref_is_null(a->src[3]) &&
                         !getenv("G4P_NOMOVCADD64");
      if (!a || (a->op != PCO_OP_FADD && a->op != PCO_OP_FMUL && !add64))
         continue;
      if (!igrp->instrs[PCO_OP_PHASE_2_TST] || !igrp->instrs[PCO_OP_PHASE_2_MOV])
         return false;
      /* the result register first (kept), then the operands' scratch (reused) */
      const unsigned t = e->nscratch;
      if (t + 3 > APPLE_MAX_REG)
         return false;
      e->nscratch = t + 1;
      const unsigned ra = add64 ? int_src(e, group_src(igrp, a->src[0])) : src_to_reg(e, group_src(igrp, a->src[0]), t + 1);
      const unsigned rb = add64 ? int_src(e, group_src(igrp, a->src[2])) : src_to_reg(e, group_src(igrp, a->src[1]), t + 2);
      if (ra > APPLE_MAX_REG || rb > APPLE_MAX_REG) {
         e->nscratch = saved;
         return false;
      }
      const uint16_t sat = pco_instr_has_mod(a, PCO_OP_MOD_SAT) && pco_instr_get_mod(a, PCO_OP_MOD_SAT) ? 2 : 0;
      e->max_temp = MAX2(e->max_temp, t + 3);
      enc_alu2(e, reg_word(e, t), ra, rb, add64 ? ALU_IADD : (a->op == PCO_OP_FADD ? ALU_FADD : ALU_FMUL) | sat);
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
   const pco_instr *t = igrp->instrs[PCO_OP_PHASE_2_TST], *m = igrp->instrs[PCO_OP_PHASE_2_MOV];
   pco_ref ra, rb, rx, ry;
   bool za = false, zb = false, zx, zy, swap = false, inv = false, xr = false;
   uint16_t op;

   if (!t || !m || t->op != PCO_OP_TST || m->op != PCO_OP_MOVC || igrp->instrs[PCO_OP_PHASE_BACKEND] || igrp->hdr.end)
      return false;
   if (!movc_operand(igrp, m->src[1], &rx, &zx, 0) || !movc_operand(igrp, m->src[2], &ry, &zy, 0) ||
       !movc_operand(igrp, t->src[0], &ra, &za, 0))
      return false;
   const bool unary = pco_ref_is_null(t->src[1]);
   if (unary) {
      zb = true;
      rb = pco_ref_null();
   } else if (!movc_operand(igrp, t->src[1], &rb, &zb, 0)) {
      return false;
   }
   {
      uint32_t kv;
      if (!zb && ref_const(rb, &kv) && !kv)
         zb = true; /* a constant 0 (sc0) */
   }
   const unsigned type = pco_instr_get_mod(t, PCO_OP_MOD_TST_TYPE_MAIN);
   const unsigned cond = pco_instr_get_mod(t, PCO_OP_MOD_TST_OP_MAIN);
   /* unary conditions against zero as binary ones */
   unsigned c = cond;
   switch (cond) {
   case PCO_TST_OP_MAIN_ZERO: c = PCO_TST_OP_MAIN_EQUAL; break;
   case PCO_TST_OP_MAIN_GZERO: c = PCO_TST_OP_MAIN_GREATER; break;
   case PCO_TST_OP_MAIN_GEZERO: c = PCO_TST_OP_MAIN_GEQUAL; break;
   default: break;
   }
   if (unary && c == cond)
      return false;
   if (type == PCO_TST_TYPE_MAIN_F32) {
      switch (c) {
      /* 6159 = a < b, 615d = a >= b (g4pvar 9.59; the corpus's float.le has swapped operands) */
      case PCO_TST_OP_MAIN_LESS: op = 0x6159; break;
      case PCO_TST_OP_MAIN_LEQUAL: op = 0x615d; swap = true; break;
      case PCO_TST_OP_MAIN_GREATER: op = 0x6159; swap = true; break;
      case PCO_TST_OP_MAIN_GEQUAL: op = 0x615d; break;
      case PCO_TST_OP_MAIN_EQUAL: op = 0x6155; break;
      case PCO_TST_OP_MAIN_NOTEQUAL: op = 0x6155; inv = true; break;
      default: return false;
      }
      /*
       * 2026-11-29: outside the fragment pair (which takes 5d as a > b, strict, 9.63), 615d is not a >= b at equality
       * either: vertex if (in0 >= 1.0) with in0 = 1.0 took the else branch (GLES3 conditionals.if.*_vertex). a >= b as
       * !(a < b), a <= b as !(b < a), as OrchardLinux/mesa 3c323a553 does for the A8 (MIT). G4P_FGE5D=1: the old 615d.
       */
      if (op == 0x615d && !(e->fs && !getenv("G4P_NOFSSEL")) && !getenv("G4P_FGE5D")) {
         op = 0x6159;
         inv = !inv;
      }
   } else if (type == PCO_TST_TYPE_MAIN_U32 || type == PCO_TST_TYPE_MAIN_S32) {
      op = type == PCO_TST_TYPE_MAIN_U32 ? 0x61b6 : 0x61be;
      switch (c) {
      case PCO_TST_OP_MAIN_LESS: break;
      case PCO_TST_OP_MAIN_GREATER: swap = true; break;
      case PCO_TST_OP_MAIN_GEQUAL: inv = true; break;
      case PCO_TST_OP_MAIN_LEQUAL: swap = true; inv = true; break;
      case PCO_TST_OP_MAIN_EQUAL:
      case PCO_TST_OP_MAIN_NOTEQUAL:
         /* a bit test, the same for s32: a == 0 <=> !(0 <u a); against b != 0: a ^ b (9.50) */
         xr = !zb;
         op = 0x61b6;
         swap = true;
         inv = c == PCO_TST_OP_MAIN_EQUAL;
         break;
      default: return false;
      }
   } else {
      return false;
   }
   const uint16_t dst = dst_word(e, igrp->dests.w[0]);
   if (!dst)
      return false;
   /*
    * scratch (9.60: registers are scarce): t always, then x / y / a / b only when they have to be materialised
    * (constants, modifiers), the compare's destination reusing a materialised operand when there is one
    */
   const unsigned sc = e->nscratch;
   unsigned nxt = sc;
   /* scratch below r32, else a free reload register (homes in use, 9.63: glmark2 terrain) */
#define MOVC_SCRATCH() (nxt <= APPLE_MAX_REG ? nxt++ : reload_scratch(e))
   /* t: the select's scratch register; the fragment pair writes the destination directly when it can (below) */
   const unsigned dhw = hw_reg(e, igrp->dests.w[0]);
   const bool pair = e->fs && !getenv("G4P_NOFSSEL");
   unsigned tt = pair ? ~0U : MOVC_SCRATCH();
   if (!pair && tt > APPLE_MAX_REG)
      return false;
#define MOVC_TAKE(var, ref, zero)                                    \
   do {                                                              \
      unsigned _s = nxt <= APPLE_MAX_REG ? nxt : reload_scratch(e);  \
      if (_s > APPLE_MAX_REG)                                        \
         return false;                                               \
      var = movc_reg(e, ref, zero, _s);                              \
      if (var == _s && _s == nxt)                                    \
         nxt++;                                                      \
      else if (var != _s && _s != nxt)                               \
         e->reload_taken &= ~(1u << (e->cs && _s < 5 ? 16 + _s : _s - e->nvtx)); \
   } while (0)
   unsigned regx, regy, rega, regb;
   MOVC_TAKE(regx, rx, zx);
   MOVC_TAKE(regy, ry, zy);
   /* 9.69: an operand copied into a borrowed compute register (r0..r4) is ours too: the compare may write it */
   const unsigned low0 = e->reload_taken;
   MOVC_TAKE(rega, ra, za);
   const bool reuse = !getenv("G4P_NOMOVCREUSE");
   const bool a_low = reuse && e->cs && rega < 5 && (e->reload_taken & ~low0 & (1u << (16 + rega)));
   const unsigned low1 = e->reload_taken;
   MOVC_TAKE(regb, rb, zb);
   const bool b_low = reuse && e->cs && regb < 5 && (e->reload_taken & ~low1 & (1u << (16 + regb)));
#undef MOVC_TAKE
   if (regx > APPLE_MAX_REG || regy > APPLE_MAX_REG || rega > APPLE_MAX_REG || regb > APPLE_MAX_REG)
      return false;
   if (xr) { /* a == b <=> (a ^ b) == 0 */
      /* two scratch registers, not necessarily adjacent (9.69: from r31 the pair did not fit: compute selects) */
      /* in place over our own copies of a / b when they are borrowed registers (the xor reads b before the zero) */
      unsigned ra2 = a_low ? rega : nxt <= APPLE_MAX_REG ? nxt++ : reload_scratch(e);
      unsigned rb2 = b_low ? regb : nxt <= APPLE_MAX_REG ? nxt++ : reload_scratch(e);
      /*
       * out of scratch (vertex programs from r26, GLES3 textureprojlod shadow vertex cases): the destination register,
       * written only at the end, when the select's values are not in it
       */
      const bool dfree = !getenv("G4P_NOSELDST") && dhw <= APPLE_MAX_REG && dhw != regx && dhw != regy &&
                         dhw != rega && dhw != regb;
      if (ra2 > APPLE_MAX_REG && dfree)
         ra2 = dhw;
      else if (rb2 > APPLE_MAX_REG && dfree)
         rb2 = dhw;
      if (ra2 > APPLE_MAX_REG || rb2 > APPLE_MAX_REG)
         return false;
      enc_alu2(e, reg_word(e, ra2), rega, regb, ALU_XOR);
      enc_mov_imm(e, reg_word(e, rb2), 0);
      rega = ra2;
      regb = rb2;
   }
   unsigned cmpd;
   if (rega >= sc + 1 && rega < nxt)
      cmpd = rega;
   else if (regb >= sc + 1 && regb < nxt)
      cmpd = regb;
   else if (xr && reuse)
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
   e->max_temp = MAX2(e->max_temp, MAX2(nxt, MAX2(tt == ~0U ? 0 : tt, cmpd) + 1));
   const unsigned first = inv ? regy : regx, second = inv ? regx : regy;
   const unsigned ca = swap ? regb : rega, cb = swap ? rega : regb;
   if (getenv("G4P_SELDBG"))
      mesa_loge("pco/apple: select type %u cond %u (as %u) unary %d za %d zb %d op %04x swap %d inv %d a r%u b r%u x r%u "
                "y r%u", type, cond, c, unary, za, zb, op, swap, inv, rega, regb, regx, regy);
   if (e->fs && !getenv("G4P_NOFSSEL")) {
      /*
       * fragment select as Apple's A8 compiler writes it (brkosebay's compare_write / predicated_move):
       * 9a 01 D 01 a b c 01 code 60 (D = c where a <rel> b, and the predicate), then
       * f8 01 D 01 s 01 54 01 38 00 (D = s on the other pixels). D is a scratch register (the move reads s after
       * the compare-write wrote D), then copied to the destination.
       */
      const unsigned code = op & 0xff;
      if (getenv("G4P_WSIDBG"))
         mesa_logi("pco/apple: fragment select pair code %02x", code);
      /*
       * in this form code 5d is a > b, strict (brkosebay's FGT): glmark2 terrain's step() was wrong where the operands
       * were equal (9.63). a >= b as !(b > a): the operands and the two values exchanged (their relation-control
       * form 61 59 00 10 came out wrong here)
       */
      unsigned pa = ca, pb = cb, pt = first, pf = second;
      if (op == 0x615d) {
         pa = cb, pb = ca;
         pt = second, pf = first;
      }
      const uint16_t cw = (uint16_t)(0x6000 | code);
      /* straight into the destination when it is none of the operands (9.63), else through t */
      if (dhw != ~0U && dhw < 128 && dhw != ca && dhw != cb && dhw != first && dhw != second) {
         EMIT(e, 0x019a, dst, (uint16_t)(pa << 2 | (0x01 | pb << 2) << 8), (uint16_t)(0x0100 | pt << 2), cw);
         EMIT(e, 0x01f8, dst, (uint16_t)(0x0100 | pf << 2), 0x0154, 0x0038);
         return true;
      }
      if (tt == ~0U && (tt = nxt <= APPLE_MAX_REG ? nxt : reload_scratch(e)) > APPLE_MAX_REG)
         return false;
      e->max_temp = MAX2(e->max_temp, tt + 1);
      EMIT(e, 0x019a, reg_word(e, tt), (uint16_t)(pa << 2 | (0x01 | pb << 2) << 8), (uint16_t)(0x0100 | pt << 2),
           cw);
      EMIT(e, 0x01f8, reg_word(e, tt), (uint16_t)(0x0100 | pf << 2), 0x0154, 0x0038);
      EMIT(e, 0x0198, dst, (uint16_t)(0x0100 | tt << 2), 0x0154, 0x0038);
      return true;
   }
   if (e->fs || (!e->cs && getenv("G4P_VSMASK"))) {
      /*
       * fragment: the predicated move does not take in fragment programs (9.47); the mask does: t = second;
       * compare; push (the predicate lanes); t = first; pop
       */
      if (!e->fs_mask)
         return false;
      if (e->fs)
         EMIT(e, 0x0198, reg_word(e, tt), (uint16_t)(0x0100 | second << 2), 0x0154, 0x0038);
      else
         enc_alu2(e, reg_word(e, tt), second, second, ALU_OR);
      EMIT(e, e->fs ? 0x0199 : 0x3199, reg_word(e, cmpd), (uint16_t)(ca << 2 | (0x01 | cb << 2) << 8), op, 0x0008);
      fs_mask_op(e, 0x46d1, e->fs_depth == 0, false);
      if (e->fs)
         EMIT(e, 0x0198, reg_word(e, tt), (uint16_t)(0x0100 | first << 2), 0x0154, 0x0038);
      else
         enc_alu2(e, reg_word(e, tt), first, first, ALU_OR);
      fs_mask_op(e, 0x46d2, false, e->fs_depth == 0);
      if (e->fs)
         EMIT(e, 0x0198, dst, (uint16_t)(0x0100 | tt << 2), 0x0154, 0x0038);
      else
         enc_alu2(e, dst, tt, tt, ALU_OR);
      return true;
   }
   /*
    * 2026-11-28: the fragment pair's compare-write with the vertex / compute header (199a ... 60xx, then 21f8) was
    * tried (G4P_CSPAIR): a8emu agreed, the phone did not (g4pcsprobe 14 / 14 kernels wrong, GLES3.1 trunc / round /
    * ceil / ssbo compute Pass -> Fail): that word is not a compare-write in these stages. Removed.
    */
   /* t = first; compare (into a scratch register); t = second if the compare was false; d = t */
   enc_alu2(e, reg_word(e, tt), first, first, ALU_OR);
   EMIT(e, 0x3199, reg_word(e, cmpd), (uint16_t)(ca << 2 | (0x01 | cb << 2) << 8), op, 0x0008);
   EMIT(e, 0x21f8, reg_word(e, tt), (uint16_t)(0x0100 | second << 2), 0x0154, 0x0038);
   if (e->fs)
      EMIT(e, 0x0198, dst, (uint16_t)(0x0100 | tt << 2), 0x0154, 0x0038);
   else
      enc_alu2(e, dst, tt, tt, ALU_OR);
   return true;
}

/*
 * Discard (9.48): pco's ISP feedback is { tst.u32.z p0 = (cond == 0) } then { if (p0) alphaf }. The A8's `6004`
 * keeps the pixel when bit 0 of r0 is set and drops it otherwise (g4pvar; iOS fs-discard2, fast punch-through
 * pass): r0 = cond ^ 1 (NIR booleans are 0 / ~0), 6004, r0 restored. True when the group was one of these.
 */
static bool enc_discard_group(struct apple_enc *e, pco_igrp *igrp)
{
   const pco_instr *t = igrp->instrs[PCO_OP_PHASE_2_TST], *be = igrp->instrs[PCO_OP_PHASE_BACKEND];

   if (!e->fs)
      return false;
   if (t && t->op == PCO_OP_TST && pco_ref_is_pred(t->dest[1]) && pco_ref_is_null(igrp->dests.w[0]) &&
       pco_instr_get_mod(t, PCO_OP_MOD_TST_OP_MAIN) == PCO_TST_OP_MAIN_ZERO) {
      pco_ref cr;
      bool z;
      if (!movc_operand(igrp, t->src[0], &cr, &z, 0) || z || ref_has_mods(cr)) {
         unsupported(e, "discard condition", 0);
         return true;
      }
      e->disc_src = hw_reg(e, cr);
      uint32_t k;
      e->disc_const_ok = e->disc_src == ~0U && pco_ref_is_reg(cr) && pco_ref_get_reg_class(cr) == PCO_REG_CLASS_CONST &&
                         pco_const_reg_value(pco_ref_get_reg_index(cr), &k) && !getenv("G4P_NODISCCONST");
      e->disc_const = e->disc_const_ok ? k : 0;
      if (e->disc_src == ~0U && !e->disc_const_ok) {
         unsupported(e, "discard condition register", 0);
         return true;
      }
      return true;
   }
   if (!be || be->op != PCO_OP_ALPHAF)
      return false;
   const unsigned sc = e->ring_blocks ? e->ring_base : e->nscratch;
   if (sc + 2 > APPLE_MAX_REG + 1) {
      unsupported(e, "discard scratch", sc);
      return true;
   }
   e->max_temp = MAX2(e->max_temp, sc + 2);
   EMIT(e, 0x0198, reg_word(e, sc), 0x0100, 0x0154, 0x0038);	/* t = r0 */
   if (e->disc_src != ~0U) { /* predicated on the preceding tst (the group's condition) */
      enc_mov_imm(e, reg_word(e, sc + 1), 1);
      enc_alu2(e, reg_word(e, 0), e->disc_src == 0 ? sc : e->disc_src, sc + 1, ALU_XOR);
   } else if (e->disc_const_ok) { /* a constant condition: the same rule, folded */
      enc_mov_imm(e, reg_word(e, 0), e->disc_const ^ 1);
   } else {
      enc_mov_imm(e, reg_word(e, 0), 1);
   }
   EMIT(e, 0x6004);
   EMIT(e, 0x0198, reg_word(e, 0), (uint16_t)(0x0100 | sc << 2), 0x0154, 0x0038);	/* r0 = t */
   e->disc_src = ~0U;
   e->disc_const_ok = false;
   return true;
}

/*
 * 2026-12-02: fragment depth feedback (gl_FragDepth; G4P_NODEPTHF=1: off). Confirmed 2026-12-07 in the A8 corpus
 * (var/gpu-cap/gfx-usc.jsonl, Apple's B-depthout fragment program: `04 21 04 00` = `2104 0004`, the depth from r2).
 * Originally not seen in an A8 capture; the A8's
 * discard is `6004` (bytes 04 60, r0 implied), Apple's A9 discard with a source `04 61 h 00` and its depth feedback
 * `04 21 h 00` (h = the source's half index: brkosebay's g5p_usc_depth_feedback / g5p_usc_discard, MIT). Taken here
 * as the same word on the A8: `2104 00h`. With a discard in the same program: refused (one feedback only). On the phone
 * (2026-12-02) GLES3 shaders.fragdepth 3 -> 15 / 17 (left: compare.const, write.const).
 */
static bool enc_depthf_group(struct apple_enc *e, pco_igrp *igrp)
{
   const pco_instr *be = igrp->instrs[PCO_OP_PHASE_BACKEND];
   if (!e->fs || !be || be->op != PCO_OP_DEPTHF)
      return false;
   /* the depth arrives routed through the group's s0 (`s0 = rN, is0 = s0 ... depthf drc0, w0`) */
   unsigned r = hw_reg(e, group_src(igrp, be->src[1]));
   if (r == ~0U)
      r = hw_reg(e, igrp->srcs.s[0]);
   /*
    * 2026-12-07: a constant depth (`s0 = sc64`: gl_FragDepth = 1.0 / 0.0, Vulkan depth.out_of_range and the
    * renderpass depth / stencil resolve passes, GLES3 fragdepth write.const / compare.const): into a scratch register
    * first. G4P_NODEPTHFCONST=1: refused as before.
    */
   uint32_t kv;
   if (r == ~0U && !getenv("G4P_NODEPTHFCONST")) {
      const pco_ref ks = pco_ref_is_reg(group_src(igrp, be->src[1])) ? group_src(igrp, be->src[1]) : igrp->srcs.s[0];
      if (pco_ref_is_reg(ks) && pco_ref_get_reg_class(ks) == PCO_REG_CLASS_CONST && !ref_has_mods(ks) &&
          pco_const_reg_value(pco_ref_get_reg_index(ks), &kv)) {
         const unsigned t = new_scratch(e);
         if (t <= APPLE_MAX_REG) {
            enc_mov_imm(e, reg_word(e, t), kv);
            e->max_temp = MAX2(e->max_temp, t + 1);
            r = t;
         }
      }
   }
   if (getenv("G4P_NODEPTHF") || r > APPLE_MAX_REG || e->disc_src != ~0U || e->disc_const_ok ||
       pco_instr_get_exec_cnd(be) != PCO_EXEC_CND_E1_ZX) {
      unsupported(e, "depthf", PCO_OP_DEPTHF);
      return true;
   }
   EMIT(e, 0x2104, (uint16_t)(2 * r));
   return true;
}

/*
 * 9.69: a group of two moves (p0: mbyp ft0 = s0; p1: mbyp ft1 = s3; w0, w1 routed from is4 / is5, default ft0 / ft1):
 * both moves, each into its own destination, both sources read before either write (a swap: the second source
 * through a scratch register). The generic move path used w0 for both and dropped the second as a move onto itself
 * (found by tools/g4pisa/a8diff.py: GLES3 shaders.random.basic_expression.combined.42 r2 <-> r3).
 */
static bool enc_dual_move_group(struct apple_enc *e, pco_igrp *igrp)
{
   const pco_instr *m0 = igrp->instrs[PCO_OP_PHASE_0], *m1 = igrp->instrs[PCO_OP_PHASE_1];
   if (!m0 || !m1 || m0->op != PCO_OP_MBYP || m1->op != PCO_OP_MBYP || igrp->hdr.end || igrp->hdr.rpt > 1 ||
       getenv("G4P_NODUALMOVE"))
      return false;
   for (unsigned p = PCO_OP_PHASE_1 + 1; p < _PCO_OP_PHASE_COUNT; p++)
      if (igrp->instrs[p])
         return false;
   pco_ref src[2];
   for (unsigned w = 0; w < 2; w++) {
      if (pco_ref_is_null(igrp->dests.w[w]))
         return false;
      pco_ref sel = igrp->iss.is[4 + w];
      const enum pco_io ft = pco_ref_is_io(sel) ? pco_ref_get_io(sel) : (w ? PCO_IO_FT1 : PCO_IO_FT0);
      if (ft == PCO_IO_FT0)
         src[w] = group_src(igrp, m0->src[0]);
      else if (ft == PCO_IO_FT1)
         src[w] = group_src(igrp, m1->src[0]);
      else
         return false;
   }
   const uint16_t d0 = dst_word(e, igrp->dests.w[0]), d1 = dst_word(e, igrp->dests.w[1]);
   if (!d0 || !d1)
      return false;
   /* the second source is overwritten by the first move: read it first */
   if (pco_ref_is_reg(src[1]) && pco_ref_is_reg(igrp->dests.w[0]) &&
       pco_ref_get_reg_class(src[1]) == pco_ref_get_reg_class(igrp->dests.w[0]) &&
       hw_reg(e, src[1]) != ~0U && hw_reg(e, src[1]) == hw_reg(e, igrp->dests.w[0])) {
      const unsigned t = new_scratch(e);
      if (e->failed || !enc_move(e, reg_word(e, t), src[1]) || !enc_move(e, d0, src[0]))
         return false;
      enc_alu2(e, d1, t, t, ALU_OR); /* d1 = the saved second source */
      return !e->failed;
   }
   return enc_move(e, d0, src[0]) && enc_move(e, d1, src[1]);
}

static void enc_jump_back(struct apple_enc *e, unsigned start);

/*
 * Threadgroup-memory address scale: the doublings of a word index. Ours: the byte offset (index * 4, 2). Apple's
 * compiler addresses in 16-bit units (iOS 2026-11-30, c30-a4-tgatomic: (U2 + 4 * (l & 3)) >> 1 into the address
 * half; xtra-cs-tgaddr: 2 * index + base), so ours touches twice the memory Apple's does (the same words for every
 * access of a program, so results agree while the allocation holds). G4P_SHMX2=1: Apple's scale (index * 2);
 * G4P_SHMDW=1: the index itself (probe).
 * 2026-12-02: Apple's scale is the default. The byte scale ran past the allocation (the threadgroup memory the kick
 * sizes from the shared words, usc_common_size): on the phone a 32-word probe (t[l] = 5 l + 1; barrier;
 * o[l] = t[(l + 19) % 32]) read garbage for the words t[24..31] by default, all 32 right with G4P_SHMX2=1, and
 * memory_model write_after_read ... payload_local.image.guard_nonlocal.workgroup hung by default, passed with it.
 * Every threadgroup access (load, store, the LL / SC atomics) takes its address from here. G4P_SHMX4=1: the byte
 * scale as before.
 */
static unsigned shm_doublings(void)
{
   return getenv("G4P_SHMDW") ? 0 : getenv("G4P_SHMX4") ? 2 : 1;
}

/* whether a shader holds a shared-memory atomic group (pco's iadd32 / xchg / cmpxchg / min / max / logical .atomic) */
static bool shader_has_shared_atomic(pco_shader *shader)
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
 * 2026-12-01: the register holding an index register's value (idx_val: a scratch copy made by the group that wrote
 * the index register) is the group's first scratch register again in the group that uses it (scratch restarts at
 * cs_scratch every group): the address computation's `mov a, off` overwrote it, so every computed shared offset
 * was off * 4 (a8diff, VK compute with s[j] at a computed j). Keep scratch allocation of this group above it.
 */
static void shm_keep_idx(struct apple_enc *e, pco_ref m)
{
   if (!pco_ref_is_idx_reg(m) || getenv("G4P_NOSHMIDXKEEP"))
      return;
   const unsigned ir = e->idx_val[m.idx_reg.num & 1];
   if (ir && ir - 1 >= e->nscratch && ir - 1 <= APPLE_MAX_REG) {
      e->nscratch = ir;
      e->max_temp = MAX2(e->max_temp, ir);
   }
}

/*
 * A threadgroup-memory byte offset in a fresh scratch register for a shared (coefficient) reference: cf<n> or
 * cf<idx + n>, as the shared load / store (PCO_OP_MBYP) computes it. ~0 when not encodable.
 */
static unsigned enc_shm_addr(struct apple_enc *e, pco_ref m)
{
   const unsigned sh0 = e->shader->data.cs.shmem.start;
   const bool ix = pco_ref_is_idx_reg(m);
   const unsigned off = ix ? m.idx_reg.offset : pco_ref_get_reg_index(m);
   const unsigned ir = ix ? e->idx_val[m.idx_reg.num & 1] : 0;

   if (off < sh0 || (ix && !ir))
      return ~0U;
   const unsigned a = new_scratch(e);
   if (e->failed || a > APPLE_MAX_REG)
      return ~0U;
   enc_mov_imm(e, REG(a), off - sh0);
   if (ix)
      enc_alu2(e, REG(a), a, ir - 1, ALU_IADD);
   for (unsigned k = 0; k < shm_doublings(); k++)
      enc_alu2(e, REG(a), a, a, ALU_IADD);
   return a;
}

static bool is_shm_ref(struct apple_enc *e, pco_ref r)
{
   return (pco_ref_is_reg(r) || pco_ref_is_idx_reg(r)) && pco_ref_get_reg_class(r) == PCO_REG_CLASS_COEFF &&
          e->shader->data.cs.shmem.count;
}

/*
 * 2026-12-01: a 32-bit threadgroup (shared) memory atomic in compute, Apple's A8 form (iOS capture
 * gfx-20261130-105349, c30-a4-tgatomic-{add,min,max,xchg,cmpxchg}-*, all correct on iOS): a load-linked /
 * store-conditional retry loop on the threadgroup-memory access words.
 *    push    21c8 m m 86d0                                (a loop level)
 *    L: LL   1515 (0x0500 | 2 o) (0x4000 | h)   024d      (o = [h], h = the address half register; 0x4000 exclusive)
 *    op      n = f(o, value)                              (iadd / and / or / xor / umin.. / select)
 *    SC      1514 (0x0500 | 2 n) (0xc000 | h)             (store n to [h] if the reservation holds; 0x8000 store)
 *            042f                                         (Apple's word after every SC: the SC outcome -> predicate)
 *            21c8 m m a6d7                                (the lanes whose SC took leave the loop)
 *            004d
 *    jump back to L while any lane is active (0101), pop 21c8 m m 86d2.
 * The address is the same half-register offset our shared load / store use (h = 2 a: the low half of a, which holds
 * the byte offset). Apple also spins a lane-dependent back-off (counter, `000f`, up to 64 rounds) between attempts:
 * left out (progress needs only one SC per address per round); G4P_NOTGATOM=1: refused as before.
 * pco's group layouts (pco_map.py): old value -> the TEMP destination, memory -> the COEFF destination / source.
 */
static bool enc_shared_atomic_group(struct apple_enc *e, pco_igrp *igrp)
{
   const pco_instr *p0 = igrp->instrs[PCO_OP_PHASE_0], *p1 = igrp->instrs[PCO_OP_PHASE_1];
   const pco_instr *tst = igrp->instrs[PCO_OP_PHASE_2_TST];
   enum { A_ADD, A_AND, A_OR, A_XOR, A_XCHG, A_UMIN, A_UMAX, A_IMIN, A_IMAX, A_CMPXCHG } kind;
   pco_ref vref = pco_ref_null(), sref = pco_ref_null(), shm = pco_ref_null(), dref = pco_ref_null();

   if (!e->cs || !e->cs_frame || getenv("G4P_NOTGATOM") || igrp->hdr.rpt > 1 || igrp->hdr.end || !p0)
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
      vref = group_src(igrp, p0->src[2]);
   } else if (p0->op == PCO_OP_BBYP0S1 && p1 && p1->op == PCO_OP_LOGICAL) {
      switch (pco_instr_get_mod(p1, PCO_OP_MOD_LOGIOP)) {
      case PCO_LOGIOP_AND: kind = A_AND; break;
      case PCO_LOGIOP_OR: kind = A_OR; break;
      case PCO_LOGIOP_XOR: kind = A_XOR; break;
      default: return false;
      }
      vref = group_src(igrp, p1->src[3]);
   } else if (p0->op == PCO_OP_MBYP && tst && tst->op == PCO_OP_TST) {
      const bool s = pco_instr_get_mod(tst, PCO_OP_MOD_TST_TYPE_MAIN) == PCO_TST_TYPE_MAIN_S32;
      if (!s && pco_instr_get_mod(tst, PCO_OP_MOD_TST_TYPE_MAIN) != PCO_TST_TYPE_MAIN_U32)
         return false;
      switch (pco_instr_get_mod(tst, PCO_OP_MOD_TST_OP_MAIN)) {
      case PCO_TST_OP_MAIN_LESS: kind = s ? A_IMIN : A_UMIN; break;
      case PCO_TST_OP_MAIN_GREATER: kind = s ? A_IMAX : A_UMAX; break;
      case PCO_TST_OP_MAIN_EQUAL: kind = A_CMPXCHG; sref = igrp->srcs.s[1]; break;
      default: return false;
      }
      vref = group_src(igrp, p0->src[0]);
   } else if (p0->op == PCO_OP_MBYP && p1 && p1->op == PCO_OP_MBYP && !tst) {
      kind = A_XCHG;
      vref = group_src(igrp, p0->src[0]);
   } else {
      return false;
   }

   const unsigned m = e->cs_scratch - 1;
   shm_keep_idx(e, shm);
   const unsigned v = int_src(e, vref);
   const unsigned sw = kind == A_CMPXCHG ? int_src(e, sref) : 0;
   const unsigned a = enc_shm_addr(e, shm);
   const unsigned o = new_scratch(e), n = new_scratch(e);
   unsigned t = ~0U, ones = ~0U;
   if (kind == A_CMPXCHG) {
      t = new_scratch(e);
      ones = new_scratch(e);
   }
   const unsigned d = pco_ref_is_null(dref) ? ~0U : hw_reg(e, dref);
   if (e->failed || v > APPLE_MAX_REG || sw > APPLE_MAX_REG || a > APPLE_MAX_REG || o > APPLE_MAX_REG ||
       n > APPLE_MAX_REG || (kind == A_CMPXCHG && (t > APPLE_MAX_REG || ones > APPLE_MAX_REG)) ||
       (d != ~0U && d > APPLE_MAX_REG))
      return false;
   if (kind == A_CMPXCHG)
      enc_mov_imm(e, REG(ones), 0xffffffffu);

   EMIT(e, 0x21c8, REG(m), (uint16_t)(0x0100 | m << 2), 0x86d0);
   const unsigned start = enc_halfwords(e);
   EMIT(e, 0x1515, (uint16_t)(0x0500 | 2 * o), (uint16_t)(0x4000 | 2 * a), 0x024d);
   switch (kind) {
   case A_ADD: enc_alu2(e, REG(n), o, v, ALU_IADD); break;
   case A_AND: enc_alu2(e, REG(n), o, v, ALU_AND); break;
   case A_OR: enc_alu2(e, REG(n), o, v, ALU_OR); break;
   case A_XOR: enc_alu2(e, REG(n), o, v, ALU_XOR); break;
   case A_XCHG: enc_alu2(e, REG(n), v, v, ALU_OR); break;
   case A_UMIN:
   case A_UMAX:
   case A_IMIN:
   case A_IMAX: {
      /* Apple: `3199 n (o | v) 21b2 0008` (umin; umax 21b3), the signed pair 21ba / 21bb (enc_minmax_group) */
      static const uint16_t mm[] = { [A_UMIN] = 0x21b2, [A_UMAX] = 0x21b3, [A_IMIN] = 0x21ba, [A_IMAX] = 0x21bb };
      EMIT(e, 0x3199, REG(n), (uint16_t)(o << 2 | (0x01 | v << 2) << 8), mm[kind], 0x0008);
      break;
   }
   case A_CMPXCHG:
      /*
       * n = o == cmp ? swap : o, branch-free from proven ops (Apple's one-word select `399a n (cmp | o) swap 20bd` is
       * not used): t = min_u(o ^ cmp, 1) - 1 (all ones where equal), n = o ^ ((o ^ swap) & t). The SC runs for every
       * lane (a strong compare-exchange, as Apple's).
       */
      enc_alu2(e, REG(t), o, v, ALU_XOR);
      enc_mov_imm(e, REG(n), 1);
      EMIT(e, 0x3199, REG(t), (uint16_t)(t << 2 | (0x01 | n << 2) << 8), 0x21b2, 0x0008);
      enc_alu2(e, REG(t), t, ones, ALU_IADD);
      enc_alu2(e, REG(n), o, sw, ALU_XOR);
      enc_alu2(e, REG(n), n, t, ALU_AND);
      enc_alu2(e, REG(n), n, o, ALU_XOR);
      break;
   }
   EMIT(e, 0x1514, (uint16_t)(0x0500 | 2 * n), (uint16_t)(0xc000 | 2 * a));
   EMIT(e, 0x042f);
   EMIT(e, 0x21c8, REG(m), (uint16_t)(0x0100 | m << 2), 0xa6d7);
   EMIT(e, 0x004d);
   enc_jump_back(e, start);
   EMIT(e, 0x21c8, REG(m), (uint16_t)(0x0100 | m << 2), 0x86d2);
   if (d != ~0U) {
      enc_alu2(e, REG(d), o, o, ALU_OR);
      e->max_temp = MAX2(e->max_temp, d + 1);
   }
   e->kmask = 0;
   return !e->failed;
}

/* the Apple workgroup-barrier markers (pco_nir_sync.c: a mutex op of the barrier id) in a shader */
static unsigned shader_tgbarriers(pco_shader *shader)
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

/* a jump with a condition word (0x0100 always, 0x0101 any active, 0x0120 / 0x0121 / 0x0161 Apple's barrier forms), offset in bytes from the jump */
static void enc_jump_word(struct apple_enc *e, uint16_t cond, int32_t off)
{
   EMIT(e, cond, (uint16_t)((off & 0xfe) | ((off >> 8) & 1) | 0x100 | (off & 0xfe00)),
        (uint16_t)(((off >> 16) & 0xff) | ((off >> 24) & 0x7f) << 9));
}

static void enc_jump_patch(struct apple_enc *e, unsigned at, int32_t off)
{
   uint16_t *w = (uint16_t *)e->buf->data + at;
   w[1] = (uint16_t)((off & 0xfe) | ((off >> 8) & 1) | 0x100 | (off & 0xfe00));
   w[2] = (uint16_t)(((off >> 16) & 0xff) | ((off >> 24) & 0x7f) << 9);
}

/*
 * 2026-12-02: Apple's A8 workgroup barrier (G4P_TGBARRIER=1), word for word from Apple's compiler output (iOS capture
 * gfx-20261130-105349: c30-a3-barrier-32 / -256 and reduce-64 / -256 (two barriers, one in a loop), xtra-cs-barrier64
 * / 128, every tgatomic kernel; the same structure as brkosebay's A9 g5p_barrier.h, MIT, whose word formulas these are).
 * The barrier word is a 32-bit word in the common store (the `1516` load family, address in 16-bit units; `1516 0004`
 * reads the workgroup ID the kick DOUTWs there): low half the tasks arrived, high half the generation. iOS's kick for
 * these kernels DOUTWs a 64-bit zero into common dwords 0..1 (data 0x90000002) instead of the workgroup ID
 * (pvr_compute_update_kernel_apple, pco_cs_data.apple_tgbar_kick). One lane per task (0182: lane == 0) arrives:
 *         (T = tasks - 1: Apple loads it from a driver uniform, `0d16 8106 0008`; here an immediate)
 *         1181 (0101 | T << 9) 0120 a5bd 0070          T == 0?
 *         0120 -> skip                                 (one task: nothing to wait for)
 *         0182 0101 0120 0121 0110 a1bd 00b0           lane == 0
 *         21c8 m m 86d1                                push
 *   LL:   1516 (0100 | 2r) (4000 | a)  004d            r = [a], load-linked
 *         398a (0300 | 2r) (017f | T << 9) 71fe (0100 | r << 2) 3fbd 0058   r.lo == T ? 0xffff : r.lo
 *         1189 (0300 | 2r) (0103 | r << 10) 0120 0ea1  r += 1 (the last: count 0, generation + 1)
 *         21a8 (0300 | 2r + 1) (0102 | r << 2) 06c5
 *         1516 (0100 | 2r) (c000 | a)  004d            store-conditional
 *         0161 -> LL                                   (the SC failed)
 *         1181 (0101 | r << 10) 0120 a5bd 0070         r.lo == 0: the last to arrive
 *         (N << 11) | 042f                             wake the tasks sleeping on barrier N
 *         0120 -> pop
 *   spin: (N << 11) | 000f                             sleep on barrier N
 *         0d16 (0100 | T) (a + 1)  004d                T = the generation (16-bit load of the high half)
 *         3181 (0100 | T << 9 | (2r + 1) << 1) acbd    still the old one?
 *         0121 -> spin
 *   pop:  21c8 m m 86d2
 *   skip: 004d
 * N: Apple numbers a program's barriers down to 1, wrapping in 1..15 (brkosebay, A9 b30..b70; A8 reduce-256: 2, 1).
 * T and r are two scratch registers (T, r: 16-bit register halves in the formulas). a: the barrier word's half index
 * (0 for kick form 1, 4 = dword 2 for form 2, Apple's xtra-cs-tgaddr / corpus tgmem address).
 */
static bool enc_tgbarrier(struct apple_enc *e)
{
   const unsigned tasks = e->shader->data.cs.apple_tgbar_tasks, form = e->shader->data.cs.apple_tgbar_kick;
   const unsigned m = e->cs_scratch - 1;

   if (!e->cs || !e->cs_frame || !tasks || tasks > 32 || (form != 1 && form != 2))
      return false;
   if (tasks == 1) /* not reached (pco removes barriers of one task), but harmless: lanes of a task run together */
      return true;
   if (getenv("G4P_TGBARPROBE")) {
      /*
       * 2026-12-02: a probe that cannot hang (no loop, no sleep): lane 0 of each task makes one LL / SC arrival on
       * the barrier word, then reads the word back (plain 1516 load, as Apple's msread kernel), and stores what it
       * saw into the program's threadgroup memory at index lid (the LL value), lid + 1 (the value read right after
       * the SC) and lid + 2 (read again after G4P_TGBARPROBE more reads: did the other task arrive meanwhile?),
       * lid = its local index (32 x task). The shader reads them back after the "barrier" (cs-v3 bartrace.comp).
       */
      const unsigned pr = new_scratch(e), ps = new_scratch(e), pq = new_scratch(e), px = new_scratch(e),
                     py = new_scratch(e);
      const unsigned a = form == 2 ? 4 : 0;
      if (e->failed || py > APPLE_MAX_REG)
         return false;
      EMIT(e, 0x004d);
      EMIT(e, 0x0182, 0x0101, 0x0120, 0x0121, 0x0110, 0xa1bd, 0x00b0);
      EMIT(e, 0x21c8, REG(m), (uint16_t)(0x0100 | m << 2), 0x86d1);
      EMIT(e, 0x1516, (uint16_t)(0x0100 | 2 * pr), (uint16_t)(0x4000 | a));
      EMIT(e, 0x004d);
      enc_alu2(e, REG(ps), pr, pr, ALU_OR);
      EMIT(e, 0x1189, (uint16_t)(0x0300 | 2 * pr), (uint16_t)(0x0103 | pr << 10), 0x0120, 0x0ea1);
      EMIT(e, 0x1516, (uint16_t)(0x0100 | 2 * pr), (uint16_t)(0xc000 | a));
      EMIT(e, 0x004d);
      EMIT(e, 0x1516, (uint16_t)(0x0100 | 2 * pq), (uint16_t)a);
      EMIT(e, 0x004d);
      enc_alu2(e, REG(px), CS_LID, CS_LID, ALU_OR);
      if (!getenv("G4P_TGBARNORESV")) { /* cs-v4: the shader's t[] starts after the reserved words (pco_nir_sync.c) */
         enc_mov_imm(e, REG(py), form == 2 ? 4 : 2);
         enc_alu2(e, REG(px), px, py, ALU_IADD);
      }
      for (unsigned k = 0; k < shm_doublings(); k++)
         enc_alu2(e, REG(px), px, px, ALU_IADD);
      EMIT(e, 0x1514, (uint16_t)(0x0500 | 2 * ps), (uint16_t)(0x8000 | 2 * px), 0x004d);
      enc_mov_imm(e, REG(py), 1u << shm_doublings());
      enc_alu2(e, REG(px), px, py, ALU_IADD);
      EMIT(e, 0x1514, (uint16_t)(0x0500 | 2 * pq), (uint16_t)(0x8000 | 2 * px), 0x004d);
      /* then G4P_TGBARPROBE more plain reads in a row (no branch), the last one stored at lid + 2 */
      const unsigned nrd = MIN2((unsigned)atoi(getenv("G4P_TGBARPROBE")), 512);
      for (unsigned k = 0; k < nrd; k++) {
         EMIT(e, 0x1516, (uint16_t)(0x0100 | 2 * pq), (uint16_t)a);
         EMIT(e, 0x004d);
      }
      enc_alu2(e, REG(px), px, py, ALU_IADD);
      EMIT(e, 0x1514, (uint16_t)(0x0500 | 2 * pq), (uint16_t)(0x8000 | 2 * px), 0x004d);
      EMIT(e, 0x21c8, REG(m), (uint16_t)(0x0100 | m << 2), 0x86d2);
      e->kmask = 0;
      return !e->failed;
   }
   const unsigned rl = new_scratch(e), tl = new_scratch(e);
   if (e->failed || rl > APPLE_MAX_REG || tl > APPLE_MAX_REG)
      return false;
   const unsigned rem = e->tgbar_left ? e->tgbar_left-- : 1;
   const unsigned N = ((rem - 1) % 15) + 1;
   const unsigned T = 2 * tl, r = rl, a = form == 2 ? 4 : 0;

   EMIT(e, 0x004d);
   enc_mov_imm(e, REG(tl), tasks - 1);
   EMIT(e, 0x1181, (uint16_t)(0x0101 | T << 9), 0x0120, 0xa5bd, 0x0070);
   const unsigned skip = enc_halfwords(e);
   enc_jump_word(e, 0x0120, 0);
   EMIT(e, 0x0182, 0x0101, 0x0120, 0x0121, 0x0110, 0xa1bd, 0x00b0);
   EMIT(e, 0x21c8, REG(m), (uint16_t)(0x0100 | m << 2), 0x86d1);
   const unsigned ll = enc_halfwords(e);
   EMIT(e, 0x1516, (uint16_t)(0x0100 | 2 * r), (uint16_t)(0x4000 | a));
   EMIT(e, 0x004d);
   EMIT(e, 0x398a, (uint16_t)(0x0300 | 2 * r), (uint16_t)(0x017f | T << 9), 0x71fe, (uint16_t)(0x0100 | r << 2), 0x3fbd,
        0x0058);
   EMIT(e, 0x1189, (uint16_t)(0x0300 | 2 * r), (uint16_t)(0x0103 | r << 10), 0x0120, 0x0ea1);
   EMIT(e, 0x21a8, (uint16_t)(0x0300 | (2 * r + 1)), (uint16_t)(0x0102 | r << 2), 0x06c5);
   EMIT(e, 0x1516, (uint16_t)(0x0100 | 2 * r), (uint16_t)(0xc000 | a));
   EMIT(e, 0x004d);
   enc_jump_word(e, 0x0161, 2 * ((int32_t)ll - (int32_t)enc_halfwords(e)));
   EMIT(e, 0x1181, (uint16_t)(0x0101 | r << 10), 0x0120, 0xa5bd, 0x0070);
   EMIT(e, (uint16_t)(N << 11 | 0x042f));
   const unsigned last = enc_halfwords(e);
   enc_jump_word(e, 0x0120, 0);
   const unsigned spin = enc_halfwords(e);
   EMIT(e, (uint16_t)(N << 11 | 0x000f));
   EMIT(e, 0x0d16, (uint16_t)(0x0100 | T), (uint16_t)(a + 1));
   EMIT(e, 0x004d);
   EMIT(e, 0x3181, (uint16_t)(0x0100 | T << 9 | (2 * r + 1) << 1), 0xacbd);
   enc_jump_word(e, 0x0121, 2 * ((int32_t)spin - (int32_t)enc_halfwords(e)));
   const unsigned pop = enc_halfwords(e);
   enc_jump_patch(e, last, 2 * ((int32_t)pop - (int32_t)last));
   EMIT(e, 0x21c8, REG(m), (uint16_t)(0x0100 | m << 2), 0x86d2);
   enc_jump_patch(e, skip, 2 * ((int32_t)enc_halfwords(e) - (int32_t)skip));
   EMIT(e, 0x004d);
   e->kmask = 0;
   return !e->failed;
}

static void enc_igrp_ops(struct apple_enc *e, pco_igrp *igrp, unsigned scratch)
{
   /* scratch registers live within a group: every group starts from the first one (compute: 9.31; others: 9.53) */
   e->nscratch = e->cs ? e->cs_scratch : e->grp_scratch;
   e->cur_igrp = igrp;
   e->reload_taken = 0;
   if (igrp->hdr.atom && e->cs && !getenv("G4P_NOTGATOM")) { /* shared-memory atomics (2026-12-01) */
      if (!enc_shared_atomic_group(e, igrp))
         unsupported(e, "shared atomic", igrp->instrs[PCO_OP_PHASE_0] ? igrp->instrs[PCO_OP_PHASE_0]->op : 0);
      return;
   }
   if (enc_discard_group(e, igrp) || enc_depthf_group(e, igrp) || enc_minmax_group(e, igrp) || enc_movc_group(e, igrp) || enc_dual_move_group(e, igrp))
      return;
   if (igrp->instrs[PCO_OP_PHASE_2_MOV] && igrp->instrs[PCO_OP_PHASE_2_MOV]->op == PCO_OP_MOVC && getenv("G4P_WSIDBG"))
      mesa_loge("pco/apple: select not encoded: fs %d fs_mask %u nscratch %u grp_scratch %u dst %04x", e->fs,
                e->fs_mask, e->nscratch, e->grp_scratch, dst_word(e, igrp->dests.w[0]));
   if (igrp->instrs[PCO_OP_PHASE_2_MOV] && igrp->instrs[PCO_OP_PHASE_2_MOV]->op == PCO_OP_MOVC && getenv("G4P_SELDBG")) {
      const pco_instr *tt = igrp->instrs[PCO_OP_PHASE_2_TST], *mm = igrp->instrs[PCO_OP_PHASE_2_MOV];
      for (unsigned ph = 0; ph < _PCO_OP_PHASE_COUNT; ph++)
         if (igrp->instrs[ph])
            mesa_loge("  phase %u op %u", ph, igrp->instrs[ph]->op);
      if (tt)
         mesa_loge("  tst type %u cond %u", pco_instr_get_mod(tt, PCO_OP_MOD_TST_TYPE_MAIN),
                   pco_instr_get_mod(tt, PCO_OP_MOD_TST_OP_MAIN));
      for (unsigned i = 0; i < 3 && mm; i++) {
         const pco_ref q = group_src(igrp, mm->src[i]);
         mesa_loge("  movc src%u: reg %d class %d idx %u io %d", i, pco_ref_is_reg(q),
                   pco_ref_is_reg(q) ? (int)pco_ref_get_reg_class(q) : -1, pco_ref_is_reg(q) ? pco_ref_get_reg_index(q) : 0,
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
         /* the group's single main-phase move: s0 -> w0 */
         if (e->cs && e->mem_slots) { /* 2026-12-01: a spill to / reload from a home in memory */
            const pco_ref msr = group_src(igrp, instr->src[0]), mdr = igrp->dests.w[0];
            const unsigned ms = mem_home(e, msr), md = mem_home(e, mdr);
            if (ms != ~0U || md != ~0U) {
               if (!enc_mem_home(e, igrp, ms, md, msr, mdr))
                  return;
               break;
            }
         }
         /*
          * on by default (G4P_NOSHM=1: off); before the 2026-11-27 capture the address was ignored (every lane hit one word: the corpus
          * kernel's `0d16 8106 000e` after its store, or an addressing bit, is still missing)
          */
         if (e->cs && !getenv("G4P_NOSHM") && (p == PCO_OP_PHASE_0 || p == PCO_OP_PHASE_1) && igrp->hdr.rpt <= 1 &&
             !igrp->hdr.end) {
            const pco_ref sr = group_src(igrp, instr->src[0]), dr = igrp->dests.w[0];
            const unsigned sh0 = e->shader->data.cs.shmem.start, shn = e->shader->data.cs.shmem.count;
            /*
             * 9.69: shared memory. pco keeps it in coefficient registers (cf<start>.. , indexed as cf<n>[idx0]);
             * the A8 has threadgroup memory (iOS corpus tgmem): store `1514 (0x0500 | 2 d) (0x8001 | 2 a)`, load
             * `1515 (0x0500 | 2 d) (2 a) 024d`, a = the byte offset. An index register's value is remembered.
             * The address operand is a 16-bit register, bit 0 the high half (iOS capture 2026-11-27, xtra-cs-tgaddr:
             * the store offset in r5.hi as 0x800b, the load offset in r5 as 0x000a): ours is the low half of a
             * 32-bit offset, 0x8000 | 2 a (0x8001 named the high half, 0 for every lane: "one word")
             */
            const bool to_idx = (pco_ref_is_reg(dr) || pco_ref_is_idx_reg(dr)) && dr.reg_class == PCO_REG_CLASS_INDEX;
            const unsigned idx_n = pco_ref_is_idx_reg(dr) ? dr.idx_reg.num : to_idx ? pco_ref_get_reg_index(dr) : 0;
            if (to_idx && idx_n < 2) {
               const unsigned r = int_src(e, sr);
               if (r == ~0U || r > APPLE_MAX_REG) {
                  unsupported(e, "index register source", instr->op);
                  return;
               }
               /* a private copy: the source register may be reused before the access */
               const unsigned c = new_scratch(e);
               enc_alu2(e, REG(c), r, r, ALU_OR);
               e->idx_val[idx_n] = c + 1;
               break;
            }
            const bool st = pco_ref_get_reg_class(dr) == PCO_REG_CLASS_COEFF &&
                            (pco_ref_is_idx_reg(dr) || pco_ref_is_reg(dr));
            const bool ld = pco_ref_get_reg_class(sr) == PCO_REG_CLASS_COEFF &&
                            (pco_ref_is_idx_reg(sr) ||
                             (pco_ref_is_reg(sr) && pco_ref_get_reg_index(sr) >= sh0 &&
                              pco_ref_get_reg_index(sr) < sh0 + shn));
            if ((st || ld) && shn) {
               const pco_ref m = st ? dr : sr;
               const bool ix = pco_ref_is_idx_reg(m);
               const unsigned off = ix ? m.idx_reg.offset : pco_ref_get_reg_index(m);
               const unsigned ir = ix ? e->idx_val[m.idx_reg.num & 1] : 0;
               if (off < sh0 || (ix && !ir)) {
                  unsupported(e, "shared memory access", instr->op);
                  return;
               }
               shm_keep_idx(e, m);
               const unsigned a = new_scratch(e);
               enc_mov_imm(e, REG(a), off - sh0);
               if (ix)
                  enc_alu2(e, REG(a), a, ir - 1, ALU_IADD);
               for (unsigned k = 0; k < shm_doublings(); k++)
                  enc_alu2(e, REG(a), a, a, ALU_IADD);
               unsigned aw = a;
               if (getenv("G4P_SHMR4")) { /* experiment: the corpus words with the address in r4 */
                  enc_alu2(e, REG(4), a, a, ALU_OR);
                  aw = 4;
               }
               if (st) {
                  const unsigned dv = int_src(e, sr);
                  if (dv == ~0U || dv > APPLE_MAX_REG) {
                     unsupported(e, "shared store data", instr->op);
                     return;
                  }
                  EMIT(e, 0x1514, (uint16_t)(0x0500 | 2 * dv),
                       (uint16_t)(0x8000 | 2 * aw | (getenv("G4P_SHMHI") ? 1 : 0)), 0x004d);
               } else {
                  const unsigned d = hw_reg(e, dr);
                  if (d == ~0U || d > APPLE_MAX_REG) {
                     unsupported(e, "shared load destination", instr->op);
                     return;
                  }
                  e->max_temp = MAX2(e->max_temp, d + 1);
                  EMIT(e, 0x1515, (uint16_t)(0x0500 | 2 * d),
                       (uint16_t)(getenv("G4P_SHMFMTL") ? (0x0001 | aw << 2) : (2 * aw)), 0x024d);
               }
               if (e->failed)
                  return;
               break;
            }
         }
         const uint16_t dst = dst_word(e, igrp->dests.w[0]);
         {
            /* a negated / absolute move: the f32 move with its modifier bits (9.53) straight into the destination */
            const pco_ref ms = group_src(igrp, instr->src[0]);
            if (p == PCO_OP_PHASE_0 && dst && igrp->hdr.rpt <= 1 && pco_ref_is_reg(ms) && (ms.neg || ms.abs) &&
                !ms.flr && !ms.oneminus && !ms.clamp && (!ms.elem || ms.elem == 0xf)) {
               pco_ref base = ms;
               base.neg = base.abs = false;
               const unsigned r = src_to_reg(e, base, e->nscratch);
               if (r <= APPLE_MAX_REG) {
                  EMIT(e, e->fs ? 0x0199 : 0x1199, dst, (uint16_t)(0x01 | (0x01 | r << 2) << 8), 0x01a0,
                       (uint16_t)(0x0944 | (ms.neg ? 0x8000 : 0)), (uint16_t)(0x0070 | (ms.abs ? 0x8000 : 0)));
                  if (igrp->hdr.end && e->shader->stage == MESA_SHADER_FRAGMENT)
                     EMIT(e, e->emit_word, 0x0900, 0x8200, 0x8000);
                  else if (igrp->hdr.end)
                     unsupported(e, "end on a move", instr->op);
                  break;
               }
            }
         }
         if (igrp->hdr.rpt > 1 && p == PCO_OP_PHASE_0 && !igrp->hdr.end) {
            /* a repeated move (shared uniform-buffer words, 9.60): one move per word */
            const pco_ref s0 = group_src(igrp, instr->src[0]), d0 = igrp->dests.w[0];
            bool ok = pco_ref_is_reg(s0) && pco_ref_is_reg(d0) && !ref_has_mods(s0);
            for (unsigned r = 0; ok && r < igrp->hdr.rpt; r++) {
               const uint16_t dw = dst_word(e, pco_ref_offset(pco_ref_chans(d0, 1), r));
               ok = dw && enc_move(e, dw, pco_ref_offset(pco_ref_chans(s0, 1), r));
            }
            if (!ok) {
               unsupported(e, "mbyp repeat", instr->op);
               return;
            }
            break;
         }
         {
            /* a move onto itself (seen in phase 1, 9.63): nothing */
            const pco_ref sr = group_src(igrp, instr->src[0]), dr = igrp->dests.w[0];
            if (pco_ref_is_reg(sr) && pco_ref_is_reg(dr) && !ref_has_mods(sr) && hw_reg(e, sr) != ~0U &&
                hw_reg(e, sr) == hw_reg(e, dr) && pco_ref_get_reg_class(sr) == pco_ref_get_reg_class(dr) &&
                !igrp->hdr.end)
               break;
         }
         /* phase 1 moves encode as phase 0 ones (the groups' phases do not change a lone move, 9.63) */
         if ((p != PCO_OP_PHASE_0 && p != PCO_OP_PHASE_1) || !dst ||
             !enc_move(e, dst, group_src(igrp, instr->src[0]))) {
            const pco_ref sr = group_src(igrp, instr->src[0]), dr = igrp->dests.w[0];
            mesa_loge("pco/apple: mbyp types: dest %d (val %u) source %d (val %u)", (int)dr.type, (unsigned)dr.val,
                      (int)sr.type, (unsigned)sr.val);
            if (pco_ref_is_idx_reg(dr) || pco_ref_is_idx_reg(sr)) {
               const pco_ref x = pco_ref_is_idx_reg(dr) ? dr : sr;
               const unsigned k = e->idx_val[x.idx_reg.num & 1];
               mesa_loge("pco/apple: mbyp indexed %s: class %d offset %u idx%u (value register %d)",
                         pco_ref_is_idx_reg(dr) ? "dest" : "source", (int)x.reg_class, (unsigned)x.idx_reg.offset,
                         (unsigned)x.idx_reg.num, k ? (int)k - 1 : -1);
            }
            mesa_loge("pco/apple: mbyp in phase %u (stage %d internal %d): dest class %d index %u, source class %d index %u", p,
                      e->shader->stage, e->shader->is_internal, pco_ref_is_reg(dr) ? (int)pco_ref_get_reg_class(dr) : -1,
                      pco_ref_is_reg(dr) ? pco_ref_get_reg_index(dr) : 0,
                      pco_ref_is_reg(sr) ? (int)pco_ref_get_reg_class(sr) : -1,
                      pco_ref_is_reg(sr) ? pco_ref_get_reg_index(sr) : 0);
            if (e->cs)
               mesa_loge("pco/apple: cs layout: wgid %u+%u numwgs %u+%u shmem %u+%u coeffs %u",
                         e->shader->data.common.sys_vals[SYSTEM_VALUE_WORKGROUP_ID].start,
                         e->shader->data.common.sys_vals[SYSTEM_VALUE_WORKGROUP_ID].count,
                         e->shader->data.common.sys_vals[SYSTEM_VALUE_NUM_WORKGROUPS].start,
                         e->shader->data.common.sys_vals[SYSTEM_VALUE_NUM_WORKGROUPS].count,
                         e->shader->data.cs.shmem.start, e->shader->data.cs.shmem.count, e->shader->data.common.coeffs);
            unsupported(e, "mbyp form", instr->op);
            return;
         }
         if (igrp->hdr.end && e->shader->stage == MESA_SHADER_FRAGMENT) {
            if (getenv("G4P_TAP") && !e->shader->is_internal) {
               /* debug (9.64): the outputs replaced by hardware register G4P_TAP as f16 (all four channels) */
               unsigned t = atoi(getenv("G4P_TAP"));
               if (t > APPLE_MAX_REG && t < 128 && e->nscratch <= APPLE_MAX_REG) {
                  enc_home_read(e, reg_word(e, e->nscratch), t);
                  t = e->nscratch;
               }
               if (e->nscratch + 1 <= APPLE_MAX_REG) { /* t * 0.25 + 0.5: signs visible */
                  const unsigned u = e->nscratch + 1;
                  enc_alu_lit(e, reg_word(e, u), 0x3e800000, t, ALU_FMUL, false);
                  enc_alu_lit(e, reg_word(e, u), 0x3f000000, u, ALU_FADD, false);
                  t = u;
               }
               for (unsigned h = 0; h < 4; h++)
                  EMIT(e, 0x0189, (uint16_t)(0x0100 + h), (uint16_t)(0x01 | (0x01 | t << 2) << 8), 0x01a0, 0x0b44,
                       0x0070);
            }
            EMIT(e, e->emit_word, 0x0900, 0x8200, 0x8000); /* emit the pixel, end of program (9.08) */
         } else if (igrp->hdr.end)
            unsupported(e, "end on a move", instr->op);
         break;
      }
      case PCO_OP_FRCP:
      case PCO_OP_FRSQ:
      case PCO_OP_FLOG:
      case PCO_OP_FEXP: {
         /*
          * one-source float ops (iOS corpus 2198 / 219c family; g4psel FLOATIN exact, 9.57): `219c d (0x0100 |
          * s << 2) op`, op 0080 rcp, 0081 rsqrt, 0084 log2, 0085 exp2. Bank 3 (compute / vertex) only so far.
          */
         const uint16_t dst = dst_word(e, igrp->dests.w[0]);
         const unsigned sc = e->ring_blocks ? e->ring_base + 3 * (e->ring_pos++ % e->ring_blocks) : e->nscratch;
         const unsigned r = dst && p == PCO_OP_PHASE_0 ? src_to_reg(e, group_src(igrp, instr->src[0]), sc) : ~0U;
         if (r > APPLE_MAX_REG || igrp->hdr.end) {
            unsupported(e, pco_op_info[instr->op].str, instr->op);
            return;
         }
         const uint16_t op = instr->op == PCO_OP_FRCP ? 0x0080 : instr->op == PCO_OP_FRSQ ? 0x0081 :
                             instr->op == PCO_OP_FLOG ? 0x0084 : 0x0085;
         EMIT(e, e->fs ? 0x019c : 0x219c, dst, (uint16_t)(0x0100 | r << 2), op); /* fragment: 019c (g4pvar 9.59) */
         break;
      }
      case PCO_OP_MIN:
      case PCO_OP_MAX:
      case PCO_OP_FADD:
      case PCO_OP_FMUL:
      case PCO_OP_FMAD: {
         const uint16_t dst = dst_word(e, igrp->dests.w[0]);
         /* fresh scratch registers per instruction (simple; the window is sized to cover them) */
         unsigned sc = e->ring_blocks ? e->ring_base + 3 * (e->ring_pos++ % e->ring_blocks) : e->nscratch;
         const bool ring = e->ring_blocks != 0;
         unsigned r[3] = { ~0U, ~0U, ~0U };
         const unsigned n = instr->op == PCO_OP_FMAD ? 3 : 2;
         if (p != PCO_OP_PHASE_0 || !dst || igrp->hdr.end) {
            unsupported(e, "alu form", instr->op);
            return;
         }
         /*
          * saturate (9.64): bit 1 of the operation (brkosebay's binop_code | 2: fadd 44 -> 46, fmul 48 -> 4a, fma
          * 4c -> 4e); it was dropped, and pco folds max(x, 0) / clamp into fadd.sat x, 0 (glmark2 terrain's noise)
          */
         const uint16_t sat = instr->op != PCO_OP_MIN && instr->op != PCO_OP_MAX && pco_instr_has_mod(instr, PCO_OP_MOD_SAT) &&
                              pco_instr_get_mod(instr, PCO_OP_MOD_SAT) ? 2 : 0;
         if ((instr->op == PCO_OP_FADD || instr->op == PCO_OP_FMUL) && !getenv("G4P_NOLIT")) {
            /* a constant source as the literal (no move into a scratch register) */
            const pco_ref s0 = group_src(igrp, instr->src[0]), s1 = group_src(igrp, instr->src[1]);
            uint32_t kv;
            int li = ref_const(s0, &kv) ? 0 : ref_const(s1, &kv) ? 1 : -1;
            if (li >= 0) {
               pco_ref b = li ? s0 : s1;
               const bool negb = b.neg;
               b.neg = false;
               uint32_t bk;
               if (!ref_const(b, &bk) && !b.abs && !b.flr && !b.oneminus && !b.clamp && (!b.elem || b.elem == 0xf)) {
                  const unsigned rb = src_to_reg(e, b, sc);
                  if (rb <= APPLE_MAX_REG) {
                     e->max_temp = MAX2(e->max_temp, rb == sc ? sc + 1 : sc);
                     if (getenv("G4P_WSIDBG"))
                        mesa_logi("pco/apple: literal %s %08x fs %d", instr->op == PCO_OP_FADD ? "fadd" : "fmul", kv, e->fs);
                     enc_alu_lit(e, dst, kv, rb, (instr->op == PCO_OP_FADD ? ALU_FADD : ALU_FMUL) | sat, negb);
                     break;
                  }
               }
            }
         }
         if (instr->op == PCO_OP_FMAD && !getenv("G4P_NOFMA")) {
            /*
             * the fused form (Apple's ffma as brkosebay's A8 / A9 encoder writes it, re/COMPARE-BRKOSEBAY-A8.md):
             * (hdr << 8 | 9a) dst (a << 2 | (01 | b << 2) << 8) (c << 2 | 0100) (4c | neg << 8), header 01
             * (fragment) / 39 (vertex: sources A, B, C in our bank), negate flags 80 / 40 / 20 for a / b / c.
             * Source modifiers other than negate (and operands past r31) take the multiply + add path below.
             */
            const pco_ref fs0 = group_src(igrp, instr->src[0]), fs1 = group_src(igrp, instr->src[1]),
                          fs2 = group_src(igrp, instr->src[2]);
            unsigned q[3];
            const pco_ref fsr[3] = { fs0, fs1, fs2 };
            bool ok = true;
            unsigned neg = 0;
            unsigned fsc = sc;
            for (unsigned i = 0; i < 3 && ok; i++) {
               pco_ref base = fsr[i];
               if (base.abs || base.flr || base.oneminus || base.clamp || (base.elem && base.elem != 0xf)) {
                  ok = false;
                  break;
               }
               if (base.neg)
                  neg |= 0x80 >> i;
               base.neg = false;
               q[i] = src_to_reg(e, base, fsc);
               if (q[i] == fsc)
                  fsc++;
               ok = q[i] <= APPLE_MAX_REG;
            }
            if (ok) {
               e->max_temp = MAX2(e->max_temp, fsc);
               EMIT(e, (uint16_t)((e->fs ? 0x01 : 0x39) << 8 | 0x9a), dst,
                    (uint16_t)(q[0] << 2 | (0x01 | q[1] << 2) << 8), (uint16_t)(q[2] << 2 | 0x0100),
                    (uint16_t)((0x4c | sat) | neg << 8));
               break;
            }
         }
         for (unsigned i = 0; i < n; i++) {
            r[i] = src_to_reg(e, group_src(igrp, instr->src[i]), sc);
            if (r[i] == sc)
               sc++;
            if (r[i] == ~0U) {
               if (getenv("G4P_WSIDBG")) {
                  const pco_ref q = group_src(igrp, instr->src[i]);
                  mesa_loge("pco/apple: alu source %u: type %u class %u index %u mods %u%u%u%u%u elem %x scratch %u", i,
                            q.type, pco_ref_is_reg(q) ? pco_ref_get_reg_class(q) : 99,
                            pco_ref_is_reg(q) ? pco_ref_get_reg_index(q) : 0, q.neg, q.abs, q.flr, q.oneminus, q.clamp,
                            q.elem, sc);
               }
               unsupported(e, "alu source", instr->op);
               return;
            }
         }
         if (instr->op == PCO_OP_FMAD) {
            /* d = a * b + c as a multiply into a scratch register and an add */
            if (sc > APPLE_MAX_REG) {
               /* out of scratch: the product in the destination, unless the addend lives there */
               const unsigned dr = hw_reg(e, igrp->dests.w[0]);
               if (dr == ~0U || dr == r[2]) {
                  /* then in the register above the homes, added back through the wide form */
                  const unsigned h = high_scratch(e);
                  enc_alu2(e, reg_word(e, h), r[0], r[1], ALU_FMUL);
                  enc_alu2_wide(e, dst, h, r[2], ALU_FADD | sat);
                  break;
               }
               enc_alu2(e, dst, r[0], r[1], ALU_FMUL);
               enc_alu2(e, dst, dr, r[2], ALU_FADD | sat);
            } else {
               e->max_temp = MAX2(e->max_temp, sc + 1);
               enc_alu2(e, reg_word(e, sc), r[0], r[1], ALU_FMUL);
               enc_alu2(e, dst, sc, r[2], ALU_FADD | sat);
               sc++;
            }
         } else if (instr->op == PCO_OP_MIN || instr->op == PCO_OP_MAX) {
            /* 5-word compare forms (iOS corpus uint/int/float.min/max): op word, then 0x0008 */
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
               unsupported(e, "min/max type", pco_instr_get_mod(instr, PCO_OP_MOD_TST_TYPE_MAIN));
               return;
            }
            EMIT(e, e->fs ? 0x0199 : 0x3199, dst, (uint16_t)(r[0] << 2 | (0x01 | r[1] << 2) << 8), opw, 0x0008);
         } else {
            enc_alu2(e, dst, r[0], r[1], (instr->op == PCO_OP_FADD ? ALU_FADD : ALU_FMUL) | sat);
         }
         if (!ring)
            e->nscratch = sc;
         break;
      }
      case PCO_OP_BBYP0BM:
         /* the shift group's bypass of its value (s1) into the bitwise pipeline: part of PCO_OP_SHIFT */
         if (p != PCO_OP_PHASE_0 || !igrp->instrs[PCO_OP_PHASE_2] ||
             igrp->instrs[PCO_OP_PHASE_2]->op != PCO_OP_SHIFT) {
            unsupported(e, "bbyp0bm form", instr->op);
            return;
         }
         break;
      case PCO_OP_BBYP0S1:
         /* the logical group's bypass of its first operand (s2): part of PCO_OP_LOGICAL */
         if (p != PCO_OP_PHASE_0 || !igrp->instrs[PCO_OP_PHASE_1] ||
             igrp->instrs[PCO_OP_PHASE_1]->op != PCO_OP_LOGICAL) {
            unsupported(e, "bbyp0s1 form", instr->op);
            return;
         }
         break;
      case PCO_OP_BBYP0BM_IMM32:
         /* a constant: every stage */
         if (igrp->hdr.end || !enc_int(e, igrp, instr))
            unsupported(e, pco_op_info[instr->op].str, instr->op);
         if (e->failed)
            return;
         break;
      case PCO_OP_IADD32:
      case PCO_OP_IMADD32:
      case PCO_OP_IMADD64:
         /* integer adds (ALU forms with the bank of the program): every stage */
         if (igrp->hdr.end || !enc_int(e, igrp, instr))
            unsupported(e, pco_op_info[instr->op].str, instr->op);
         if (e->failed)
            return;
         break;
      case PCO_OP_LOGICAL:
         /* bit logic (ALU forms in the program's bank): every stage */
         if (igrp->hdr.end || !enc_int(e, igrp, instr))
            unsupported(e, pco_op_info[instr->op].str, instr->op);
         if (e->failed)
            return;
         break;
      case PCO_OP_ATOMIC:
      case PCO_OP_LD:
      case PCO_OP_SHIFT:
      case PCO_OP_ADD64_32:
      case PCO_OP_ST:
         /*
          * compute; vertex and fragment programs: loads, their 64-bit address adds (9.53, 9.60) and shifts (9.67: the
          * packing of 565 / 5551 targets), not stores
          */
         if ((!e->cs && instr->op == PCO_OP_ST && getenv("G4P_NOGFXST")) || igrp->hdr.end ||
             !enc_int(e, igrp, instr))
            unsupported(e, pco_op_info[instr->op].str, instr->op);
         if (e->failed)
            return;
         break;
      case PCO_OP_FITR:
      case PCO_OP_FITRP:
      case PCO_OP_SMP:
      case PCO_OP_PCK:
      case PCO_OP_UNPCK:
         if (!enc_tex(e, igrp, instr))
            unsupported(e, pco_op_info[instr->op].str, instr->op);
         if (e->failed)
            return;
         break;
      case PCO_OP_MOVWM: {
         /* a move of a special register (the pixel position: pco_trans_nir's apple path) */
         const uint16_t dst = dst_word(e, igrp->dests.w[0]);
         if (!dst || igrp->hdr.end || !enc_move(e, dst, igrp->srcs.s[1])) {
            unsupported(e, "movwm form", instr->op);
            return;
         }
         break;
      }
      case PCO_OP_MUTEX:
         /* 2026-12-02: Apple's workgroup barrier (pco_nir_sync.c's marker, G4P_TGBARRIER=1) */
         if (!pco_ref_is_imm(instr->src[0]) || pco_ref_get_imm(instr->src[0]) != PCO_MUTEX_ID_BARRIER ||
             igrp->hdr.end || !enc_tgbarrier(e))
            unsupported(e, pco_op_info[instr->op].str, instr->op);
         if (e->failed)
            return;
         break;
      case PCO_OP_WDF:
      case PCO_OP_NOP:
         /*
          * a fragment program without colour writes (depth-only passes): emit, end (9.60). 9.69: the tile's colour
          * loaded into the output registers first, so the emit stores what was there: the emit of the unwritten
          * registers stored garbage under a zero colour write mask, and those draws lost depth writes in part of
          * their area (GLES3 fragment_ops.depth_stencil, g4pvk TRI=7 G4PVK_ZMASK0=1). G4P_NOEMPTYTILE=1: as before.
          */
         if (igrp->hdr.end && e->fs) {
            if (e->fs_noout && !e->tile_loaded && !getenv("G4P_NOEMPTYTILE")) {
               EMIT(e, !getenv("G4P_TILELD2") ? (uint16_t)((e->emit_word & 0xf000) | 0x11c) : 0x211c, 0x2900, 0x0200,
                    0x004d);
               e->tile_loaded = true;
            }
            EMIT(e, e->emit_word, 0x0900, 0x8200, 0x8000);
         }
         else if (igrp->hdr.end && !e->cs)
            unsupported(e, "end on a nop", instr->op);
         break;
      case PCO_OP_FDSX:
      case PCO_OP_FDSXF:
      case PCO_OP_FDSY:
      case PCO_OP_FDSYF: {
         /*
          * 9.69: screen-space derivatives (fragment), the A9's form (brkosebay g5p_usc_derivative, from Apple's A9
          * output) in our fragment move's layout: `0198 d (0x0100 | s << 2) 0144 0200` (x) / `... 0400` (y).
          * G4P_NODERIV=1: refuse as before.
          */
         const uint16_t dst = dst_word(e, igrp->dests.w[0]);
         const pco_ref sr = group_src(igrp, instr->src[0]);
         const unsigned r = src_to_reg(e, sr, e->nscratch);
         if (!e->fs || getenv("G4P_NODERIV") || p != PCO_OP_PHASE_0 || !dst || r > APPLE_MAX_REG || igrp->hdr.end) {
            unsupported(e, pco_op_info[instr->op].str, instr->op);
            return;
         }
         e->max_temp = MAX2(e->max_temp, r + 1);
         const bool y = instr->op == PCO_OP_FDSY || instr->op == PCO_OP_FDSYF;
         EMIT(e, 0x0198, dst, (uint16_t)(0x0100 | r << 2), 0x0144, y ? 0x0400 : 0x0200);
         break;
      }
      default:
         unsupported(e, pco_op_info[instr->op].str, instr->op);
         return;
      }
   }
}

/* vertex input registers (one past the highest named) and one past every register (vertex inputs + temps) */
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
               const unsigned end = pco_ref_get_reg_index(refs[i]) + pco_ref_get_chans(refs[i]);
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
   /*
    * 9.69: the identity shape only (found by tools/g4pisa/a8diff.py: a swizzled pass-through, po0 = pack(v.y, v.z),
    * was emitted as the plain iterate): the iterate's base register, each pack's source and result, each output's
    * source; checked below
    */
   unsigned itr_base = ~0u, pck_src[2] = { ~0u, ~0u }, pck_dst[2] = { ~0u, ~0u }, po_src[2] = { ~0u, ~0u };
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
                      pco_ref_get_reg_class(igrp->srcs.s[0]) != PCO_REG_CLASS_COEFF ||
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
                     mods |= ref_has_mods(ps) || igrp->hdr.rpt != 2;
                     pck_src[n_pck] = pco_ref_is_reg(ps) && pco_ref_get_reg_class(ps) == PCO_REG_CLASS_TEMP
                                         ? pco_ref_get_reg_index(ps) : ~0u;
                     pck_dst[n_pck] = pco_ref_is_reg(pd) && pco_ref_get_reg_class(pd) == PCO_REG_CLASS_TEMP
                                         ? pco_ref_get_reg_index(pd) : ~0u;
                  }
                  n_pck++;
                  break;
               case PCO_OP_MBYP: {
                  const pco_ref d = igrp->dests.w[0];
                  if (pco_ref_is_reg(d) && pco_ref_get_reg_class(d) == PCO_REG_CLASS_PIXOUT) {
                     const pco_ref ms = igrp->srcs.s[0];
                     mods |= ref_has_mods(ms);
                     if (pco_ref_get_reg_index(d) < 2)
                        po_src[pco_ref_get_reg_index(d)] =
                           pco_ref_is_reg(ms) && pco_ref_get_reg_class(ms) == PCO_REG_CLASS_TEMP ? pco_ref_get_reg_index(ms) : ~0u;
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
   if (n_itr != 1 || n_pck != 2 || n_po != 2 || po_mask != 3 || !end_on_po || n_other || mods)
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

   EMIT(e, 0x0118, 0xa100, 0x0104, 0x0004); /* iterate the vec4 varying into the output registers (f16) */
   EMIT(e, 0x004d);                         /* wait for the iteration */
   EMIT(e, e->emit_word, 0x0900, 0x8200, 0x8000); /* emit, end */
   return true;
}

/* compute: instances per workgroup, and whether the dispatch pads them (more than one task, not whole tasks) */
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

/* whether a CF list holds an if (compute shaders with ifs get the frame: its mask register carries the if stack) */
static bool cf_list_has_if(struct list_head *list)
{
   list_for_each_entry (pco_cf_node, node, list, link) {
      if (node->type == PCO_CF_NODE_TYPE_IF || node->type == PCO_CF_NODE_TYPE_LOOP)
         return true;
   }
   return false;
}

/* an if's condition register: the prologue's `tst.u32.z p0 = (cond == 0)` (the then-lanes: cond != 0) */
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
         if (t && t->op == PCO_OP_TST && pco_instr_get_mod(t, PCO_OP_MOD_TST_OP_MAIN) == PCO_TST_OP_MAIN_ZERO &&
             movc_operand(igrp, t->src[0], &cr, &z, 0) && !z && !ref_has_mods(cr))
            c = hw_reg(e, cr);
      }
   }
   return c;
}

static void enc_igrp(struct apple_enc *e, pco_igrp *igrp, unsigned scratch);

/*
 * The prologue's work (the emulator sweep 2026-11-27: 15 compute programs lost it): pco_ra puts the home reload of
 * the condition there (`mbyp w0 = r<home>`). Everything before the condition test (if_cond_reg) but the branch
 * bookkeeping (cndst / cndef / cndend / br / nop) is encoded, before the compare that reads it.
 *
 * 2026-12-04: nothing after the test. What follows it is pco_ra's reload and spill around cndst (Rogue's execution
 * mask counter, `mbyp r0 = r<home>; cndst r1; mbyp r<home> = r1`), which this encoder does not use: encoded, the
 * reload overwrote the condition's register (r0) before the compare read it, so the then-body ran whatever the
 * condition (the quad tessellator's centre strip: tessellation.misc_draw.fill_cover_quads_*). G4P_IFPRO=all (ifs)
 * / G4P_BRKPRO=all (breaks): as before. (The triangle tessellator only seemed to need those moves: as memory home
 * moves they freed r1..r2 for the compare's scratch, which otherwise borrowed live registers: cf_scratch2.)
 */
static unsigned enc_if_prologue(struct apple_enc *e, pco_if *pif, unsigned scratch, unsigned c, bool brk)
{
   /* G4P_IFPRO / G4P_BRKPRO=all: the groups after the test encoded too (as before 2026-12-04), for ifs / breaks */
   const char *mode = getenv(brk ? "G4P_BRKPRO" : "G4P_IFPRO");
   bool all = mode && !strcmp(mode, "all");

   list_for_each_entry (pco_cf_node, node, &pif->prologue, link) {
      if (node->type != PCO_CF_NODE_TYPE_BLOCK)
         continue;
      pco_foreach_igrp_in_block (igrp, pco_cf_node_as_block(node)) {
         bool work = false;
         if (igrp->instrs[PCO_OP_PHASE_2_TST]) {
            if (!all)
               return c;
            continue;
         }
         for (unsigned ph = 0; ph < _PCO_OP_PHASE_COUNT; ph++) {
            const pco_instr *in = igrp->instrs[ph];
            if (in && in->op != PCO_OP_CNDST && in->op != PCO_OP_CNDEF && in->op != PCO_OP_CNDEND &&
                in->op != PCO_OP_BR && in->op != PCO_OP_NOP)
               work = true;
         }
         if (work && !getenv("G4P_NOIFPRO"))
            enc_igrp(e, igrp, scratch);
         if (e->failed)
            return c;
      }
   }
   return c;
}

/* whether an if is a loop break: its then-body only masks the lanes off (cndsm), no else */
/*
 * 2026-12-04: pco_ra's reload and spill of the execution mask counter around a cndsm (`mbyp r0 = r<home>; cndsm r1,
 * r0; mbyp r<home> = r1`, as around the if prologue's cndst): Rogue bookkeeping this encoder does not use. A move
 * into the cndsm's counter source or out of its result is part of the break, not work: unrecognised, a break whose
 * counter was spilled was encoded as an if with the cndsm dropped, so its lanes never left the loop (poly's quad
 * tessellator, writing pass: tessellation.common_edge.quads_* hung, a store at VA 0xbc0). G4P_BRKEMCOLD=1: as before.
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
   return pco_ref_is_reg(a) && pco_ref_is_reg(b) && pco_ref_get_reg_class(a) == pco_ref_get_reg_class(b) &&
          pco_ref_get_reg_index(a) == pco_ref_get_reg_index(b);
}

/* a group that only moves the cndsm's counter in (its source) or its result out (group registers) */
static bool is_emc_move(const pco_igrp *g, const pco_igrp *sm)
{
   unsigned n = 0;

   if (!sm || getenv("G4P_BRKEMCOLD"))
      return false;
   for (unsigned ph = 0; ph < _PCO_OP_PHASE_COUNT; ph++) {
      if (g->instrs[ph] && g->instrs[ph]->op != PCO_OP_NOP) {
         if (g->instrs[ph]->op != PCO_OP_MBYP)
            return false;
         n++;
      }
   }
   return n == 1 && (same_reg(g->dests.w[0], sm->srcs.s[0]) || same_reg(g->srcs.s[0], sm->dests.w[0]));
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
 * 2026-12-02: an if whose then-body does some work and ends in the break (cndsm last, no else, blocks only): GLES3
 * shaders.discard.dynamic_loop_* (`if (c) { discard-flag = 0; break; }`: "cndsm (73)"). Encoded as the if with the
 * body (the cndsm skipped), then the break on the same condition. G4P_NOBRKBODY=1: refused as before.
 */
static bool if_is_body_break(pco_if *pif)
{
   const pco_instr *last = NULL;

   if (getenv("G4P_NOBRKBODY") || !list_is_empty(&pif->else_body))
      return false;
   list_for_each_entry (pco_cf_node, node, &pif->then_body, link) {
      if (node->type != PCO_CF_NODE_TYPE_BLOCK)
         return false;
      pco_foreach_igrp_in_block (igrp, pco_cf_node_as_block(node)) {
         for (unsigned ph = 0; ph < _PCO_OP_PHASE_COUNT; ph++) {
            const pco_instr *instr = igrp->instrs[ph];
            if (!instr || instr->op == PCO_OP_NOP)
               continue;
            /* nothing after the break, and no other control (a second break, an end, a branch) */
            if (last && last->op == PCO_OP_CNDSM)
               return false;
            /* PCO_OP_PHASE_CTRL is phase 0: a control group by its ALU type */
            if (igrp->hdr.alutype == PCO_ALUTYPE_CONTROL && instr->op != PCO_OP_CNDSM)
               return false;
            last = instr;
         }
      }
   }
   return last && last->op == PCO_OP_CNDSM && pco_instr_get_mod(last, PCO_OP_MOD_CND) != PCO_CND_ALWAYS;
}

static void enc_cf_list(struct apple_enc *e, struct list_head *list, unsigned scratch, unsigned depth);
static void enc_loop(struct apple_enc *e, pco_loop *lp, unsigned scratch, unsigned depth);
static void enc_break(struct apple_enc *e, pco_if *pif, unsigned scratch);
static unsigned fs_cmp_scratch(struct apple_enc *e);
static unsigned fs_cmp_scratch_c(struct apple_enc *e, unsigned c);
static void fs_cmp_restore(struct apple_enc *e);

/*
 * An if (9.42): p = 0 < cond (u32 compare 61b6 into a scratch register: p is the compare's truth); `21c8 m m 46d1`
 * leaves the p lanes active, then-body, `46d4` the other lanes, else-body, `46d2` restores. The prologue,
 * interlogue and epilogue hold Rogue's predicated-execution bookkeeping (cndst / cndef / cndend / br): not encoded.
 * One level deep (the frame's mask register m).
 */
/*
 * Fragment programs (9.47, iOS fs-loop + g4pvar): mask ops are `01c8` (bank 1) on a 16-bit half register h (inside the
 * register window): destination byte h, source byte 2h; no frame, so the outermost push takes an immediate source
 * (`01c8 h 0101 0120 op`).
 */
static void fs_mask_op(struct apple_enc *e, uint16_t op, bool imm_src, bool last)
{
   const unsigned h = 2 * e->fs_mask + 1;

   if (imm_src)
      EMIT(e, 0x01c8, (uint16_t)(0x0100 | h), 0x0101, 0x0120, op);
   else
      EMIT(e, 0x01c8, (uint16_t)(0x0100 | h), (uint16_t)(0x0100 | 2 * h | (last ? 0x80 : 0)), op);
}

/*
 * Skip when no lane is active (iOS vs-if / compute frame: `0900 (0x0100 | bytes) 0000` right after a push, the
 * offset in bytes from the skip to its target): needed because memory loads issue even with every lane masked
 * off (9.54: Zink's null-descriptor guard faulted at address 0). Offsets past 254 bytes use the backward jump's bit
 * layout (0101; not seen with 0900 yet).
 */
static unsigned enc_skip(struct apple_enc *e)
{
   const unsigned at = enc_halfwords(e);
   EMIT(e, 0x0900, 0x0100, 0x0000);
   return at;
}

static void enc_skip_patch(struct apple_enc *e, unsigned at)
{
   const uint32_t off = 2 * (enc_halfwords(e) - at);
   uint16_t *w = (uint16_t *)e->buf->data + at;
   w[1] = (uint16_t)((off & 0xfe) | ((off >> 8) & 1) | 0x100 | (off & 0xfe00));
   w[2] = (uint16_t)(((off >> 16) & 0xff) | ((off >> 24) & 0x7f) << 9);
}

/*
 * 2026-12-04: the deepest if / loop nesting encoded. 7 since bring-up, never probed. Compute (the mask counter in a full
 * register): 12 and 24 nested lane-dependent if / else levels with a store in each are exact on the A8
 * (tools/vk/ifnest.comp, ifnest24.comp: 256 / 256), so 24. Fragment and vertex programs (the mask on a half register)
 * stay at 7 until probed. G4P_IFDEPTH=n sets both.
 */
static unsigned apple_if_depth_max(bool cs)
{
   const char *v = getenv("G4P_IFDEPTH");
   return v ? (unsigned)atoi(v) : cs ? 24 : 7;
}

/*
 * 2026-12-04: the two scratch registers of a compute control-flow compare (enc_if / enc_break / the continue). They
 * are taken between groups, where new_scratch() past r31 borrowed through the previous group (e->cur_igrp still
 * set): the borrowed registers were saved but never restored (a borrow is undone at the end of enc_igrp, and the next
 * group starts with none), so the compare's zero and result overwrote two live registers (poly's tess_tri: r31 / r30,
 * tessellation fractional_even triangles DeviceLost). Between groups r1..r4 are the encoder's and free (9.69: not
 * r0); a register @avoid (the condition) is skipped. G4P_CFSCOLD=1: as before.
 */
static void cf_scratch2(struct apple_enc *e, unsigned avoid, unsigned *a, unsigned *b)
{
   e->nscratch = e->cs_scratch;
   if (getenv("G4P_CFSCOLD") || e->cs_scratch + 1 <= APPLE_MAX_REG) {
      *a = new_scratch(e);
      *b = new_scratch(e);
      return;
   }
   unsigned got[2], n = 0;
   for (unsigned r = 1; r < 5 && n < 2; r++)
      if (r != avoid)
         got[n++] = r;
   *a = got[0];
   *b = got[1];
}

static void enc_if_fs(struct apple_enc *e, pco_if *pif, unsigned scratch, unsigned depth)
{
   const unsigned c = enc_if_prologue(e, pif, scratch, if_cond_reg(e, pif), false);

   if (e->failed)
      return;
   if (!e->fs_mask || depth > apple_if_depth_max(false) || c > APPLE_MAX_REG) {
      unsupported(e, "fragment if", depth);
      return;
   }
   const unsigned sc = fs_cmp_scratch_c(e, c);
   if (sc == ~0U)
      return;
   enc_mov_imm(e, reg_word(e, sc), 0);
   EMIT(e, e->fs ? 0x0199 : 0x3199, reg_word(e, sc + 1), (uint16_t)(sc << 2 | (0x01 | c << 2) << 8), 0x61b6, 0x0008); /* p = 0 < c */
   fs_cmp_restore(e);
   fs_mask_op(e, 0x46d1, e->fs_depth == 0, false);
   e->fs_depth++;
   unsigned skip = enc_skip(e);
   enc_cf_list(e, &pif->then_body, scratch, depth + 1);
   enc_skip_patch(e, skip); /* to the else (or the pop) */
   if (!list_is_empty(&pif->else_body)) {
      fs_mask_op(e, 0x46d4, false, false);
      skip = enc_skip(e);
      enc_cf_list(e, &pif->else_body, scratch, depth + 1);
      enc_skip_patch(e, skip);
   }
   e->fs_depth--;
   fs_mask_op(e, 0x46d2, false, e->fs_depth == 0);
}

static void enc_if(struct apple_enc *e, pco_if *pif, unsigned scratch, unsigned depth)
{
   const unsigned m = e->cs_scratch - 1;
   unsigned c;

   if (!e->cs) { /* fragment and vertex programs: the mask on a half register (9.47, 9.50) */
      enc_if_fs(e, pif, scratch, depth);
      return;
   }

   c = enc_if_prologue(e, pif, scratch, if_cond_reg(e, pif), false);
   if (e->failed)
      return;
   if (!e->cs || !e->cs_frame || depth > apple_if_depth_max(true) || c > APPLE_MAX_REG) {
      unsupported(e, "if", depth);
      return;
   }
   unsigned z, t;
   cf_scratch2(e, c, &z, &t);
   if (e->failed)
      return;
   enc_mov_imm(e, REG(z), 0);
   EMIT(e, 0x3199, REG(t), (uint16_t)(z << 2 | (0x01 | c << 2) << 8), 0x61b6, 0x0008);
   EMIT(e, 0x21c8, REG(m), (uint16_t)(0x0100 | m << 2), 0x46d1);
   enc_cf_list(e, &pif->then_body, scratch, depth + 1);
   if (!list_is_empty(&pif->else_body)) {
      EMIT(e, 0x21c8, REG(m), (uint16_t)(0x0100 | m << 2), 0x46d4);
      enc_cf_list(e, &pif->else_body, scratch, depth + 1);
   }
   EMIT(e, 0x21c8, REG(m), (uint16_t)(0x0100 | m << 2), 0x46d2);
}

/* a loop break (9.44): the lanes with cond != 0 leave the loop: p = 0 < cond, `21c8 m m a6d7` */
/* fragment: a scratch pair (constant zero, compare result) at the ring / scratch start */
/*
 * 2026-12-02 (experiment, G4P_CFBORROW=1): no pair left below r32 (Vulkan robustness2 fragment programs, graphicsfuzz:
 * "fragment control-flow scratch (31 / 32)"): a pair the program holds values in, saved above the homes, used for
 * the compare, and restored right after it, before the mask op (which reads the predicate, not the pair), so lanes a
 * break or an if switches off keep their values. Not the condition, the mask half, the pixel position or the
 * coverage. Unproven: that the restoring moves leave the compare's predicate alone (no A8 test yet).
 */
static unsigned fs_cmp_scratch_c(struct apple_enc *e, unsigned c)
{
   unsigned sc = e->ring_blocks ? e->ring_base : e->nscratch;
   /*
    * 2026-12-07: every caller is a control-flow point between groups (if, break, loop entry), where the per-group
    * scratch is free again (enc_igrp_ops resets it at each group): the pair from the group scratch start, not from
    * where the previous group (or the condition's prologue) left nscratch. The condition is a register pco_ra gave,
    * never scratch, but it is skipped anyway. Vulkan spirv_assembly float_controls2.fp64 / robustness2 /
    * descriptorset_random frag: scratch from r29, the previous group had taken up to r31: "fragment control-flow
    * scratch (32)". G4P_CFSCRATCHOLD=1: as before.
    */
   if (!e->ring_blocks && !e->cs && !getenv("G4P_CFSCRATCHOLD")) {
      unsigned b = e->grp_scratch;
      while (c != ~0U && (b == c || b + 1 == c))
         b++;
      if (b < sc)
         sc = b;
   }

   e->cf_borrow = 0;
   if (sc + 2 > APPLE_MAX_REG + 1) {
      if (getenv("G4P_CFBORROW")) {
         for (unsigned r = APPLE_MAX_REG - 1; r >= 1; r--) {
            bool skip = false;
            for (unsigned q = r; q <= r + 1 && !skip; q++)
               skip = q == c || (e->fs_mask && q == e->fs_mask) ||
                      (e->pos_reg && (q == e->pos_reg || q == e->pos_reg + 1)) ||
                      (e->cov_reg && (q == e->cov_reg || q == e->cov_reg + 1));
            if (skip)
               continue;
            const unsigned h = high_scratch(e) + 1;
            e->max_temp = MAX2(e->max_temp, h + 2);
            enc_alu2(e, reg_word(e, h), r, r, ALU_OR);
            enc_alu2(e, reg_word(e, h + 1), r + 1, r + 1, ALU_OR);
            e->cf_borrow = r;
            e->cf_home = h;
            return r;
         }
      }
      unsupported(e, "fragment control-flow scratch", sc);
      return ~0U;
   }
   e->max_temp = MAX2(e->max_temp, sc + 2);
   return sc;
}

static unsigned fs_cmp_scratch(struct apple_enc *e)
{
   return fs_cmp_scratch_c(e, ~0U);
}

/* after the compare, before the mask op: the borrowed pair back (G4P_CFBORROW) */
static void fs_cmp_restore(struct apple_enc *e)
{
   if (!e->cf_borrow)
      return;
   enc_home_read(e, reg_word(e, e->cf_borrow), e->cf_home);
   enc_home_read(e, reg_word(e, e->cf_borrow + 1), e->cf_home + 1);
   e->cf_borrow = 0;
}

static void enc_break(struct apple_enc *e, pco_if *pif, unsigned scratch)
{
   const unsigned m = e->cs_scratch - 1, c = enc_if_prologue(e, pif, scratch, if_cond_reg(e, pif), true);

   if (e->failed)
      return;
   if (!e->cs) { /* fragment and vertex programs: the mask on a half register (9.47, 9.50) */
      const unsigned sc = c > APPLE_MAX_REG ? ~0U : fs_cmp_scratch_c(e, c);
      if (c > APPLE_MAX_REG || sc == ~0U) {
         unsupported(e, "fragment break", c);
         return;
      }
      enc_mov_imm(e, reg_word(e, sc), 0);
      EMIT(e, e->fs ? 0x0199 : 0x3199, reg_word(e, sc + 1), (uint16_t)(sc << 2 | (0x01 | c << 2) << 8), 0x61b6, 0x0008);
      fs_cmp_restore(e);
      fs_mask_op(e, 0xa6d7, false, false);
      return;
   }

   if (c > APPLE_MAX_REG) {
      unsupported(e, "break condition", c);
      return;
   }
   unsigned one, t;
   cf_scratch2(e, c, &one, &t);
   if (e->failed)
      return;
   /* p = 0 < cond (the lanes that break); a6d7 drops the predicate lanes from the loop (measured: 9.44) */
   enc_mov_imm(e, REG(one), 0);
   EMIT(e, 0x3199, REG(t), (uint16_t)(one << 2 | (0x01 | c << 2) << 8), 0x61b6, 0x0008);
   EMIT(e, 0x21c8, REG(m), (uint16_t)(0x0100 | m << 2), 0xa6d7);
}

/* every active lane leaves the loop: the break with a true predicate (p = 0 < 1) */
static void enc_break_all(struct apple_enc *e)
{
   if (!e->cs) {
      const unsigned sc = fs_cmp_scratch(e);
      if (sc == ~0U) {
         unsupported(e, "fragment break", 0);
         return;
      }
      enc_mov_imm(e, reg_word(e, sc), 0);
      enc_mov_imm(e, reg_word(e, sc + 1), 1);
      EMIT(e, e->fs ? 0x0199 : 0x3199, reg_word(e, sc + 1), (uint16_t)(sc << 2 | (0x01 | (sc + 1) << 2) << 8), 0x61b6,
           0x0008);
      fs_cmp_restore(e);
      fs_mask_op(e, 0xa6d7, false, false);
      return;
   }
   const unsigned m = e->cs_scratch - 1;
   unsigned zero, t;
   cf_scratch2(e, ~0U, &zero, &t);
   if (e->failed)
      return;
   enc_mov_imm(e, REG(zero), 0);
   enc_mov_imm(e, REG(t), 1);
   EMIT(e, 0x3199, REG(t), (uint16_t)(zero << 2 | (0x01 | t << 2) << 8), 0x61b6, 0x0008);
   EMIT(e, 0x21c8, REG(m), (uint16_t)(0x0100 | m << 2), 0xa6d7);
}

/*
 * A loop (iOS mem.while, 9.44): `21c8 m m 86d0`; the body (breaks: enc_break); a jump back to the body while any
 * lane is active: `0101 W1 W2`, byte offset from the jump, W1 = off[7:1] | off[8] | 0x100 | off[15:9], W2 =
 * off[23:16] | off[30:24] << 9; `21c8 m m 86d2`. pco's prologue / interlogue / epilogue (Rogue's predicate bookkeeping
 * and branches) are not encoded. Not nested in other loops or ifs.
 *
 * 2026-12-04: W2 is verified on the device for jumps past 64 KiB (tools/vk/bigloop.comp: a 250 KB loop body, 64 / 64
 * against the CPU); W2 laid out like W1 (off[22:16] in bits 1-7, off[23] in bit 0) hung the same probe.
 */
static void enc_jump_back(struct apple_enc *e, unsigned start)
{
   const int32_t off = 2 * ((int32_t)start - (int32_t)enc_halfwords(e));
   /* W1 = off[7:1] | off[8] (bit 0) | 0x100 | off[15:9]; W2 = off[23:16] | off[30:24] << 9 */
   EMIT(e, 0x0101, (uint16_t)((off & 0xfe) | ((off >> 8) & 1) | 0x100 | (off & 0xfe00)),
        (uint16_t)(((off >> 16) & 0xff) | ((off >> 24) & 0x7f) << 9));
}

/*
 * A fragment loop (iOS fs-loop, 9.49): the mask ops on the fragment mask half; outside any if, iOS opens a push
 * with an immediate source around the loop: here p = 0 < 1 (every pixel), push, loop, last pop.
 */
static void enc_loop_fs(struct apple_enc *e, pco_loop *lp, unsigned scratch, unsigned depth)
{
   const bool wrap = e->fs_depth == 0;

   if (!e->fs_mask || depth > apple_if_depth_max(false)) {
      unsupported(e, "fragment loop", depth);
      return;
   }
   if (wrap) {
      const unsigned sc = fs_cmp_scratch(e);
      if (sc == ~0U)
         return;
      enc_mov_imm(e, reg_word(e, sc), 0);
      enc_mov_imm(e, reg_word(e, sc + 1), 1);
      EMIT(e, e->fs ? 0x0199 : 0x3199, reg_word(e, sc + 1), (uint16_t)(sc << 2 | (0x01 | (sc + 1) << 2) << 8), 0x61b6, 0x0008);
      fs_cmp_restore(e);
      fs_mask_op(e, 0x46d1, true, false);
   }
   e->fs_depth++;
   fs_mask_op(e, 0x86d0, false, false);
   const unsigned start = enc_halfwords(e);
   const bool outer_loop = e->in_loop;
   e->in_loop = true;
   enc_cf_list(e, &lp->body, scratch, depth + 1);
   e->in_loop = outer_loop;
   if (e->failed)
      return;
   enc_jump_back(e, start);
   fs_mask_op(e, 0x86d2, false, false);
   e->fs_depth--;
   if (wrap)
      fs_mask_op(e, 0x46d2, false, true);
}

static void enc_loop(struct apple_enc *e, pco_loop *lp, unsigned scratch, unsigned depth)
{
   const unsigned m = e->cs_scratch - 1;

   if (!e->cs) { /* fragment and vertex programs: the mask on a half register (9.47, 9.50) */
      enc_loop_fs(e, lp, scratch, depth);
      return;
   }
   if (!e->cs || !e->cs_frame || depth > apple_if_depth_max(true)) {
      unsupported(e, "loop", depth);
      return;
   }
   const bool outer_loop = e->in_loop;
   EMIT(e, 0x21c8, REG(m), (uint16_t)(0x0100 | m << 2), 0x86d0);
   const unsigned start = enc_halfwords(e);
   e->in_loop = true;
   enc_cf_list(e, &lp->body, scratch, depth + 1);
   e->in_loop = outer_loop;
   if (e->failed)
      return;
   enc_jump_back(e, start);
   EMIT(e, 0x21c8, REG(m), (uint16_t)(0x0100 | m << 2), 0x86d2);
}

static void enc_cf_list(struct apple_enc *e, struct list_head *list, unsigned scratch, unsigned depth)
{
   list_for_each_entry (pco_cf_node, node, list, link) {
      if (e->failed)
         return;
      switch (node->type) {
      case PCO_CF_NODE_TYPE_BLOCK: {
         pco_block *block = pco_cf_node_as_block(node);
         e->kmask = 0; /* known constants hold within a block only */
         /*
          * G4P_SH512 (limit probe only: shareds past 255 hold nothing, enc_shared_move()): pco reaches them
          * through an index register loaded with a constant (bbyp0bm_imm32 idx0 = k; sh<o>[idx0]); the source
          * becomes sh<o + k>, the index load nothing
          */
         uint32_t idxk[2] = { 0, 0 };
         bool idxv[2] = { false, false };
         pco_foreach_igrp_in_block (igrp, block) {
            /*
             * 2026-11-28: on by default (G4P_NOIDXFOLD=1: off): the descriptor-array ladders (pco_nir.c
             * apple_lower_dyn_deref) leave constant indices in index registers; shared and coefficient registers
             * (compute shared memory) both, sources and the destination
             */
            if (getenv("G4P_SH512") || !getenv("G4P_NOIDXFOLD")) {
               const pco_instr *p0 = igrp->instrs[PCO_OP_PHASE_0];
               const pco_ref w0 = igrp->dests.w[0];
               if (p0 && p0->op == PCO_OP_BBYP0BM_IMM32 && !igrp->instrs[PCO_OP_PHASE_2] &&
                   (pco_ref_is_reg(w0) || pco_ref_is_idx_reg(w0)) && w0.reg_class == PCO_REG_CLASS_INDEX) {
                  const unsigned n = pco_ref_is_idx_reg(w0) ? w0.idx_reg.num : pco_ref_get_reg_index(w0);
                  uint32_t k;
                  if (n < 2 && ref_const(p0->src[1], &k)) {
                     idxk[n] = k;
                     idxv[n] = true;
                     continue;
                  }
               }
               for (unsigned w = 0; w < ARRAY_SIZE(igrp->dests.w); w++) {
                  pco_ref r = igrp->dests.w[w];
                  if (pco_ref_is_idx_reg(r) && r.reg_class == PCO_REG_CLASS_COEFF && r.idx_reg.num < 2 &&
                      idxv[r.idx_reg.num] && r.idx_reg.offset + idxk[r.idx_reg.num] < 256) {
                     pco_ref d = pco_ref_hwreg(r.idx_reg.offset + idxk[r.idx_reg.num], PCO_REG_CLASS_COEFF);
                     d.chans = r.chans;
                     igrp->dests.w[w] = d;
                  }
               }
               for (unsigned i = 0; i < ARRAY_SIZE(igrp->srcs.s); i++) {
                  pco_ref r = igrp->srcs.s[i];
                  if (pco_ref_is_idx_reg(r) &&
                      (r.reg_class == PCO_REG_CLASS_SHARED || r.reg_class == PCO_REG_CLASS_COEFF) &&
                      r.idx_reg.num < 2 && idxv[r.idx_reg.num] &&
                      (getenv("G4P_SH512") || r.idx_reg.offset + idxk[r.idx_reg.num] < 256)) {
                     pco_ref d = pco_ref_hwreg(r.idx_reg.offset + idxk[r.idx_reg.num], r.reg_class);
                     d.chans = r.chans;
                     d.flr = r.flr, d.abs = r.abs, d.neg = r.neg, d.oneminus = r.oneminus, d.clamp = r.clamp;
                     d.elem = r.elem;
                     igrp->srcs.s[i] = d;
                  }
               }
            }
            /*
             * 2026-11-28: an unconditional break in a loop body (cndsm.if(1): a switch's last break, GLES3
             * shaders.switch.*_fall_through_*): every active lane leaves the loop (G4P_NOBRKALL=1: refused)
             */
            const pco_instr *ci = igrp->instrs[PCO_OP_PHASE_CTRL];
            if (e->skip_cndsm && ci && ci->op == PCO_OP_CNDSM)
               continue;
            if (e->in_loop && ci && ci->op == PCO_OP_CNDSM && pco_instr_get_mod(ci, PCO_OP_MOD_CND) == PCO_CND_ALWAYS &&
                !getenv("G4P_NOBRKALL")) {
               enc_break_all(e);
               if (e->failed)
                  return;
               continue;
            }
            enc_igrp(e, igrp, scratch);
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
         unsupported(e, "cf node", node->type);
         return;
      }
   }
}

/* a home index referenced by @ref (pco_ra's spills: temporaries from PCO_APPLE_HOME_BASE), else ~0 */
static unsigned ref_home(pco_ref ref)
{
   if (!pco_ref_is_reg(ref) || pco_ref_get_reg_class(ref) != PCO_REG_CLASS_TEMP ||
       pco_ref_get_reg_index(ref) < PCO_APPLE_HOME_BASE)
      return ~0U;
   const unsigned h = pco_ref_get_reg_index(ref) - PCO_APPLE_HOME_BASE;
   return h < PCO_APPLE_HOME_INDICES ? h : ~0U;
}

/*
 * Home reuse (9.63, after brkosebay's home_reuse): pco_ra gives every spilled temporary its own home index, so a
 * shader with more than 96 spills (glmark2 terrain: 113) ran out of registers above r31. Values whose lifetimes do
 * not overlap share a register: per home index the first and last group that names it (program order; a home named
 * inside a loop is live over the whole outermost loop), then a linear scan onto r32..r127.
 */
static bool apple_map_homes(struct apple_enc *e, pco_shader *shader, unsigned cap, bool mem)
{
   static_assert(PCO_APPLE_HOME_BASE + PCO_APPLE_HOME_INDICES <= 2048, "11-bit register fields");
   unsigned first[PCO_APPLE_HOME_INDICES], last[PCO_APPLE_HOME_INDICES], nidx = 0, n = 0;
   for (unsigned h = 0; h < PCO_APPLE_HOME_INDICES; h++)
      first[h] = ~0U, last[h] = 0;
   /* loops: the outermost loop of each group's block, and each loop's span */
   struct { const pco_cf_node *loop; unsigned lo, hi; } loops[64];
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
   /* linear scan in order of first use */
   unsigned busy_until[PCO_APPLE_MAX_HOMES], owner[PCO_APPLE_MAX_HOMES];
   bool used[PCO_APPLE_MAX_HOMES] = { false };
   const unsigned first0_n = nidx;
   unsigned first0[PCO_APPLE_HOME_INDICES]; /* the lifetimes again for the memory slots (the scan consumes first[]) */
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
          * 2026-12-01 (compute): every register taken: the value whose lifetime ends last (this one or a register's
          * occupant, the linear-scan choice) goes to memory; homes are only named by pco_ra's moves (spill_home),
          * so a home index is a register or a memory word for its whole lifetime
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
      /* the memory homes' words by the same scan (no limit; words whose values do not overlap are shared) */
      unsigned *slot_until = calloc(first0_n, sizeof(unsigned));
      if (!slot_until)
         return false;
      for (;;) {
         unsigned best = ~0U;
         for (unsigned h = 0; h < first0_n; h++)
            if (e->home_mem[h] && first0[h] != ~0U && (best == ~0U || first0[h] < first0[best]))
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
   if (getenv("G4P_WSIDBG") && nidx > PCO_APPLE_MAX_HOMES)
      mesa_loge("pco/apple: %u home indices share %u registers above r31", nidx, e->nhomes);
   return true;
}

void pco_encode_ir_apple(pco_ctx *ctx, pco_shader *shader)
{
   struct apple_enc e = { .buf = &shader->binary, .shader = shader, .cs = shader->stage == MESA_SHADER_COMPUTE,
                          .disc_src = ~0U };
   unsigned mask_at = 0;
   shader->data.common.apple_spill_group_bytes = 0;
   if (shader->data.common.apple_stub) {
      e.failed = true; /* register allocation gave up (pco_ra.c): ungrouped IR, the stand-in only */
      goto stand_in;
   }
   regs_count(shader, &e.nvtx, &e.nscratch);
   /* vertex inputs past PCO_APPLE_VIN_KEEP move above r31 (the prologue below); the temporaries start after the kept */
   if (shader->stage == MESA_SHADER_VERTEX && e.nvtx > PCO_APPLE_VIN_KEEP && !getenv("G4P_NOVINRELOC")) {
      e.vin_total = e.nvtx;
      e.nscratch = PCO_APPLE_VIN_KEEP + (e.nscratch - e.nvtx);
      e.nvtx = PCO_APPLE_VIN_KEEP;
   }
   {
      /* 9.67: the emit covers the output registers written (iOS: 1 for R / RG targets, 2 for RGBA, 4 for RGBA32F) */
      unsigned npo = 0;
      pco_foreach_func_in_shader (f, shader) {
         pco_foreach_block_in_func (blk, f) {
            pco_foreach_igrp_in_block (g, blk) {
               for (unsigned i = 0; i < ARRAY_SIZE(g->dests.w); i++) {
                  const pco_ref q = g->dests.w[i];
                  if (pco_ref_is_reg(q) && pco_ref_get_reg_class(q) == PCO_REG_CLASS_PIXOUT)
                     npo = MAX2(npo, pco_ref_get_reg_index(q) + pco_ref_get_chans(q));
               }
               pco_foreach_instr_in_igrp (in, g) {
                  pco_foreach_instr_dest (pd, in) {
                     if (pco_ref_is_reg(*pd) && pco_ref_get_reg_class(*pd) == PCO_REG_CLASS_PIXOUT)
                        npo = MAX2(npo, pco_ref_get_reg_index(*pd) + pco_ref_get_chans(*pd));
                  }
               }
            }
         }
      }
      e.fs_noout = !npo;
      npo = !npo || npo == 2 ? 2 : npo == 1 ? 1 : 4;
      /*
       * 9.69: one colour target only (no multiple-render-target end of tile on the A8 yet; a render with several
       * hung the GPU): a shader writing more is not encoded (its pipeline is not created). G4P_MRT=1: try anyway.
       */
      unsigned ntargets = 0;
      /* the four colour attachments' slots only (later slots carry other data, with formats in GLES3 cases) */
      /* G4P_TILEBUF: targets in tile buffers are stores (pco_trans_nir.c), not the end of tile's */
      const bool tilebuf = !getenv("G4P_NOTILEBUF");
      for (unsigned i = FRAG_RESULT_DATA0; i < FRAG_RESULT_DATA0 + 4; i++)
         ntargets += shader->data.fs.outputs[i].count > 0 && shader->data.fs.output_formats[i] != PIPE_FORMAT_NONE &&
                     !(tilebuf && (shader->data.fs.output_tile_buffers & BITFIELD_BIT(i - FRAG_RESULT_DATA0)));
      /*
       * several targets (9.69): up to four, RGBA8 / BGRA8 UNORM (two output registers each, f16 pairs) and R32 float /
       * integer (one), at most four registers, each target's outputs right after the previous target's: the winsys's
       * multi-target end of tile (formats checked at render pass / rendering creation, pvr_apple_mrt_ok()).
       * G4P_NOMRT=1: refused.
       */
      bool mrt2 = ntargets > 1 && !getenv("G4P_NOMRT") && (tilebuf || !shader->data.fs.output_tile_buffers);
      unsigned mrt_reg = 0;
      /* 2026-11-28: RGBA8 / BGRA8 targets packed into one register each when the f16 pairs do not fit (pco_nir_pvfio.c) */
      enum pipe_format mrt_fl[4];
      for (unsigned i = 0; i < ntargets && i < 4; i++)
         mrt_fl[i] = shader->data.fs.output_formats[FRAG_RESULT_DATA0 + i];
      const bool mrt_pack8 = ntargets <= 4 && pvr_apple_mrt_pack8(mrt_fl, ntargets);
      for (unsigned i = FRAG_RESULT_DATA0; mrt2 && i < FRAG_RESULT_DATA0 + ntargets; i++) {
         const enum pipe_format f = shader->data.fs.output_formats[i];
         const unsigned regs = mrt_pack8 && pvr_apple_mrt_pack8_fmt(f) ? 1 : pvr_apple_mrt_regs_pipe(f);
         if (!regs || !shader->data.fs.outputs[i].count || shader->data.fs.outputs[i].start != mrt_reg)
            mrt2 = false;
         mrt_reg += regs;
      }
      if (mrt_reg > 4)
         mrt2 = false;
      /*
       * 2026-12-02 (common/pvr_apple_mrt.h): unused colour slots between targets (or a first slot the shader does
       * not write): any layout whose targets' registers do not overlap and fit in the four. Each target's first
       * register goes to the end of tile from the render's layout (bits 4..5 of its format word, pvr_g4p.c).
       */
      if (ntargets > 1 && !mrt2 && !getenv("G4P_NOMRT") && pvr_apple_mrt_gaps() &&
          (tilebuf || !shader->data.fs.output_tile_buffers)) {
         const bool pack8 = pvr_apple_mrt_pack8_slots(&shader->data.fs.output_formats[FRAG_RESULT_DATA0]);
         unsigned used = 0;
         mrt2 = true;
         for (unsigned i = FRAG_RESULT_DATA0; i < FRAG_RESULT_DATA0 + 4; i++) {
            const enum pipe_format f = shader->data.fs.output_formats[i];
            if (!shader->data.fs.outputs[i].count || f == PIPE_FORMAT_NONE ||
                (tilebuf && (shader->data.fs.output_tile_buffers & BITFIELD_BIT(i - FRAG_RESULT_DATA0))))
               continue;
            const unsigned regs = pack8 && pvr_apple_mrt_pack8_fmt(f) ? 1 : pvr_apple_mrt_regs_pipe(f);
            const unsigned start = shader->data.fs.outputs[i].start;
            if (!regs || start + regs > 4 || (used & BITFIELD_RANGE(start, regs)))
               mrt2 = false;
            else
               used |= BITFIELD_RANGE(start, regs);
         }
      }
      if (ntargets > 1 && !mrt2 && !shader->is_internal && !getenv("G4P_MRT")) {
         for (unsigned i = FRAG_RESULT_DATA0; i < FRAG_RESULT_MAX; i++)
            if (shader->data.fs.outputs[i].count)
               mesa_loge("pco/apple: output %u: start %u count %u format %s (%u regs)", i - FRAG_RESULT_DATA0,
                         shader->data.fs.outputs[i].start, shader->data.fs.outputs[i].count,
                         util_format_short_name(shader->data.fs.output_formats[i]),
                         pvr_apple_mrt_regs_pipe(shader->data.fs.output_formats[i]));
         mesa_loge("pco/apple: %u colour targets: not encodable yet (one only)", ntargets);
         e.failed = true;
      }
      if (getenv("G4P_EMIT2"))
         npo = 2;
      e.emit_word = (uint16_t)(npo << 12 | 0x11c);
   }
   e.home_skip = getenv("G4P_HOMESKIP") ? atoi(getenv("G4P_HOMESKIP")) : 0;
   /*
    * 2026-12-01: compute homes that do not fit the registers go to memory (mapped again below, once the registers
    * left above the scratch are known). 81 homes + 38 memory words hung robustness2 on the phone (2026-12-01); with
    * the register ceiling below r64 and the long-job deadline (2026-12-02) default: on the phone robustness2 compute
    * 11 -> 15 / 20 pass, no hang, nothing lost. Only programs that were refused take memory homes. G4P_NOMEMHOMES=1:
    * refused as before. G4P_MEMHOMECAP=n (test): memory past n home registers in every compute shader with homes
    * (tools: compare against the all-register encoding).
    */
   bool mem_homes = false;
   const bool mem_ok = e.cs && !getenv("G4P_NOMEMHOMES") && !getenv("G4P_NOHOMEREUSE") && !getenv("G4P_NOCSHOMES");
   if ((!e.cs || !getenv("G4P_NOCSHOMES")) && shader->data.common.spilled_temps && !getenv("G4P_NOHOMEREUSE")) {
      if (mem_ok && getenv("G4P_MEMHOMECAP"))
         mem_homes = true;
      else if (!apple_map_homes(&e, shader, PCO_APPLE_MAX_HOMES, false)) {
         if (mem_ok)
            mem_homes = true;
         else
            mesa_loge("pco/apple: home reuse failed: more than %u values live above r31 at once", PCO_APPLE_MAX_HOMES);
      }
   }
   if (e.cs) {
      if (getenv("G4P_REGDBG"))
         mesa_loge("pco/apple: compute: nscratch %u nvtx %u temps %u spilled %u", e.nscratch, e.nvtx,
                   shader->data.common.temps, shader->data.common.spilled_temps);
      e.nscratch = CS_TEMPS + (e.nscratch - e.nvtx);
      e.nvtx = CS_TEMPS;
      e.max_temp = CS_TEMPS;
      pco_foreach_func_in_shader (f, shader)
         e.cs_frame |= cf_list_has_if(&f->body);
      e.cs_frame |= apple_cs_padded(shader);
      e.cs_frame |= !getenv("G4P_NOTGATOM") && shader_has_shared_atomic(shader); /* the atomic loop's mask level */
      e.tgbar_left = shader->data.cs.apple_tgbar_kick ? shader_tgbarriers(shader) : 0;
      e.cs_frame |= e.tgbar_left > 0; /* the barrier's push / pop (enc_tgbarrier) */
      /*
       * 2026-12-01: MAX2 evaluates the ++ twice, so the mask register is one past the next free one (a hole). Kept
       * for programs where that still lands below r32 (their encoding unchanged); where it would land on r32, the
       * mask takes the free register instead (GLES3.1 precision outerproduct.lowp_compute.mat2x3: r9 + 22
       * temporaries, mask r31). G4P_NOCSMASKCHK=1: always the old place.
       */
      if (e.cs_frame && e.nscratch + 1 > APPLE_MAX_REG && e.nscratch <= APPLE_MAX_REG && !getenv("G4P_NOCSMASKCHK")) {
         e.nscratch++;
         e.max_temp = MAX2(e.max_temp, e.nscratch);
      } else if (e.cs_frame) { /* the frame's mask register */
         e.max_temp = MAX2(e.max_temp, ++e.nscratch);
      }
      e.cs_scratch = e.nscratch;
      /*
       * 2026-12-01: the frame's mask register (cs_scratch - 1: r9 + the RA's temporaries, + 1 with the hole above)
       * must be below
       * r32: the push / pop / if forms carry it in a 5-bit field (0x0100 | m << 2: r32 sets the operand's bit-7 flag
       * and reads r0). With 23+ temporaries it landed on r32 / r33 and the GPU hung (GLES3.1 precision
       * asin.lowp_compute.vec3, outerproduct.highp_compute.mat3x2 / mediump_compute.mat2x4, usubborrow.uvec4
       * compute). Refused here, so the pipeline compiles it again with fewer temporaries (pvr_arch_pipeline.c).
       * G4P_NOCSMASKCHK=1: not checked.
       */
      if (e.cs_frame && e.cs_scratch - 1 > APPLE_MAX_REG && !getenv("G4P_NOCSMASKCHK")) {
         cur_igrp = NULL; /* no group yet (a previous shader's would be printed) */
         unsupported(&e, "compute frame mask register above r31", e.cs_scratch - 1);
      }
      if (getenv("G4P_REGDBG"))
         mesa_loge("pco/apple: compute: frame %d, mask register r%u", e.cs_frame, e.cs_scratch - 1);
   }
   e.fs = shader->stage == MESA_SHADER_FRAGMENT;
   if (e.fs) {
      /*
       * temporaries after the pixel output registers actually used (bank 1 r0..: two per 8 / 16-bit target) instead
       * of a fixed 8: registers are scarce (9.60)
       */
      unsigned fs_base = 2;
      for (unsigned l = FRAG_RESULT_DATA0; l < FRAG_RESULT_DATA0 + 8; l++) {
         const pco_range *o = &shader->data.fs.outputs[l];
         if (o->count && !(shader->data.fs.output_tile_buffers & BITFIELD_BIT(l - FRAG_RESULT_DATA0)))
            fs_base = MAX2(fs_base, o->start + o->count);
      }
      fs_base = MIN2(fs_base, FS_TEMPS);
      if (getenv("G4P_FSBASE8"))
         fs_base = FS_TEMPS;
      e.nscratch = fs_base + (e.nscratch - e.nvtx);
      e.nvtx = fs_base;
      e.max_temp = fs_base;
      bool cf = false;
      pco_foreach_func_in_shader (f, shader)
         cf |= cf_list_has_if(&f->body);
      (void)cf;
      { /* the mask's register (its high half): ifs and selects */
         e.fs_mask = e.nscratch++;
         e.max_temp = MAX2(e.max_temp, e.nscratch);
      }
      /* the pixel position, when read: two registers, filled by the prologue */
      bool pos = false;
      pco_foreach_func_in_shader (f, shader)
         pco_foreach_block_in_func (blk, f)
            pco_foreach_igrp_in_block (g, blk) {
               for (unsigned k = 0; k < ARRAY_SIZE(g->srcs.s); k++)
                  pos |= pco_ref_is_reg(g->srcs.s[k]) && pco_ref_get_reg_class(g->srcs.s[k]) == PCO_REG_CLASS_SPEC &&
                         (pco_ref_get_reg_index(g->srcs.s[k]) == PCO_SR_X_P ||
                          pco_ref_get_reg_index(g->srcs.s[k]) == PCO_SR_Y_P);
               /* 9.69: also as an instruction's own operand (GLES3.1 separate_shader.random: alu source x_p) */
               for (unsigned p = 0; p < ARRAY_SIZE(g->instrs); p++) {
                  if (!g->instrs[p])
                     continue;
                  pco_foreach_instr_src (ps, g->instrs[p])
                     pos |= pco_ref_is_reg(*ps) && pco_ref_get_reg_class(*ps) == PCO_REG_CLASS_SPEC &&
                            (pco_ref_get_reg_index(*ps) == PCO_SR_X_P || pco_ref_get_reg_index(*ps) == PCO_SR_Y_P);
               }
            }
      if (pos) {
         e.pos_reg = e.nscratch;
         e.nscratch += 2;
         e.max_temp = MAX2(e.max_temp, e.nscratch);
      }
      /* G4P_FSSTGUARD=5: the coverage for the stores' guard, two registers (when they fit below r32) */
      if (fsst_variant(&e) == 5 && shader_has_fs_store(shader) && e.nscratch + 2 <= APPLE_MAX_REG + 1) {
         e.cov_reg = e.nscratch;
         e.nscratch += 2;
         e.max_temp = MAX2(e.max_temp, e.nscratch);
      }
   }
   if (shader->stage == MESA_SHADER_VERTEX) {
      /* the mask's register (its high half), as in fragment programs (iOS vs-if, 9.50): ifs, loops and selects */
      {
         e.fs_mask = e.nscratch++;
         e.max_temp = MAX2(e.max_temp, e.nscratch);
      }
   }
   /* the ALU ring (blocks of 3), leaving 6 registers for per-group scratch (selects / loads need 5, 9.58) */
   if (!e.cs && e.nscratch + 3 + 6 <= APPLE_MAX_REG + 1) {
      e.ring_base = e.nscratch;
      e.ring_blocks = MIN2(4, (APPLE_MAX_REG + 1 - 6 - e.nscratch) / 3);
      e.nscratch += 3 * e.ring_blocks;
   }
   /* scratch registers for constants: the first ones the shader does not use */
   const unsigned scratch = e.nscratch;
   e.grp_scratch = e.nscratch;
   /*
    * 9.65: per-group scratch past r31 (vertex inputs + RA temporaries + mask fill r0..r31: glmark2 terrain.vert, 11 + 20
    * + 1) runs into the homes, which start at r32: they then start above the scratch (6 for a group, up to 4 more in the
    * sample / unpck paths)
    */
   if ((!e.cs || !getenv("G4P_NOCSHOMES")) && shader->data.common.spilled_temps && e.grp_scratch + 10 > 32)
      e.home_skip = MAX2(e.home_skip, e.grp_scratch + 10 - 32);
   if (mem_homes) {
      /*
       * 2026-12-01: the home registers left above the scratch, less the two for the invocation's spill address and
       * six for borrowed registers (saved above the homes, high_scratch); the rest of the homes in memory
       */
      /*
       * 2026-12-02: within r0..r63 by default. Every compute program verified on the phone stays below r64 (GLES3.1
       * compute list: highest 64 registers, opaque_type_indexing samplercubeshadow); the four robustness2 programs
       * that hung (DEVICE_LOST) were the only ones past it (81 homes from r39, the spill address in r120:r121,
       * borrowed registers to r127), while 18 memory words with the address in r34 passed. Whether r64+ is not
       * addressable by the 0x80 bit of the destination byte (Apple's corpus sets that bit on ~14% of its
       * destinations, the disassembler reads it as a flag) or the instance allocation is limited is open.
       * G4P_MEMREGS=n: the register ceiling (128 = the 2026-12-01 layout).
       */
      const unsigned regmax = MIN2(getenv("G4P_MEMREGS") ? (unsigned)atoi(getenv("G4P_MEMREGS")) : 64u, 128u);
      e.mem_regmax = regmax;
      const pco_range *si = &shader->data.common.spill_info;
      unsigned cap = 32 + e.home_skip + 2 + 6 < regmax ? regmax - (32 + e.home_skip + 2 + 6) : 0;
      if (getenv("G4P_MEMHOMECAP"))
         cap = MIN2(cap, (unsigned)atoi(getenv("G4P_MEMHOMECAP")));
      if (si->count < 2 || si->start + 1 >= 256 || !apple_map_homes(&e, shader, cap, true)) {
         mesa_loge("pco/apple: home reuse failed: more than %u values live above r31 at once (memory homes: spill info "
                   "%u+%u)", cap, si->start, si->count);
         e.failed = true;
      } else if (e.mem_slots) {
         e.mem_base = 32 + e.home_skip + e.nhomes;
         e.nhomes += 2;
         e.max_temp = MAX2(e.max_temp, e.mem_base + 2);
         if (getenv("G4P_WSIDBG") || getenv("G4P_REGDBG"))
            mesa_loge("pco/apple: compute: %u home registers from r%u, %u words in memory per invocation (address in r%u, "
                      "ceiling r%u)", e.nhomes - 2, 32 + e.home_skip, e.mem_slots, e.mem_base, regmax - 1);
      }
   }
   if (getenv("G4P_REGDBG"))
      mesa_loge("pco/apple: stage %d: nvtx %u, ring %u x %u, group scratch from r%u, RA temps %u, homes from r%u", shader->stage,
                e.nvtx, e.ring_base, e.ring_blocks, e.nscratch, shader->data.common.temps, 32 + e.home_skip);
   if (!e.cs && 32 + e.home_skip + (e.home_mapped ? e.nhomes : MIN2(shader->data.common.spilled_temps, PCO_APPLE_MAX_HOMES)) > 128)
      mesa_loge("pco/apple: homes past r127 (from r%u)", 32 + e.home_skip);
   if (e.vin_total) { /* the relocated vertex inputs after the homes */
      e.vin_home = 32 + e.home_skip +
                   (e.home_mapped ? e.nhomes : MIN2(shader->data.common.spilled_temps, PCO_APPLE_MAX_HOMES));
      if (e.vin_home + e.vin_total - PCO_APPLE_VIN_KEEP > 128) {
         mesa_loge("pco/apple: relocated vertex inputs past r127");
         e.failed = true;
      }
      e.max_temp = MAX2(e.max_temp, e.vin_home + e.vin_total - PCO_APPLE_VIN_KEEP);
      if (getenv("G4P_REGDBG"))
         mesa_loge("pco/apple: vertex inputs %u..%u relocated to r%u..", PCO_APPLE_VIN_KEEP, e.vin_total - 1, e.vin_home);
   }

   util_dynarray_init(&shader->binary, shader);
   if (e.pos_reg) {
      /*
       * the pixel position (iOS fs_uint4: `211c 6800`, wait: x / y in r0 / r1; u2f with the 0x80 source flag)
       */
      const unsigned t = e.nscratch;
      e.max_temp = MAX2(e.max_temp, t + 1);
      EMIT(&e, 0x211c, 0x6800, 0x004d);
      EMIT(&e, 0x0199, reg_word(&e, e.pos_reg), 0x8115, 0x0120, 0x0468);
      EMIT(&e, 0x0199, reg_word(&e, e.pos_reg + 1), 0x8515, 0x0120, 0x0468);
      /* the raw value is the sample position in 1/16 pixels (pixel centre: 16 x + 8, g4pgl G4PGL_FC, 9.60) */
      enc_mov_imm(&e, reg_word(&e, t), 0x3d800000);
      enc_alu2(&e, reg_word(&e, e.pos_reg), e.pos_reg, t, ALU_FMUL);
      enc_alu2(&e, reg_word(&e, e.pos_reg + 1), e.pos_reg + 1, t, ALU_FMUL);
   }
   if (e.cov_reg)
      EMIT(&e, 0x8104, (uint16_t)(2 * e.cov_reg), 0x004d); /* the coverage (G4P_FSSTGUARD=5), wait */
   if (shader->stage == MESA_SHADER_FRAGMENT && !e.pos_reg && !e.cov_reg && enc_varying_passthrough(&e, shader)) {
      /* done */
   } else if (shader->stage != MESA_SHADER_VERTEX && shader->stage != MESA_SHADER_FRAGMENT && !e.cs) {
      e.failed = true; /* other stages: not yet (quietly) */
   } else {
      if (e.cs && e.cs_frame) {
         /*
          * The dispatch pads this workgroup to whole 32-instance tasks (pvr_compute_update_kernel_apple): iOS's
          * frame masks the instances from the count on (r0 >= count), tested with g4pframe (9.30): prologue with
          * the count as an immediate, mask push into register M (inside the register window: patched below, once
          * the program's registers are known), pop at the end. No skip branch (its offset reaches 255 bytes).
          */
         const unsigned count = apple_cs_size(shader);
         EMIT(&e, 0x1181, 0x0101 | (count & 0x3f) << 1, 0x0120 | ((count >> 6) & 7) << 1 | ((count >> 10) & 1) << 4,
              0xacb7);
         mask_at = enc_halfwords(&e) + 1;
         EMIT(&e, 0x01c8, 0, 0x0101, 0x0120, 0x46d1);
      }
      /*
       * the relocated vertex inputs, first: before any temporary (now in their registers) is written. 9.69: inputs at
       * r32 and above through the extension-word form (the plain form's 5-bit field read them as r0: found by
       * tools/g4pisa/a8diff.py, precision.matrixcompmult.lowp_vertex.mat4 with 34 input registers)
       */
      /*
       * 2026-11-28: from the top down (a memmove: the homes are above the inputs and overlap those at r32+): upwards,
       * input 12 went to vin_home = r32 before input 32 was read there, so inputs 32.. read inputs 12.. (a8diff:
       * GLES3 transform_feedback.* with 33+ input registers, o30 = vi12 instead of vi32). G4P_VINUP=1: upwards.
       */
      if (getenv("G4P_VINUP")) {
         for (unsigned i = PCO_APPLE_VIN_KEEP; e.vin_home && i < e.vin_total; i++)
            enc_alu2_wide(&e, reg_word(&e, e.vin_home + i - PCO_APPLE_VIN_KEEP), i, i, ALU_OR);
      } else {
         for (unsigned i = e.vin_total; e.vin_home && i-- > PCO_APPLE_VIN_KEEP;)
            enc_alu2_wide(&e, reg_word(&e, e.vin_home + i - PCO_APPLE_VIN_KEEP), i, i, ALU_OR);
      }
      if (e.cs) {
         EMIT(&e, 0x3199, REG3(CS_LID), 0x0100, ALU_OR); /* r5 = r0 | r0: the local index */
         EMIT(&e, 0x1516, 0x0004, 0x004d);               /* r2..r4 = workgroup ID (8.74), wait */
         for (unsigned i = 0; i < 3; i++)
            enc_alu2(&e, REG3(CS_WGID + i), 2 + i, 2 + i, ALU_OR);
         if (e.mem_slots) {
            /*
             * 2026-12-01: the invocation's spill words: base + group * group bytes + local index * 4 slots (the
             * dispatch is linear: the group ID's x is the group's index, pvr_compute_update_kernel_apple; the local
             * index runs to the padded task size)
             */
            const unsigned sb = 4 * e.mem_slots, gb = ALIGN_POT(apple_cs_size(shader), 32) * sb;
            const unsigned si = shader->data.common.spill_info.start;
            enc_mov_imm(&e, REG3(0), gb);
            enc_alu2(&e, REG3(0), CS_WGID, 0, ALU_IMUL);
            enc_mov_imm(&e, REG3(1), sb);
            enc_alu2(&e, REG3(1), CS_LID, 1, ALU_IMUL);
            enc_alu2(&e, REG3(0), 0, 1, ALU_IADD);
            enc_shared_move(&e, REG3(1), si);
            enc_alu2(&e, REG3(0), 0, 1, ALU_IADD);
            enc_shared_move(&e, REG3(1), si + 1);
            enc_alu2(&e, REG3(e.mem_base), 0, 0, ALU_OR);
            enc_alu2(&e, REG3(e.mem_base + 1), 1, 1, ALU_OR);
            shader->data.common.apple_spill_group_bytes = gb;
         }
      }
      pco_foreach_func_in_shader (func, shader) {
         if (func->type != PCO_FUNC_TYPE_ENTRYPOINT) {
            unsupported(&e, "function type", func->type);
            break;
         }
         shader->data.common.entry_offset = 0;
         func->enc_offset = 0;
         if (e.cs || e.fs || shader->stage == MESA_SHADER_VERTEX) {
            enc_cf_list(&e, &func->body, scratch, 0);
         } else {
            pco_foreach_block_in_func (block, func) {
               e.kmask = 0; /* known constants hold within a block only */
               pco_foreach_igrp_in_block (igrp, block) {
                  enc_igrp(&e, igrp, scratch);
                  if (e.failed)
                     break;
               }
            }
         }
      }
   }
   if (e.cs && !e.failed && mask_at) {
      const unsigned m = e.cs_scratch - 1; /* reserved before the groups' scratch registers */
      ((uint16_t *)shader->binary.data)[mask_at] = REG3(m);
      EMIT(&e, 0x21c8, REG3(m), 0x0180 | 4 * m, 0x46d2); /* pop the mask */
   }
   if (e.cs && !e.failed) {
      enc_jump_to_block_end(&e); /* the end word at a 64-byte boundary (8.62; no frame needed: g4pframe) */
      EMIT(&e, 0x8000);
   }
stand_in:
   if (e.failed) {
      util_dynarray_fini(&shader->binary);
      util_dynarray_init(&shader->binary, shader);
      shader->data.common.apple_stub = true;
      shader->data.common.apple_spill_group_bytes = 0;
      if (getenv("G4P_ROGUEFALLBACK"))
         return; /* the old way: pco then encodes for Rogue (it does not run on the A8 and hangs it) */
      /*
       * 9.69: a minimal valid A8 program instead (the draw / dispatch then gives wrong results, which the caller sees,
       * but the GPU never runs non-A8 code: under the Vulkan CTS that hung the GPU and lost the device each time).
       * Vertex: r0 to output 0 with end (8.99); fragment: emit the pixel, end (9.08); compute: end.
       */
      if (shader->stage == MESA_SHADER_VERTEX) {
         EMIT(&e, 0x155e, 0xc100, 0x0000);
      } else if (shader->stage == MESA_SHADER_FRAGMENT) {
         /* the emit word of this shader's outputs (a fixed 211c hung renders of 1- / 4-dword targets) */
         EMIT(&e, e.emit_word ? e.emit_word : 0x211c, 0x0900, 0x8200, 0x8000);
      } else {
         enc_jump_to_block_end(&e); /* compute: the end word at a 64-byte boundary (8.62) */
         EMIT(&e, 0x8000);
      }
      shader->data.common.temps = MAX2(shader->data.common.temps, 8);
      return;
   }
   /*
    * 2026-12-02: a program with memory homes that still ended above its register ceiling (borrowed or scratch
    * registers past the reserve) is refused rather than run (the robustness2 hang)
    */
   if (e.cs && e.mem_slots && e.mem_regmax && e.max_temp > e.mem_regmax) {
      mesa_loge("pco/apple: compute with memory homes uses %u registers, over the ceiling of %u (G4P_MEMREGS)",
                e.max_temp, e.mem_regmax);
      e.failed = true;
      goto stand_in;
   }
   /* the registers the program uses, for the USC allocation */
   shader->data.common.temps = MAX2(shader->data.common.temps, e.max_temp);
   if (getenv("G4P_MINTEMPS") && shader->stage == MESA_SHADER_FRAGMENT && !shader->is_internal) /* experiment: pad the allocation */
      shader->data.common.temps = MAX2(shader->data.common.temps, (unsigned)atoi(getenv("G4P_MINTEMPS")));
   if (getenv("G4P_REGDBG"))
      mesa_loge("pco/apple: stage %d uses %u registers (highest home r%u)", shader->stage, shader->data.common.temps,
                e.home_mapped ? 31 + e.nhomes : 0);
   /* fragment shaders: with 0 temporaries the pixel task does not run; iOS's kicks allocate 8 (9.27) */
   if (shader->stage == MESA_SHADER_FRAGMENT)
      shader->data.common.temps = MAX2(shader->data.common.temps, 8);
   while (shader->binary.size % 64)
      util_dynarray_append_typed(&shader->binary, uint16_t, 0x0000);

   /*
    * G4P_CODEDUMP=FILE: append the program as a JSON line {"name", "stage", "usc": hex}, the format of the iOS
    * capture corpus, for tools/g4pisa/a8isa.py (our encodings checked against Apple's)
    */
   const char *dump = getenv("G4P_CODEDUMP");
   if (dump) {
      /* one write() per line on an O_APPEND file: Zink compiles on several threads, stdio lines interleaved */
      const char *nm = shader->name ? shader->name : "?";
      const size_t cap = strlen(nm) + 128 + 2 * shader->binary.size;
      char *line = malloc(cap);
      if (line) {
         static uint32_t dump_seq;
         const uint32_t seq = p_atomic_inc_return(&dump_seq);
         size_t n = (size_t)snprintf(line, cap, "{\"name\": \"%s\", \"stage\": %d, \"seq\": \"%d.%u\", \"usc\": \"",
                                     nm, shader->stage, (int)getpid(), seq);
         const uint8_t *b8 = shader->binary.data;
         for (unsigned i = 0; i < shader->binary.size && n + 3 < cap; i++)
            n += (size_t)snprintf(line + n, cap - n, "%02x", b8[i]);
         n += (size_t)snprintf(line + n, cap - n, "\"");
         if (shader->stage == MESA_SHADER_COMPUTE) /* the coefficient-register layout (the emulator: a8diff.py) */
            n += (size_t)snprintf(line + n, cap - n, ", \"shmem\": [%u, %u], \"wgid\": [%u, %u], \"spill\": [%u, %u, %u]",
                                  shader->data.cs.shmem.start, shader->data.cs.shmem.count,
                                  shader->data.common.sys_vals[SYSTEM_VALUE_WORKGROUP_ID].start,
                                  shader->data.common.sys_vals[SYSTEM_VALUE_WORKGROUP_ID].count,
                                  shader->data.common.spill_info.start, shader->data.common.apple_spill_group_bytes,
                                  e.mem_slots);
         n += (size_t)snprintf(line + n, cap - n, "}\n");
         const int fd = open(dump, O_WRONLY | O_APPEND | O_CREAT, 0644);
         if (fd >= 0) {
            if (write(fd, line, n) < 0)
               mesa_loge("pco/apple: G4P_CODEDUMP write failed");
            close(fd);
         }
         /* G4P_CODEDUMP_MARK=1: the program's sequence number on stderr, so a log interleaving the test's case names
          * maps each dump line to its case (tools/g4pisa/casemap.py) */
         if (getenv("G4P_CODEDUMP_MARK"))
            fprintf(stderr, "g4p codedump %d.%u\n", (int)getpid(), seq);
         free(line);
      }
   }

   if (pco_should_print_binary(shader))
      pco_print_binary(shader, stdout, "after Apple encoding");
}
