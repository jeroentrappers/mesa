/*
 * Copyright © 2026 Jeroen Trappers
 * SPDX-License-Identifier: MIT
 */

#ifndef PCO_APPLE_PRIV_H
#define PCO_APPLE_PRIV_H

/**
 * \file pco_apple_priv.h
 *
 * The encoder for Apple's USC (the A8, "G4P", a PowerVR 6XT derivative; the
 * apple-g4p kernel driver). pco's IR, after its passes and register allocation,
 * is encoded per instruction group in Apple's format instead of Rogue's. Only
 * encodings checked on the hardware are used (linux-on-iphone6
 * re/GPU-BRINGUP.md); a shader with anything else gets a minimal stand-in
 * program and the refused operation is logged (pco_apple_refusal).
 *
 *   pco_apple.c        the program frame, the group dispatch and the entry
 * point (pco_encode_ir_apple) pco_apple_regs.c   operands and registers:
 * register words, scratch, borrowing, the reload registers pco_apple_alu.c
 * moves, immediates and arithmetic: ALU forms, integer operations, min / max,
 * selects pco_apple_tex.c    texture sampling and varying iteration
 *   pco_apple_mem.c    shared memory, its atomics and the workgroup barrier
 *   pco_apple_homes.c  homes: spilled values above r31 and, for compute, in
 * memory pco_apple_frag.c   fragment specifics: the execution mask, store
 * guards, discard, depth output pco_apple_cf.c     control flow: jumps, ifs,
 * breaks and loops
 *
 * The register model is in pco_apple_hw.h.
 */

#include "pco.h"
#include "pco_builder.h"
#include "pco_internal.h"
#include "pco_apple_isa.h"
#include "common/pvr_apple_mrt.h"
#include "common/pvr_apple_options.h"
#include "util/log.h"
#include "util/u_atomic.h"
#include "util/u_dynarray.h"

#include <fcntl.h>
#include <stdbool.h>
#include <stdint.h>
#include <string.h>
#include <unistd.h>

/** The state of one program's encoding. */
struct apple_enc {
   struct util_dynarray *buf;
   pco_shader *shader;
   unsigned max_temp; /* highest temporary register used + 1 */
   /* vertex input registers: they come first in the A8's register window, pco's
    * temps after */
   unsigned nvtx;
   /* first scratch register (above everything the shader uses) */
   unsigned nscratch;
   /*
    * vertex / fragment ALU ops take their scratch registers (constants, shared
    * registers, the fmad product) from a ring of blocks of 3 above the shader's
    * registers, reused every ring_blocks ops
    */
   unsigned ring_base, ring_blocks, ring_pos;
   /* compute: scratch registers are live within one group only; reset to this
    * per group */
   unsigned cs_scratch;
   unsigned cs_mask; /* the compute frame's mask register (below r32) */
   unsigned cs_lid; /* the local index's copy (CS_LID; the workgroup ID's x / y / z follow) */
   /* compute: the program starts with iOS's frame (mask register cs_scratch -
    * 1) */
   bool cs_frame;
   bool in_loop; /* encoding a loop body (ifs that only break are breaks) */
   /* experiment G4P_FMAORD: the in-place literal FMAs of the innermost loop body (halfword offset, length) */
   unsigned fma_at[1024], fma_len[1024], fma_n;
   /* encoding the body of an if that also breaks (apple_enc_cf_list): its cndsm
    * is the break after */
   bool skip_cndsm;
   /* G4P_CFBORROW: the borrowed pair of a control-flow compare
    * (fs_cmp_scratch), 0 = none */
   unsigned cf_borrow;
   unsigned cf_home; /* its first home (the saved values) */
   /* fragment: the register whose high half holds the mask (9.47), 0 = none */
   unsigned fs_mask;
   /* fragment: mask pushes open (0: the next push takes an immediate source) */
   unsigned fs_depth;
   /* vertex / fragment: the first per-group scratch register (after the ring)
    */
   unsigned grp_scratch;
   pco_igrp *cur_igrp; /* the group being encoded */
   bool home_mapped; /* home indices remapped by lifetime (apple_map_homes) */
   /* fragment: the pixel emit's first word, N << 12 | 0x11c for N output
    * registers (9.67) */
   uint16_t emit_word;
   /* home index - PCO_APPLE_HOME_BASE -> register above r31 - 32 */
   uint8_t home_map[PCO_APPLE_HOME_INDICES];
   unsigned nhomes; /* registers above r31 the map uses */
   /*
    * 2026-12-01: compute homes in memory when more than fit r32..r127 are live
    * at once (apple_map_homes): per home index its slot + 1 (0: a register);
    * mem_slots words per invocation; the invocation's slot-0 address (lo, hi)
    * is kept in the two registers from mem_base (set in the prologue)
    */
   uint16_t home_mem[PCO_APPLE_HOME_INDICES];
   unsigned mem_slots, mem_base;
   /* 2026-12-02: memory homes: the program's registers stay below this (0: no
    * ceiling) */
   unsigned mem_regmax;
   /* experiment: homes start this far above r32 (G4P_HOMESKIP) */
   unsigned home_skip;
   /* vertex: the shader's input registers when some are relocated above r31,
    * else 0 */
   unsigned vin_total;
   /* vertex: where input PCO_APPLE_VIN_KEEP lives once relocated (0: not
    * relocated) */
   unsigned vin_home;
   /* reload registers r0..r2 taken as scratch in it (homes in use, 9.63) */
   unsigned reload_taken;
   /* 2026-11-28: registers borrowed as scratch for one group (saved above the
    * homes, restored after it) */
   /* 8 gave a8diff mismatches in compute (2026-11-28): borrow_max */
   unsigned borrow_n, borrow_reg[6], borrow_home[6];
   unsigned disc_src;
   bool in_sel; /* encoding a select group (apple_enc_movc_group) */
   /* the discard condition is a constant (9.69: discard.basic_always kept its
    * pixels) */
   bool disc_const_ok;
   uint32_t disc_const;
   /* compute: the register holding index register 0 / 1's value, +1 (0:
    * none; 9.69) */
   unsigned idx_val[2];
   /* fragment: the tile's colour is in the output registers (211c 2900
    * 0200, 9.60) */
   bool tile_loaded;
   /* fragment: the program writes no colour output (all writes masked, depth
    * only) */
   bool fs_noout;
   /* fragment: the pixel position x (y in the next), loaded in the prologue; 0
    * = unused */
   unsigned pos_reg;
   /* fragment (G4P_FSSTGUARD=5): the coverage, read in the prologue (two
    * registers); 0 = unused */
   unsigned cov_reg;
   unsigned fsst_mask;
   /* the open store guard's mask register (its high half), 0: fs_mask */ /* fragment:
                                                                             the
                                                                             register
                                                                             tested
                                                                             into
                                                                             p0
                                                                             for
                                                                             the
                                                                             discard
                                                                             feedback
                                                                             (~0:
                                                                             none)
                                                                           */
   bool cs; /* compute: fixed register layout (CS_*) */
   bool fs; /* fragment: every register in bank 1 (FS_TEMPS) */
   bool b1; /* temporaries in bank 1: fragment programs, and compute with G4P_CSBANK1 (2026-12-21) */
   bool failed;
   /* compute: Apple barriers still to encode (their N counts down,
    * apple_enc_tgbarrier) */
   unsigned tgbar_left;
   /* pco registers (A8 numbering) whose value is a known constant, set by an
    * immediate move in this block */
   uint64_t kmask;
   /* 2026-12-21: known constants whose move was left out (only literal FMAs read them before the register is
    * written again); written on demand by apple_kvirt_flush */
   uint64_t kvirt;
   /* G4P_CSBANK1: a spilled FMA's home register (pco_apple.c apple_spill_fma_triple); fuse_state 1: the FMA next,
    * 2: the home store next (left out) */
   unsigned fuse_home, fuse_state;
   /*
    * G4P_CSB3HOMES (2026-12-21): a bank-1 compute program's homes in bank 3 from CS_B3HOME (Apple's fma:16 keeps 8
    * of its accumulators there, `199a 030e ..`); fuse_b3: the fused FMA's home is one of them
    */
   bool b3homes, fuse_b3;
   /* 2026-12-21: a loop break's compare left out of its block (apple_brk_take), written by enc_break straight into
    * the predicate: its condition register, test type / relation and operands */
   bool brk_ok;
   unsigned brk_c, brk_type, brk_cond;
   pco_ref brk_a, brk_b;
   uint32_t kval[64];
};

/*
 * Compute register layout. At entry r0 = the instance's index in its workgroup
 * (8.74); the prologue copies it to CS_LID and loads the workgroup ID (`1516
 * 0004` + wait: r2..r4) into CS_WGID..+2. The store (8.52) takes its address
 * from r0:r1 and its data from r2, so r0..r4 stay free for that; pco's
 * temporaries start at CS_TEMPS.
 */
#define CS_LID 5
#define CS_WGID 6
#define CS_TEMPS 9
/* bank-3 homes of a bank-1 compute program: r8.. (r0..r4 the dispatch's inputs), at most CS_B3HOMES_MAX */
#define CS_B3HOME 8
#define CS_B3HOMES_MAX PCO_APPLE_B3HOMES_MAX

/*
 * Fragment register layout (9.33): iOS's fragment programs keep everything in
 * register bank 1 (operand words 0x01xx: the iterate's and the sample's
 * registers, the output registers 0.. that the emit reads); bank 3 (0x03xx) is
 * another file. pco's temporaries go to bank 1 above the output registers;
 * moves are `0198 d (0x0100 | s << 2) 0154 0038`, two-source ALU ops the bank-1
 * form (W0 bit 12 clear: 0x0199) and packs `0189`.
 */
#define FS_TEMPS 8

#define EMIT(e, ...)                                 \
   do {                                              \
      const uint16_t _w[] = { __VA_ARGS__ };         \
      apple_emit(e, _w, sizeof(_w) / sizeof(_w[0])); \
   } while (0)

/* a register in the program's bank (fragment programs: bank 1, 9.27); REG3:
 * compute's bank 3 */
#define REG(r) apple_reg_word(e, r)
#define REG3(r) (uint16_t)(0x0300 | 2 * (r))
/* the compute frame mask's two words (Apple's high-half form `01c8 0115 012a` ran the same) */
#define CSMW1(e, m) apple_reg_word((e), (m))
#define CSMW2(e, m) ((uint16_t)(0x0100 | (m) << 2))

/* G4P_SMPDBG=1 names the sample encoder's refusing line */
#define SMP_FAIL()                                                         \
   do {                                                                    \
      if (g4p_opt(SMPDBG))                                                 \
         mesa_loge("pco/apple: smp refused at %s:%d", __FILE__, __LINE__); \
      return false;                                                        \
   } while (0)

/* the fragment store guard variant without the switch (pco_apple_frag.c
 * apple_fsst_variant) */
#define FSST_DEFAULT 5u

/* pco_apple.c */
unsigned apple_enc_halfwords(struct apple_enc *e);
void apple_emit(struct apple_enc *e, const uint16_t *w, unsigned n);
void apple_fma_reorder(struct apple_enc *e, bool cnt, unsigned start, unsigned from);
void apple_unsupported(struct apple_enc *e, const char *what, unsigned arg);
unsigned apple_b3_home(struct apple_enc *e, pco_ref ref);
void apple_enc_igrp(struct apple_enc *e, pco_igrp *igrp, unsigned scratch);
bool apple_is_io(pco_ref ref, enum pco_io io);
void apple_enc_igrp_ops(struct apple_enc *e, pco_igrp *igrp, unsigned scratch);

/* pco_apple_regs.c */
uint16_t apple_reg_word(struct apple_enc *e, unsigned r);
unsigned apple_hw_reg(struct apple_enc *e, pco_ref ref);
bool apple_ref_has_mods(pco_ref ref);
pco_ref apple_group_src(pco_igrp *igrp, pco_ref ref);
void apple_kvirt_flush(struct apple_enc *e, pco_igrp *igrp, bool all);
unsigned apple_high_scratch(struct apple_enc *e);
bool apple_reg_kept(const struct apple_enc *e, unsigned r);
unsigned apple_borrow_scratch(struct apple_enc *e);
void apple_reload_release(struct apple_enc *e, unsigned r);
unsigned apple_scratch_pair(struct apple_enc *e);
unsigned apple_reload_scratch(struct apple_enc *e);
unsigned apple_src_to_reg(struct apple_enc *e, pco_ref ref, unsigned scratch);
uint16_t apple_dst_word(struct apple_enc *e, pco_ref ref);
unsigned
apple_vertex_src_reg(struct apple_enc *e, pco_ref ref, unsigned scratch);
bool apple_ref_const(pco_ref ref, uint32_t *val);
bool apple_ref_known(struct apple_enc *e, pco_ref ref, uint32_t *val);
unsigned apple_new_scratch(struct apple_enc *e);
unsigned apple_int_src(struct apple_enc *e, pco_ref ref);

/* pco_apple_alu.c */
bool apple_enc_unpack(struct apple_enc *e, pco_igrp *igrp, pco_instr *instr);
bool apple_enc_pack(struct apple_enc *e, pco_igrp *igrp, pco_instr *instr);
void apple_enc_mov_imm(struct apple_enc *e, uint16_t dst, uint32_t imm);
void apple_enc_alu_lit(struct apple_enc *e,
                       uint16_t dst,
                       uint32_t imm,
                       unsigned rb,
                       uint16_t code,
                       bool negb);
void apple_enc_alu2(struct apple_enc *e,
                    uint16_t dst,
                    unsigned ra,
                    unsigned rb,
                    uint16_t op);
bool apple_enc_shared_move(struct apple_enc *e, uint16_t dst, unsigned n);
void apple_enc_alu2_wide(struct apple_enc *e,
                         uint16_t dst,
                         unsigned ra,
                         unsigned rb,
                         uint16_t op);
bool apple_enc_move(struct apple_enc *e, uint16_t dst, pco_ref src);
bool apple_enc_int(struct apple_enc *e, pco_igrp *igrp, pco_instr *instr);
bool apple_enc_minmax_group(struct apple_enc *e, pco_igrp *igrp);
bool apple_movc_operand(pco_igrp *igrp,
                        pco_ref ref,
                        pco_ref *out,
                        bool *zero,
                        unsigned depth);
bool apple_enc_movc_group(struct apple_enc *e, pco_igrp *igrp);
bool apple_enc_dual_move_group(struct apple_enc *e, pco_igrp *igrp);

/* pco_apple_tex.c */
unsigned apple_shared_base(pco_ref ref);
bool apple_is_samp_num(struct apple_enc *e, pco_ref ref);
void apple_enc_samp_num(struct apple_enc *e, uint16_t dst);
bool apple_enc_tex(struct apple_enc *e, pco_igrp *igrp, pco_instr *instr);
bool apple_enc_varying_passthrough(struct apple_enc *e, pco_shader *shader);

/* pco_apple_mem.c */
bool apple_enc_load(struct apple_enc *e, pco_igrp *igrp, pco_instr *instr);
bool apple_enc_atomic(struct apple_enc *e, pco_igrp *igrp, pco_instr *instr);
bool apple_enc_store(struct apple_enc *e, pco_igrp *igrp, pco_instr *instr);
unsigned apple_shm_doublings(void);
bool apple_shader_has_shared_atomic(pco_shader *shader);
void apple_shm_keep_idx(struct apple_enc *e, pco_ref m);
bool apple_enc_shared_atomic_group(struct apple_enc *e, pco_igrp *igrp);
unsigned apple_shader_tgbarriers(pco_shader *shader);
bool apple_enc_tgbarrier(struct apple_enc *e);

/* pco_apple_homes.c */
void apple_enc_home_read(struct apple_enc *e, uint16_t dst, unsigned r);
unsigned apple_mem_home(struct apple_enc *e, pco_ref ref);
bool apple_enc_mem_home(struct apple_enc *e,
                        pco_igrp *igrp,
                        unsigned ms,
                        unsigned md,
                        pco_ref sr,
                        pco_ref dr);
bool apple_map_homes(struct apple_enc *e,
                     pco_shader *shader,
                     unsigned cap,
                     bool mem);

/* pco_apple_frag.c */
unsigned apple_fsst_variant(struct apple_enc *e);
bool apple_shader_has_fs_store(pco_shader *shader);
bool apple_fsst_guard_begin(struct apple_enc *e);
unsigned apple_if_depth_max(bool cs);
void apple_fsst_guard_end(struct apple_enc *e, bool guard);
bool apple_fsst_apple_form(struct apple_enc *e, unsigned data, unsigned pair);
bool apple_enc_discard_group(struct apple_enc *e, pco_igrp *igrp);
bool apple_enc_depthf_group(struct apple_enc *e, pco_igrp *igrp);
void apple_fs_mask_op(struct apple_enc *e, uint16_t op, bool imm_src, bool last);

/* pco_apple_cf.c */
void apple_enc_jump_to_block_end(struct apple_enc *e);
void apple_enc_jump_word(struct apple_enc *e, uint16_t cond, int32_t off);
void apple_enc_jump_patch(struct apple_enc *e, unsigned at, int32_t off);
bool apple_cf_list_has_if(struct list_head *list);
void apple_enc_jump_back(struct apple_enc *e, unsigned start);
void apple_enc_cf_list(struct apple_enc *e,
                       struct list_head *list,
                       unsigned scratch,
                       unsigned depth);

#endif /* PCO_APPLE_PRIV_H */
