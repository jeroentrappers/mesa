/*
 * Copyright © 2026 Jeroen Trappers
 * SPDX-License-Identifier: MIT
 */

#ifndef PCO_APPLE_ISA_H
#define PCO_APPLE_ISA_H

/**
 * \file pco_apple_isa.h
 *
 * Instruction words of Apple's USC in the A8. Code is a stream of little-endian
 * 16-bit words; bit 8 of a word means another word of the same instruction
 * follows. The forms and their fields are those of linux-on-iphone6
 * tools/g4pisa/a8isa.py (checked against iOS's own A8 programs by `a8isa.py
 * --test`); a constructor here only names what that table names, the bits it
 * does not understand stay literal where they are used.
 */

#include <stdint.h>

/** End of program. */
#define A8_END 0x8000

/** Padding (a program ends on a 64-byte boundary). */
#define A8_PAD 0xc000

/**
 * Wait for the outstanding loads, samples and memory accesses of wait group @g
 * (0..7) before the next instruction reads their registers (`004d`, `024d`,
 * ...: bits 9..11).
 */
#define A8_WAIT(g) ((uint16_t)(0x004d | (g) << 9))

/**
 * First word of the two-source ALU form (`x199 W1 W2 op`, a8isa.py "alu2"):
 * bits 11..13 select the register bank, bank 1 in fragment programs (0199),
 * bank 3 in vertex and compute programs (3199).
 */
#define A8_ALU2_W0(fs) ((uint16_t)((fs) ? 0x0199 : 0x3199))

/**
 * The register move's last two words (`x198 W1 W2 0154 0038`, a8isa.py "mov"):
 * fixed in every move iOS emits, their meaning not known. Two words: for an
 * EMIT() list.
 */
#define A8_MOV_TAIL 0x0154, 0x0038

/* ALU operations of the two-source form (its last word, 8.55): rd = a op b,
 * 32-bit */
#define ALU_FADD 0x0044
#define ALU_FMUL 0x0048
#define ALU_OR 0x00ce
#define ALU_IADD 0x00a1
#define ALU_IMUL                                                      \
   0x00a2 /* the low 32 bits (brkosebay g5p binop_code: iadd a1, imul \
             a2), 9.69 */
#define ALU_AND 0x00c8
#define ALU_XOR 0x00c6

#endif /* PCO_APPLE_ISA_H */
