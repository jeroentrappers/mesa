/*
 * Copyright © 2026 Jeroen Trappers
 * SPDX-License-Identifier: MIT
 */

#ifndef PCO_APPLE_HW_H
#define PCO_APPLE_HW_H

/**
 * \file pco_apple_hw.h
 *
 * The register model of Apple's USC in the A8 (G4P), as far as the compiler
 * depends on it. Each value was measured on the device or read from iOS's own
 * programs; linux-on-iphone6 re/GPU-BRINGUP.md has the experiments (the section
 * numbers below).
 *
 * Registers. An instance has 128 temporaries, r0..r127. Instruction operands
 * name a register in 5 bits, so they reach r0..r31 only (8.55; operand bit 7 is
 * a flag, and r32 and above read as r0, 9.58); the two-source form's extension
 * word reaches the rest, which is how values above r31 are moved in and out.
 *
 * Homes. Register allocation works within r0..r31 and spills to the registers
 * above ("homes"): a spilled value is moved to its home after its definition
 * and back into one of the three reload registers r0..r2 before each use. pco
 * names homes as temporaries from PCO_APPLE_HOME_BASE, one index per spilled
 * value; the encoder maps the indices onto r32..r127 by lifetime (pco_apple.c
 * apple_map_homes) and, in compute programs, onto memory past that.
 */

/** Highest register an instruction operand can name (5-bit fields). */
#define APPLE_MAX_REG 31

/** Temporaries per instance: r0..r127. */
#define APPLE_NUM_TEMPS 128u

/** Reload registers r0..r2: a spilled value is moved into one of these before
 * each instruction that reads it. */
#define APPLE_RELOAD_REGS 3u
#define APPLE_RELOAD_MASK ((1u << APPLE_RELOAD_REGS) - 1)

/** Shared registers a program can read (sh0..sh255; past them the register
 * file's power-on pattern, 9.60). */
#define APPLE_NUM_SHARED_REGS 256u

/**
 * pco's index of the first home: temporary PCO_APPLE_HOME_BASE + n is home n.
 * Base + 96 stays within ROGUE_MAX_REG_OFFSET (255), so pco_legalize.c needs no
 * index register for the first 96.
 */
#define PCO_APPLE_HOME_BASE 128u

/** Homes in registers: r32..r127. */
#define PCO_APPLE_MAX_HOMES (APPLE_NUM_TEMPS - (APPLE_MAX_REG + 1))
/* a bank-1 compute program's homes in bank 3 */
#define PCO_APPLE_B3HOMES_MAX 24

/**
 * Home indices pco can name: the base plus these stay within the 11-bit
 * register fields of pco's group variants (pco_map.h pco_igrp_dest_variant, at
 * most 1920); past them a home would go through idx0, which the encoder
 * refuses. pco_ra.c compacts the indices by lifetime before the table fills.
 */
#define PCO_APPLE_HOME_INDICES 1900u

#endif /* PCO_APPLE_HW_H */
