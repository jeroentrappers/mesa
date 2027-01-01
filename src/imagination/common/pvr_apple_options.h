/*
 * Copyright © 2026 Jeroen Trappers
 * SPDX-License-Identifier: MIT
 */

#ifndef PVR_APPLE_OPTIONS_H
#define PVR_APPLE_OPTIONS_H

#include <stdbool.h>
#include <stdlib.h>
#include <string.h>

/**
 * \file pvr_apple_options.h
 *
 * The A8 (apple-g4p) driver's environment variables, one table for the
 * compiler, the Vulkan driver and the winsys. Every variable is read once, the
 * first time any of them is asked for; G4P_HELP=1 prints this table, and a
 * G4P_* variable that is not in it is reported (a typo, or a switch that no
 * longer exists).
 *
 * Kinds:
 *   DEBUG  diagnostic output only, the code is unchanged
 *   TOOL   for test tools (the drm-shim triage, code dumps, the poly kernel
 * builds) EXP    an experiment: a candidate encoding or path, off until it is
 * proven on the phone OFF    turns off a mechanism that is on by default (to
 * bisect a failure) TUNE   a limit or a value to try (a number unless stated
 * otherwise)
 */

#include <stdbool.h>

/* clang-format off */
#define PVR_APPLE_OPTIONS(X)                                                                                         \
   /* --- compiler: register allocation and spilling (pco_ra.c) --- */                                               \
   X(BATCHFILL, EXP, "fill spill rounds from nodes not reached, from round n on")                            \
   X(FILLSIZE, EXP, "compute values above which spill rounds are filled from round 32 (default 12000; every stage 30000)")                    \
   X(FSTEMPS, TUNE, "fragment programs' register budget (default 22)")                                               \
   X(TEMPS, TUNE, "every stage's register budget")                                                                   \
   X(HOMECOMPACT_AT, TOOL, "compact the home indices from n indices on, every round (emulator checks)")              \
   X(NOREMAT, OFF, "spilled constants go to homes instead of being made again before each use")                      \
   X(NOVECSPILL, OFF, "no vector spilling")                                                                          \
   X(POLY_NOVECSPILL, OFF, "no vector spilling in the geometry / tessellation emulation's compute programs")         \
   X(RADBG, DEBUG, "register allocation statistics (2: the shader at a failure)")                                    \
   X(RAOLDINTF, TOOL, "build the interference graph with the old pairwise loop (equivalence checks)")                \
   X(SPILLDBG, DEBUG, "vector spills logged")                                                                        \
   X(SPILLVECSRC, OFF, "vec sources are not spilled to homes")                                                       \
   X(VECSPILL_CS, EXP, "vector spilling in every compute program, not only those that failed to allocate")           \
   X(VECSPILL_FORCE, TOOL, "spill n vectors of a program that allocated (emulator checks)")                          \
   /* --- compiler: NIR passes (pco_nir*.c) --- */                                                                    \
   X(GPUXFER_NULLGUARD, DEBUG, "null-descriptor guards in the transfer programs too")                                \
   X(MEMVEC16, TUNE, "memory accesses of up to 16 words instead of 4")                                               \
   X(NOSINKBUF, OFF, "buffer loads are not sunk to their uses")                                                      \
   X(NOPIPECACHE, OFF, "compiled pipelines are neither kept nor looked up (pvr_compile_cache.c)")                    \
   X(PIPECACHEVERIFY, DEBUG, "a cached pipeline is compiled again and compared")                                     \
   X(PIPECACHEDBG, DEBUG, "the compile cache's hits and misses at the end")                                          \
   X(NOLOADREMAT, OFF, "vertex programs do not load read-only values again in each block")                           \
   X(PACKDBG, DEBUG, "the uses of 64-bit packs left after the folds")                                                \
   X(SMPGRAD2D, EXP, "fragment 2D textureGrad as the 01b8 form (inferred)")                                          \
   X(FSUBOMAX, TUNE, "fragment programs: uniform buffer dwords moved to shared registers (default 256)")          \
   X(VSUBOMAX, TUNE, "vertex programs: uniform buffer dwords moved to shared registers (default 128)")            \
   /* --- compiler: translation and legalisation --- */                                                               \
   X(HOMEDBG, DEBUG, "home legalisation logged")                                                                     \
   /* --- compiler: workgroup barriers (pco_nir_sync.c) --- */                                                        \
   X(TGBARRIER, OFF, "workgroup barrier: Apple's form by default; 0: none (refused), spin: the software barrier")    \
   /* --- compiler: the A8 encoder (pco_apple.c) --- */                                                               \
   X(BORROWDBG, DEBUG, "register borrowing logged")                                                                  \
   X(CODEDUMP, TOOL, "append every encoded program to FILE as a JSON line")                                          \
   X(CODEDUMP_MARK, TOOL, "each code dump's sequence number on stderr")                                              \
   X(VREGSPILLGFXMAX, TUNE,"spill rounds after which vertex / fragment vreg spilling stops (160)")                   \
   X(NORGB32BUF, OFF, "no 96-bit (RGB32) uniform texel buffers (three R32 fetches), so no GL_OES_texture_buffer")          \
   X(NOBATCHFILL, OFF, "compute: spill rounds past the 256th not filled from unreached nodes (old)")          \
   X(NOUSCCACHE, OFF, "internal USC programs: compile every time (no cache; old)")                                           \
   X(NOTWTILES, OFF, "CPU twiddle transfers in 8 x 8 blocks only (no 16 KiB tiles through a cached buffer)")                 \
   X(TWTILESUP, OFF, "twiddle tiles also when the twiddled side is written (uploads; 512 x 512 was slower)")                 \
   X(NOTWQUADS, OFF, "CPU twiddle reorder per texel (not 2 x 2 quads, NEON zip / unzip of two rows)")                        \
   X(NOTWSEQ, OFF, "upload 8x8 twiddle blocks through a stack buffer instead of straight in memory order")                   \
   X(ASYNCRENDER, OFF, "renders return after the kick (kernel fence; the next GPU or CPU job waits for it)")                 \
   X(NOWG3D, OFF, "the group ID's y / z divided out of a linear grid (default: from the kick, iOS's grid kick)") \
   X(CSBANK1, OFF, "0: compute temporaries in bank 3 (default bank 1, as iOS; falls back where a form refuses)")      \
   X(NOSPILLFUSE, OFF, "bank-1 compute: a spilled FMA keeps its home read / store (not one FMA on the home)")      \
   X(NOLOWMASK, OFF, "bank-1 compute: the frame mask register after the temporaries (refused above r31)")       \
   X(CSB1TEMPS, OFF, "bank-1 compute: the register allocator's budget (default 52)")                             \
   X(LOWMASKALL, OFF, "bank-1 compute: the frame mask register always r9 (temporaries from r10)")            \
   X(CSB1SPILL, TUNE, "bank-1 compute that spills keeps n temporaries (default 48; homes in bank 3)")              \
   X(CSB3HOMES, OFF, "0: bank-1 compute homes not in bank 3 (default: r8.., Apple's fma:16, FMAs in place)")  \
   X(NOLOWCLASS, OFF, "bank-1 compute: no r0..r31 register class for values non-FMA instructions use")        \
   X(FMAORD, OFF, "0: in-place FMA runs in their allocated order (default: interleaved, register banks apart)")  \
   X(RABANK, OFF, "compute: registers of nearby scalars in different banks (r mod 4)")  \
   X(LOWCLASSN, TUNE, "bank-1 compute low register class: n temporaries from the first (default 20: r10..r29)")  \
   X(NOCSSKIP, OFF, "compute if / else bodies without the skip when no lane takes them")                             \
   X(NOBLITFAST, OFF, "CPU transfers: 8-bit filtered blits address every tap (old)")                                         \
   X(NOBLITHALF, OFF, "exact 2x 8-bit linear blits through the float filter (not the integer (a+b+c+d+2)>>2)")               \
   X(NODIRECTXFER, OFF, "CPU transfers: stage 1:1 twiddle-block copies in cached memory (old)")                              \
   X(NOHIC, OFF, "VK_EXT_host_image_copy not advertised (Zink uploads through staging buffers; old)")                        \
   X(FSSTGUARD, EXP, "the fragment store guard variant (default 5, 0: none)")                                        \
   X(IFDEPTH, EXP, "the deepest if nesting to encode")                                                               \
   X(MEMHOMECAP, TOOL, "memory homes past n home registers in every compute shader (emulator checks)")               \
   X(MEMHOMES, TOOL, "memory homes for every compute shader with more homes than registers")                         \
   X(NOATOMIC, OFF, "no compute atomics (refused)")                                                                  \
   X(NOBORROW, OFF, "no register borrowing")                                                                         \
   X(NOHOMEREUSE, OFF, "no home register reuse by lifetime")                                                         \
   X(NOFSMEMHOMES, OFF, "fragment programs past the home registers are refused (no homes in memory per pixel)")      \
   X(NOMEMHOMES, OFF, "no memory homes: compute programs past the home registers are refused")                       \
   X(REGDBG, DEBUG, "register layout of each program")                                                               \
   X(RELOADDBG, DEBUG, "reload register use logged")                                                                 \
   X(SELDBG, DEBUG, "select encoding logged")                                                                        \
   X(SMPDBG, DEBUG, "the sample encoder's refusing line")                                                            \
   X(TAP, DEBUG, "replace the outputs with hardware register n as f16")                                              \
   X(INDIRECTREC, OFF, "indirect draw / dispatch parameters read at record time (old)")                              \
   /* --- Vulkan: pipelines and shaders --- */                                                                        \
   X(DESCMEM, TOOL, "every used descriptor set in memory")                                                           \
   X(DESCRESV, TUNE, "a flat shared-register reserve for descriptors")                                               \
   X(INDBG, DEBUG, "the stages' inputs")                                                                             \
   X(NOF64, OFF, "no shaderFloat64")                                                                                 \
   X(NOINT64, OFF, "no shaderInt64")                                                                                 \
   X(NORETRY, OFF, "no recompile with fewer registers after a refusal")                                              \
   X(NULLGUARD, EXP, "null-descriptor guards for Zink too")                                                          \
   X(REFUSEABORT, TOOL, "an encoder refusal ends the process with its reason (shim triage)")                         \
   X(REFUSEPIPE, TOOL, "pipeline creation fails on a refusal (the Vulkan CTS runs)")                                 \
   X(RETRYROUNDS, TUNE, "retry with fewer registers only below n spill rounds (default 40)")                         \
   X(RETRYWORK, TUNE, "no further retry past n million spill rounds x values (default 16)")                          \
   X(RETRYSTEP4, TUNE, "retry steps 4, 8 instead of 4, 6, 8")                                                        \
   X(SHDBG, DEBUG, "each stage's shared-register count")                                                             \
   /* --- Vulkan: features and formats --- */                                                                         \
   X(NOFBFETCH, OFF, "no KHR_dynamic_rendering_local_read / EXT_rasterization_order_attachment_access")               \
   X(F16, EXP, "shaderFloat16 (16-bit floats in 32 bits)")                                                           \
   X(FMTDBG, DEBUG, "which image shapes are refused")                                                                \
   X(INT16, EXP, "shaderInt16 (16-bit integers in 32 bits)")                                                         \
   X(NOSMALLSTORE, OFF, "no 8 / 16-bit storage, shaderInt8 / shaderInt16 (on since 2027-01-01: all 1719 storage cases pass)") \
   X(NOBDA, OFF, "no bufferDeviceAddress / VK_KHR_buffer_device_address (on since 2027-01-01)")                      \
   X(NOXQUEUES, OFF, "no compute-only / transfer-only queue families (two general ones)")                           \
   X(NOADDRREMAT, OFF, "no recomputing of shared 2x32 global addresses before each access")                        \
   X(NOSMALLEXT, OFF, "8 / 16-bit integers widened by a move (upper bits as they come; old)")                      \
   X(NOF16RTZ, OFF, "f2f16 / f2f32 (float16): the encoder forms, no IEEE edge fixes, unspecified toward zero (old)") \
   X(NOFMTLESSALPHA, OFF, "formatless image loads out of bounds give (0, 0, 0, 1) whatever the view (as before 12-30)") \
   X(DBGTEXZERO, TOOL, "mask: compute texture ops give zero (1 tex, 2 txl, 4 txd, 8 txf, 16 other; hang bisection)")  \
   X(NOLOOPLONGJOB, OFF, "compute programs with a loop keep the size-based job deadline (not the longest)")          \
   X(NOCSMSVTX, OFF, "compute multisample fetches in the fragment form (018d), not the vertex form (05ad)")          \
   X(UNROLLCAP, TUNE, "[[unroll]] hints kept up to this instruction cost x trip count (default 6144)")             \
   X(NOUNROLLCAP, OFF, "every [[unroll]] hint kept, whatever the loop's size")                                       \
   X(NOROBUST2ALPHA, OFF, "robustness2 out-of-bounds texelFetch gives zero alpha for views without alpha too")       \
   X(NOMSARRSNO, OFF, "vertex / compute 2D multisample array fetches without the sample word (every index one sample)") \
   X(NOROBUSTLOD, OFF, "robustImageAccess: texelFetch levels not checked against the image's level count")         \
   X(NOSTOREGUARD, OFF, "storage image stores / atomics bounds-checked only with robustness")         \
   X(NOROBUSTTXF, TOOL, "robustImageAccess: texelFetch not bounded in the shader (hang bisection)")              \
   X(NOROBUST2ZERO, OFF, "robustBufferAccess2 loads past the range read element 0 (as robustness 1)")             \
   X(NOFP64MUL2, OFF, "64-bit multiplies by +-2.0 through __fmul64 (as before 12-30)")                            \
   X(NORAST64, OFF, "the rast VS writes 64-bit GS outputs as uvec4 halves (as before 12-30)")                      \
   X(NOGSLOOPUNROLL, OFF, "the rast VS unrolls invocation loops only, not the GS's own")                       \
   X(NOCONDREND, OFF, "VK_EXT_conditional_rendering not advertised")                                                 \
   X(NONESTED, OFF, "VK_EXT_nested_command_buffer off (and the winsys's flattened-call records)")                      \
   X(NOCONDCLEAR, OFF, "a clear in an inheriting secondary drawn there (runs whatever the predicate)")              \
   X(NOMAINT9, OFF, "VK_KHR_maintenance9 not advertised")                                                            \
   X(NOMSAA, OFF, "one sample only")                                                                                 \
   X(NOPOLYGS, OFF, "no geometry shaders through the poly emulation")                                                \
   X(NOPOLYTESS, OFF, "no tessellation through the poly emulation")                                                  \
   X(VIEWDBG, DEBUG, "image view creation logged")                                                                   \
   X(TEXDBG, DEBUG, "texture state words as the iOS captures print them")                                         \
   /* --- Vulkan: command buffers, renders and transfers --- */                                                       \
   X(CPUXFER, DEBUG, "every copy / blit / clear on the CPU path (meaningful results on the drm-shim)")               \
   X(GEOMCLEAR, EXP, "draw clears with geometry anyway")                                                             \
   X(GPUXFER, EXP, "transfers on the GPU")                                                                           \
   X(GPUXFER_ANYRECT, EXP, "GPU transfers of any rectangle")                                                         \
   X(GPUXFER_ARRAYS, EXP, "GPU transfers of arrays rendered")                                                        \
   X(GPUXFER_INTBLIT, EXP, "integer blits on the GPU")                                                               \
   X(GPUXFER_LOG, DEBUG, "every transfer decision and why")                                                          \
   X(GPUXFER_NOI2B, EXP, "image-to-buffer copies on the CPU")                                                        \
   X(GPUXFER_SKIP, DEBUG, "transfer kinds to keep on the CPU (blit,copy,b2i,i2b,clear)")                             \
   X(GPUXFER_WIDEB2I, EXP, "wide buffer-to-image copies on the GPU")                                                 \
   X(LAYERDBG, DEBUG, "layered rendering logged")                                                                    \
   X(LAYERMAX, DEBUG, "render only the first n layers")                                                              \
   X(PBEDBG, DEBUG, "each target's subresource and address")                                                         \
   X(NOPERSAMPLE, OFF, "no per-sample shading (except multisampled input attachments)")                            \
   X(NOTDONELOG, TOOL, "append every draw, dispatch or copy left out to this file")                                   \
   X(POLYCHECK, TOOL, "check the poly kernels against the prebuilt ones")                                            \
   X(POLYDBG, DEBUG, "each emulated draw logged")                                                                    \
   X(POLYDUMP, DEBUG, "emulated draws' buffers dumped")                                                              \
   X(POLYKERNELS, TOOL, "the directory of the prebuilt poly kernels")                                                \
   X(POLYNIR, DEBUG, "the poly programs' NIR as pco takes it")                                                       \
   X(POLYNIRDUMP, DEBUG, "the poly programs' NIR dumped")                                                            \
   X(POLYPREBUILD, TOOL, "compile the named poly kernel into the prebuilt directory")                                \
   X(POLYUNROLL, EXP, "unroll the tessellators' loops")                                                              \
   X(QUERYGPU, EXP, "queries by the compute programs instead of on the CPU")                                         \
   X(RENDERLOG, DEBUG, "every render logged")                                                                        \
   X(RIDEFER, EXP, "layered clear load ops by background and deferred fills")                                        \
   X(RTCACHE_LOG, DEBUG, "render target dataset cache hits / misses")                                                \
   X(SMPMETA, DEBUG, "the sampler words also at shared 4..7")                                                        \
   X(SPILLGROUPS, TUNE, "the spill buffer sized for at least n workgroups")                                          \
   X(STUBDRAW, DEBUG, "run the draws of stand-in pipelines")                                                         \
   X(SYNCDBG, DEBUG, "synchronisation logged")                                                                       \
   X(TBDBG, DEBUG, "tile buffer use logged")                                                                         \
   X(TESPASSALL, TOOL, "the pass-through geometry stage behind every tessellation stage")                            \
   X(TESSBATCH, TUNE, "tessellate in batches of n")                                                                  \
   X(TESSDUMP, DEBUG, "a tessellation draw's heap and blob as files in DIR")                                         \
   X(TESSGSOWNMB, EXP, "MB of own buffers for tessellation + GS draws before the heap")                              \
   X(D24, EXP, "offer D24_UNORM_S8_UINT / X8_D24_UNORM_PACK32 (Rogue's 24-bit integer ZLS, cleared with a float as D16)") \
   X(DBIASINT, EXP, "D16 renders: ISP_CTL bit 20 (Rogue dbias_is_int) and the integer bias factor (being measured)") \
   X(NOROBUST2, OFF, "robustBufferAccess2 / robustImageAccess2 not offered (default on since 2026-12-31)")            \
   X(REMATCUT0, OFF, "the descriptor-word retry starts from the full temporary budget even after a large spill")      \
   X(NOASTC, OFF, "ASTC LDR not offered (on by default again 2027-01-01: level layout of non-4x4 arrays and cubes measured)")   \
   X(ASTCCUBERECT, EXP, "cube-compatible rectangular-block ASTC images: rectangular level chain (before 2027-01-01)")                               \
   X(ASTCLVLPOW2, EXP, "non-4x4 ASTC levels: pow2 of each level's own block grid (before 2027-01-01) instead of level 0's halved")                               \
   X(ZINKASTC, EXP, "ASTC offered to Zink too (it decodes ASTC itself otherwise)")                               \
   X(NOBLITDECODE, OFF, "compressed formats are not blit sources (no CPU decode in the transfer path)")           \
   X(TESSHEAPMB, TUNE, "the tessellation heap size in MB")                                                           \
   X(TESSSKIP, DEBUG, "tessellation passes to skip (bit mask)")                                                      \
   X(TEX3DPROBE, TOOL, "3D-twiddle probe: each texel its own memory index")                                          \
   X(SHIM_MAXBO, TOOL, "drm-shim: buffers larger than n bytes fail (read by the shim, not the driver)")              \
   X(WATCHVA, DEBUG, "which job changes the 16 bytes at a GPU address")                                              \
   X(XFBDBG, DEBUG, "transform feedback logged")                                                                     \
   X(XFERTIME, DEBUG, "phase times of the CPU transfers")                                                            \
   X(ZSDBG, DEBUG, "depth / stencil transfers logged")                                                               \
   X(BLITDBG, DEBUG, "the CPU blit's fast path conditions logged")                                                   \
   /* --- winsys (winsys/g4p) --- */                                                                                  \
   X(BGDBG, DEBUG, "renders without a background logged")                                                            \
   X(BOTRACE, DEBUG, "buffer objects traced")                                                                        \
   X(CDMMAX, TUNE, "the compute control stream's size")                                                              \
   X(CSTIMEOUT, TUNE, "every compute job's timeout in ms")                                                           \
   X(DEBUG, DEBUG, "nobg: no background object; noeot: no end-of-tile program")                                      \
   X(RENDER_TIMEOUT, TUNE, "a render's timeout in ms (the kernel's default: 2 s)")                                   \
   X(TDDUMP, DEBUG, "append each render's command words to FILE")                                                    \
   X(INVDUMP, DEBUG, "the N most common words of each invalidated mapped range (readbacks)")                         \
   X(VDMDUMP, DEBUG, "the vertex control stream dumped")                                                             \
   X(WSIDBG, DEBUG, "winsys and encoder decisions logged")
/* clang-format on */

enum pvr_apple_option {
#define PVR_APPLE_OPTION_ENUM(name, kind, desc) PVR_APPLE_OPT_##name,
   PVR_APPLE_OPTIONS(PVR_APPLE_OPTION_ENUM)
#undef PVR_APPLE_OPTION_ENUM
      PVR_APPLE_OPT_COUNT,
};

/** The value of G4P_<option>, or NULL when it is not set (read once for every
 * option). */
const char *pvr_apple_option(enum pvr_apple_option opt);

/** G4P_<name>'s value, or NULL: g4p_opt(WSIDBG) for G4P_WSIDBG. */
#define g4p_opt(name) pvr_apple_option(PVR_APPLE_OPT_##name)

/**
 * Set while a compute pipeline is compiled again without Apple's workgroup barrier: its program was over the barrier's
 * register budget (pco_apple.c, pvr_arch_pipeline.c).
 */
extern __thread bool pvr_apple_tgbar_fallback;

/**
 * G4P_TGBARRIER=0 (or off), or the budget fallback above: no workgroup barrier for programs past one task (the A8
 * encoder refuses pco's).
 */
static inline bool g4p_tgbarrier_off(void)
{
   const char *t = g4p_opt(TGBARRIER);
   return pvr_apple_tgbar_fallback || (t && (!strcmp(t, "0") || !strcmp(t, "off")));
}

/**
 * 2026-12-21: compute temporaries in register bank 1 (iOS's layout; G4P_CSBANK1=0 for bank 3). FMA loops 1..12
 * chains 49 / 70.6 / 82.8 / 78.5 / 78.2 / 90.9 / 86.9 / 86.5 / 86.0 GFLOPS vs bank 3 41.3 / 65.3 / 81.0 / 70.9 / - /
 * 70.6 / - / 49.3 / 53.7.
 */
static inline bool g4p_csbank1(void)
{
   const char *t = g4p_opt(CSBANK1);
   return !t || strcmp(t, "0");
}

/** 2026-12-21: a bank-1 compute program's homes in bank 3 (G4P_CSB3HOMES=0: off) */
static inline bool g4p_csb3homes(void)
{
   const char *t = g4p_opt(CSB3HOMES);
   return !t || strcmp(t, "0");
}

#endif /* PVR_APPLE_OPTIONS_H */
