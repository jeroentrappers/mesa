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
   X(FSGROW24, TUNE, "fragment programs grow to 24 registers at most")                                               \
   X(FSTEMPS, TUNE, "fragment programs' register budget (default 22)")                                               \
   X(TEMPS, TUNE, "every stage's register budget")                                                                   \
   X(HOMECOMPACT_AT, TOOL, "compact the home indices from n indices on, every round (emulator checks)")              \
   X(NOGROWCUT, OFF, "the encoder's retry with fewer registers does not lower the growth ceiling")                   \
   X(NOIMGROBUST, OFF, "robustImageAccess is not offered (old)")                                                     \
   X(MS4PART7, OFF, "4x with four output registers: seven partitions as at 1x (old)")                                 \
   X(NOTILEREGS, OFF, "the tile is sized for the stored targets only, not every output register (old)")              \
   X(NOREMAT, OFF, "spilled constants go to homes instead of being made again before each use")                      \
   X(NOVECSPILL, OFF, "no vector spilling")                                                                          \
   X(POLY_NOVECSPILL, OFF, "no vector spilling in the geometry / tessellation emulation's compute programs")         \
   X(RADBG, DEBUG, "register allocation statistics (2: the shader at a failure)")                                    \
   X(RAOLDINTF, TOOL, "build the interference graph with the old pairwise loop (equivalence checks)")                \
   X(SPILL1, TUNE, "spill one value per round")                                                                      \
   X(SPILLDBG, DEBUG, "vector spills logged")                                                                        \
   X(SPILLROUNDS, TUNE, "give up (stand-in program) after n spill rounds")                                           \
   X(SPILLVECSRC, OFF, "vec sources are not spilled to homes")                                                       \
   X(VECSPILL_CS, EXP, "vector spilling in every compute program, not only those that failed to allocate")           \
   X(VECSPILL_FORCE, TOOL, "spill n vectors of a program that allocated (emulator checks)")                          \
   X(VECSPILL_NOGROW, TUNE, "vector spilling from the budget before growth on the first compile too")                \
   X(VECSPILL_NOSRC, TUNE, "vector spilling: the vector only, not its sources")                                      \
   X(VREGLAST, TUNE, "spill vregs only when nothing else is left")                                                   \
   /* --- compiler: NIR passes (pco_nir*.c) --- */                                                                    \
   X(DYNDESCFS, EXP, "dynamically indexed descriptors: the select ladder in fragment programs only")                 \
   X(FLATFLOATALL, EXP, "split every flat float varying")                                                            \
   X(NOFMTLESSCSLOOP, OFF, "formatless images in compute loops keep pck.prog / the sample (refused)")                \
   X(NONARROWIMG, OFF, "no R8 / RG8 / R16 storage images (atomic and + or stores)")                                   \
   X(NOFMTLESSLDFS, OFF, "fragment formatless image loads keep the sample (wrong texels; old)")  \
   X(NOTG4CUBEARRAY, OFF, "cube array gathers not taken (refused; old)")            \
   X(GATHERBORDERALL, EXP, "the border-aware gather in every shader")                                                \
   X(NODEPTHCLIPCTL, OFF, "no VK_EXT_depth_clip_control (old)")                                                      \
   X(GPUXFER_NULLGUARD, DEBUG, "null-descriptor guards in the transfer programs too")                                \
   X(MEMVEC16, TUNE, "memory accesses of up to 16 words instead of 4")                                               \
   X(MSPERM, EXP, "the 4x surface's sample order to try (hex)")                                                      \
   X(NOIAPACKED16, OFF, "16-bit packed input attachments are not loaded packed")                                     \
   X(CUBESHADOWNATIVE, OFF, "shadow cube samples native, compared after the hardware filter (old, 12-18..12-22)")                        \
   X(NOTW3DLAYER, OFF, "a layered render's load of a 3D image: one slice, whole volumes apart (old)")                \
   X(S8NATIVE, OFF, "stencil-only (S8) images sampled with their own state (old: unorm values in usamplers)")      \
   X(NOCOVMASK, OFF, "discard drops sample 0 only (r0 = cond ^ 1), no sample mask / alpha to coverage feedback")     \
   X(NOBGRACLR, OFF, "a BGRA8 geometry clear keeps its constants in memory order")                                   \
   X(FILLSAMPLE0, OFF, "a CPU fill of a multisampled surface writes sample 0 only")                                  \
   X(RGB32RT, EXP, "R32G32B32 formats offered as render targets")                                                    \
   X(FSIGNNAN, OFF, "sign(NaN) returns the NaN (old)")                                                               \
   X(PACK8F32, OFF, "multi-target RGBA8 / BGRA8 packs round from the 32-bit float, not the f16 value (old)")         \
   X(PACK11FSHL, OFF, "packed B10G11R11 channels placed by integer shifts (doubling adds) (old)")                    \
   X(NOTG4OFFSPLIT, OFF, "textureGatherOffsets split after the A8 gather emulation")                                 \
   X(NOSINKBUF, OFF, "buffer loads are not sunk to their uses")                                                      \
   X(NOPIPECACHE, OFF, "compiled pipelines are neither kept nor looked up (pvr_compile_cache.c)")                    \
   X(PIPECACHEVERIFY, DEBUG, "a cached pipeline is compiled again and compared")                                     \
   X(PIPECACHEDBG, DEBUG, "the compile cache's hits and misses at the end")                                          \
   X(NOLOADREMAT, OFF, "vertex programs do not load read-only values again in each block")                           \
   X(PACKDBG, DEBUG, "the uses of 64-bit packs left after the folds")                                                \
   X(SHMZERONOBAR, EXP, "the shared-memory zeroing loop without the barrier split")                                  \
   X(SMPGRAD2D, EXP, "fragment 2D textureGrad as the 01b8 form (inferred)")                                          \
   X(TXFLOD0, EXP, "texelFetch at level 0")                                                                          \
   X(FSUBOMAX, TUNE, "fragment programs: uniform buffer dwords moved to shared registers (default 256)")          \
   X(VSUBOMAX, TUNE, "vertex programs: uniform buffer dwords moved to shared registers (default 128)")            \
   /* --- compiler: translation and legalisation --- */                                                               \
   X(HOMEDBG, DEBUG, "home legalisation logged")                                                                     \
   /* --- compiler: workgroup barriers (pco_nir_sync.c) --- */                                                        \
   X(TGBARKICK, EXP, "the barrier kick form (1 or 2) whatever the shader reads")                                     \
   X(TGBARBUDGETMODE, EXP, "over the barrier budget: retry with the spills in memory first (hangs, open)")           \
   X(TGBARBUDGETTEMPS, TUNE, "RA temporaries of barrier programs compiled for the register budget (12)")             \
   X(TGBARNOBUDGET, EXP, "no register budget check for barrier workgroups (hangs past it)")                          \
   X(TGBARNORESV, EXP, "no reserved words for the barrier")                                                          \
   X(TGBARNOTAG, EXP, "the untagged barrier counter")                                                                \
   X(TGBARPROBE, EXP, "extra reads of the barrier word (probe)")                                                     \
   X(TGBARRIER, OFF, "workgroup barrier: Apple's form by default; 0: none (refused), spin: the software barrier")    \
   X(TGBARSPINMAX, EXP, "bound the barrier's loops at n rounds")                                                     \
   X(TGBARSPINZERO, EXP, "zero the barrier word in the spin barrier")                                                \
   /* --- compiler: the A8 encoder (pco_apple.c) --- */                                                               \
   X(BORROW4, TUNE, "borrow at most 4 registers everywhere")                                                         \
   X(BORROWDBG, DEBUG, "register borrowing logged")                                                                  \
   X(CFBORROW, EXP, "borrow a register pair for a fragment control-flow compare")                                    \
   X(CODEDUMP, TOOL, "append every encoded program to FILE as a JSON line")                                          \
   X(CODEDUMP_MARK, TOOL, "each code dump's sequence number on stderr")                                              \
   X(CSLOWMASK, EXP, "compute: the low registers to use as scratch (bit mask)")                                      \
   X(CSLOWSCALL, EXP, "compute: low scratch also in groups that own r0..r2")                                         \
   X(EMIT2, EXP, "a second pixel emit")                                                                              \
   X(EOTEMITN, EXP, "probe: the end of tile emit's register count")                                                  \
   X(FSEMITN, EXP, "probe: the fragment emit's register count")                                                      \
   X(FACE, EXP, "facing from special register 24")                                                                   \
   X(FACEINV, EXP, "invert the facing")                                                                              \
   X(FORMGATE, TUNE, "no retry with fewer registers after a form refusal other than tst / ld")                       \
   X(NORG16SWZ, OFF, "RG16 integer views with a swizzle sampled unswizzled (old; the swizzle in the shader now)")    \
   X(TEXDYNEARLY, OFF, "texture ops at a dynamic array index cloned per element before lowering (old)")              \
   X(DYNSTATECHAIN, OFF, "dynamic-element state reads as a compare chain, not a bit tree (old)")                     \
   X(HOMELOOPWIDE, OFF, "every home referenced in a loop live over the whole outermost loop (old)")                  \
   X(VREGSPILLGFXMAX, TUNE,"spill rounds after which vertex / fragment vreg spilling stops (160)")                   \
   X(NOMINCLIPX, OFF, "end of tile: drop the render area's min x clip from the PBE word (old)")                      \
   X(NORESUMELOAD, OFF, "dynamic rendering: keep the load / store ops of suspended / resumed renders (old)")         \
   X(NOCLEAROUT8, OFF, "attachment clears: precompiled programs for output registers 0..3 only (old)")               \
   X(SPAN8000, OFF, "TA +0x454: always 0x8000, not the render's tile span (old, before 12-22)")                             \
   X(NORGB32BUF, OFF, "no 96-bit (RGB32) uniform texel buffers (three R32 fetches), so no GL_OES_texture_buffer")          \
   X(NOBATCHFILL, OFF, "compute: spill rounds past the 256th not filled from unreached nodes (old)")          \
   X(NOTESSPRESPLIT, OFF, "tessellated draws in many instance chunks: one compute job for all (old; over 10 s)")             \
   X(POLYSCRATCHOWN, OFF, "emulation kernels: scratch memory of its own per dispatch (old)")                              \
   X(NOLDCOUNT, OFF, "tile load of two registers in programs without colour writes (old)")                            \
   X(NORENDERCLIP, OFF, "the scissor not clipped to the render area (old)") \
   X(NODYNA2C, OFF, "dynamic alpha to coverage, alpha to one and one-sample dynamic sample masks not compiled in (old)") \
   X(NOUSCCACHE, OFF, "internal USC programs: compile every time (no cache; old)")                                           \
   X(NOTWTILES, OFF, "CPU twiddle transfers in 8 x 8 blocks only (no 16 KiB tiles through a cached buffer)")                 \
   X(TWTILESUP, OFF, "twiddle tiles also when the twiddled side is written (uploads; 512 x 512 was slower)")                 \
   X(NOTWQUADS, OFF, "CPU twiddle reorder per texel (not 2 x 2 quads, NEON zip / unzip of two rows)")                        \
   X(NOTWSEQ, OFF, "upload 8x8 twiddle blocks through a stack buffer instead of straight in memory order")                   \
   X(ASYNCRENDER, OFF, "renders return after the kick (kernel fence; the next GPU or CPU job waits for it)")                 \
   X(NOMASKBANK, OFF, "the compute frame mask at the top register whatever its bank (default: out of the loop tail's bank)") \
   X(NOWG3D, OFF, "the group ID's y / z divided out of a linear grid (default: from the kick, iOS's grid kick)") \
   X(NOPIPEROBUST, OFF, "VkPipelineRobustnessCreateInfo ignored: bounds checks whenever robustBufferAccess is on")  \
   X(CSBANK1, OFF, "0: compute temporaries in bank 3 (default bank 1, as iOS; falls back where a form refuses)")      \
   X(NOSPILLFUSE, OFF, "bank-1 compute: a spilled FMA keeps its home read / store (not one FMA on the home)")      \
   X(NOLOWMASK, OFF, "bank-1 compute: the frame mask register after the temporaries (refused above r31)")       \
   X(NOVECREINDEX, OFF, "vector source copies keep an index past the end (old: wrong live ranges)")             \
   X(CSB1TEMPS, OFF, "bank-1 compute: the register allocator's budget (default 52)")                             \
   X(LOWMASKALL, OFF, "bank-1 compute: the frame mask register always r9 (temporaries from r10)")            \
   X(CSB1SPILL, TUNE, "bank-1 compute that spills keeps n temporaries (default 48; homes in bank 3)")              \
   X(CSB3HOMES, OFF, "0: bank-1 compute homes not in bank 3 (default: r8.., Apple's fma:16, FMAs in place)")  \
   X(NOLOWCLASS, OFF, "bank-1 compute: no r0..r31 register class for values non-FMA instructions use")        \
   X(FMAORD, OFF, "0: in-place FMA runs in their allocated order (default: interleaved, register banks apart)")  \
   X(RABANK, OFF, "compute: registers of nearby scalars in different banks (r mod 4)")  \
   X(FSFMALIT, OFF, "0: fragment programs keep FMA constants in moves (default: literals, compute's form)")  \
   X(LOWCLASSN, TUNE, "bank-1 compute low register class: n temporaries from the first (default 20: r10..r29)")  \
   X(NOFLRDENORM, OFF, "trunc / ceil without flushing denormal inputs (old: trunc(-denorm) = -1)")                \
   X(NOCSSKIP, OFF, "compute if / else bodies without the skip when no lane takes them")                             \
   X(NOCASLOCK, OFF, "device compare-and-swap: the lane loop without the 000e / 040e mutex (tasks race)")  \
   X(NOIVPROP, OFF, "loop variables: no copy folding into integer adds / compares (old)")                          \
   X(NOBLITFAST, OFF, "CPU transfers: 8-bit filtered blits address every tap (old)")                                         \
   X(NOBLITHALF, OFF, "exact 2x 8-bit linear blits through the float filter (not the integer (a+b+c+d+2)>>2)")               \
   X(NODIRECTXFER, OFF, "CPU transfers: stage 1:1 twiddle-block copies in cached memory (old)")                              \
   X(NOHIC, OFF, "VK_EXT_host_image_copy not advertised (Zink uploads through staging buffers; old)")                        \
   X(NOLATEUSUBSAT, OFF, "no second usub_sat lowering at the end of the NIR passes (old)")                           \
   X(FSBASE8, EXP, "fragment registers from r8")                                                                     \
   X(FSSTGUARD, EXP, "the fragment store guard variant (default 5, 0: none)")                                        \
   X(HOMESKIP, EXP, "homes start n registers above r32")                                                             \
   X(IFDEPTH, EXP, "the deepest if nesting to encode")                                                               \
   X(IMADDCHAIN, OFF, "integer multiply-adds are not chained in place")                                              \
   X(MEMHOMECAP, TOOL, "memory homes past n home registers in every compute shader (emulator checks)")               \
   X(MEMHOMES, TOOL, "memory homes for every compute shader with more homes than registers")                         \
   X(MEMREGS, TUNE, "the register ceiling of programs with memory homes")                                            \
   X(MHWAITALL, EXP, "a wait after every memory home move")                                                          \
   X(MINTEMPS, EXP, "fragment programs allocate at least n registers")                                               \
   X(MOVALU, EXP, "register moves as ALU ors")                                                                       \
   X(MOVWAIT, EXP, "a wait after every immediate move")                                                              \
   X(NOATOMIC, OFF, "no compute atomics (refused)")                                                                  \
   X(NOBORROW, OFF, "no register borrowing")                                                                         \
   X(NOHOMEREUSE, OFF, "no home register reuse by lifetime")                                                         \
   X(NOMEMHOMES, OFF, "no memory homes: compute programs past the home registers are refused")                       \
   X(NODIV64SPLIT, OFF, "64-bit vector divisions not split by component")                                                 \
   X(KEEPDEADVEC, OFF, "vector spilling leaves dead vecs behind (old)")                                                   \
   X(NOMEMRETRY, OFF, "compute programs past r127 by a borrowed register: refused, not encoded again with memory homes")   \
   X(PCKDELAY, EXP, "delay the pack's conversion")                                                                   \
   X(POOFF, EXP, "pixel outputs n registers further up")                                                             \
   X(REGDBG, DEBUG, "register layout of each program")                                                               \
   X(RELOADDBG, DEBUG, "reload register use logged")                                                                 \
   X(SAMPIDSRC, EXP, "the sample-ID source words to try (w2:w3, hex)")                                               \
   X(SELDBG, DEBUG, "select encoding logged")                                                                        \
   X(SH512, EXP, "shared registers past sh255")                                                                      \
   X(SHMDW, EXP, "shared memory: the index itself as the address")                                                   \
   X(SHMFMTL, EXP, "shared memory: the alternative wait form")                                                       \
   X(SHMHI, EXP, "shared memory: the high-half address bit")                                                         \
   X(SHMR4, EXP, "shared memory: the corpus words with the address in r4")                                           \
   X(SHMX4, EXP, "shared memory: the byte address")                                                                  \
   X(SMP44, EXP, "samples up to shared register 44")                                                                 \
   X(NOSMPBIAS2D, OFF, "fragment 2D bias in the plain sample form (drops the bias; old)")                            \
   X(SMPDBG, DEBUG, "the sample encoder's refusing line")                                                            \
   X(TAOINPLACE, EXP, "the texture address override in place")                                                       \
   X(TAP, DEBUG, "replace the outputs with hardware register n as f16")                                              \
   X(TILELD2, EXP, "the 211c tile load form")                                                                        \
   X(SHADOWPCFANY, OFF, "shadow PCF when the mag or the min filter is linear, whatever the level of detail (old)")   \
   X(NOATSAMPLE, OFF, "interpolateAtSample in pixel-rate programs at the pixel centre (old)")                        \
   X(NOMASKINMETA, OFF, "gl_SampleMaskIn of pixel-rate programs 1 always, not the sample mask state (old)")          \
   X(NOMSLOAD, OFF, "4x loads with Apple's 2D load program once per pixel (old: one sample into all four)")          \
   X(INDIRECTREC, OFF, "indirect draw / dispatch parameters read at record time (old)")                              \
   X(VINUP, EXP, "relocate vertex inputs upwards")                                                                   \
   X(VSMASK, EXP, "the execution mask stack in vertex programs")                                                     \
   /* --- Vulkan: pipelines and shaders --- */                                                                        \
   X(DESCMEM, TOOL, "every used descriptor set in memory")                                                           \
   X(DESCRESV, TUNE, "a flat shared-register reserve for descriptors")                                               \
   X(IMG16, TUNE, "at most 16 copied image states")                                                                  \
   X(NOIMGJOIN, OFF, "image states: one DMA each, however many (old)")                                               \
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
   X(UBOSHPAD, EXP, "pad the fragment UBO shared registers")                                                         \
   /* --- Vulkan: features and formats --- */                                                                         \
   X(NOFBFETCH, OFF, "no KHR_dynamic_rendering_local_read / EXT_rasterization_order_attachment_access")               \
   X(1D, EXP, "1D images as native 1D")                                                                              \
   X(3DRT8, EXP, "3D render targets RGBA8 only")                                                                     \
   X(F16, EXP, "shaderFloat16 (16-bit floats in 32 bits)")                                                           \
   X(FMTDBG, DEBUG, "which image shapes are refused")                                                                \
   X(INT16, EXP, "shaderInt16 (16-bit integers in 32 bits)")                                                         \
   X(MRT, EXP, "any number of colour targets (bring-up)")                                                            \
   X(MRTCLEAR1, EXP, "multi-target clears read one clear word per target (old)")                                     \
   X(NOMSAA, OFF, "one sample only")                                                                                 \
   X(NOPOLYGS, OFF, "no geometry shaders through the poly emulation")                                                \
   X(NOPOLYTESS, OFF, "no tessellation through the poly emulation")                                                  \
   X(POLYPIPE, EXP, "advertise geometry and tessellation for the poly emulation")                                    \
   X(VIEWDBG, DEBUG, "image view creation logged")                                                                   \
   X(TEXDBG, DEBUG, "texture state words as the iOS captures print them")                                         \
   /* --- Vulkan: command buffers, renders and transfers --- */                                                       \
   X(CPUXFER, DEBUG, "every copy / blit / clear on the CPU path (meaningful results on the drm-shim)")               \
   X(CSSDNONE, EXP, "compute without SD USC")                                                                        \
   X(CSTEMPS, EXP, "compute: n registers per instance")                                                              \
   X(FSLAYERVAR, EXP, "the layer as a flat varying in layered replay")                                               \
   X(GEOMCLEAR, EXP, "draw clears with geometry anyway")                                                             \
   X(GPUXFER, EXP, "transfers on the GPU")                                                                           \
   X(GPUXFER_ANYRECT, EXP, "GPU transfers of any rectangle")                                                         \
   X(GPUXFER_ARRAYS, EXP, "GPU transfers of arrays rendered")                                                        \
   X(GPUXFER_INTBLIT, EXP, "integer blits on the GPU")                                                               \
   X(GPUXFER_LOG, DEBUG, "every transfer decision and why")                                                          \
   X(GPUXFER_NOI2B, EXP, "image-to-buffer copies on the CPU")                                                        \
   X(GPUXFER_SKIP, DEBUG, "transfer kinds to keep on the CPU (blit,copy,b2i,i2b,clear)")                             \
   X(GPUXFER_WIDEB2I, EXP, "wide buffer-to-image copies on the GPU")                                                 \
   X(GSKEEPWRITES, EXP, "keep the geometry stage's writes")                                                          \
   X(K8MAXINST, EXP, "the barrier kernel's maximum instances (1..32)")                                               \
   X(LAYERDBG, DEBUG, "layered rendering logged")                                                                    \
   X(LAYERMAX, DEBUG, "render only the first n layers")                                                              \
   X(PBEDBG, DEBUG, "each target's subresource and address")                                                         \
   X(PBERESOLVE2, EXP, "the second PBE emit for resolves")                                                           \
   X(OUTREGS4, OFF, "multi-target renders in four output registers (old), not eight")                                \
   X(NOPERSAMPLE, OFF, "no per-sample shading (except multisampled input attachments)")                            \
   X(POLYCHECK, TOOL, "check the poly kernels against the prebuilt ones")                                            \
   X(POLYCHECK_ONLY, TOOL, "check only the named poly kernel")                                                       \
   X(POLYCHECK_SPEC, TOOL, "check a specialised tessellator (mode,partitioning,points)")                             \
   X(POLYDBG, DEBUG, "each emulated draw logged")                                                                    \
   X(POLYDUMP, DEBUG, "emulated draws' buffers dumped")                                                              \
   X(POLYKERNELS, TOOL, "the directory of the prebuilt poly kernels")                                                \
   X(POLYNIR, DEBUG, "the poly programs' NIR as pco takes it")                                                       \
   X(POLYNIRDUMP, DEBUG, "the poly programs' NIR dumped")                                                            \
   X(POLYPREBUILD, TOOL, "compile the named poly kernel into the prebuilt directory")                                \
   X(POLYSPEC, TUNE, "0: the generic tessellators")                                                                  \
   X(POLYUNROLL, EXP, "unroll the tessellators' loops")                                                              \
   X(QUERYGPU, EXP, "queries by the compute programs instead of on the CPU")                                         \
   X(RENDERLOG, DEBUG, "every render logged")                                                                        \
   X(RIDEFER, EXP, "layered clear load ops by background and deferred fills")                                        \
   X(RTCACHE_LOG, DEBUG, "render target dataset cache hits / misses")                                                \
   X(SCALEDCLEARF, EXP, "clear scaled formats as floats")                                                            \
   X(SMPMETA, DEBUG, "the sampler words also at shared 4..7")                                                        \
   X(SPILLGROUPS, TUNE, "the spill buffer sized for at least n workgroups")                                          \
   X(STUBDRAW, DEBUG, "run the draws of stand-in pipelines")                                                         \
   X(SYNCDBG, DEBUG, "synchronisation logged")                                                                       \
   X(TB32ONLY, EXP, "tile buffers for 32-bit channels only")                                                         \
   X(TBDBG, DEBUG, "tile buffer use logged")                                                                         \
   X(TBEMIT, EXP, "targets in tile buffers emitted too")                                                             \
   X(TESPASSALL, TOOL, "the pass-through geometry stage behind every tessellation stage")                            \
   X(TESSBATCH, TUNE, "tessellate in batches of n")                                                                  \
   X(TESSDUMP, DEBUG, "a tessellation draw's heap and blob as files in DIR")                                         \
   X(TESSGSOWNMB, EXP, "MB of own buffers for tessellation + GS draws before the heap")                              \
   X(TESSHEAPMB, TUNE, "the tessellation heap size in MB")                                                           \
   X(TESSSKIP, DEBUG, "tessellation passes to skip (bit mask)")                                                      \
   X(TEX3DPROBE, TOOL, "3D-twiddle probe: each texel its own memory index")                                          \
   X(SHIM_MAXBO, TOOL, "drm-shim: buffers larger than n bytes fail (read by the shim, not the driver)")              \
   X(VPTSIZE, EXP, "the viewport target word outside the vertex size")                                               \
   X(WATCHVA, DEBUG, "which job changes the 16 bytes at a GPU address")                                              \
   X(XFBDBG, DEBUG, "transform feedback logged")                                                                     \
   X(XFERTIME, DEBUG, "phase times of the CPU transfers")                                                            \
   X(ZSDBG, DEBUG, "depth / stencil transfers logged")                                                               \
   X(3DSLICES, EXP, "3D-twiddled transfer slices")                                                                   \
   X(TWXY, EXP, "twiddled texel addresses with x and y swapped")                                                   \
   /* --- winsys (winsys/g4p) --- */                                                                                  \
   X(3C8, EXP, "probe: 3D +0x3c8 (hex)")                                                                             \
   X(3CC, EXP, "the 0x3cc clear format word for every format")                                                       \
   X(APPLELOADALL, EXP, "Apple's load program for every single target")                                              \
   X(BGCLAMP, DEBUG, "the background program loads at most n shared registers")                                      \
   X(BGDBG, DEBUG, "renders without a background logged")                                                            \
   X(BGT1, EXP, "the background's word 1 forced to this value")                                                      \
   X(BOTRACE, DEBUG, "buffer objects traced")                                                                        \
   X(CDMMAX, TUNE, "the compute control stream's size")                                                              \
   X(CDMSPLIT, EXP, "split compute into several jobs")                                                               \
   X(CSTIMEOUT, TUNE, "every compute job's timeout in ms")                                                           \
   X(DEBUG, DEBUG, "nobg: no background object; noeot: no end-of-tile program")                                      \
   X(EOTEMIT, EXP, "the end of tile's emit word (hex)")                                                              \
   X(LCX, EXP, "the line centre's x (float)")                                                                        \
   X(LCY, EXP, "the line centre's y (float)")                                                                        \
   X(PB20, EXP, "the first target's first output register in the format word")                                       \
   X(PB21, EXP, "the format word's bit 21")                                                                          \
   X(PBW100OLD, EXP, "end-of-tile format word bit 8 for two-register targets, not bits 8..9 = the index")            \
   X(PBXK, EXP, "probe: the target G4P_PBX1 applies to")                                                             \
   X(PBX1, EXP, "probe: bits XOR-ed into target G4P_PBXK's (1) end-of-tile format word")                             \
   X(POC, EXP, "the pixel output control word")                                                                      \
   X(RENDER_TIMEOUT, TUNE, "a render's timeout in ms (the kernel's default: 2 s)")                                   \
   X(RGB10A2UI0E, EXP, "the RGB10A2UI pack mode 0x0e")                                                               \
   X(RTA, EXP, "keep render target arrays")                                                                          \
   X(SLOTWORD, EXP, "the slot word to try")                                                                          \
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
static inline bool g4p_fsfmalit(void){ const char *t=g4p_opt(FSFMALIT); return !t || strcmp(t,"0"); }
static inline bool g4p_csb3homes(void)
{
   const char *t = g4p_opt(CSB3HOMES);
   return !t || strcmp(t, "0");
}

#endif /* PVR_APPLE_OPTIONS_H */
