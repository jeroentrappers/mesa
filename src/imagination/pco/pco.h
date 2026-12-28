/*
 * Copyright © 2024 Imagination Technologies Ltd.
 *
 * SPDX-License-Identifier: MIT
 */

#ifndef PCO_H
#define PCO_H

/**
 * \file pco.h
 *
 * \brief Main compiler interface header.
 */

#include "compiler/nir/nir.h"

/* Defines. */
#define PCO_REG_UNUSED (~0U)

/* Driver-specific forward-declarations. */
struct pvr_device_info;
struct pvr_device_runtime_info;

/* Compiler-specific forward-declarations. */
typedef struct _pco_shader pco_shader;
typedef struct _pco_ctx pco_ctx;
typedef struct _pco_data pco_data;

void pco_ctx_set_apple_usc(pco_ctx *ctx, bool apple_usc);
pco_ctx *pco_ctx_create(const struct pvr_device_info *dev_info,
                        const struct pvr_device_runtime_info *dev_runtime_info,
                        void *mem_ctx);
void pco_ctx_setup_usclib(pco_ctx *ctx, const void *data, unsigned size);
void pco_ctx_update_dev_info(pco_ctx *ctx,
                             const struct pvr_device_info *dev_info);
const struct spirv_to_nir_options *pco_spirv_options(void);
const nir_shader_compiler_options *pco_nir_options(void);

void pco_preprocess_nir(pco_ctx *ctx, nir_shader *nir, pco_data *data);

/* apple-g4p (2026-12-06): the driver's software double lowering, run in pco's optimisation loop (NULL: none) */
extern bool (*pco_lower_fp64_hook)(nir_shader *nir);
void pco_link_nir(pco_ctx *ctx,
                  nir_shader *producer,
                  nir_shader *consumer,
                  pco_data *producer_data,
                  pco_data *consumer_data);
void pco_rev_link_nir(pco_ctx *ctx, nir_shader *producer, nir_shader *consumer);
void pco_lower_nir(pco_ctx *ctx, nir_shader *nir, pco_data *data);
void pco_postprocess_nir(pco_ctx *ctx, nir_shader *nir, pco_data *data);
bool pco_nir_apple_remat_desc(nir_shader *nir);

pco_shader *
pco_trans_nir(pco_ctx *ctx, nir_shader *nir, pco_data *data, void *mem_ctx);
void pco_process_ir(pco_ctx *ctx, pco_shader *shader);
void pco_encode_ir(pco_ctx *ctx, pco_shader *shader);
/* apple-g4p: temporaries taken off the register-allocation limits (thread-local), for the encoder's retry */
extern __thread unsigned pco_apple_temp_cut;
extern __thread uint64_t pco_apple_ra_work; /* spill rounds x values of every allocation since it was cleared */
extern __thread bool pco_apple_wg3d_retry; /* the caller compiles apple_wg3d_refused programs again */
/* apple-g4p (2026-12-21): compute compiled for bank 3 only (bank 1 refused it: the bank-3 register budget) */
extern __thread bool pco_apple_no_b1;
extern __thread bool pco_apple_no_wg3d;
/* apple-g4p (2026-12-20): the control-flow compare pair borrowed (pco_apple_cf.c), the pipeline's last retry */
extern __thread bool pco_apple_cf_borrow;

/* apple-g4p: the vertex inputs kept below r32 (PCO_APPLE_VIN_KEEP; the pipeline's last retry of a vertex program: 0) */
extern __thread unsigned pco_apple_vin_keep;
extern __thread bool pco_apple_vec_first; /* spill vectors before scalars (pco_ra.c) */
extern __thread bool pco_apple_spill_one; /* spill one value a round (pco_ra.c) */
/*
 * apple-g4p (2026-12-18): a compute program compiled again to fit the register budget of Apple's workgroup barrier
 * (pco_apple.c): fewer RA temporaries, every spill in memory, the spill address below r32
 */
extern __thread bool pco_apple_tgbar_budget;
extern __thread char pco_apple_refusal[96];
/* apple-g4p (2026-12-11): how many of the emulations below this compile emitted */
extern __thread unsigned pco_apple_border_emitted;
/*
 * apple-g4p: emulations a program can go without when it is refused for registers, in the order they are given up
 * (pvr_arch_pipeline.c): @pco_apple_extras_used those of the programs compiled since it was cleared,
 * @pco_apple_extras_off those not to use
 */
enum pco_apple_extra {
   PCO_APPLE_EXTRA_RG16_SWIZZLE = 1 << 0,  /* RG16 integer views: without it their swizzle is ignored */
   PCO_APPLE_EXTRA_GATHER_BORDER = 1 << 1, /* border colours of more than two gathers: clamp to edge */
   PCO_APPLE_EXTRA_CUBE_SEAMS = 1 << 2,    /* cube arrays filtered across faces: within the face */
   PCO_APPLE_EXTRA_BORDER = 1 << 3,        /* border colours of samples: clamp to edge */
};
extern __thread uint8_t pco_apple_extras_used, pco_apple_extras_off;
/* apple-g4p (2026-12-02): compute programs spill vectors too (thread-local; the poly emulation's programs) */
extern __thread bool pco_apple_vecspill_cs;

pco_data *pco_shader_data(pco_shader *shader);

unsigned pco_shader_binary_size(pco_shader *shader);
const void *pco_shader_binary_data(pco_shader *shader);
/* apple-g4p (2026-12-20): a shader from a stored data block and binary (vulkan/pvr_usc.c program cache) */
pco_shader *pco_shader_from_binary(const pco_data *data, const void *binary, unsigned size);

void pco_validate_shader(pco_shader *shader, const char *when);

void pco_print_shader_stats(pco_shader *shader, FILE *fp);
void pco_print_shader(pco_shader *shader, FILE *fp, const char *when);
void pco_print_binary(pco_shader *shader, FILE *fp, const char *when);

#include "compiler/nir/nir_builder.h"

typedef struct _pco_smp_params {
   nir_def *tex_state;
   nir_def *smp_state;

   nir_alu_type dest_type;

   enum glsl_sampler_dim sampler_dim;

   bool nncoords;
   bool apple_native; /* apple-g4p: a cube / 3D sample the A8 does natively (tex backend_flags APPLE_NATIVE) */
   nir_def *coords;
   nir_def *array_index;

   nir_def *proj;

   nir_def *lod_bias;
   nir_def *lod_replace;
   nir_def *lod_ddx;
   nir_def *lod_ddy;

   nir_def *addr_lo;
   nir_def *addr_hi;

   nir_def *offset;
   nir_def *ms_index;

   nir_def *write_data;

   bool sample_coeffs;
   bool sample_raw;
   unsigned sample_components;

   bool int_mode;
} pco_smp_params;
nir_intrinsic_instr *pco_emit_nir_smp(nir_builder *b, pco_smp_params *params);

enum pco_pck_format pco_pipe_to_pck_format(enum pipe_format format,
                                           bool *scale,
                                           bool *roundzero,
                                           bool *split);
#endif /* PCO_H */
