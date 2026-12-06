/*
 * Copyright © 2026 Jeroen Trappers
 * SPDX-License-Identifier: MIT
 */

#ifndef PVR_FP64_H
#define PVR_FP64_H

#include <stdbool.h>

typedef struct nir_shader nir_shader;

/* apple-g4p (2026-12-06): a shader's 64-bit float operations in software (float64.glsl); true if it had any */
bool pvr_lower_fp64(nir_shader *nir);

#endif /* PVR_FP64_H */
