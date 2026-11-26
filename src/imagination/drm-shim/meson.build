# Copyright © 2026 Imagination Technologies Ltd.
# Copyright 2019 Broadcom
# SPDX-License-Identifier: MIT

libpowervr_noop_drm_shim = shared_library(
  'powervr_noop_drm_shim',
  'pvr_noop.c',
  link_with : [libpowervr_common],
  include_directories: [inc_imagination, inc_include, inc_src],
  dependencies: [dep_drm_shim, dep_valgrind, dep_csbgen],
  gnu_symbol_visibility : 'hidden',
  install : true,
)

# apple-g4p (the Apple A8 GPU): no-op shim for compiling / encoding without the device (g4p_noop.c)
libapple_g4p_noop_drm_shim = shared_library(
  'apple_g4p_noop_drm_shim',
  'g4p_noop.c',
  include_directories: [inc_imagination, inc_include, inc_src],
  dependencies: [dep_drm_shim],
  gnu_symbol_visibility : 'hidden',
  install : true,
)
