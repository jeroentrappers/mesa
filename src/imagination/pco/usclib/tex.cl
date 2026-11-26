/*
 * Copyright © 2025 Imagination Technologies Ltd.
 * SPDX-License-Identifier: MIT
 */

#ifndef __pvr_address_type
#define __pvr_address_type uint64_t
#define __pvr_get_address(addr) addr
#define __pvr_make_address(addr) addr
#endif /* __pvr_address_type */

#include "csbgen/rogue/texstate.h"
#include "libcl.h"
#include "util/u_math.h"


uint
usclib_tex_state_levels(uint4 tex_state)
{
   uint32_t texstate_image_word1[] = {tex_state.z, tex_state.w};
   struct ROGUE_TEXSTATE_IMAGE_WORD1 texstate_image_struct;

   ROGUE_TEXSTATE_IMAGE_WORD1_unpack(texstate_image_word1, &texstate_image_struct);

   return texstate_image_struct.num_mip_levels;
}

uint
usclib_tex_state_samples(uint4 tex_state)
{
   uint32_t texstate_image_word0[] = {tex_state.x, tex_state.y};
   struct ROGUE_TEXSTATE_IMAGE_WORD0 texstate_image_struct;

   ROGUE_TEXSTATE_IMAGE_WORD0_unpack(texstate_image_word0, &texstate_image_struct);

   return 1 << texstate_image_struct.smpcnt;
}

uint2
usclib_tex_state_address(uint4 tex_state)
{
   uint32_t texstate_image_word1[] = {tex_state.z, tex_state.w};
   struct ROGUE_TEXSTATE_IMAGE_WORD1 texstate_image_struct;

   ROGUE_TEXSTATE_IMAGE_WORD1_unpack(texstate_image_word1, &texstate_image_struct);

   uint64_t addr = texstate_image_struct.texaddr;

   return (uint2)(addr & 0xffffffff, addr >> 32);
}

uint
usclib_tex_state_array_max(uint4 tex_state)
{
   uint32_t texstate_image_word1[] = {tex_state.z, tex_state.w};
   struct ROGUE_TEXSTATE_IMAGE_WORD1 texstate_image_struct;

   ROGUE_TEXSTATE_IMAGE_WORD1_unpack(texstate_image_word1, &texstate_image_struct);

   return texstate_image_struct.depth;
}

uint3
usclib_tex_state_size(uint4 tex_state, uint num_comps, enum glsl_sampler_dim dim, bool is_array, bool is_image, uint lod)
{
   uint32_t texstate_image_word0[] = {tex_state.x, tex_state.y};
   uint32_t texstate_image_word1[] = {tex_state.z, tex_state.w};
   struct ROGUE_TEXSTATE_IMAGE_WORD0 texstate_image_struct0;
   struct ROGUE_TEXSTATE_IMAGE_WORD1 texstate_image_struct1;

   ROGUE_TEXSTATE_IMAGE_WORD0_unpack(texstate_image_word0, &texstate_image_struct0);
   ROGUE_TEXSTATE_IMAGE_WORD1_unpack(texstate_image_word1, &texstate_image_struct1);

   /*
    * apple-g4p (9.69): stride (linear) textures, all of the A8's linear images: word 1's bits 60..63 are the mip
    * count there, not a base level, and there is no depth (sizes were halved: R32UI read-backs sampled outside)
    */
   const bool stride = texstate_image_struct0.textype == ROGUE_TEXSTATE_TEXTYPE_STRIDE;
   if (!stride)
      lod += texstate_image_struct1.baselevel;

   uint3 size_comps = (uint3)(texstate_image_struct0.width + 1,
                              texstate_image_struct0.height + 1,
                              stride ? 1 : texstate_image_struct1.depth + 1);

   if (is_array)
      --num_comps;

   for (unsigned u = 0; u < num_comps; ++u)
      size_comps[u] = MAX2(size_comps[u] >> lod, 1);

   if (is_array) {
      if (dim == GLSL_SAMPLER_DIM_1D)
         size_comps.y = size_comps.z;
      else if (dim == GLSL_SAMPLER_DIM_CUBE && is_image)
         size_comps.z /= 6;
   }

   return size_comps;
}

/*
 * apple-g4p (9.69): a stride (linear) state has no depth / layer count and its word 1 low bits are the row stride (the
 * IMAGE_WORD1 depth and num_mip_levels read there were stride bits: array indices clamped to (stride - 1) >> 4, 2D
 * arrays sized 1 deep). The A8's image views put them in the image meta word PCO_IMAGE_META_BUFFER_ELEMS instead:
 * bit 31 set, the level count in bits 16..30, the last layer (array) or slice (3D) in bits 0..15.
 */
#define USCLIB_APPLE_META_VALID (1u << 31)

uint
usclib_tex_state_levels_m(uint4 tex_state, uint meta)
{
   if (meta & USCLIB_APPLE_META_VALID)
      return (meta >> 16) & 0x7fff;
   return usclib_tex_state_levels(tex_state);
}

uint
usclib_tex_state_array_max_m(uint4 tex_state, uint meta)
{
   if (meta & USCLIB_APPLE_META_VALID)
      return meta & 0xffff;
   return usclib_tex_state_array_max(tex_state);
}

/*
 * apple-g4p (9.69): the A8's linear layers as one tall 2D image (pvr_arch_tex_state.c): the meta layer-size word is
 * bit 31 | R (the layer stride in rows) and the state's height H spans every layer; a layer is h = H - last R rows
 */
uint
usclib_apple_tall_height(uint4 tex_state, uint layer_meta, uint meta)
{
   uint32_t texstate_image_word0[] = {tex_state.x, tex_state.y};
   struct ROGUE_TEXSTATE_IMAGE_WORD0 texstate_image_struct0;
   ROGUE_TEXSTATE_IMAGE_WORD0_unpack(texstate_image_word0, &texstate_image_struct0);
   const uint tall = texstate_image_struct0.height + 1;
   if (!(layer_meta & USCLIB_APPLE_META_VALID) || !(meta & USCLIB_APPLE_META_VALID))
      return tall;
   return tall - (meta & 0xffff) * (layer_meta & 0x7fffffff);
}

/* the v coordinate of layer `layer` in the tall image: (v h + layer R) / H */
float
usclib_apple_tall_v(uint4 tex_state, uint layer_meta, uint meta, float v, uint layer)
{
   if (!(layer_meta & USCLIB_APPLE_META_VALID))
      return v;
   uint32_t texstate_image_word0[] = {tex_state.x, tex_state.y};
   struct ROGUE_TEXSTATE_IMAGE_WORD0 texstate_image_struct0;
   ROGUE_TEXSTATE_IMAGE_WORD0_unpack(texstate_image_word0, &texstate_image_struct0);
   const float tall = (float)(texstate_image_struct0.height + 1);
   const float h = (float)usclib_apple_tall_height(tex_state, layer_meta, meta);
   return (v * h + (float)(layer * (layer_meta & 0x7fffffff))) / tall;
}

uint3
usclib_tex_state_size_m(uint4 tex_state, uint meta, uint layer_meta, uint num_comps, enum glsl_sampler_dim dim,
                        bool is_array, bool is_image, uint lod)
{
   uint3 size_comps = usclib_tex_state_size(tex_state, num_comps, dim, is_array, is_image, lod);

   if (!(meta & USCLIB_APPLE_META_VALID))
      return size_comps;

   /* a tall image's height is one layer's (the state's spans them all) */
   if (layer_meta & USCLIB_APPLE_META_VALID)
      size_comps.y = MAX2(usclib_apple_tall_height(tex_state, layer_meta, meta) >> lod, 1);

   const uint last = meta & 0xffff;
   if (dim == GLSL_SAMPLER_DIM_3D)
      size_comps.z = MAX2((last + 1) >> lod, 1);
   else if (is_array && dim == GLSL_SAMPLER_DIM_1D)
      size_comps.y = last + 1;
   else if (is_array && dim == GLSL_SAMPLER_DIM_CUBE && !is_image) /* cube arrays: the last face; cubes = faces / 6 */
      size_comps.z = (last + 1) / 6;
   else if (is_array)
      size_comps.z = last + 1;

   return size_comps;
}

uint
usclib_tex_state_base_level(uint4 tex_state)
{
   uint32_t texstate_image_word1[] = {tex_state.z, tex_state.w};
   struct ROGUE_TEXSTATE_IMAGE_WORD1 texstate_image_struct;

   ROGUE_TEXSTATE_IMAGE_WORD1_unpack(texstate_image_word1, &texstate_image_struct);

   /* apple-g4p (9.69): no base level in a stride texture's words (bits 60..63 are its mip count) */
   uint32_t texstate_image_word0[] = {tex_state.x, tex_state.y};
   struct ROGUE_TEXSTATE_IMAGE_WORD0 texstate_image_struct0;
   ROGUE_TEXSTATE_IMAGE_WORD0_unpack(texstate_image_word0, &texstate_image_struct0);
   if (texstate_image_struct0.textype == ROGUE_TEXSTATE_TEXTYPE_STRIDE)
      return 0;

   return texstate_image_struct.baselevel;
}

bool
usclib_smp_state_mipfilter(uint4 smp_state)
{
   uint32_t texstate_sampler_word0[] = {smp_state.x, smp_state.y};
   struct ROGUE_TEXSTATE_SAMPLER_WORD0 texstate_sampler_struct;

   ROGUE_TEXSTATE_SAMPLER_WORD0_unpack(texstate_sampler_word0, &texstate_sampler_struct);

   return texstate_sampler_struct.mipfilter;
}

float
usclib_tex_lod_dval_post_clamp_resource_to_view_space(uint4 tex_state, uint4 smp_state, float lod_dval_post_clamp)
{
   lod_dval_post_clamp -= (float)usclib_tex_state_base_level(tex_state);
   if (!usclib_smp_state_mipfilter(smp_state))
      lod_dval_post_clamp = floor(lod_dval_post_clamp + 0.5f);

   return MAX2(lod_dval_post_clamp, 0.0f);
}

uint32_t
usclib_twiddle2d(uint2 coords, uint2 size)
{
   /* Round the dimensions up to be a power of two. */
   size.x = util_next_power_of_two(size.x);
   size.y = util_next_power_of_two(size.y);

   /* Shift the coords right by the number of common bits.
    * The coords with the smaller dimension will end up as zero.
    */
   uint common_bits = nir_ufind_msb(MIN2(size.x, size.y));
   uint32_t remaining = ((coords.x >> common_bits) | (coords.y >> common_bits));

   /* Interleave the common parts of the coords. */
   uint32_t common_mask = (1u << common_bits) - 1u;
   uint32_t common = nir_interleave(coords.y & common_mask, coords.x & common_mask);

   /* Insert the remaining parts of the coords above the common interleaved
    * parts.
    */
   return nir_bitfield_insert(common, remaining, common_bits * 2u, 32u - common_bits);
}

/* TODO: this can probably be optimized with nir_interleave. */
uint32_t
usclib_twiddle3d(uint3 coords, uint3 size)
{
   uint32_t width = nir_umax(size.x, 4);
   width = util_next_power_of_two(width);

   uint32_t height = nir_umax(size.y, 4);
   height = util_next_power_of_two(height);

   uint32_t depth = nir_umax(size.z, 4);
   depth = util_next_power_of_two(depth);

   /* Get to the inner 4x4 cube. */
   width /= 4;
   height /= 4;
   depth /= 4;

   uint32_t cx = coords.x / 4;
   uint32_t cy = coords.y / 4;
   uint32_t cz = coords.z / 4;
   uint32_t shift = 0;
   uint32_t cubeoffset = 0;
   uint32_t i = 0;

   while (width > 1 || height > 1 || depth > 1) {
      uint32_t b1, b2, b3;

      if (height > 1) {
         b2 = ((cy & (1 << i)) >> i);
         cubeoffset |= (b2 << shift);
         shift++;
         height >>= 1;
      }

      if (width > 1) {
         b1 = ((cx & (1 << i)) >> i);
         cubeoffset |= (b1 << shift);
         shift++;
         width >>= 1;
      }

      if (depth > 1) {
         b3 = ((cz & (1 << i)) >> i);
         cubeoffset |= (b3 << shift);
         shift++;
         depth >>= 1;
      }

      ++i;
    }

    cubeoffset *= 4 * 4 * 4;

    /* Get to slice. */
    cubeoffset += 4 * 4 * (coords.z % 4);

    /* Twiddle within slice. */
    uint32_t r = (coords.y & 1) | ((coords.x & 1) << 1) | (((coords.y & 2) >> 1) << 2) | (((coords.x & 2) >> 1) << 3);

    return cubeoffset + r;
}

/* apple-g4p (9.69): a stride (linear) state's row stride in pixels (word 1 bits 0..14, stride - 1) */
uint
usclib_apple_tex_state_stride(uint4 tex_state)
{
   uint32_t texstate_image_word1[] = {tex_state.z, tex_state.w};
   struct ROGUE_TEXSTATE_STRIDE_IMAGE_WORD1 texstate_image_struct;

   ROGUE_TEXSTATE_STRIDE_IMAGE_WORD1_unpack(texstate_image_word1, &texstate_image_struct);

   return texstate_image_struct.stride + 1;
}
