/*
 * Copyright © 2026 Jeroen Trappers
 * SPDX-License-Identifier: MIT
 */

#include "pvr_compile_cache.h"

#include <stdlib.h>
#include <string.h>

#include "pvr_apple_options.h"
#include "pvr_device.h"
#include "pvr_instance.h"
#include "pvr_physical_device.h"

#include "util/disk_cache.h"
#include "util/hash_table.h"
#include "util/log.h"
#include "vk_pipeline_cache.h"

/* a program is some 10 to 60 kB */
#define PVR_COMPILE_CACHE_MAX_SIZE (8u << 20)

struct pvr_compile_cache_entry {
   struct list_head link;
   blake3_hash key;
   size_t size;
   uint8_t data[];
};

static uint32_t key_hash(const void *key)
{
   uint32_t h;
   memcpy(&h, key, sizeof(h)); /* already a hash */
   return h;
}

static bool key_equal(const void *a, const void *b)
{
   return !memcmp(a, b, sizeof(blake3_hash));
}

static int compare_strings(const void *a, const void *b)
{
   return strcmp(*(const char *const *)a, *(const char *const *)b);
}

/* any compiler switch changes the code (G4P_*, PCO_*) */
static void hash_switches(struct mesa_blake3 *ctx)
{
   extern char **environ;
   unsigned count = 0;

   for (char **e = environ; e && *e; e++)
      count++;

   const char **vars = calloc(count + 1, sizeof(*vars));
   if (!vars)
      return;

   count = 0;
   for (char **e = environ; e && *e; e++) {
      if (!strncmp(*e, "G4P_", 4) || !strncmp(*e, "PCO_", 4))
         vars[count++] = *e;
   }
   qsort(vars, count, sizeof(*vars), compare_strings);
   for (unsigned i = 0; i < count; i++)
      _mesa_blake3_update(ctx, vars[i], strlen(vars[i]) + 1);
   free(vars);
}

void pvr_compile_cache_init(struct pvr_device *device)
{
   struct pvr_compile_cache *cc = &device->compile_cache;
   const char *engine = device->vk.physical->instance->app_info.engine_name;
   struct mesa_blake3 ctx;

   simple_mtx_init(&cc->mtx, mtx_plain);
   list_inithead(&cc->lru);
   cc->max_size = PVR_COMPILE_CACHE_MAX_SIZE;
   cc->table = _mesa_hash_table_create(NULL, key_hash, key_equal);

   _mesa_blake3_init(&ctx);
   hash_switches(&ctx);
   _mesa_blake3_update(&ctx,
                       &device->vk.enabled_features,
                       sizeof(device->vk.enabled_features));
   /* the null descriptor guards and image bounds checks depend on it (pvr_early_init_shader_data) */
   if (engine)
      _mesa_blake3_update(&ctx, engine, strlen(engine) + 1);
   _mesa_blake3_final(&ctx, cc->device_hash);
}

void pvr_compile_cache_finish(struct pvr_device *device)
{
   struct pvr_compile_cache *cc = &device->compile_cache;

   if (g4p_opt(PIPECACHEDBG))
      mesa_loge("pvr: compile cache: %u hits, %u misses, %zu bytes", cc->hits, cc->misses, cc->size);

   list_for_each_entry_safe (struct pvr_compile_cache_entry, entry, &cc->lru, link)
      free(entry);
   _mesa_hash_table_destroy(cc->table, NULL);
   simple_mtx_destroy(&cc->mtx);
}

static void memory_add(struct pvr_compile_cache *cc, const blake3_hash key, const void *data, size_t size)
{
   if (!cc->table || size > cc->max_size / 4)
      return;

   struct pvr_compile_cache_entry *entry = malloc(sizeof(*entry) + size);
   if (!entry)
      return;
   memcpy(entry->key, key, sizeof(entry->key));
   entry->size = size;
   memcpy(entry->data, data, size);

   simple_mtx_lock(&cc->mtx);
   if (_mesa_hash_table_search(cc->table, key)) {
      free(entry); /* another thread's */
   } else {
      _mesa_hash_table_insert(cc->table, entry->key, entry);
      list_addtail(&entry->link, &cc->lru);
      cc->size += size;
      while (cc->size > cc->max_size) {
         struct pvr_compile_cache_entry *old = list_first_entry(&cc->lru, struct pvr_compile_cache_entry, link);
         _mesa_hash_table_remove_key(cc->table, old->key);
         list_del(&old->link);
         cc->size -= old->size;
         free(old);
      }
   }
   simple_mtx_unlock(&cc->mtx);
}

static void *memory_lookup(struct pvr_compile_cache *cc, const blake3_hash key, size_t *size_out)
{
   void *data = NULL;

   if (!cc->table)
      return NULL;

   simple_mtx_lock(&cc->mtx);
   struct hash_entry *he = _mesa_hash_table_search(cc->table, key);
   if (he) {
      struct pvr_compile_cache_entry *entry = he->data;
      data = malloc(entry->size);
      if (data) {
         memcpy(data, entry->data, entry->size);
         *size_out = entry->size;
      }
      list_del(&entry->link);
      list_addtail(&entry->link, &cc->lru);
   }
   simple_mtx_unlock(&cc->mtx);

   return data;
}

static void app_cache_add(struct pvr_device *device,
                          struct vk_pipeline_cache *cache,
                          const blake3_hash key,
                          const void *data,
                          size_t size)
{
   struct vk_raw_data_cache_object *raw =
      vk_raw_data_cache_object_create(&device->vk, key, sizeof(blake3_hash), data, size);

   if (raw)
      vk_pipeline_cache_object_unref(&device->vk, vk_pipeline_cache_add_object(cache, &raw->base));
}

void *pvr_compile_cache_lookup(struct pvr_device *device,
                               struct vk_pipeline_cache *cache,
                               const blake3_hash key,
                               size_t *size_out)
{
   struct pvr_compile_cache *cc = &device->compile_cache;
   struct disk_cache *disk = device->vk.physical->disk_cache;
   void *data = NULL;
   bool in_app_cache = false;

   if (cache) {
      struct vk_pipeline_cache_object *object =
         vk_pipeline_cache_lookup_object(cache, key, sizeof(blake3_hash), &vk_raw_data_cache_object_ops, NULL);
      if (object) {
         const struct vk_raw_data_cache_object *raw = container_of(object, struct vk_raw_data_cache_object, base);
         data = malloc(raw->data_size);
         if (data) {
            memcpy(data, raw->data, raw->data_size);
            *size_out = raw->data_size;
            in_app_cache = true;
         }
         vk_pipeline_cache_object_unref(&device->vk, object);
      }
   }

   if (!data)
      data = memory_lookup(cc, key, size_out);

   /* the runtime looks there itself for an application's cache */
   if (!data && !cache && disk) {
      cache_key disk_key;
      disk_cache_compute_key(disk, key, sizeof(blake3_hash), disk_key);
      data = disk_cache_get(disk, disk_key, size_out);
      if (data)
         memory_add(cc, key, data, *size_out);
   }

   if (data && cache && !in_app_cache)
      app_cache_add(device, cache, key, data, *size_out);

   p_atomic_inc(data ? &cc->hits : &cc->misses);

   return data;
}

void pvr_compile_cache_add(struct pvr_device *device,
                           struct vk_pipeline_cache *cache,
                           const blake3_hash key,
                           const void *data,
                           size_t size)
{
   struct disk_cache *disk = device->vk.physical->disk_cache;

   memory_add(&device->compile_cache, key, data, size);

   if (cache) {
      app_cache_add(device, cache, key, data, size);
   } else if (disk) {
      cache_key disk_key;
      disk_cache_compute_key(disk, key, sizeof(blake3_hash), disk_key);
      disk_cache_put(disk, disk_key, data, size, NULL);
   }
}
