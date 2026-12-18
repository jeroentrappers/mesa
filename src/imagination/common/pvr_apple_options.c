/*
 * Copyright © 2026 Jeroen Trappers
 * SPDX-License-Identifier: MIT
 */

#include "pvr_apple_options.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "util/log.h"
#include "util/u_call_once.h"

extern char **environ;

struct pvr_apple_option_info {
   const char *name; /* without the G4P_ prefix */
   const char *kind;
   const char *desc;
};

static const struct pvr_apple_option_info option_info[PVR_APPLE_OPT_COUNT] = {
#define PVR_APPLE_OPTION_INFO(name, kind, desc) { #name, #kind, desc },
   PVR_APPLE_OPTIONS(PVR_APPLE_OPTION_INFO)
#undef PVR_APPLE_OPTION_INFO
};

static const char *option_value[PVR_APPLE_OPT_COUNT];
static util_once_flag options_once = UTIL_ONCE_FLAG_INIT;

static void print_help(void)
{
   fprintf(stderr, "apple-g4p environment variables (G4P_<name>):\n");
   for (unsigned i = 0; i < PVR_APPLE_OPT_COUNT; i++)
      fprintf(stderr,
              "  %-20s %-5s %s\n",
              option_info[i].name,
              option_info[i].kind,
              option_info[i].desc);
}

static void read_options(void)
{
   static const char prefix[] = "G4P_";

   for (unsigned i = 0; i < PVR_APPLE_OPT_COUNT; i++) {
      char var[64];

      snprintf(var, sizeof(var), "%s%s", prefix, option_info[i].name);
      option_value[i] = getenv(var);
   }

   if (getenv("G4P_HELP"))
      print_help();

   /* a G4P_ variable this table does not know: a typo, or a switch that was
    * retired */
   for (char **env = environ; env && *env; env++) {
      const char *e = *env;
      const char *eq = strchr(e, '=');

      if (strncmp(e, prefix, sizeof(prefix) - 1) || !eq)
         continue;

      const char *name = e + sizeof(prefix) - 1;
      const size_t len = (size_t)(eq - name);
      bool known = len == 4 && !strncmp(name, "HELP", 4);

      for (unsigned i = 0; i < PVR_APPLE_OPT_COUNT && !known; i++)
         known = strlen(option_info[i].name) == len &&
                 !strncmp(option_info[i].name, name, len);

      if (!known)
         mesa_logw(
            "apple-g4p: unknown environment variable %.*s (G4P_HELP=1 lists them)",
            (int)(eq - e),
            e);
   }
}

__thread bool pvr_apple_tgbar_fallback;

const char *pvr_apple_option(enum pvr_apple_option opt)
{
   util_call_once(&options_once, read_options);
   return option_value[opt];
}
