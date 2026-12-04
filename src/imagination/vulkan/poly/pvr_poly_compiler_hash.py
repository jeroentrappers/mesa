# Copyright 2026 Collabora Ltd.
# SPDX-License-Identifier: MIT
#
# apple-g4p (2026-12-04): a hash of the sources a poly driver kernel is made from (its OpenCL, poly, NIR, SPIR-V,
# pco, the driver's compile path), the key of a prebuilt driver kernel (pvr_arch_pipeline.c pvr_poly_prebuilt_key):
# a kernel made from other sources is never loaded. Not the NIR itself: builds by different C compilers make the same
# NIR in a different order (argument evaluation order), so it never matched across the laptop and the phone.
# Usage: pvr_poly_compiler_hash.py OUT.h DEPFILE PATH...  (directories are walked; __pycache__ skipped)

import hashlib
import os
import sys

out = sys.argv[1]
depfile = sys.argv[2]
files = []
for p in sys.argv[3:]:
    if os.path.isdir(p):
        for root, dirs, names in os.walk(p):
            dirs[:] = sorted(d for d in dirs if d != '__pycache__')
            files += [os.path.join(root, n) for n in sorted(names) if not n.endswith('.pyc')]
    else:
        files.append(p)

h = hashlib.sha256()
top = os.path.commonpath([os.path.abspath(f) for f in files])
for f in sorted(files, key=lambda f: os.path.relpath(os.path.abspath(f), top)):
    h.update(os.path.relpath(os.path.abspath(f), top).encode() + b'\0')
    with open(f, 'rb') as fh:
        h.update(fh.read())
    h.update(b'\0')

with open(depfile, 'w') as fh:
    fh.write('%s: %s\n' % (out, ' '.join(os.path.abspath(f).replace(' ', '\\ ') for f in files)))

text = '#define PVR_POLY_COMPILER_HASH "%s"\n' % h.hexdigest()
try:
    with open(out) as fh:
        if fh.read() == text:
            sys.exit(0)
except OSError:
    pass
with open(out, 'w') as fh:
    fh.write(text)
