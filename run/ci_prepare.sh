#!/bin/bash
# Public compute bundle: verify the reference file and field data against hashes copied from the frozen Round 11 kit,
# build V11's C kernels (double precision, no fast-math, as in the sources' build lines).
set -euo pipefail
cd "$(git rev-parse --show-toplevel)"
sha256sum -c --strict ref/HASHES && echo "frozen-kit hashes OK"
mkdir -p work/V11/runs/A work/V11/runs/B work/V11/runs/D work/V11/ck work/V11/logs
gcc -O2 -fopenmp -fPIC -shared -o code/V11/libv11a.so code/V11/v11a.c -lm
gcc -O2 -fopenmp -fPIC -shared -o code/V11/libv11d.so code/V11/v11d.c -lm
gcc --version | head -1
