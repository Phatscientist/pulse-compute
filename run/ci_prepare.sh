#!/bin/bash
# Public compute bundle: verify the frozen reference file and the field data against the hashes copied from the
# frozen Round 11 kit, lay out work/ the way runAD expects, build the C kernel with BUILD.txt flags.
set -euo pipefail
cd "$(git rev-parse --show-toplevel)"
sha256sum -c --strict ref/HASHES && echo "frozen-kit hashes OK"
mkdir -p work/round11_kit/reference work/round11_kit/data work/SW11/S11/code
ln -sf "$PWD/ref/fs3d_ref.py" work/round11_kit/reference/fs3d_ref.py
ln -sf "$PWD/data/A0_tT.npz"  work/round11_kit/data/A0_tT.npz
cp code/S11/* work/SW11/S11/code/     # code only; checkpoints live in runs/AD and are never touched
gcc -O3 -fopenmp -fPIC -shared -ffp-contract=off -o work/SW11/S11/code/libs11k.so work/SW11/S11/code/s11k.c -lm
gcc --version | head -1
