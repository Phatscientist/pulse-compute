#!/bin/bash
# V12 (Round 12): build the kernel. Double precision, -O2, OpenMP; never -ffast-math.
set -e
cd "$(dirname "$0")"
g++ -O2 -fopenmp -fPIC -shared -std=c++17 kern12.cpp -o libkern12.so
