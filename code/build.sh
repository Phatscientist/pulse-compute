#!/bin/bash
# S12 kernel build: double precision, -O2, no -ffast-math
set -e
cd "$(dirname "$0")"
g++ -O2 -fopenmp -fPIC -shared -std=c++17 s12k.cpp -o libs12k.so
