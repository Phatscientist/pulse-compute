#!/bin/bash
set -e
cd "$(dirname "$0")"
cc -O2 -fopenmp -fPIC -shared k12.c -o libk12.so -lm
