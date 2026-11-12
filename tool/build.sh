#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

g++ -O3 -march=native -mavx2 -mfma -fopenmp -funroll-loops -std=c++17 \
    "$SCRIPT_DIR/src/main.cpp" \
    -o "$SCRIPT_DIR/phylo_ml" \
    -lm
chmod +x "$SCRIPT_DIR/phylo_ml"
