#!/usr/bin/env bash
set -euo pipefail

if [ "$#" -lt 2 ]; then
    echo "Usage: $0 <msa.fasta> <out.nwk> [threads]" >&2
    exit 1
fi

MSA_FASTA="$1"
OUT_NWK="$2"
THREADS="${3:-8}"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

if [ ! -x "$SCRIPT_DIR/phylo_ml" ]; then
    "$SCRIPT_DIR/build.sh" >&2
fi

export OMP_NUM_THREADS="$THREADS"
exec "$SCRIPT_DIR/phylo_ml" "$MSA_FASTA" "$OUT_NWK" "$THREADS"
