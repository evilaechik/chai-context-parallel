#!/usr/bin/env bash
# Usage:
#   scripts/run_two_gpu.sh INPUT.fasta OUTPUT_DIR PATH/TO/state_dict.pt
set -euo pipefail

if [ "$#" -ne 3 ]; then
  echo "Usage: $0 INPUT.fasta OUTPUT_DIR PATH/TO/state_dict.pt" >&2
  exit 2
fi

INPUT_FASTA=$1
OUTPUT_DIR=$2
STATE_DICT=$3

CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1}" \
PYTHONPATH="${PYTHONPATH:+$PYTHONPATH:}." \
torchrun --standalone --nproc_per_node=2 run_exact_cp.py \
  "$INPUT_FASTA" "$OUTPUT_DIR" \
  --state "$STATE_DICT" \
  --seed "${CHAI_CP_SEED:-20261130}" \
  --recycles 1 \
  --diffusion-steps 1 \
  --cpu-feature-embedding \
  --defer-post-trunk-modules

