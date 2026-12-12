#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
: "${MODEL_PATH:?Set MODEL_PATH to the Llama-3.1-8B-Instruct snapshot}"
: "${RULER_DATA_ROOT:?Set RULER_DATA_ROOT to the directory containing the four length directories}"
common=(--model "$MODEL_PATH" --ruler_lengths 16384 32768 65536 131072)
python evaluate_ruler.py "${common[@]}" --gain_modes full_attention --save_root runs/ruler/full
for tau in 0.15 0.2; do
    python evaluate_ruler.py "${common[@]}" --gain_modes per_layer --tau "$tau" \
        --coeff_file "checkpoints/gain_tau${tau}.json" --fuse_kernel_fast \
        --cpu_tree_early_h2d --save_root "runs/ruler/tau${tau}"
done
