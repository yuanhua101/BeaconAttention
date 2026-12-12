#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
: "${MODEL_PATH:?Set MODEL_PATH to the Llama-3.1-8B-Instruct snapshot}"
: "${LONGBENCH_DATA_ROOT:?Set LONGBENCH_DATA_ROOT to the LongBench v1 JSONL directory}"
if (( $# == 0 )); then
    set -- 0.15 0.2
fi
for tau in "$@"; do
    case "$tau" in
        0.20) tau=0.2 ;;
        0.15|0.2) ;;
        *) echo "Expected 0.15 or 0.20" >&2; exit 2 ;;
    esac
    dumps="runs/dumps/$tau"
    python collect.py --model "$MODEL_PATH" --tau "$tau" --out_root "$dumps" \
        --layers {15..30} --no_exit_after_dump
    python train.py --dump_root "$dumps" --out_dir "runs/fits/$tau" \
        --tau "$tau" --coeff_type per_layer
done
