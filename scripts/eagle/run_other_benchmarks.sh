#!/bin/bash
# HumanEval, GSM8K and Alpaca (Appendix D.5): EAGLE-2 (--mode sps) and on-the-fly
# tree-depth selection (--mode schedule) for one model pair.
# Requires eagle/data/{humaneval,gsm8k,alpaca}/question.jsonl (see README, "Data").
#
# Usage: bash scripts/eagle/run_other_benchmarks.sh <model> [extra arguments]
#   <model>: vicuna-7b | llama2-7b | llama2-13b | llama2-70b | llama3-8b | llama3-70b
set -e
source "$(dirname "$0")/models.sh"
set_model "${1:?usage: run_other_benchmarks.sh <model> [extra arguments]}"
shift

schedule_args=""
if [ "$family" = llama2chat ]; then
    schedule_args="-w 5 -a 0.98"
fi

for bench in humaneval gsm8k alpaca; do
    if [ ! -f eagle/data/$bench/question.jsonl ]; then
        echo "eagle/data/$bench/question.jsonl not found (see README, Data)" >&2
        exit 1
    fi
    for depth in 4 5 6 7; do
        python -m $spec --ea-model-path $draft --base-model-path $target --bench-name $bench \
            --mode sps --depth $depth "$@"
    done
    for depth in 8 9; do
        python -m $spec --ea-model-path $draft --base-model-path $target --bench-name $bench \
            --mode schedule --depth $depth $schedule_args "$@"
    done
done
