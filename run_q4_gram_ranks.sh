#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
python3 prepare_q4_inputs.py
g++ -O3 -march=native -fopenmp -std=c++17 q4_character_hist.cpp -o q4_character_hist
OMP_NUM_THREADS=${OMP_NUM_THREADS:-4} ./q4_character_hist q4_double_coset_reps.txt > q4_character_hist.txt
python3 analyze_q4_char_sums.py
python3 solve_q4_gram_blocks.py
