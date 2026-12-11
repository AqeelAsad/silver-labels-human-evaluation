#!/usr/bin/env bash
set -euo pipefail
project="${1:?usage: run_accuracy_v8.sh PROJECT_DIR [SPLITS_DIR] [OUTPUT_DIR]}"
splits="${2:-$project/sentiment_revision_v3_20261103_001917_948423}"
root="${3:-$project/sentiment_accuracy_v8_$(date +%Y%m%d_%H%M%S)}"
script="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)/train_neural.py"
mkdir -p "$root"
[[ -d "$project" && -d "$splits" ]] || { echo 'Project/split directory missing'; exit 1; }
echo "ACCURACY V8 ROOT: $root"
echo "V7 outputs are untouched; test partition remains locked."
run_one() {
  local tag="$1" maxlen="$2" lr="$3" dropout="$4"
  local out="$root/$tag"
  echo
  echo "===== START $tag | maxlen=$maxlen lr=$lr dropout=$dropout ====="
  python -u "$script" --project "$project" --splits-dir "$splits" --output-dir "$out" \
    --protocols text_group_disjoint temporal_group_disjoint \
    --models transformer residual_hybrid --seeds 42 13 2024 \
    --maxlen "$maxlen" --lr "$lr" --dropout "$dropout" \
    --epochs 18 --patience 4 --batch 512 --predict-batch 1024 \
    2>&1 | tee "$root/${tag}.log"
}
run_one transformer_len96 96 0.0002 0.10
run_one transformer_len128 128 0.0002 0.10
echo
echo "ACCURACY V8 COMPLETE"
echo "Reports are under: $root"
