#!/usr/bin/env bash
# 完整跑：2D（三序列 × 全部 backbone）→ 2.5D（三序列 × ResNet18）→ 圖表
# 用法：在專案根目錄  ./scripts/run_full_pipeline.sh
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
export PYTHONPATH="$ROOT"
export RSNA2024_DATA_DIR="${RSNA2024_DATA_DIR:-$ROOT}"
export RSNA2024_USE_DICOM_CACHE="${RSNA2024_USE_DICOM_CACHE:-1}"

mkdir -p outputs/logs
LOG="outputs/logs/full_pipeline_$(date +%Y%m%d_%H%M%S).log"
exec > >(tee -a "$LOG") 2>&1

echo "========== $(date -u) START =========="
echo "ROOT=$ROOT"
echo "LOG=$LOG"

echo ""
echo "=== [1/3] Full 2D: all MRI series × all CLASSIC_2D_MODELS ==="
RUN_NAME="full2d_$(date +%Y%m%d_%H%M%S)"
python3 scripts/train_2d_complete.py \
  --series all \
  --all-models \
  --epochs 15 \
  --scheduler cosine \
  --early-stopping-patience 4 \
  --augment \
  --weighted-sampler \
  --device mps \
  --dicom-cache \
  --run-name "$RUN_NAME"

echo ""
echo "=== [2/3] 2.5D (ResNet18, 10 epochs each series) ==="
for s in "Sagittal T1" "Axial T2" "Sagittal T2/STIR"; do
  echo "--- train_25d: $s ---"
  python3 scripts/train_25d.py \
    --series "$s" \
    --model resnet18 \
    --epochs 10 \
    --batch-size 4 \
    --device mps \
    --dicom-cache || true
done

echo ""
echo "=== [3/3] Generate all figures ==="
LATEST="$(ls -td outputs/train2d_runs/*/ 2>/dev/null | head -1 || true)"
if [[ -n "${LATEST}" ]]; then
  python3 scripts/generate_all_figures.py \
    --data-dir "$ROOT" \
    --experiment-dir "${LATEST%/}" \
    --classic-results outputs/classic_runs/results.json \
    --out-dir outputs/figures
else
  python3 scripts/generate_all_figures.py \
    --data-dir "$ROOT" \
    --classic-results outputs/classic_runs/results.json \
    --out-dir outputs/figures || true
fi

echo ""
echo "========== $(date -u) DONE =========="
echo "Latest 2D run dir: outputs/train2d_runs/ (newest: $RUN_NAME)"
echo "Figures: outputs/figures/"
echo "Full log: $LOG"
