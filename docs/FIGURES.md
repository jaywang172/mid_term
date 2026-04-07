# 圖表產生說明（簡報／報告）

重新產生（專案根目錄、`PYTHONPATH=.`）：

```bash
pip install matplotlib seaborn
python scripts/generate_all_figures.py \
  --data-dir "$PWD" \
  --experiment-dir outputs/train2d_runs/run_<你的時間戳> \
  --classic-results outputs/classic_runs/results.json \
  --out-dir outputs/figures
```

| 路徑 | 內容 |
|------|------|
| **EDA** | |
| `eda/01_severity_distribution.png` | 訓練表合併後，三類嚴重度筆數 |
| `eda/02_severity_by_series.png` | 各 MRI 序列（Sagittal T1 / Axial T2 / Sagittal T2/STIR）× 嚴重度 |
| `eda/03_rows_per_series.png` | 各序列對應的訓練列數（合併後） |
| **完整 2D 實驗**（`--experiment-dir` 指向 `train_2d_complete` 的某次 `run_*`） | |
| `experiments/<run>/<series>__<model>/training_curves.png` | Train CE、Val weighted log loss、LR、Val accuracy |
| `experiments/<run>/<series>__<model>/training_curves_f1_metrics.png` | Val macro F1、balanced accuracy、weighted F1（若有欄位） |
| `experiments/<run>/<series>__<model>/confusion_matrix.png` | 驗證集混淆矩陣（計數） |
| `experiments/<run>/<series>__<model>/confusion_matrix_normalized.png` | 列歸一化（各真實類別上的預測比例） |
| `experiments/<run>/<series>__<model>/per_class_recall.png` | 各類 recall 長條圖 |
| `experiments/<run>/aggregate_val_weighted_logloss_<序列>.png` | **依序列彙總**：八個模型之 **val weighted log loss** 對 epoch 疊加曲線（`<序列>` = `Sagittal_T1` / `Axial_T2` / `Sagittal_T2_STIR`） |
| `experiments/<run>/aggregate_train_loss_ce_<序列>.png` | **依序列彙總**：八個模型之 **train CE** 對 epoch 疊加曲線 |
| `experiments/<run>/aggregate_val_macro_f1_<序列>.png` | **依序列彙總**：八個模型之 **val macro F1** 對 epoch 疊加曲線（欄位存在時） |
| `experiments/<run>/model_comparison_val_wlogloss.png` | 該次 run 內 **全部序列 × 模型** best val weighted log loss 柱狀圖（24 根） |
| `experiments/<run>/model_comparison_val_wlogloss_<序列>.png` | **單一 MRI 序列** 八個 backbone 的 best val weighted log loss 柱狀圖 |
| **classic 掃描** | |
| `classic_runs_model_comparison.png` | `classic_runs/results.json` 內各 backbone 的 best val weighted log loss |

程式碼：`rsna2024/figure_reports.py`、`scripts/generate_all_figures.py`。
