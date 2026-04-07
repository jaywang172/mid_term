# RSNA 2024 訓練流程說明

## 環境

- 設定資料根目錄（含 `train.csv`、`train_images/` 等）：`export RSNA2024_DATA_DIR=/path/to/competition`
- 專案根目錄執行時需：`export PYTHONPATH=.`
- 可選：DICOM 轉 PNG 快取以加速反覆實驗  
  `export RSNA2024_USE_DICOM_CACHE=1`  
  `export RSNA2024_CACHE_DIR=/path/to/cache`

## 驗證指標與切分

- **Loss**：與競賽一致採用類別權重 `normal_mild:moderate:severe = 1:2:4`（`CrossEntropyLoss(weight=...)`）。
- **驗證**：`competition_metric_batch` 為加權 log loss 的本地近似；正式評分另含 `any_severe` 等項，請對照官方 metric notebook。
- **切分**：務必以 **`study_id` 分組**（`train_val_split_by_study` / `GroupKFold`），避免同一病患切片同時出現在訓練與驗證集。

## 經典 2D 模型（建議順序）

在單一 MRI 序列（例如 `Sagittal T2/STIR`）上，先跑輕量 backbone 確認管線，再換較大模型：

| 名稱 | 說明 |
|------|------|
| `resnet18` / `resnet34` / `resnet50` | 經典殘差網路，穩定易除錯 |
| `densenet121` | 特徵重用，參數效率尚可 |
| `efficientnet_b0` | 小模型、常作強 baseline |
| `mobilenet_v3_small` | 極輕量，適合快速迭代 |
| `efficientnet_v2_s` | 較強、較重 |
| `convnext_tiny` | 較新架構，可作對照 |

### 完整 2D 管線（推薦）：`scripts/train_2d_complete.py`

相較於簡化腳本，包含：

| 項目 | 說明 |
|------|------|
| **加權 CE** | 與競賽一致 1:2:4 |
| **驗證** | 加權 log loss + accuracy + balanced accuracy + macro F1 + **混淆矩陣** + 各類 recall |
| **Scheduler** | `cosine`（帶 `eta_min`，避免少 epoch 時 LR 歸零）/ `step` / `onecycle` / `none` |
| **Early stopping** | 監看 `val weighted_logloss`，可設 `patience` 與 `min_delta` |
| **最佳檢查點** | `best_model.pth`（驗證最佳）+ 訓練結束再存 `final_model.pth` |
| **日誌** | `history.csv`、`val_metrics_final.json`、`confusion_matrix.json`、`metrics_report.txt` |
| **資料增強** | `--augment`：RandomCrop / HorizontalFlip / RandomRotation（訓練集；驗證集僅 resize） |
| **類別平衡** | `--weighted-sampler`：`WeightedRandomSampler` |
| **只訓練頭** | `--freeze-backbone`：凍結 trunk，只更新分類頭 |
| **混合精度** | `--amp`（**僅 CUDA**；MPS 不支援則自動略過） |
| **梯度裁剪** | `--grad-clip` |
| **可重現** | `--seed` |
| **多序列** | `--series all` 會依序訓練 `Sagittal T1`、`Axial T2`、`Sagittal T2/STIR` |
| **實驗目錄** | `outputs/train2d_runs/run_<UTC時間>/`，含 `run_config.json` 與 `summary_all.json` |

範例（單一序列、兩模型、完整設定）：

```bash
PYTHONPATH=. python scripts/train_2d_complete.py \
  --series "Sagittal T2/STIR" \
  --models resnet18,efficientnet_b0 \
  --epochs 20 \
  --scheduler cosine \
  --early-stopping-patience 5 \
  --augment \
  --weight-decay 1e-4 \
  --device mps
```

三種 MRI 序列各跑一輪（較耗時）：

```bash
PYTHONPATH=. python scripts/train_2d_complete.py \
  --series all \
  --models resnet18,efficientnet_b0 \
  --epochs 15 \
  --run-name myexp_v1
```

跑滿 `CLASSIC_2D_MODELS` 全部 backbone：

```bash
PYTHONPATH=. python scripts/train_2d_complete.py --series "Sagittal T2/STIR" --all-models --epochs 10
```

核心實作：`rsna2024/training_2d.py`（`TrainConfig2D`、`train_loop`）、`rsna2024/evaluation.py`。

---

### 簡化批次腳本：`scripts/train_classic_2d.py`

較輕量、無混淆矩陣／early stopping 等；適合快速掃模型。

```bash
PYTHONPATH=. python scripts/train_classic_2d.py \
  --series "Sagittal T2/STIR" \
  --models resnet18,resnet34,efficientnet_b0,densenet121 \
  --epochs 2 --batch-size 8
```

輸出：`outputs/classic_runs/` 下各模型權重與 `results.json`。可用 `--output-dir` 改路徑。

若 `torch.hub` 下載權重出現 hash 錯誤，請刪除 `~/.cache/torch/hub/checkpoints/` 對應檔案後重試。

快速煙霧測試（只取前 N 筆）：

```bash
PYTHONPATH=. python scripts/train_classic_2d.py --models resnet18 --max-samples 64 --epochs 1
```

## 2.5D（相鄰三張切片 → 三通道）

以標註切片的 `instance_number` 為中心，讀取 `instance±1` 的 DICOM；缺檔時以中心切片複製補齊。輸入為 **真實三通道**（非灰階複製成 RGB），再接與 2D 相同的 ImageNet backbone。

```bash
PYTHONPATH=. python scripts/train_25d.py \
  --series "Axial T2" \
  --model resnet18 \
  --epochs 2
```

權重檔：`outputs/runs_25d/<model>_25d_<series_slug>.pth`

## 單一模型（舊版腳本）

```bash
PYTHONPATH=. python scripts/train_baseline.py --series "Sagittal T2/STIR" --model resnet18 --epochs 2
```

## 一鍵全跑（2D 全序列 × 全 backbone → 2.5D → 圖表）

```bash
chmod +x scripts/run_full_pipeline.sh
./scripts/run_full_pipeline.sh
# 或背景：nohup ./scripts/run_full_pipeline.sh >> outputs/logs/nohup_master.txt 2>&1 &
```

內容：`train_2d_complete.py --series all --all-models`（15 epoch、cosine、early stopping、增強、weighted sampler、DICOM 快取）→ 三序列各跑 `train_25d.py`（ResNet-18）→ `generate_all_figures.py`。  
日誌：`outputs/logs/full_pipeline_<時間>.log`。

---

## 圖表（簡報／報告）

一鍵產生 EDA、訓練曲線、混淆矩陣、模型比較等 PNG（`matplotlib` + `seaborn`）：

```bash
pip install matplotlib seaborn
PYTHONPATH=. python scripts/generate_all_figures.py \
  --data-dir "$PWD" \
  --experiment-dir outputs/train2d_runs/run_<時間戳> \
  --classic-results outputs/classic_runs/results.json \
  --out-dir outputs/figures
```

輸出說明見 [`docs/FIGURES.md`](FIGURES.md)（含 `eda/`、`experiments/.../training_curves.png`、混淆矩陣、歸一化混淆矩陣、`classic_runs_model_comparison.png`）。

---

## 下一步（專題建議）

1. 三種 `series_description` 各訓練一個模型或共用 encoder + 條件 head。  
2. ROI：依 `(x,y)` 裁切再 `Resize`。  
3. 序列聚合：對同一 `series_id` 的切片特徵用 `SliceEmbeddingAggregator`（見 `rsna2024/sequence.py`）。  
4. 測試集 `row_id` 與椎節對齊需獨立策略，勿直接沿用 Kaggle starter 的輪替 level 假設。
