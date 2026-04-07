# RSNA 2024 腰椎 MRI 退化嚴重度分類 — 完整專題報告

| 項目 | 內容 |
|------|------|
| 競賽 | Kaggle *RSNA 2024 Lumbar Spine Degenerative Classification* |
| 任務 | 依單張腰椎 MRI 切片預測 **三類嚴重度**（Normal/Mild、Moderate、Severe）之多類別分類 |
| 主要實驗（UTC） | 2026-04-01（完整管線約 08:56–21:57） |
| 完整 2D 實驗目錄 | `outputs/train2d_runs/full2d_20260401_165650/` |
| 管線日誌 | `outputs/logs/full_pipeline_20260401_165650.log` |

---

## 目錄

1. [摘要](#摘要)  
2. [競賽背景與問題定義](#1-競賽背景與問題定義)  
3. [資料來源、欄位與建表流程](#2-資料來源欄位與建表流程)  
4. [前處理、增強與資料載入](#3-前處理增強與資料載入)  
5. [訓練驗證切分與洩漏控制](#4-訓練驗證切分與洩漏控制)  
6. [損失函數、指標與評估輸出](#5-損失函數指標與評估輸出)  
7. [模型架構與實驗設定](#6-模型架構與實驗設定)  
8. [完整 2D 實驗結果](#7-完整-2d-實驗結果)  
9. [2.5D 對照實驗](#8-25d-對照實驗)  
10. [圖表與可視化索引](#9-圖表與可視化索引)  
11. [綜合討論](#10-綜合討論)  
12. [限制與後續工作](#11-限制與後續工作)  
13. [結論](#12-結論)  
14. [附錄](#附錄)

---

## 摘要

本專題使用競賽提供之 **DICOM 影像** 與 **表格標籤**，將 `train.csv` 由寬表轉為長表後，與 `train_label_coordinates.csv`、`train_series_descriptions.csv` **內連結合**，得到「每一列對應一張切片路徑與一個嚴重度標籤」之訓練表。實務上僅保留 **磁碟上實際存在** 之 DICOM 路徑，以避免缺檔造成訓練中斷。

驗證策略採 **`study_id`（病患／檢查）層級分組切分**：同一 `study_id` 之所有切片僅能出現在訓練集 **或** 驗證集，避免同一病患之影像同時出現在兩邊而造成 **標註洩漏** 與過度樂觀的驗證分數。

**損失函數**採 **加權多類別交叉熵**，類別權重與競賽說明一致：**Normal/Mild : Moderate : Severe = 1 : 2 : 4**。**驗證主指標**為與上式一致之 **樣本加權 multiclass log loss**（對真實類別權重加總後平均）。本報告中所有「val weighted log loss」皆指此量；**數值愈低愈佳**。

在 **三種 MRI 序列**（Sagittal T1、Axial T2、Sagittal T2/STIR）上，各別訓練 **八種 ImageNet 預訓練 2D 卷積骨干**（ResNet-18/34/50、DenseNet-121、EfficientNet-B0、EfficientNet-V2-S、MobileNet-V3-Small、ConvNeXt-Tiny），共 **24 組**獨立實驗；並以 **2.5D**（相鄰三切片堆成三通道）搭配 **ResNet-18**、每序列 **10 epoch** 作探索性對照。

**主要發現：**（一）**Axial T2** 整體驗證加權 log loss **明顯優於** Sagittal T1 與 Sagittal T2/STIR，八模型中最佳為 **DenseNet-121**（約 **0.647**）。（二）**Sagittal T1** 最難優化，八模型中最佳為 **EfficientNet-V2-S**（約 **0.928**）；**ResNet-34** 於此序列出現 **異常偏高** 之 loss，宜搭配混淆矩陣與曲線檢視是否訓練不穩。（三）**Sagittal T2/STIR** 樣本量較少，最佳為 **MobileNet-V3-Small**（約 **0.672**）。（四）**ConvNeXt-Tiny** 於三序列皆顯著劣於其他骨干，可能與預訓練分佈、超參數或需更長訓練有關。

訓練／驗證曲線、混淆矩陣、per-class recall、序列內多模型疊加曲線與柱狀圖，皆已輸出至 `outputs/figures/`（見第 9 節）。

---

## 1. 競賽背景與問題定義

### 1.1 臨床與競賽目標

腰椎 MRI 單次檢查包含 **多個序列**（不同對比、不同切面），放射科醫師需在多 **節段**（disc level）與多種 **退化相關病灶**上判讀嚴重度。競賽目標為利用深度學習協助 **自動或半自動** 推估嚴重度，以減輕閱片負擔。

### 1.2 本專題採用之學習問題

本實作將問題簡化為 **切片級多類別分類**：每一訓練樣本為一張 **2D DICOM 切片**（或 2.5D 之三切片堆疊），標籤為該列對應之 **三類嚴重度** 之一。實務上，同一張切片可能與多個 `(condition, level)` 組合關聯；建表時依合併後之長表，**每一列仍對應一個 `(study, condition, level)` 與指定之 instance**，與競賽座標檔一致。

### 1.3 與正式提交指標之差異（須聲明）

競賽 **公開 leaderboard** 所使用之完整 metric，除多類別概率校準相關項外，尚可能包含 **`any_severe`** 等與多標籤、多節段聚合有關之項目（以官方 metric notebook 為準）。本專題訓練與驗證所優化、所報告者，為 **單切片三類別** 之 **加權 log loss**，與 leaderboard **數值不可直接等同**，但可用於 **同一切分下** 比較模型與序列。

---

## 2. 資料來源、欄位與建表流程

### 2.1 主要檔案

| 檔案 | 角色 |
|------|------|
| `train.csv` | 每個 `study_id` 一列；欄位為多種 **病變 × 節段** 組合之嚴重度字串（**寬表**） |
| `train_label_coordinates.csv` | 將 `(study_id, condition, level)` 對應到 `series_id`、`instance_number` 及影像平面座標 `(x, y)` |
| `train_series_descriptions.csv` | 將 `(study_id, series_id)` 對應到 **`series_description`**（如 Sagittal T1、Axial T2、Sagittal T2/STIR） |
| `train_images/<study_id>/<series_id>/<instance_number>.dcm` | 實際 DICOM 切片 |

測試集相關之 `test_series_descriptions.csv`、`sample_submission.csv` 用於推論管線設計；**本報告數值皆來自訓練資料之訓練／驗證切分**。

### 2.2 寬表轉長表

`train.csv` 之欄位命名規則可拆解為 **病變（condition）** 與 **節段（level）**。程式將每一 `study_id` 列 **展開** 為多列，每列含 `(study_id, condition, level, severity 字串)`。嚴重度字串經對照表轉為 **`normal_mild` / `moderate` / `severe`**（見 `rsna2024/dataframe.py` 之 `SEVERITY_MAP`）。

### 2.3 合併鍵與影像路徑

1. 長表與 `train_label_coordinates.csv` 以 **`(study_id, condition, level)`** 做 **inner merge**，僅保留同時具標籤與座標之列。  
2. 再與 `train_series_descriptions.csv` 以 **`(study_id, series_id)`** 合併，取得 **`series_description`**。  
3. 依競賽路徑慣例組出 **`image_path`**：`train_images/{study_id}/{series_id}/{instance_number}.dcm`。  
4. 可選 **`filter_existing_files=True`**：只保留 `image_path` 實際存在之列（本完整 2D 實驗採用之）。

### 2.4 依序列之樣本數（本次實驗）

篩選現有 DICOM 後，各序列之 **訓練／驗證列數**（`val_fraction=0.2`，`random_state=42`）如下：

| `series_description` | 訓練列數 | 驗證列數 |
|------------------------|----------|----------|
| Sagittal T1 | 15,765 | 3,929 |
| Axial T2 | 15,406 | 3,809 |
| Sagittal T2/STIR | 7,807 | 1,941 |

**說明：** 驗證集為 **study 集合** 抽樣後之所有切片列，故各序列之 train/val 筆數比例僅近似 8:2，且 **不同序列之 study 抽樣結果彼此獨立**（每次 `--series` 各自對該序列子表做 `train_val_split_by_study`）。

---

## 3. 前處理、增強與資料載入

### 3.1 DICOM 讀取與強度正規化

讀取 DICOM 後取得 `pixel_array`，以 **min–max** 線性縮放至 **uint8 灰階**，利於後續與 PIL／torchvision 管線銜接（實作見 `rsna2024/dicom_io.py`）。可選 **DICOM 快取**（環境變數 `RSNA2024_USE_DICOM_CACHE=1`）以降低反覆讀檔 I/O。

### 3.2 空間尺寸與通道

- **2D 管線：** 將單通道灰階圖 **resize 至 224×224**，再以 `Grayscale(num_output_channels=3)` **複製為三通道**，以使用 ImageNet 預訓練權重（與多數醫學影像遷移學習實務一致）。  
- **訓練集增強**（`--augment`）：在 `train_augment_transform` 中採用 **較保守** 之隨機裁切（先放大再 `RandomCrop`）、**水平翻轉**、**小角度旋轉**（預設約 ±7°），避免過強變形破壞解剖結構。  
- **驗證集：** 僅 resize 與對齊至 224，**不做隨機增強**。

### 3.3 類別平衡取樣

啟用 **`--weighted-sampler`** 時，依訓練集各類別筆數建構 **反頻率權重**，使用 `WeightedRandomSampler` 進行 **有放回** 取樣，緩解類別不平衡；此與 **loss 端加權** 並行，屬常見組合，但可能使有效訓練分佈與真實採樣分佈不同，解讀驗證指標時應一併考量。

---

## 4. 訓練驗證切分與洩漏控制

### 4.1 分組單次切分（本報告採用）

函式 `train_val_split_by_study`（`rsna2024/split.py`）對所有出現於該序列子表之 **`study_id` 去重**，以固定隨機種子 **抽樣約 20% 的 study** 作為驗證集，其餘為訓練集；再依 `study_id` 是否屬於驗證 study 集合，**二分所有列**。因此 **同一病患不會同時出現在 train 與 val**。

### 4.2 其他可用策略（程式已提供但未用於本次主表）

- **`GroupKFold`**：可做 k 折交叉驗證，估計分數變異。  
- **`stratified_group_split`**：以 study 多數標籤近似分層，嘗試平衡驗證集類別分佈（啟發式）。

---

## 5. 損失函數、指標與評估輸出

### 5.1 加權交叉熵（訓練）

對 logits 與類別索引 \(y \in \{0,1,2\}\)，使用 `torch.nn.functional.cross_entropy(..., weight=[1,2,4])`（見 `rsna2024/metrics.py` 之 `CLASS_WEIGHTS`）。

### 5.2 驗證加權 multiclass log loss

對樣本 \(i\)，真實類別 \(y_i\)，模型對該類別之預測機率 \(p_{i,y_i}\)（softmax 後），單樣本貢獻為 \(-\log p_{i,y_i}\)。**樣本權重**取決於真實類別：\(w_{y_i} \in \{1,2,4\}\)。驗證集上報告之值為：

\[
\frac{\sum_i w_{y_i}\cdot \bigl(-\log p_{i,y_i}\bigr)}{\sum_i w_{y_i}}
\]

（實作：`competition_metric_batch` → `weighted_log_loss_probs`。）

### 5.3 其他驗證輸出（輔助分析）

每個子實驗結束時另計算 **accuracy、balanced accuracy、macro F1、weighted F1**、**混淆矩陣**、**各類 recall**（見 `rsna2024/evaluation.py`）。**Accuracy 在類別不平衡下僅供參考**；主指標仍以 **加權 log loss** 為準。

### 5.4 訓練過程儲存物

每個 `(序列, 模型)` 子目錄通常含：`history.csv`、`best_model.pth`、`final_model.pth`、`val_metrics_final.json`、`confusion_matrix.json`、`metrics_report.txt`（依 `rsna2024/training_2d.py` 實際寫入為準）。

---

## 6. 模型架構與實驗設定

### 6.1 八種 2D 骨干（`CLASSIC_2D_MODELS`）

| 名稱 | 簡述 |
|------|------|
| `resnet18` / `resnet34` / `resnet50` | 殘差連接之經典 CNN，深度與計算量遞增 |
| `densenet121` | 密集連結，特徵重用 |
| `efficientnet_b0` | 複合縮放之小型 EfficientNet |
| `mobilenet_v3_small` | 輕量行動端架構，參數少 |
| `efficientnet_v2_s` | EfficientNetV2 小型變體，較強但較慢 |
| `convnext_tiny` | 現代化卷積架構之 tiny 變體 |

各模型皆替換最後分類層為 **3 類 logits**，並載入 **ImageNet 預訓練**（`torchvision`）。

### 6.2 完整 2D 實驗超參數（`full2d_20260401_165650`）

| 項目 | 設定 |
|------|------|
| 序列 | `all` → Sagittal T1、Axial T2、Sagittal T2/STIR 各跑一輪 |
| 模型 | 八種骨干全跑 |
| Epoch 上限 | 15 |
| Batch size | 8 |
| 優化器 | AdamW，lr = **1e-3**，weight_decay = **1e-4** |
| Scheduler | **CosineAnnealingLR**，\( \eta_{\min} = \max(\text{lr}\times 10^{-3}, 10^{-7}) \)（避免後期學習率過早歸零） |
| Early stopping | patience = **4**，監看 **val weighted log loss**，**min_delta = 1e-5** |
| 梯度裁剪 | 0（未啟用） |
| 混合精度 AMP | 關閉（MPS 路徑） |
| `num_workers` | 0 |
| 隨機種子 | 42 |
| 增強 | 開啟（`--augment`） |
| 加權取樣 | 開啟（`--weighted-sampler`） |
| 裝置 | **Apple MPS** |
| DICOM 快取 | 開啟 |

完整 JSON：`outputs/train2d_runs/full2d_20260401_165650/run_config.json`。

### 6.3 自動化管線

`scripts/run_full_pipeline.sh` 順序為：**[1/3]** `train_2d_complete.py`（本次 full 2D）→ **[2/3]** 三序列 `train_25d.py`（ResNet-18，10 epochs）→ **[3/3]** `generate_all_figures.py`。

---

## 7. 完整 2D 實驗結果

以下為 `summary_all.json` 之 **best_val_weighted_logloss**（小數保留較多位以與 JSON 一致；閱讀時以相對大小為主）。

### 7.1 Sagittal T1（由佳至劣排序）

| 排名 | 模型 | best val weighted log loss |
|------|------|----------------------------|
| 1 | efficientnet_v2_s | 0.9281 |
| 2 | efficientnet_b0 | 0.9473 |
| 3 | mobilenet_v3_small | 0.9696 |
| 4 | resnet18 | 0.9827 |
| 5 | resnet50 | 0.9942 |
| 6 | densenet121 | 1.0942 |
| 7 | convnext_tiny | 1.4394 |
| 8 | resnet34 | 1.4762 |

### 7.2 Axial T2（由佳至劣排序）

| 排名 | 模型 | best val weighted log loss |
|------|------|----------------------------|
| 1 | densenet121 | 0.6471 |
| 2 | efficientnet_b0 | 0.6478 |
| 3 | efficientnet_v2_s | 0.6561 |
| 4 | resnet34 | 0.6650 |
| 5 | mobilenet_v3_small | 0.6651 |
| 6 | resnet18 | 0.6890 |
| 7 | resnet50 | 0.6891 |
| 8 | convnext_tiny | 1.3252 |

### 7.3 Sagittal T2/STIR（由佳至劣排序）

| 排名 | 模型 | best val weighted log loss |
|------|------|----------------------------|
| 1 | mobilenet_v3_small | 0.6724 |
| 2 | resnet34 | 0.6794 |
| 3 | efficientnet_v2_s | 0.6945 |
| 4 | resnet50 | 0.7372 |
| 5 | resnet18 | 0.7682 |
| 6 | densenet121 | 0.7756 |
| 7 | efficientnet_b0 | 0.8252 |
| 8 | convnext_tiny | 1.5478 |

### 7.4 跨序列比較（各序列第一名）

| 序列 | 最佳模型 | best val wlogloss |
|------|----------|-------------------|
| Sagittal T1 | EfficientNet-V2-S | ≈ 0.928 |
| Axial T2 | DenseNet-121 | ≈ 0.647 |
| Sagittal T2/STIR | MobileNet-V3-Small | ≈ 0.672 |

**整體觀察：** Axial T2 之最佳值 **顯著低於** 另兩序列，與該切面對椎管／椎間盤等結構之可視化較直觀有關，但亦可能受 **該子表之標籤分佈與任務難度** 影響，不宜單憑數值斷言「模型已學到普適於全競賽之泛化能力」。

---

## 8. 2.5D 對照實驗

### 8.1 設定

- **輸入：** 以 `instance_number` 為中心，讀取 **相鄰三張切片**（`load_triplet_slices`），堆疊為 **三通道**，不再做灰階複製（見 `Slice25DDataset`、`transform_25d`）。  
- **模型：** ResNet-18，ImageNet 預訓練。  
- **優化：** AdamW，lr = 1e-3；**batch size = 4**（管線預設）。  
- **Epoch：** 每序列 **10**。  
- **切分：** 同 `study_id` 分組 8:2，`random_state=42`。  
- **驗證輸出：** log 中印出 **val weighted log loss (proxy)**，與 2D 完整管線之 **early stopping／scheduler** 不完全相同，**僅供探索對照**，不宜與第 7 節表格直接混為「公平排名」。

### 8.2 管線 log 摘要（`full_pipeline_20260401_165650.log`）

各序列訓練末段之 **proxy** 驗證加權 log loss 約為：

- **Sagittal T1：** 最後一個 epoch 印出約 **0.958**（全 10 epoch 中較低者曾出現約 **0.921** 量級，視為訓練波動）。  
- **Axial T2：** 末段約 **0.645** 量級。  
- **Sagittal T2/STIR：** 最後一個 epoch 約 **0.601**。

Checkpoint 路徑型式：`outputs/runs_25d/resnet18_25d_<序列slug>.pth`。

---

## 9. 圖表與可視化索引

圖檔相對於本報告（`docs/PROJECT_REPORT.md`）之路徑為 `../outputs/figures/...`。若缺圖，於專案根目錄執行：

```bash
pip install matplotlib seaborn
PYTHONPATH=. python scripts/generate_all_figures.py \
  --data-dir "$PWD" \
  --experiment-dir outputs/train2d_runs/full2d_20260401_165650 \
  --classic-results outputs/classic_runs/results.json \
  --out-dir outputs/figures
```

### 9.1 EDA（資料分佈）

![訓練表合併後三類嚴重度筆數](../outputs/figures/eda/01_severity_distribution.png)

![各 MRI 序列與嚴重度筆數](../outputs/figures/eda/02_severity_by_series.png)

![各序列訓練列數](../outputs/figures/eda/03_rows_per_series.png)

### 9.2 依序列彙總：驗證加權 log loss（八模型疊加）

![Sagittal T1](../outputs/figures/experiments/full2d_20260401_165650/aggregate_val_weighted_logloss_Sagittal_T1.png)

![Axial T2](../outputs/figures/experiments/full2d_20260401_165650/aggregate_val_weighted_logloss_Axial_T2.png)

![Sagittal T2/STIR](../outputs/figures/experiments/full2d_20260401_165650/aggregate_val_weighted_logloss_Sagittal_T2_STIR.png)

### 9.3 依序列彙總：Train CE

![Sagittal T1](../outputs/figures/experiments/full2d_20260401_165650/aggregate_train_loss_ce_Sagittal_T1.png)

![Axial T2](../outputs/figures/experiments/full2d_20260401_165650/aggregate_train_loss_ce_Axial_T2.png)

![Sagittal T2/STIR](../outputs/figures/experiments/full2d_20260401_165650/aggregate_train_loss_ce_Sagittal_T2_STIR.png)

### 9.4 依序列彙總：Val macro F1

![Sagittal T1](../outputs/figures/experiments/full2d_20260401_165650/aggregate_val_macro_f1_Sagittal_T1.png)

![Axial T2](../outputs/figures/experiments/full2d_20260401_165650/aggregate_val_macro_f1_Axial_T2.png)

![Sagittal T2/STIR](../outputs/figures/experiments/full2d_20260401_165650/aggregate_val_macro_f1_Sagittal_T2_STIR.png)

### 9.5 柱狀圖（best val weighted log loss）

**每序列八模型：**

![Sagittal T1](../outputs/figures/experiments/full2d_20260401_165650/model_comparison_val_wlogloss_Sagittal_T1.png)

![Axial T2](../outputs/figures/experiments/full2d_20260401_165650/model_comparison_val_wlogloss_Axial_T2.png)

![Sagittal T2/STIR](../outputs/figures/experiments/full2d_20260401_165650/model_comparison_val_wlogloss_Sagittal_T2_STIR.png)

**三序列 × 八模型共 24 組：**

![全部 24 組](../outputs/figures/experiments/full2d_20260401_165650/model_comparison_val_wlogloss.png)

### 9.6 單一實驗細節（每個子資料夾）

路徑範例：`outputs/figures/experiments/full2d_20260401_165650/Axial_T2__densenet121/`

| 檔名 | 內容 |
|------|------|
| `training_curves.png` | Train CE、Val weighted log loss、LR、Val accuracy |
| `training_curves_f1_metrics.png` | Macro F1、balanced acc、weighted F1（欄位存在時） |
| `confusion_matrix.png` | 混淆矩陣（計數） |
| `confusion_matrix_normalized.png` | 列歸一化 |
| `per_class_recall.png` | 各類 recall 長條圖 |

### 9.7 Classic 掃描（若專案內有執行）

`outputs/figures/classic_runs_model_comparison.png`（來自 `outputs/classic_runs/results.json`）。

---

## 10. 綜合討論

### 10.1 序列差異

三種序列之 **對比機制、解剖切面、SNR** 皆不同，同一 CNN 架構不應預設可遷移。**分序列訓練** 符合臨床「依序列判讀」之流程，亦便於後續與 **submission 之 row_id／病變類型** 對齊時做 **條件—序列** 對應（見 `rsna2024/submission.py` 之設計說明）。

### 10.2 模型差異

- **Axial T2** 上 **DenseNet-121** 與 **EfficientNet-B0** 幾乎並列最佳，顯示在中等資料量下 **較深或較有效率之特徵抽取** 有幫助。  
- **Sagittal T1** 上 **EfficientNet-V2-S** 最佳，但 **ResNet-34** 明顯異常，可能原因包括：**隨機種子與 early stopping** 下的不幸初始化、**學習率對該深度不適配**、或 **驗證集類別分佈** 導致少數類預測崩潰；建議檢視該目錄 **混淆矩陣** 是否呈現幾乎單一類預測。  
- **ConvNeXt-Tiny** 三序列皆差，**不建議**在未重新調參前作為主模型。

### 10.3 訓練穩定性與再現性

已固定 **隨機種子** 與 **確定性切分**；若需論文級再現，建議補充 **PyTorch／MPS 之非確定性** 說明，並可報告 **多次種子** 之平均與標準差。

---

## 11. 限制與後續工作

1. **指標與提交：** 本地 **加權 log loss** 與 Kaggle **完整 metric** 不一致；正式評分需依官方 notebook。  
2. **切片級 vs 競賽列級：** 測試階段需依 `sample_submission` 之 `row_id` 聚合多序列／多條件預測，本報告未涵蓋完整 **推論與後處理** 實作細節。  
3. **2D／2.5D／3D：** 目前未使用 **3D CNN** 或 **Transformer**；2.5D 僅初步探索。  
4. **超參數：** 24 組實驗共用同一組 **lr、epoch、scheduler**；**per-model** 調參可能提升表現。  
5. **資料：** 僅使用競賽訓練集之一部分合併結果；**外部驗證** 不可用。  
6. **臨床：** 本專題為學術／競賽用途，**不可**直接作為臨床診斷依據。

---

## 12. 結論

本專題完成 **三種 MRI 序列 × 八種 2D 骨干** 之系統性訓練與評估，嚴格採用 **study 層級切分** 與 **競賽對齊之加權損失與驗證指標**。實驗顯示 **Axial T2** 上 **DenseNet-121**（及相近之 EfficientNet-B0）表現最佳；**Sagittal T1** 以 **EfficientNet-V2-S** 最佳但整體仍較難；**Sagittal T2/STIR** 以 **MobileNet-V3-Small** 最佳。**ConvNeXt-Tiny** 表現穩定偏劣，**ResNet-34** 於 Sagittal T1 需進一步診斷。後續應接軌 **官方 metric** 與 **提交格式**，並視資源擴充 **集成學習、調參與 3D／序列建模**。

---

## 參考資料

- RSNA 2024 Lumbar Spine Degenerative Classification — Kaggle 競賽與資料說明。  
- 專案文件：`docs/TRAINING.md`、`docs/FIGURES.md`、`README.md`。  
- 期中口試英文大綱：`docs/MIDTERM_PRESENTATION_REPORT.md`。

---

## 附錄

### A. 專案目錄與產出（摘要）

| 路徑 | 說明 |
|------|------|
| `rsna2024/` | 核心套件：資料、`split`、`metrics`、`dataset`、`training_2d`、`evaluation`、`figure_reports` 等 |
| `scripts/train_2d_complete.py` | 完整 2D 多序列多模型訓練 |
| `scripts/train_25d.py` | 2.5D 三切片實驗 |
| `scripts/generate_all_figures.py` | 產生 EDA、訓練曲線、混淆矩陣、彙總疊加圖、柱狀圖 |
| `scripts/run_full_pipeline.sh` | 一鍵：2D → 2.5D → 圖表 |
| `outputs/train2d_runs/<run>/` | 各實驗 checkpoint、`summary_all.json`、`run_config.json` |
| `outputs/figures/` | 報告用圖表 |

### B. `summary_all.json` 完整數值

請直接開啟：`outputs/train2d_runs/full2d_20260401_165650/summary_all.json`（內含每組之 `output_dir` 與浮點數）。

### C. 重新產生圖表指令（複製即用）

```bash
cd /path/to/rsna-2024-lumbar-spine-degenerative-classification
export PYTHONPATH=.
pip install matplotlib seaborn
python scripts/generate_all_figures.py \
  --data-dir "$PWD" \
  --experiment-dir outputs/train2d_runs/full2d_20260401_165650 \
  --classic-results outputs/classic_runs/results.json \
  --out-dir outputs/figures
```

若僅更新實驗圖、跳過 EDA 以節省時間，可加 `--skip-eda`。
