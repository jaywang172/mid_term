# Midterm Project — Presentation Report & Slide Outline

**Course context:** *Project with Deep Learning* (per *Midterm-Project Presentation (Guideline).pdf*)  
**Presentation:** English · **6–7 minutes** · personal project · upload slides to iLearning before **04/10** · prepare **one question** for the audience  

---

## 繁體中文摘要（給自己對照）

本專題以 **Kaggle RSNA 2024 腰椎 MRI 退化分類** 為題，屬 **影像分類**（每筆為單張 DICOM 切片與三類嚴重度標籤）。我們將 `train.csv` 與座標、序列描述合併成訓練表，並以 **`study_id` 分組切分**訓練/驗證以避免病患層級洩漏；損失函數採競賽對齊之 **類別權重 1:2:4**（Normal/Mild : Moderate : Severe）。在 **Sagittal T2/STIR** 序列上比較 **ResNet-18** 與 **EfficientNet-B0**，驗證指標為 **加權 multiclass log loss** 之本地近似。目前 **EfficientNet-B0** 驗證分數較佳。後續可延伸 **2.5D**（相鄰三切片）與 ROI。

---

## 1. Topic & Motivation (≈45 s)

**What:** RSNA 2024 *Lumbar Spine Degenerative Classification* — predict **severity** (Normal/Mild, Moderate, Severe) for degenerative conditions at each disc level from **lumbar MRI**.

**Why DL:** Large volume of slices per study; manual reading is time-consuming. CNNs can learn appearance patterns from 2D slices to assist triage or second reading.

**Problem type:** **Image classification** (multiclass, 3 severity levels) on **2D MRI slices**; each training row links one DICOM slice to a label from tabular data merged with radiologist coordinates.

---

## 2. Dataset Introduction (≈60 s)

**Source:** Kaggle competition data (~35 GB DICOM + CSV).

**Key files:**

| File | Role |
|------|------|
| `train.csv` | Per-study severity labels for 5 conditions × 5 levels (wide table). |
| `train_label_coordinates.csv` | `series_id`, `instance_number`, condition, level, **(x, y)** on slice. |
| `train_series_descriptions.csv` | Maps `series_id` → modality (e.g. Sagittal T1, Axial T2, Sagittal T2/STIR). |
| `train_images/.../instance.dcm` | Actual MRI slices. |

**Modalities:** One study contains multiple **series** (different orientations). Labels are tied to specific series/instances via the coordinate file.

**Train/validation split:** **Group split by `study_id`** — all slices from the same patient stay in train **or** val (no leakage across patients).

**Scope of current experiments:** Single series description **Sagittal T2/STIR** (commonly associated with **spinal canal** findings in the starter analysis) — **7,807** training rows and **1,941** validation rows after filtering to existing DICOM paths.

---

## 3. Data Processing & Training Workflow (≈75 s)

**Workflow (high level):**

1. **Reshape** `train.csv` from wide to long: columns like `spinal_canal_stenosis_l1_l2` → rows `(study_id, condition, level, severity)`.
2. **Merge** with `train_label_coordinates.csv` on `(study_id, condition, level)` to attach `series_id`, `instance_number`, and `(x, y)`.
3. **Merge** with `train_series_descriptions.csv` to get `series_description`.
4. **Build path** to DICOM: `train_images/{study_id}/{series_id}/{instance_number}.dcm`.
5. **Encode labels** as `normal_mild`, `moderate`, `severe` → class indices 0, 1, 2.

**Preprocessing on each slice:**

- Read DICOM → `pixel_array` → **min–max normalize** to uint8 grayscale.
- **Resize** to 224×224; **replicate to 3 channels** for ImageNet-pretrained backbones (standard practice for single-channel MRI).

**Augmentation (current baseline):** None in the first sweep; can add flips/noise later.

**Loss / optimization:**

- **Weighted cross-entropy** with class weights **[1, 2, 4]** matching the competition’s sample weights for Normal/Mild, Moderate, Severe.
- Optimizer: AdamW; **2 epochs** per model in the reported run; device **Apple MPS**.

---

## 4. Deep Learning Models & Comparison (≈90 s)

We compare two widely used **2D CNN** families suitable for ImageNet-scale inputs:

| Model | Family | Key idea (one line) |
|-------|--------|---------------------|
| **ResNet-18** | ResNet (He et al.) | **Residual connections** ease optimization in deeper nets; 18 layers = light and fast baseline. |
| **EfficientNet-B0** | EfficientNet (Tan & Le) | **Compound scaling** (depth/width/resolution) improves accuracy per parameter; B0 is the smallest variant. |

**Why these two:** Both support transfer learning from ImageNet; ResNet is the classic baseline taught in many courses; EfficientNet often gives better accuracy–efficiency trade-offs on natural images — we test whether that transfers to this MRI slice task.

**Head:** Replace the final classifier with a **3-way softmax** for severity.

**Training:** Same data split, same hyperparameters (epochs, batch size pipeline), same loss weights — **fair comparison**.

---

## 5. Evaluation (≈45 s)

**Task type:** Multiclass probabilistic prediction → **cross-entropy / log loss** is appropriate (not RMSE).

**Primary metric (local validation):** **Sample-weighted multiclass log loss** with weights 1/2/4 on the true class — aligned with the competition description (full leaderboard metric also includes an **any_severe** term in the official notebook).

**Not used as primary:** Accuracy alone — **misleading** here because classes are imbalanced and Severe is rare; weighted loss matches the scoring philosophy better.

**Optional (future):** Confusion matrix on **argmax** predictions for error analysis.

---

## 6. Results (≈45 s)

**Validation sample-weighted log loss (lower is better):**

| Model | Best val weighted log loss |
|-------|----------------------------|
| ResNet-18 | **0.635** |
| EfficientNet-B0 | **0.591** |

**Checkpoint files (this repo):**

- `outputs/classic_runs/resnet18_series_Sagittal_T2_STIR.pth`
- `outputs/classic_runs/efficientnet_b0_series_Sagittal_T2_STIR.pth`
- Summary JSON: `outputs/classic_runs/results.json`

**Takeaway:** On this single-series baseline, **EfficientNet-B0** achieved a lower (better) weighted log loss than ResNet-18 under the same training setup.

---

## 7. Limitations & Next Steps (≈45 s)

- **Single series only** — full solution needs models for **Sagittal T1** and **Axial T2** as well, then aggregation to submission `row_id`s.
- **2D slice** — does not explicitly model **3D context**; **2.5D** (stack adjacent slices as 3 channels) or 3D CNNs are natural next steps (implementation started in `scripts/train_25d.py`).
- **ROI:** Coordinates `(x, y)` are not yet used for cropping — using local patches may reduce background dominance.
- **Test-time mapping:** Test set has no coordinates; mapping predictions to each vertebral **level** requires a clear strategy (not just duplicating slice predictions).

---

## 8. Question for the Audience (required)

**Suggested question:**  
*“When we use ImageNet-pretrained networks on MRI, which layers would you fine-tune first — only the classifier, or also shallow layers — if the intensity distribution and texture differ a lot from natural images?”*

---

## Slide outline (6–7 min, English)

1. **Title** — RSNA 2024 Lumbar Spine MRI / Severity classification with CNNs.  
2. **Problem & data** — Kaggle task; CSV + DICOM; image classification; study-level split.  
3. **Pipeline** — Merge tables → DICOM path → normalize/resize → weighted CE (1,2,4).  
4. **Models** — ResNet-18 vs EfficientNet-B0 (one slide with table + diagrams optional).  
5. **Evaluation** — Weighted log loss; why not accuracy alone.  
6. **Results** — 0.635 vs 0.591; winner = EfficientNet-B0.  
7. **Limitations & future** — multi-series, 2.5D/ROI, test mapping.  
8. **Q & your question** — invite one question + ask the prepared question.

---

## Integrity checklist (rubric alignment)

| Indicator | How this report helps |
|-----------|------------------------|
| **Time control** | Slide outline targets **6–7 min** with per-section timing. |
| **Content richness** | Topic, data, workflow, **two architectures compared**, metric, results, limitations. |
| **Correctness** | Explains **group split**, **weighted loss**, **ResNet vs EfficientNet** roles; evaluation matches problem type. |
| **Integrity** | States limitations (single series, 2D, test mapping); cites actual metric numbers from `results.json`. |

---

*Generated for the RSNA 2024 lumbar spine project repository; metrics from run dated 2026-04-01 UTC in `outputs/classic_runs/results.json`.*
