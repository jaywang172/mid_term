---
marp: true
paginate: true
theme: default
size: 16:9
style: |
  :root {
    --c-navy: #0b1f3a;
    --c-slate: #334155;
    --c-accent: #7f1d1d;
    --c-bg: #f8fafc;
    --c-line: #cbd5e1;
    --c-note-bg: #eef2f7;
  }
  section {
    background: linear-gradient(180deg, #ffffff 0%, var(--c-bg) 100%);
    color: #111827;
    font-family: "Times New Roman", "Noto Serif TC", serif;
    font-size: 29px;
    line-height: 1.35;
    padding: 52px 68px 40px 68px;
    border-top: 10px solid var(--c-navy);
  }
  h1, h2, h3 {
    color: var(--c-navy);
    font-family: "Arial", "Noto Sans TC", sans-serif;
    letter-spacing: 0.2px;
  }
  h1 {
    font-size: 1.62em;
    border-bottom: 2px solid var(--c-line);
    padding-bottom: 8px;
    margin-bottom: 14px;
  }
  h2 {
    color: var(--c-slate);
    font-size: 1.08em;
  }
  strong {
    color: var(--c-accent);
  }
  table {
    font-size: 0.72em;
  }
  thead th {
    background: var(--c-navy);
    color: #ffffff;
  }
  .notes {
    margin-top: 12px;
    padding: 10px 12px;
    border-left: 4px solid var(--c-slate);
    background: var(--c-note-bg);
    font-size: 0.55em;
    line-height: 1.35;
  }
  section.lead {
    text-align: center;
    border-top: none;
    border-left: 12px solid var(--c-navy);
    background: linear-gradient(135deg, #ffffff 0%, #eef2f7 100%);
  }
  section.closing {
    text-align: center;
    border-top: none;
    border-left: 12px solid var(--c-navy);
  }
---

<!-- _class: lead -->
# RSNA 2024 Lumbar Spine Degenerative Classification
## Comprehensive Experimental Analysis and Model Validation

Course / Project Seminar
April 2026

<div class="notes">
EN: This talk presents our full pipeline, key results, and next technical steps.<br>
ZH: 本報告重點是完整流程、核心結果與下一步技術方向。
</div>

---

# 1. Clinical Background and Objective

- Clinical target: assist radiologists in grading lumbar degeneration from MRI.
- Task setting: slice-level 3-class classification.
- Labels: Normal/Mild, Moderate, Severe.
- Optimization target: weighted multiclass log loss with stronger severe-class penalty.

<div class="notes">
EN: We treat this as clinically oriented risk-sensitive classification.<br>
ZH: 我們把這題視為臨床導向、且重視重症風險的分類問題。
</div>

---

# 2. Core Technical Challenges

- Extreme class imbalance: severe cases are substantially underrepresented.
- Patient-level leakage risk: multiple slices from one study can cross train/validation splits.
- Sequence heterogeneity: Sagittal T1, Axial T2, and Sagittal T2/STIR differ in anatomy emphasis.

<div class="notes">
EN: These three issues dominate both model design and validation strategy.<br>
ZH: 這三個問題決定了模型設計與驗證策略。
</div>

---

# 3. Data Pipeline: Tabular Processing

- Reformatted wide competition labels into standardized long format.
- Merged coordinate labels with series descriptions to map exact DICOM paths.
- Applied integrity checks to remove broken paths and avoid runtime interruption.

<div class="notes">
EN: The objective here is reliable sample indexing before image loading.<br>
ZH: 這一步的目標是先把樣本索引做正確，避免後段訓練中斷。
</div>

---

# 4. Data Pipeline: Image Processing

- DICOM parsing with min-max normalization to uint8 grayscale.
- Spatial standardization to 224 x 224 and 3-channel tensor format.
- Conservative augmentation only: mild crop, flip, and small-angle rotation.

<div class="notes">
EN: We intentionally avoid aggressive augmentation to preserve spinal geometry.<br>
ZH: 我們避免過度增強，確保脊椎幾何結構不被扭曲。
</div>

---

# 5. Validation Protocol and Anti-Leakage

- Group-based split by study_id to isolate patients between train and validation sets.
- Deterministic split with fixed random seed for reproducibility.
- Weighted sampling to increase severe-class visibility at batch level.

<div class="notes">
EN: study_id-based split is non-negotiable for fair validation.<br>
ZH: 以 study_id 分割是必要條件，不可妥協。
</div>

---

# 6. Experimental Matrix

24 backbones were evaluated under sequence-specific training.

| MRI sequence | Candidate backbones |
|---|---|
| Sagittal T1 | ResNet18/34/50, DenseNet121, EfficientNet-B0, EfficientNet-V2-S, MobileNet-V3-S, ConvNeXt-T |
| Axial T2 | ResNet18/34/50, DenseNet121, EfficientNet-B0, EfficientNet-V2-S, MobileNet-V3-S, ConvNeXt-T |
| Sagittal T2/STIR | ResNet18/34/50, DenseNet121, EfficientNet-B0, EfficientNet-V2-S, MobileNet-V3-S, ConvNeXt-T |

<div class="notes">
EN: Same search space across sequences ensures comparison fairness.<br>
ZH: 三個序列採同一組候選模型，確保比較公平。
</div>

---

# 7. Unified Hyperparameter Configuration

- Optimizer: AdamW, learning rate 1e-3, weight decay 1e-4.
- Scheduler: CosineAnnealingLR, minimum LR 1e-7.
- Batch size: 8; maximum epochs: 15.
- Early stopping: patience 4 on validation weighted log loss.
- Loss: weighted cross-entropy with class weights 1:2:4.

<div class="notes">
EN: Uniform settings reduce confounding factors in backbone comparison.<br>
ZH: 統一超參數可以降低比較時的干擾因子。
</div>

---

# 8. Benchmark Results
## Validation Weighted Log Loss (lower is better)

| MRI sequence | Best model | Score |
|---|---:|---:|
| Axial T2 | DenseNet121 | 0.647 |
| Sagittal T2/STIR | MobileNet-V3-Small | 0.672 |
| Sagittal T1 | EfficientNet-V2-S | 0.928 |

Observation: Axial T2 consistently provides stronger discriminative signal.

<div class="notes">
EN: Axial T2 likely benefits from clearer structural visibility for degeneration cues.<br>
ZH: Axial T2 的結構可視性較好，因而在退化訊號上更有優勢。
</div>

---

# 9. Preliminary 2.5D Exploration

- Hypothesis: adjacent slices add structural context absent in single-slice 2D input.
- Method: stack N-1, N, N+1 slices into a 3-channel tensor.
- Baseline test with ResNet18 shows immediate potential improvement.

Preliminary validation:
- Axial T2 around 0.645
- Sagittal T2/STIR around 0.601

<div class="notes">
EN: Early gains suggest local depth context is useful for this task.<br>
ZH: 初步結果顯示，局部深度上下文確實對本任務有幫助。
</div>

---

# 10. Discussion I: Sequence Isolation

- Sequence-specific training is necessary due to modality domain shift.
- Shared universal weights across T1/T2 settings are suboptimal.
- Medium-scale backbones with robust inductive bias performed more reliably.

<div class="notes">
EN: Sequence isolation improves both convergence stability and final metric.
ZH: 序列隔離訓練同時提升收斂穩定度與最終分數。
</div>

---

# 11. Discussion II: Convergence Behavior

- In difficult settings such as Sagittal T1, some deeper models displayed unstable convergence.
- Typical failure: minority-class ignorance while preserving superficial accuracy.
- Recommended mitigation:
  - sequence-specific learning-rate tuning
  - confusion-matrix monitoring per epoch
  - class-wise calibration review

<div class="notes">
EN: We need class-wise diagnostics, not only aggregate loss, to catch these failures.
ZH: 不能只看總 loss，必須加上類別別診斷才能及早發現失敗模式。
</div>

---

# 12. Current Limitations

- Local metric and official competition aggregate metric are not fully identical.
- Global hyperparameters may suppress architecture-specific peak performance.
- 2.5D experiments are still in early-stage sweep and not fully expanded.

<div class="notes">
EN: These limitations define our near-term optimization roadmap.
ZH: 這些限制也正是我們下一輪優化路線圖的核心。
</div>

---

# 13. Future Work

- Build full inference pipeline aligned with official row_id submission format.
- Extend to stronger volumetric designs and sequence-level fusion methods.
- Evaluate ensemble strategies across heterogeneous top-performing backbones.

<div class="notes">
EN: The objective is a competition-ready and clinically robust inference system.
ZH: 最終目標是可比賽提交、也更具臨床穩健性的推論系統。
</div>

---

# 14. Conclusion

- The framework is reproducible, leakage-aware, and sequence-sensitive.
- Axial T2 currently leads in validation performance.
- 2.5D context is a promising direction for measurable gains.

<div class="notes">
EN: Thank you for your attention, and I welcome technical questions.
ZH: 感謝聆聽，歡迎就方法與結果提出問題。
</div>

---

<!-- _class: closing -->
# Thank You
## Q and A

<div class="notes">
EN: Happy to discuss data protocol, modeling choices, and deployment direction.<br>
ZH: 歡迎討論資料流程、模型選擇與後續落地方向。
</div>
