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
  }
  section {
    background: linear-gradient(180deg, #ffffff 0%, var(--c-bg) 100%);
    color: #111827;
    font-family: "Times New Roman", "Noto Serif TC", serif;
    font-size: 30px;
    line-height: 1.4;
    padding: 56px 72px 44px 72px;
    border-top: 10px solid var(--c-navy);
  }
  h1, h2, h3 {
    color: var(--c-navy);
    font-family: "Arial", "Noto Sans TC", sans-serif;
    letter-spacing: 0.2px;
  }
  h1 {
    font-size: 1.7em;
    border-bottom: 2px solid var(--c-line);
    padding-bottom: 8px;
    margin-bottom: 18px;
  }
  h2 {
    color: var(--c-slate);
    font-size: 1.15em;
  }
  strong {
    color: var(--c-accent);
  }
  table {
    font-size: 0.78em;
  }
  thead th {
    background: var(--c-navy);
    color: #ffffff;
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

---

# 1. Clinical Background and Objective

- Clinical target: assist radiologists in grading lumbar degeneration from MRI.
- Task setting: slice-level 3-class classification.
- Labels: Normal/Mild, Moderate, Severe.
- Optimization target: weighted multiclass log loss with stronger severe-class penalty.

---

# 2. Core Technical Challenges

- Extreme class imbalance: severe cases are substantially underrepresented.
- Patient-level leakage risk: multiple slices from one study can cross train/validation splits.
- Sequence heterogeneity: Sagittal T1, Axial T2, and Sagittal T2/STIR differ in anatomy emphasis.

---

# 3. Data Pipeline: Tabular Processing

- Reformatted wide competition labels into standardized long format.
- Merged coordinate labels with series descriptions to map exact DICOM paths.
- Applied integrity checks to remove broken paths and avoid runtime interruption.

---

# 4. Data Pipeline: Image Processing

- DICOM parsing with min-max normalization to uint8 grayscale.
- Spatial standardization to 224 x 224 and 3-channel tensor format.
- Conservative augmentation only: mild crop, flip, and small-angle rotation.

---

# 5. Validation Protocol and Anti-Leakage

- Group-based split by study_id to isolate patients between train and validation sets.
- Deterministic split with fixed random seed for reproducibility.
- Weighted sampling to increase severe-class visibility at batch level.

---

# 6. Experimental Matrix

24 backbones were evaluated under sequence-specific training.

| MRI sequence | Candidate backbones |
|---|---|
| Sagittal T1 | ResNet18/34/50, DenseNet121, EfficientNet-B0, EfficientNet-V2-S, MobileNet-V3-S, ConvNeXt-T |
| Axial T2 | ResNet18/34/50, DenseNet121, EfficientNet-B0, EfficientNet-V2-S, MobileNet-V3-S, ConvNeXt-T |
| Sagittal T2/STIR | ResNet18/34/50, DenseNet121, EfficientNet-B0, EfficientNet-V2-S, MobileNet-V3-S, ConvNeXt-T |

---

# 7. Unified Hyperparameter Configuration

- Optimizer: AdamW, learning rate 1e-3, weight decay 1e-4.
- Scheduler: CosineAnnealingLR, minimum LR 1e-7.
- Batch size: 8; maximum epochs: 15.
- Early stopping: patience 4 on validation weighted log loss.
- Loss: weighted cross-entropy with class weights 1:2:4.

---

# 8. Benchmark Results
## Validation Weighted Log Loss (lower is better)

| MRI sequence | Best model | Score |
|---|---:|---:|
| Axial T2 | DenseNet121 | 0.647 |
| Sagittal T2/STIR | MobileNet-V3-Small | 0.672 |
| Sagittal T1 | EfficientNet-V2-S | 0.928 |

Observation: Axial T2 consistently provides stronger discriminative signal.

---

# 9. Preliminary 2.5D Exploration

- Hypothesis: adjacent slices add structural context absent in single-slice 2D input.
- Method: stack N-1, N, N+1 slices into a 3-channel tensor.
- Baseline test with ResNet18 shows immediate potential improvement.

Preliminary validation:
- Axial T2 around 0.645
- Sagittal T2/STIR around 0.601

---

# 10. Discussion I: Sequence Isolation

- Sequence-specific training is necessary due to modality domain shift.
- Shared universal weights across T1/T2 settings are suboptimal.
- Medium-scale backbones with robust inductive bias performed more reliably.

---

# 11. Discussion II: Convergence Behavior

- In difficult settings such as Sagittal T1, deeper models may show unstable convergence.
- Typical failure: minority-class ignorance while preserving superficial accuracy.
- Recommended mitigation:
  - sequence-specific learning-rate tuning
  - confusion-matrix monitoring per epoch
  - class-wise calibration review

---

# 12. Current Limitations

- Local metric and official competition aggregate metric are not fully identical.
- Global hyperparameters may suppress architecture-specific peak performance.
- 2.5D experiments are still in early-stage sweep and not fully expanded.

---

# 13. Future Work

- Build full inference pipeline aligned with official row_id submission format.
- Extend to stronger volumetric designs and sequence-level fusion methods.
- Evaluate ensemble strategies across heterogeneous top-performing backbones.

---

# 14. Conclusion

- The framework is reproducible, leakage-aware, and sequence-sensitive.
- Axial T2 currently leads in validation performance.
- 2.5D context is a promising direction for measurable gains.

---

<!-- _class: closing -->
# Thank You
## Q and A
