# RSNA Seminar Bilingual Script

## Slide 1 - Title
[English]
Good afternoon, everyone. Today I will present our project on RSNA 2024 lumbar spine degenerative classification. This talk focuses on our end-to-end pipeline, experimental findings, and future directions for improving clinical reliability.

[中文]
各位老師、同學大家好。今天我要報告的是我們在 RSNA 2024 腰椎退化分類的專題成果。這份報告會聚焦在完整流程、實驗結果，以及後續如何提升臨床可用性。

---

## Slide 2 - Clinical Background and Objective
[English]
Our clinical objective is to assist radiologists in grading lumbar degeneration from MRI images. We formulated this as a three-class slice-level classification task: Normal or Mild, Moderate, and Severe. For optimization, we followed the weighted multiclass log loss so that severe-case errors are penalized more strongly.

[中文]
我們的臨床目標是協助放射科醫師判讀 MRI 並分級腰椎退化程度。任務被定義為切片層級的三分類：正常或輕度、中度、重度。優化指標使用加權多類別 log loss，讓重度誤判受到更高懲罰。

---

## Slide 3 - Core Technical Challenges
[English]
There are three main challenges. First, class imbalance is severe, because severe samples are much fewer than normal or mild samples. Second, there is substantial patient-level leakage risk if slices from the same study appear in both training and validation. Third, different MRI sequences have different feature characteristics, so model transferability is limited.

[中文]
這個題目有三個核心挑戰。第一是類別不平衡非常明顯，重度樣本遠少於輕度樣本。第二是病人層級資料洩漏風險高，若同一個 study 的切片同時出現在訓練與驗證就會高估效能。第三是不同 MRI 序列的特徵差異很大，模型不一定能直接互相泛化。

---

## Slide 4 - Data Pipeline: Tabular Processing
[English]
In tabular preprocessing, we first converted labels from wide format to long format so each row corresponds to a standardized training unit. Next, we merged coordinates and series metadata to locate exact DICOM files. Finally, we performed integrity checks to remove broken or missing paths before model training.

[中文]
在表格資料前處理中，我們先把寬表轉成長表，讓每一列對應到標準化訓練單位。接著合併座標標註與序列描述，精確對應到 DICOM 路徑。最後做完整性檢查，先排除缺檔或壞路徑，再進入訓練。

---

## Slide 5 - Data Pipeline: Image Processing
[English]
For image preprocessing, we parsed DICOM images and normalized intensities into uint8 grayscale. We then resized all images to 224 by 224 and converted them into three-channel tensors for pretrained backbones. Data augmentation was intentionally conservative to avoid distorting sensitive spinal structures.

[中文]
影像前處理方面，我們解析 DICOM 後做強度正規化，轉成 uint8 灰階。接著統一縮放到 224 乘 224，並轉成三通道張量以相容預訓練模型。資料增強採保守策略，避免破壞脊椎關鍵解剖結構。

---

## Slide 6 - Validation Protocol and Anti-Leakage
[English]
To prevent leakage, we split data strictly by study_id. This ensures that patient identity does not overlap between training and validation. We also used deterministic seeds for reproducibility. In addition, weighted sampling was adopted to increase the visibility of severe samples during mini-batch training.

[中文]
為了避免資料洩漏，我們以 study_id 為單位做分割，確保同一位病人的資料不會同時出現在訓練與驗證。分割時使用固定隨機種子以保證可重現。另外我們採用加權抽樣，提升重度樣本在訓練批次中的出現機率。

---

## Slide 7 - Experimental Matrix
[English]
We designed a structured experimental matrix with 24 models in total, across three MRI sequences and eight ImageNet-pretrained backbones. This design allows fair cross-sequence and cross-architecture comparison under consistent conditions.

[中文]
我們建立了結構化實驗矩陣，總計 24 組模型，涵蓋三種 MRI 序列與八種 ImageNet 預訓練骨幹網路。這樣的設計可以在一致條件下公平比較不同序列與不同架構。

---

## Slide 8 - Unified Hyperparameter Configuration
[English]
To maintain a fair benchmark, all experiments shared a unified setting: AdamW optimizer, cosine annealing scheduler, batch size eight, and early stopping on validation weighted log loss. The loss function used class weights of 1, 2, and 4 to emphasize harder classes.

[中文]
為了確保基準比較公平，我們讓所有實驗使用統一超參數：AdamW、cosine annealing、batch size 8，並以驗證 weighted log loss 做 early stopping。損失函數權重設定為 1、2、4，以加強困難類別的學習。

---

## Slide 9 - Benchmark Results
[English]
Our best results show that Axial T2 with DenseNet121 achieved the strongest score. Sagittal T2/STIR performed second, while Sagittal T1 remained the most challenging sequence. This pattern indicates that sequence-specific anatomical visibility directly affects classification performance.

[中文]
最佳結果顯示 Axial T2 搭配 DenseNet121 表現最強，Sagittal T2/STIR 次之，而 Sagittal T1 仍是最困難的序列。這個趨勢反映了不同序列的解剖可見性，會直接影響分類表現。

---

## Slide 10 - Preliminary 2.5D Exploration
[English]
We tested a preliminary 2.5D strategy by stacking adjacent slices N minus 1, N, and N plus 1. The motivation is to inject local spatial context that single-slice input cannot capture. Early validation scores indicate this direction is promising and worth systematic expansion.

[中文]
我們進行初步 2.5D 測試，把相鄰切片 N-1、N、N+1 疊成輸入。這樣做的目的是補上單張切片缺乏的局部空間資訊。早期驗證分數顯示這個方向有潛力，值得進一步系統化擴展。

---

## Slide 11 - Discussion I: Sequence Isolation
[English]
A key finding is that sequence isolation is not optional but necessary. Because T1 and T2 sequences encode different physical contrast patterns, sharing one universal model is often suboptimal. Sequence-specific training provides better stability and stronger final scores.

[中文]
一個關鍵發現是序列隔離訓練不是加分項，而是必要條件。因為 T1 與 T2 的物理對比機制不同，使用單一通用模型常常會次優。採用序列專屬訓練，整體穩定性與最終分數都更好。

---

## Slide 12 - Discussion II: Convergence Behavior
[English]
In difficult settings such as Sagittal T1, some deeper models displayed unstable convergence. A common failure mode is minority-class ignorance, where the model over-predicts majority classes to gain superficial loss reduction. Future training should include sequence-specific learning-rate tuning and class-wise monitoring.

[中文]
在像 Sagittal T1 這類困難設定中，部分深層模型出現收斂不穩定。常見失敗模式是忽略少數類別，模型偏向預測多數類別以換取表面上的 loss 下降。後續訓練需要加入序列特化學習率與類別別監控。

---

## Slide 13 - Current Limitations
[English]
Current limitations include metric mismatch between local validation and official competition aggregation, potential underfitting due to global hyperparameters, and limited 2.5D coverage. These constraints define the main priorities for our next iteration.

[中文]
目前限制包含本地驗證指標與官方聚合評分仍有落差、統一超參數可能壓抑個別模型潛能，以及 2.5D 掃描範圍仍不足。這些限制也明確指向我們下一輪迭代的優先工作。

---

## Slide 14 - Future Work
[English]
Our next steps are threefold: first, build a complete inference pipeline aligned with official row_id submission format; second, extend to stronger volumetric or fusion architectures; third, evaluate robust ensembling across complementary backbones.

[中文]
下一步有三個方向：第一，建立符合官方 row_id 的完整推論與提交流程；第二，擴展到更強的體積式或序列融合架構；第三，評估互補性骨幹網路的集成策略。

---

## Slide 15 - Conclusion
[English]
In conclusion, we established a reproducible and leakage-aware framework for lumbar degeneration classification. Axial T2 currently provides the strongest signal, while 2.5D context appears highly promising for further gains. Thank you, and I welcome your questions.

[中文]
總結來說，我們建立了一套可重現、且具防洩漏設計的腰椎退化分類流程。現階段 Axial T2 訊號最強，而 2.5D 空間上下文是最值得投入的下一步。謝謝大家，歡迎提問。

---

## Slide 16 - Q and A
[English]
Thank you for your attention. I am happy to discuss the modeling choices, data protocol, and possible clinical extensions.

[中文]
感謝各位聆聽。接下來我很樂意進一步討論模型設計、資料流程與臨床延伸方向。