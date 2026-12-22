# HistoVision AI — Research Evaluation Report (Experiments 1–10)

**Dataset:** PatchCamelyon (PCam, Zenodo Record `2546921`) — official corpus audited (`327,680` patches, `399` WSIs, zero cross-split WSI overlap). Active local partitions verified with `0` Zenodo label mismatches and `0` WSI overlap: `train` (`2,400`, `216` WSIs, `15` exact PCam duplicates), `val` (`600`, `54` WSIs, `5` duplicates), `test` (`1,000`, `129` WSIs, `5` duplicates).  
**External OOD Dataset:** PathMNIST (`MedMNIST v2 / NCT-CRC-HE-100K`, test split, `300` colorectal patches: `150` TUM vs `150` LYM/NORM).  
**Hardware:** CPU (`Intel Core i5-8350U`, PyTorch `2.14.1+cpu`).

> Note: PCam metadata exposes WSI filenames (verified strictly disjoint across splits) but not explicit patient IDs; therefore patient-level independence beyond the official PCam split protocol is not independently claimed here.

---

## Experiment 1 — Baseline CNN vs Transfer Learning
- **Objective:** Quantify benefit of ImageNet transfer learning over a custom 4-block CNN trained from scratch.
- **Result:** Best single transfer model (`ConvNeXt-Tiny`) achieved Test ROC-AUC **`0.9009`** vs `Baseline CNN` **`0.8710`** (**`+0.0299` AUC**, **`+0.1064` F1**, Brier `0.1321` vs `0.1686`).

## Experiment 2 — Architecture Comparison (Official PCam Test, n=1,000)
| Model | Train N | Params (M) | Accuracy | Precision | Recall | Spec. | F1 | ROC-AUC | PR-AUC | MCC | Brier | ECE | Latency (ms/img) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| ConvNeXt-Tiny | 1,200 | 27.92 | 0.8010 | 0.7702 | 0.8580 | 0.7440 | 0.8117 | 0.9009 | 0.9050 | 0.6060 | 0.1321 | 0.0527 | 34.59 |
| DenseNet121 | 1,600 | 7.09 | 0.8000 | 0.8205 | 0.7680 | 0.8320 | 0.7934 | 0.8860 | 0.8899 | 0.6012 | 0.1376 | 0.0390 | 57.90 |
| EfficientNet-B0 | 1,600 | 4.17 | 0.7710 | 0.8297 | 0.6820 | 0.8600 | 0.7486 | 0.8757 | 0.8680 | 0.5508 | 0.1494 | 0.0667 | 8.56 |
| Baseline CNN | 1,600 | 0.60 | 0.7510 | 0.8638 | 0.5960 | 0.9060 | 0.7053 | 0.8710 | 0.8661 | 0.5280 | 0.1686 | 0.1327 | 17.72 |
| ResNet50 | 1,600 | 23.77 | 0.7720 | 0.8105 | 0.7100 | 0.8340 | 0.7569 | 0.8645 | 0.8473 | 0.5482 | 0.1547 | 0.0671 | 25.66 |
| ViT-Tiny (224px) | 600 | 5.55 | 0.7710 | 0.7390 | 0.8380 | 0.7040 | 0.7854 | 0.8629 | 0.8496 | 0.5469 | 0.1546 | 0.0577 | 64.94 |
| EfficientNet-B3 | 1,400 | 10.95 | 0.7350 | 0.7701 | 0.6700 | 0.8000 | 0.7166 | 0.8289 | 0.8300 | 0.4740 | 0.1727 | 0.0626 | 34.28 |

*Observation:* Larger compound model `EfficientNet-B3` underperformed on test despite strong validation AUC (`0.8691`), illustrating cross-slide distribution shift / capacity overfitting on small CPU sample budgets. `ViT-Tiny` reached `0.8629` ROC-AUC with only `600` training patches, demonstrating strong ImageNet-21k pretraining transfer.

## Experiment 3 — Ensemble Learning vs Individual Models
- **Best single model (`ConvNeXt-Tiny`):** ROC-AUC `0.9009`, Accuracy `0.8010`, F1 `0.8117`, Brier `0.1321`.
- **Uniform soft voting (top 3):** ROC-AUC `0.9190`.
- **Validation-weighted ensemble** (`ConvNeXt-Tiny` `0.5280`, `DenseNet121` `0.2953`, `EfficientNet-B0` `0.1767`):
  - **ROC-AUC `0.9193` (`+0.0184`)**, **Accuracy `0.8410` (`+4.0%`)**, **F1 `0.8452` (`+0.0335`)**, **Brier `0.1207` (`-0.0114`)**.

## Experiment 4 — Augmentation, MixUp/CutMix & Hyperparameter Ablation (`EfficientNet-B0`, n=1,400)
| Setting | Aug | MixUp/CutMix | Loss | LR | Val AUC | Test Acc | Test F1 | Test AUC | Test Brier |
| :--- | :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `no_aug_bce` | none | Off | BCE | 1.0e-3 | 0.8672 | 0.7430 | 0.7197 | 0.8435 | 0.1659 |
| `standard_aug_bce` | standard | Off | BCE | 1.2e-3 | 0.8794 | 0.7690 | 0.7425 | 0.8706 | 0.1552 |
| `mixup_cutmix_bce` | standard | On | BCE | 1.2e-3 | 0.8621 | 0.7770 | 0.7558 | 0.8639 | 0.1563 |
| `standard_aug_focal` | standard | Off | Focal | 1.0e-3 | 0.8641 | 0.7560 | 0.7169 | 0.8592 | 0.1655 |
| `standard_aug_bce_lr5e4` | standard | Off | BCE | 5.0e-4 | 0.8780 | **0.7950** | **0.7760** | **0.8808** | **0.1461** |

*Observation:* Removing augmentation dropped test ROC-AUC by `0.0271` and caused overconfidence (`T=1.179`). Focal loss compressed logits requiring sharp recalibration (`T=0.350`). Lower head learning rate (`5e-4`) improved calibration and test AUC to `0.8808`.

## Experiment 5 — Grad-CAM vs Grad-CAM++ (`ConvNeXt-Tiny`, 20 Tumor Patches)
- Mean Pearson correlation: **`0.7899 ± 0.3087`**; Top-25% IoU: **`0.6496`**.
- Central 32×32 target energy fraction: Grad-CAM **`0.0991`** vs Grad-CAM++ **`0.1348`** (`+36%` higher center weighting).
- High-salience area fraction (≥0.65): Grad-CAM `0.1425` vs Grad-CAM++ `0.1509`.

## Experiment 6 — Image Quality Degradation Robustness (`ConvNeXt-Tiny`, n=250)
| Condition | Severity | Accuracy | ROC-AUC | F1 | Brier | AUC Drop |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| Clean | 0.00 | 0.8160 | 0.9001 | 0.8189 | 0.1309 | 0.0000 |
| Gaussian blur | 0.35 | 0.6880 | 0.8492 | 0.5618 | 0.1905 | 0.0509 |
| Gaussian blur | 0.70 | 0.6720 | **0.7888** | 0.5233 | 0.2103 | **0.1113** |
| Brightness shift | 0.70 | 0.7760 | 0.8822 | 0.7544 | 0.1416 | 0.0179 |
| Low contrast | 0.70 | 0.7880 | 0.8883 | 0.7782 | 0.1351 | 0.0118 |
| Gaussian noise | 0.70 | 0.7960 | 0.8833 | 0.7650 | 0.1470 | 0.0168 |
| JPEG compression | 0.70 | 0.7760 | 0.8753 | 0.7647 | 0.1447 | 0.0248 |

*Observation:* Out-of-focus blur is the dominant failure mode (`-0.1113` AUC drop at severity `0.70`), directly validating Laplacian blur screening in the IQA module.

## Experiment 7 — Calibration & Selective Uncertainty Triage (`ConvNeXt-Tiny`, n=160)
- Uncertainty error-detection AUROC: **`0.7632`** (mean uncertainty on errors **`0.6559`** vs correct **`0.4614`**).
- Overall accuracy: `81.87%`.
- **Confident retained subset** (`55` patches): **`94.55%`** accuracy.
- **Flagged human-review subset** (`105` patches): **`75.24%`** accuracy.

## Experiment 8 — External Cross-Organ OOD Evaluation (PathMNIST, n=300)
- Zero-shot `ConvNeXt-Tiny` evaluation (breast lymph node metastasis → colorectal adenocarcinoma `TUM` vs `LYM`/`NORM`):
  - Accuracy: `0.6967` · Sensitivity: `0.8667` · Specificity: `0.5267` · F1: `0.7407` · **ROC-AUC: `0.6216`** · Brier: `0.2510` · ECE: `0.2257`.
- *Limitation:* Severe cross-organ / staining / resolution domain shift substantially degrades discrimination and calibration. Models must **not** be deployed out-of-domain without target-site adaptation and re-validation.

## Experiment 9 — Error Analysis (Official PCam Test, n=1,000)
- `ConvNeXt-Tiny`: `128` FP (mean p=`0.6932`), `71` FN (mean p=`0.3417`) → `199` total errors.
- `Weighted Ensemble (Top-3)`: `93` FP (mean p=`0.6361`), `66` FN (mean p=`0.3417`) → **`159` total errors (-20.1%)**.

## Experiment 10 — Computational Efficiency (CPU)
- Fastest screening model: **`EfficientNet-B0`** (`4.17M` params, `8.56 ms/img`, `116.8 img/s`).
- Strongest single accuracy/latency balance: **`ConvNeXt-Tiny`** (`27.92M` params, `34.59 ms/img`, `28.9 img/s`).
- Heaviest CPU latency: **`ViT-Tiny`** (`5.55M` params, `224×224` input, `64.94 ms/img`, `15.4 img/s`).

---

## Key Limitations & Future Work
1. **Training Scale:** Laptop CPU execution used stratified subsets (`600–1,600` train patches vs `262,144` full official corpus). Running `src/training/run_pipeline.py` on a CUDA GPU automatically activates full-resolution batch sizes and mixed-precision training.
2. **Patch-Level Context:** Single `96×96` patches exclude broader tissue architecture, slide-level aggregation (MIL), and clinical/IHC metadata.
3. **Patient-Level Metadata:** PCam exposes WSI IDs (verified disjoint) but not explicit patient linkage IDs.
