# Masters Thesis Proposal

**Title:** Comparative Analysis of Vision Transformers and Convolutional Neural Networks for Tuberculosis Detection from Chest Radiographs: A Cross-Dataset Benchmark for Resource-Constrained Healthcare Settings

**Candidate:** [Student Name]
**Roll Number:** [XX-CS-XXX]
**Department:** Computer & Information Systems Engineering
**Institution:** NED University of Engineering and Technology, Karachi
**Supervisor:** [Dr. Name], [Designation], Department of CIS
**Co-Supervisor (proposed):** [Optional — radiologist from AKUH / Indus Hospital]
**Submission Date:** May 2026
**Expected Defense:** November 2026

---

## 1. Abstract

Tuberculosis (TB) remains a leading cause of mortality in Pakistan, which ranks 5th globally in TB burden with approximately 626,000 new cases annually according to the WHO Global TB Report 2023. Chest radiography is the primary screening modality, yet Pakistan suffers a critical shortage of qualified radiologists, particularly in rural districts where TB prevalence is highest. Deep learning offers a path to automated TB screening, but two architectural families — Convolutional Neural Networks (CNNs) and Vision Transformers (ViTs) — currently dominate the field with conflicting reports about which performs better in the medical imaging domain. Most published comparisons are conducted on a single dataset, at uneven computational budgets, and without analysis of calibration or cross-dataset generalization, all of which are critical for clinical deployment.

This thesis proposes a rigorous, FLOP-matched comparative benchmark of CNN, ViT, and hybrid architectures for binary TB detection on chest radiographs. Three publicly available datasets (Shenzhen, Montgomery County, TBX11K) will be used to train and evaluate nine model variants across three computational tiers. The central novelty lies in cross-dataset external validation, calibration analysis using Expected Calibration Error, interpretability assessment via Grad-CAM lesion overlap, and carbon-cost reporting indexed to the Pakistani electricity grid. If institutional ethics approval permits, a small external validation set from a Pakistani hospital will provide population-specific performance estimates. The expected output is a deployment recommendation tailored to low-resource Pakistani healthcare settings.

## 2. Problem Statement

Pakistan faces a dual challenge in tuberculosis control: a high disease burden and a shortage of diagnostic capacity. Of the estimated 626,000 incident TB cases in 2022, approximately 28% went undiagnosed, contributing to continued community transmission and antimicrobial resistance. Public-sector primary healthcare facilities in rural Sindh, Khyber Pakhtunkhwa, and Balochistan often operate without on-site radiologists, leading to chest X-rays being either deferred or interpreted by general practitioners with limited training.

Automated TB screening using deep learning could provide decision support at the point of care, but three open problems must be resolved before such systems can be responsibly deployed:

1. **Architectural uncertainty.** Recent literature is divided on whether CNNs (e.g., ResNet, ConvNeXt) or ViTs (e.g., DeiT, Swin) provide better accuracy for medical image classification. Reported gaps are small and often confounded by uneven compute budgets, different augmentation regimes, and different pretraining strategies.

2. **Generalization gap.** Models that achieve high accuracy on one dataset often degrade sharply when tested on data from a different scanner, hospital, or population. This is particularly relevant for Pakistan, where deployed models will encounter chest X-rays from population subgroups not represented in published training data (predominantly Chinese, American, and European cohorts).

3. **Deployment-readiness gap.** Most published TB-detection studies report only discrimination metrics (AUC, accuracy) and omit calibration, interpretability, and computational cost, all of which are essential for clinical use in resource-constrained settings.

This thesis addresses these three gaps through a controlled, reproducible benchmark designed for the Pakistani deployment context.

## 3. Research Objectives

The thesis pursues four research objectives, each tied to a specific research question.

**RO1 — Compute-matched accuracy comparison.** Quantify whether ViT-based architectures outperform CNN-based architectures for binary TB detection on chest radiographs when computational budgets (parameters and FLOPs) are held equal.

**RO2 — Cross-dataset generalization.** Measure how performance changes when models trained on Shenzhen and Montgomery County are evaluated on TBX11K, which differs in scanner technology, patient demographics, and label provenance.

**RO3 — Calibration and interpretability.** Evaluate the calibration quality (Expected Calibration Error) and lesion-localization fidelity (Grad-CAM overlap with radiologist annotations on TBX11K) of each architecture family.

**RO4 — Deployment recommendation.** Derive a concrete recommendation for which architecture family and pretraining strategy is best suited for a Pakistani primary-care deployment scenario, accounting for inference latency, model size, energy consumption, and robustness.

## 4. Research Questions

- **RQ1:** Under FLOP-matched conditions, do Vision Transformers achieve statistically higher AUC than Convolutional Neural Networks on binary TB chest-radiograph classification?
- **RQ2:** Which architecture family exhibits smaller performance degradation under cross-dataset evaluation?
- **RQ3:** Which architecture family produces better-calibrated probabilities, as measured by Expected Calibration Error?
- **RQ4:** Which combination of architecture and pretraining strategy yields the highest sensitivity at 95% specificity on an external test set?

## 5. Scope and Limitations

**In scope.** Binary classification of TB versus normal on posterior-anterior chest radiographs in adults. Three public datasets. Nine model variants across three FLOP-matched computational tiers. Three pretraining regimes (ImageNet, RadImageNet, self-supervised). Calibration, interpretability, and carbon-cost analysis. Optional Pakistani external validation subject to IRB approval.

**Out of scope.** Multi-disease classification, pediatric TB, extra-pulmonary TB, drug resistance prediction, longitudinal monitoring, segmentation of TB lesions, and prospective clinical trials. Lateral view radiographs are excluded due to limited dataset support. Models with greater than 100 million parameters are excluded because they exceed the practical compute budget of a Pakistani academic environment.

## 6. Literature Review Summary

A structured literature review has been completed across ten thematic groups covering 50 peer-reviewed papers. The full review document accompanies this proposal and is summarized below.

**CNN foundations** (Chapter 1 of the review): VGG, GoogLeNet, ResNet, DenseNet, and MobileNet establish the architectural principles (depth, skip connections, dense connectivity, factorization, depthwise separable convolutions) that underpin most medical-imaging CNN literature.

**ViT foundations** (Chapter 2): The Transformer architecture (Vaswani et al., 2017), the original Vision Transformer (Dosovitskiy et al., 2020), Swin Transformer, DeiT, and PVT introduce the patch-tokenization paradigm and demonstrate that self-attention can match or exceed CNN accuracy given sufficient data.

**Efficient architectures** (Chapter 3): EfficientNet, ConvNeXt, MobileViT, EfficientFormer, and SqueezeNet provide the parameter-efficient and latency-efficient variants required for deployment on Pakistani clinic hardware.

**Medical CNN** (Chapter 4): CheXNet, U-Net, dermatologist-level skin cancer detection, COVID-Net, and brain tumor segmentation studies establish that CNNs achieve clinically meaningful performance on medical tasks but suffer documented generalization failures across institutions and populations.

**Medical ViT** (Chapter 5): MedViT, TransUNet, Swin-UNet, Medical Transformer, and UNETR show that ViT-based models match or exceed CNN performance on medical segmentation and classification, but typically require ImageNet pretraining and hybrid CNN-ViT designs to be data-efficient.

**Hybrid CNN-ViT** (Chapter 6): CvT, CoAtNet, BoTNet, Mobile-Former, and LeViT demonstrate that combining the convolutional inductive bias with self-attention yields strong accuracy-efficiency trade-offs, particularly relevant for medium-data medical regimes.

**Self-supervised learning** (Chapter 7): SimCLR, MoCo, DINO, MAE, and DINOv2 provide pretraining strategies that alleviate label scarcity, with DINOv2 demonstrating linear-probe ImageNet accuracy of 86.5% from purely unlabeled data.

**Transfer learning** (Chapter 8): Raghu et al. (Transfusion, 2019) question the benefit of ImageNet pretraining for medical tasks; RadImageNet provides domain-specific pretraining; MedCLIP and MedSAM offer foundation-model alternatives.

**Datasets and benchmarks** (Chapter 9): MedMNIST, ChestX-ray14, CheXpert, ISIC, and BraTS define the public-benchmark landscape. Critical labeling-quality issues (NLP-mined labels, uncertain labels) inform our protocol.

**Surveys** (Chapter 10): Shamshad et al. (2023), Henry et al. (2022), Litjens et al. (2017), Raghu et al. (2021), and Khan et al. (2021) synthesize the field. Raghu et al. (2021) provides mechanistic evidence that ViTs aggregate global context earlier than CNNs and rely more heavily on skip connections, predictions that this thesis will test empirically on TB radiographs.

**Identified gap.** No prior study compares CNN, ViT, and hybrid architectures for TB detection at matched FLOPs across multiple datasets while also reporting calibration, interpretability, and carbon cost. This thesis fills that gap.

## 7. Methodology

### 7.1 Models and Computational Tiers

Nine model variants will be benchmarked across three FLOP-matched tiers.

| Tier | FLOPs (approx) | CNN | ViT | Hybrid |
|------|----------------|-----|-----|--------|
| Small | ~2 GFLOPs | ResNet-18 | DeiT-Tiny | MobileViT-S |
| Medium | ~8 GFLOPs | ResNet-50 | DeiT-Small | Swin-Tiny |
| Large | ~16 GFLOPs | ConvNeXt-Base | ViT-Base/16 | CoAtNet-2 |

All models will be loaded from the `timm` library to ensure consistent implementation.

### 7.2 Datasets

| Dataset | Modality | Size | Labels | Role |
|---------|----------|------|--------|------|
| Shenzhen | CXR PA | 662 | TB / Normal | Training |
| Montgomery | CXR PA | 138 | TB / Normal | Training |
| TBX11K | CXR PA | 11,200 | TB / Normal / Sick non-TB | External test (TB vs Normal subset) |
| Pakistani hospital cohort | CXR PA | 100-500 (target) | TB / Normal | External test (optional, IRB pending) |

The Shenzhen and Montgomery datasets will be pooled and split 80/20 for training and internal testing. TBX11K and the Pakistani cohort serve as held-out external test sets to measure generalization.

### 7.3 Pretraining Regimes

Each of the nine models will be trained under three pretraining conditions:

1. **ImageNet-1K** supervised pretraining (baseline)
2. **RadImageNet** domain-specific pretraining (where weights are publicly available)
3. **DINOv2** self-supervised pretraining (ViT variants only)

This yields up to 27 experimental conditions before considering seed variability.

### 7.4 Training Protocol

- **Input resolution:** 224 × 224 pixels
- **Augmentation:** RandAugment, random crop, horizontal flip, mixup with α = 0.2
- **Optimizer:** AdamW with cosine schedule
- **Learning rate:** 1e-4 (CNN), 5e-5 (ViT), 1e-4 (hybrid), tuned per family
- **Batch size:** 32 (T4 memory permitting)
- **Epochs:** 50 with early stopping (patience = 10) on internal validation AUC
- **Seeds:** 5 independent runs per condition

### 7.5 Evaluation Metrics

- **Discrimination:** AUC-ROC, AUC-PR
- **Clinical operating point:** Sensitivity at 95% specificity, specificity at 95% sensitivity
- **Calibration:** Expected Calibration Error (ECE) with 15 bins
- **Robustness:** Cross-dataset AUC drop (internal minus external)
- **Interpretability:** Intersection-over-Union of Grad-CAM heatmap with TBX11K bounding-box annotations
- **Efficiency:** Parameters, FLOPs, inference latency on T4 and on a representative ARM CPU (Raspberry Pi 4)
- **Carbon cost:** Estimated energy consumption (kWh) multiplied by Pakistani grid carbon intensity (390 g CO₂e/kWh per IEA 2022)

### 7.6 Statistical Analysis

Paired bootstrap with 10,000 resamples will provide 95% confidence intervals on AUC differences. DeLong's test will be used for pairwise AUC comparison. A pre-registered alpha of 0.05 with Bonferroni correction across 9 pairwise model comparisons will define statistical significance.

## 8. Experimental Setup

### 8.1 Hardware

- **Primary:** Google Colab Pro (T4 16 GB) and Kaggle Notebooks (P100 16 GB, 30 hours per week)
- **Backup:** University lab GPU if available
- **Edge benchmarking:** Raspberry Pi 4 (4 GB) for ARM latency tests

### 8.2 Software Stack

- Python 3.11
- PyTorch 2.x
- `timm` (model zoo)
- `torchmetrics` (metrics)
- `albumentations` (augmentation)
- `grad-cam` (interpretability)
- `codecarbon` (energy tracking)
- `pandas`, `seaborn`, `matplotlib` (analysis and plotting)

### 8.3 Reproducibility

- All code released under MIT license on GitHub
- Trained model weights archived on Hugging Face Hub
- Random seeds fixed and reported
- Hyperparameter search logs preserved
- Dataset version pinned by SHA256

### 8.4 Ethics

- Public datasets (Shenzhen, Montgomery, TBX11K) used under their original licenses; no IRB required.
- Pakistani local cohort (optional) requires NED Ethical Review Committee approval and partner-hospital IRB. Application to be submitted within Month 1.
- No patient identifiers will be processed. DICOM files anonymized at source by partner hospital.

## 9. Timeline (6 Months)

| Month | Milestones |
|-------|-----------|
| 1 (Jun 2026) | Finalize proposal, secure supervisor sign-off, submit IRB application, download and verify all public datasets, prototype data-loading pipeline, run baseline ResNet-18 on Shenzhen+Montgomery |
| 2 (Jul 2026) | Implement all 9 model variants, run small-tier experiments (3 models × 5 seeds × 3 datasets = 45 runs), produce first internal report |
| 3 (Aug 2026) | Run medium and large tiers (6 models × 5 seeds × 3 datasets = 90 runs), implement Grad-CAM and ECE evaluation pipelines |
| 4 (Sep 2026) | Cross-dataset transfer matrix, calibration analysis, edge-device latency benchmark, carbon-cost accounting, optional Pakistani cohort evaluation if IRB approved |
| 5 (Oct 2026) | Draft Chapters 3, 4, 5 (Methodology, Setup, Results), prepare figures and tables, internal review with supervisor |
| 6 (Nov 2026) | Write Chapters 1, 2, 6 (Introduction, Literature Review final edit, Conclusion), submit thesis to committee, prepare defense slides, conduct mock defense |

## 10. Expected Contributions

1. The first compute-matched comparison of CNN, ViT, and hybrid architectures for TB chest-radiograph classification across three public datasets.
2. A reproducible cross-dataset transfer-matrix protocol that disentangles in-distribution accuracy from generalization capacity.
3. Calibration and interpretability analysis that goes beyond AUC and addresses clinical deployment requirements.
4. The first carbon-cost report for medical-AI training indexed to the Pakistani electricity grid.
5. A deployment recommendation table linking architecture choice to a Pakistani primary-care use case (tier 1: handheld portable CXR; tier 2: district hospital workstation; tier 3: tertiary-hospital PACS).
6. Optional: the first published external-validation result on a Pakistani-population TB chest-radiograph cohort.

## 11. Risk Analysis and Mitigation

| Risk | Likelihood | Impact | Mitigation |
|------|------------|--------|-----------|
| Cloud compute quotas exhausted | Medium | High | Use Kaggle Free (30 hr/week P100) as secondary; reduce seeds from 5 to 3 if needed |
| TBX11K download instability | Low | Medium | Pre-download in Month 1; mirror to Google Drive and university server |
| IRB approval delayed | High | Low | Pakistani cohort is optional; thesis proceeds on public data |
| Inconclusive results | Medium | Medium | Negative findings are publishable; frame as "no significant advantage at compute-matched scale" |
| Supervisor scope-creep | Medium | High | Lock 4 RQs in Month 1; formal change-control via written agreement |
| Library API changes | Low | Low | Pin all package versions in `requirements.txt`; use Docker image |
| Loss of work | Low | High | Daily git push; weekly backup to external drive and Google Drive |

## 12. Required Resources

- Google Colab Pro subscription (~PKR 3,000 per month for 6 months)
- Kaggle account (free)
- GitHub account (free, education plan available)
- Hugging Face Hub account (free)
- Raspberry Pi 4 for edge benchmark (PKR 15,000 one-time, may be borrowed from CIS lab)
- Optional: travel to partner hospital for data collection (PKR 5,000 estimated)

Total estimated cost: PKR 38,000 (approximately USD 135).

## 13. References (Selected)

Bakas, S., Reyes, M., Jakab, A., et al. (2019). Identifying the best machine learning algorithms for brain tumor segmentation, progression assessment, and overall survival prediction in the BRATS challenge. arXiv:1811.02629.

Caron, M., Touvron, H., Misra, I., Jégou, H., Mairal, J., Bojanowski, P., & Joulin, A. (2021). Emerging properties in self-supervised vision transformers. ICCV 2021.

Chen, J., Lu, Y., Yu, Q., et al. (2021). TransUNet: Transformers make strong encoders for medical image segmentation. arXiv:2102.04306.

Codella, N., Rotemberg, V., Tschandl, P., et al. (2019). Skin lesion analysis toward melanoma detection 2018: A challenge hosted by the International Skin Imaging Collaboration (ISIC). arXiv:1902.03368.

Dosovitskiy, A., Beyer, L., Kolesnikov, A., et al. (2020). An image is worth 16×16 words: Transformers for image recognition at scale. arXiv:2010.11929.

He, K., Zhang, X., Ren, S., & Sun, J. (2015). Deep residual learning for image recognition. arXiv:1512.03385.

He, K., Chen, X., Xie, S., Li, Y., Dollár, P., & Girshick, R. (2021). Masked autoencoders are scalable vision learners. arXiv:2111.06377.

Irvin, J., Rajpurkar, P., Ko, M., et al. (2019). CheXpert: A large chest radiograph dataset with uncertainty labels and expert comparison. AAAI 2019.

Khan, S., Naseer, M., Hayat, M., et al. (2021). Transformers in vision: A survey. arXiv:2101.01169.

Liu, Z., Lin, Y., Cao, Y., et al. (2021). Swin Transformer: Hierarchical vision transformer using shifted windows. arXiv:2103.14030.

Liu, Z., Mao, H., Wu, C-Y., Feichtenhofer, C., Darrell, T., & Xie, S. (2022). A ConvNet for the 2020s. arXiv:2201.03545.

Oquab, M., Darcet, T., Moutakanni, T., et al. (2023). DINOv2: Learning robust visual features without supervision. arXiv:2304.07193.

Rajpurkar, P., Irvin, J., Zhu, K., et al. (2017). CheXNet: Radiologist-level pneumonia detection on chest X-rays with deep learning. arXiv:1711.05225.

Raghu, M., Unterthiner, T., Kornblith, S., Zhang, C., & Dosovitskiy, A. (2021). Do vision transformers see like convolutional neural networks? arXiv:2108.08810.

Raghu, M., Zhang, C., Kleinberg, J., & Bengio, S. (2019). Transfusion: Understanding transfer learning for medical imaging. arXiv:1902.07208.

Shamshad, F., Khan, S., Zamir, S. W., et al. (2023). Transformers in medical imaging: A survey. arXiv:2201.09873.

Wang, X., Peng, Y., Lu, L., Lu, Z., Bagheri, M., & Summers, R. M. (2017). ChestX-ray8: Hospital-scale chest X-ray database and benchmarks on weakly-supervised classification and localization of common thorax diseases. CVPR 2017.

World Health Organization. (2023). Global Tuberculosis Report 2023. Geneva: WHO.

Yang, J., Shi, R., Wei, D., et al. (2021). MedMNIST v2: A large-scale lightweight benchmark for 2D and 3D biomedical image classification. arXiv:2110.14795.

(The full 50-paper bibliography is included in the accompanying literature review document.)

## 14. Approval

Candidate signature: ____________________________ Date: ______________

Supervisor signature: ____________________________ Date: ______________

Department Chair: ________________________________ Date: ______________

---

*This proposal is submitted in partial fulfillment of the requirements for the degree of Master of Science in Computer & Information Systems Engineering at NED University of Engineering and Technology, Karachi.*
