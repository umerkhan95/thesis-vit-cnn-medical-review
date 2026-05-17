# Chapter 9: Medical Imaging Datasets and Benchmarks

*Masters Thesis Review — NED University of Engineering and Technology, Karachi, Pakistan*
*Topic: Vision Transformers vs Convolutional Neural Networks for Medical Image Classification*

---

## 9.1 Why Open Datasets Matter

The single most consequential difference between general-purpose computer vision and medical image analysis is data access. ImageNet has been freely downloadable since 2009 (Russakovsky et al., 2015); the medical analogue does not exist. Hospitals collect images under HIPAA, GDPR, and Pakistan's Personal Data Protection Bill, and the cost of de-identification, expert annotation, and ethics review pushes the marginal cost per labelled medical image orders of magnitude above the natural-image equivalent. Wang et al. (2017) note that "generic, open-ended image-level anatomy and pathology labels cannot be obtained through crowd-sourcing such as AMT, which is prohibitively implausible for non-medically trained annotators" (p. 2).

Open datasets serve three roles this thesis depends on. **First, reproducibility.** Without a shared image set and a frozen test split, a claim that "a Swin Transformer beats a ResNet-50 by 0.8 AUC" is unfalsifiable. MedMNIST v2 (Yang et al., 2022) provides "standard train-validation-test splits for all datasets" so "algorithms could be easily compared" (p. 2). **Second, fair comparison.** Challenge benchmarks such as ISIC 2018 (Codella et al., 2019) and BraTS (Bakas et al., 2019) hide test labels behind a submission portal, eliminating the test-set leakage that corrupted privately held leaderboards. **Third, low-resource access.** For a Masters student in Karachi on a Google Colab T4 GPU with no PACS access, open datasets are the only viable avenue. MedMNIST v2 is distributed as 28x28 NumPy arrays; the entire 2D collection is ~100 MB and trains on a free-tier notebook in minutes. Open datasets also discipline the field by making biases visible — the known limitations of ChestX-ray14's NLP-mined labels and CheXpert's uncertainty handling are themselves contributions.

## 9.2 Per-Dataset Analysis

### 9.2.1 MedMNIST v2 (Yang et al., 2022)

**Modality.** A meta-collection of 18 datasets covering colon pathology (PathMNIST), chest X-ray (ChestMNIST, PneumoniaMNIST), dermatoscopy (DermaMNIST), retinal OCT (OCTMNIST), fundus photography (RetinaMNIST), breast ultrasound (BreastMNIST), blood-cell microscopy (BloodMNIST), kidney-cortex microscopy (TissueMNIST), abdominal CT (Organ{A,C,S}MNIST, OrganMNIST3D), thoracic CT (NoduleMNIST3D), shape-from-CT (AdrenalMNIST3D, FractureMNIST3D), brain MRA (VesselMNIST3D), and electron microscopy (SynapseMNIST3D).
**Size.** 708,069 2D images and 9,998 3D volumes (Yang et al., 2022, Table 2).
**Classes/tasks.** Binary, multi-class, multi-label, and ordinal regression. Class counts range from 2 (BreastMNIST, PneumoniaMNIST) to 14 (ChestMNIST multi-label).
**Labelling methodology.** Inherited from source datasets — MedMNIST does not re-label, it only resizes (to 28x28 for 2D, 28x28x28 for 3D, via cubic spline interpolation) and splits.
**Known biases.** Severe resolution loss. The authors warn that "this dataset is NOT intended for clinical use, as substantially reducing the resolution of medical images might result in images that are insufficient to represent and capture different disease pathologies" (Yang et al., 2022, p. 9). PathMNIST, BloodMNIST, and TissueMNIST inherit a microscopy-source bias toward stained tissue from a single institution.
**Licence.** Creative Commons (mixed CC-BY and CC-BY-NC across sub-datasets); MedMNIST aggregator licence is CC-BY 4.0.

### 9.2.2 ChestX-ray14 (Wang et al., 2017)

**Modality.** Frontal-view chest radiograph (1024x1024 PNG, originally 2000x3000 DICOM).
**Size.** 112,120 images of 30,805 unique patients. (The paper title says "ChestX-ray8" but the released dataset was expanded to 14 disease labels and 112k images, hence "ChestX-ray14" in subsequent literature.)
**Classes/tasks.** Multi-label classification across 14 pathologies — Atelectasis, Cardiomegaly, Effusion, Infiltration, Mass, Nodule, Pneumonia, Pneumothorax, Consolidation, Edema, Emphysema, Fibrosis, Pleural Thickening, and Hernia. Bounding boxes provided for 983 images (1,600 instances) for weakly-supervised localization (Wang et al., 2017, p. 5).
**Labelling methodology.** Labels were *text-mined* from free-text radiology reports using DNorm and MetaMap with custom syntactic-dependency rules for negation and uncertainty detection (Wang et al., 2017, Section 2.1). No image-level radiologist review for the bulk of the dataset.
**Known biases.** Three: (i) text-mining error — the authors themselves report precision/recall around 0.90/0.91 on the OpenI validation set, meaning roughly 10% of labels are wrong; (ii) class imbalance — 84,312 of 112,120 images are labelled "No Finding"; (iii) patient overlap — the original train/test split was not patient-stratified in early releases, causing leakage (subsequently fixed in the official NIH split).
**Licence.** Free for research and commercial use via NIH Box repository.

### 9.2.3 CheXpert (Irvin et al., 2019)

**Modality.** Frontal and lateral chest radiograph from Stanford Hospital, 2002–2017.
**Size.** 224,316 radiographs of 65,240 patients.
**Classes/tasks.** Multi-label classification across 14 observations including No Finding, Enlarged Cardiomediastinum, Cardiomegaly, Lung Lesion, Lung Opacity, Edema, Consolidation, Pneumonia, Atelectasis, Pneumothorax, Pleural Effusion, Pleural Other, Fracture, and Support Devices.
**Labelling methodology.** Three-state labels (positive / negative / uncertain / blank) extracted by a rule-based labeller operating on the Impression section of reports, with mention extraction, mention classification (universal-dependency-graph based), and mention aggregation (Irvin et al., 2019, p. 2). The labeller outperforms the ChestX-ray14 (NIH) labeller on every mention-F1, negation-F1, and uncertainty-F1 metric (Irvin et al., 2019, Table 2).
**Known biases.** Single-institution (Stanford); uncertainty prevalence varies wildly per pathology (12.78% uncertain on Consolidation versus 0.0% on No Finding). The validation set is only 200 studies, manually labelled by 3 radiologists; test set is 500 studies labelled by 5 radiologists (majority vote ground truth).
**Licence.** Stanford CheXpert Research Use Agreement — non-commercial.

### 9.2.4 ISIC 2018 (Codella et al., 2019)

**Modality.** Dermatoscopic image (clinical-grade close-up colour photography of pigmented skin lesions, derived from the HAM10000 base corpus).
**Size.** 12,500+ images across three tasks. Task 3 (classification) uses 10,015 training, 193 validation, and 1,512 test images. Test set is split into an *internal* partition (1,196 images from institutions that contributed training data) and an *external* partition (316 images from Turkey, New Zealand, Sweden, and Argentina) explicitly to measure generalization (Codella et al., 2019, Section 2.3).
**Classes/tasks.** Three parallel tasks: (1) lesion segmentation (binary mask), (2) attribute detection (5 dermoscopic attributes — pigment network, negative network, streaks, milia-like cysts, globules), (3) disease classification across 7 classes — Melanoma, Melanocytic Nevus, Basal Cell Carcinoma, Actinic Keratosis, Benign Keratosis, Dermatofibroma, Vascular Lesion.
**Labelling methodology.** Histopathology-confirmed diagnoses where possible; expert consensus where biopsy not available. Ground-truth segmentation masks created by experienced annotators with inter-observer Jaccard averaging 0.786 (Codella et al., 2019, p. 3).
**Known biases.** Severe class imbalance toward Melanocytic Nevus (>60% of training data); under-representation of dark skin types (Fitzpatrick V–VI); demographic skew toward European populations.
**Licence.** CC-BY-NC for the HAM10000 base; ISIC archive under separate user agreement, free for research.

### 9.2.5 BraTS (Bakas et al., 2019)

**Modality.** Multi-parametric MRI (mpMRI): T1-weighted, post-contrast T1 (T1Gd), T2-weighted, and T2-FLAIR. All volumes co-registered to a common anatomical template and resampled to 1 mm^3 isotropic, skull-stripped (Bakas et al., 2019, Section 2.3).
**Size.** Grew from 50 cases in 2012 to 542 in 2018 (Table 2 of the paper). BraTS 2018: 285 training, 66 validation, 191 testing volumes.
**Classes/tasks.** Multi-class semantic segmentation into three nested sub-regions: Whole Tumor (WT), Tumor Core (TC), and Enhancing Tumor (ET). BraTS 2017–2018 added a secondary survival-prediction task (3-class: short, mid, long) on 346 glioblastoma patients with gross-total-resection status (Bakas et al., 2019, Section 2.3.6).
**Labelling methodology.** Manual segmentation by 1–4 raters per scan following a fixed protocol, then reviewed and harmonized by a single board-certified neuro-radiologist with >15 years experience (Bakas et al., 2019, Section 2.1).
**Known biases.** Multi-institutional but European/North-American dominated; gliomas only (no metastases, no paediatric tumours in pre-2021 instances); inter-rater disagreement on the non-enhancing tumour (NET) sub-region led the organizers to merge NET with NCR from BraTS 2017 onward.
**Licence.** Free for research via SMIR (BraTS 2012–2016) and CBICA Image Processing Portal (2017+); citation required.

## 9.3 Annotation Quality Issues

Annotation quality is the most under-discussed variable in ViT-vs-CNN comparisons. Three failure modes recur.

**NLP-mined labels in ChestX-ray14.** Wang et al. (2017) had no gold-standard image-level labels and validated their NLP pipeline against OpenI at precision 0.90 / recall 0.91 / F1 0.90. Re-running on OpenI is not the same as re-running on the NIH images themselves; the NIH labels are uncorrected output of the same pipeline. Oakden-Rayner (2020) found 4–7% systematic error on Pneumothorax and Atelectasis when NIH images were re-read by a radiologist. Reported AUCs on ChestX-ray14 sit in the 0.75–0.85 range, so a 5% label-noise floor is on the same order as the gap between a ResNet-50 and a Swin-T.

**Uncertainty labels in CheXpert.** Irvin et al. (2019) exposed the radiologist's hedge — "may represent", "cannot exclude" — as an explicit `uncertain` class rather than collapsing it to positive or negative. They compared five training strategies: U-Ignore (mask the loss), U-Zeros (treat as negative), U-Ones (treat as positive), U-SelfTrained (relabel with a first-pass model), and U-MultiClass (3-class softmax). No single strategy wins across all pathologies — U-Ones is best for Atelectasis (AUC 0.858), U-MultiClass for Cardiomegaly (0.854), and U-Zeros for Consolidation (0.937) (Irvin et al., 2019, Table 3). Thesis experiments must declare their uncertainty handling explicitly.

**Ground-truth provenance.** The five datasets span a quality spectrum (Table 9.1).

**Table 9.1 — Ground-truth provenance by dataset.**

| Dataset | GT source | Per-image radiologist review? | Estimated label noise |
|---|---|---|---|
| MedMNIST (inherited) | Mixed | Depends on sub-dataset | Sub-dataset-dependent |
| ChestX-ray14 | NLP-mined from reports | No | ~5–10% |
| CheXpert (train) | NLP-mined from reports (improved labeller) | No | ~3–7% |
| CheXpert (val/test) | 3- and 5-radiologist consensus | Yes | <2% |
| ISIC 2018 | Histopathology (where available) + expert consensus | Yes for masks | <3% |
| BraTS | Manual seg by 1–4 raters + neuro-radiologist review | Yes | Inter-rater Dice ~0.85 on WT |

The corollary for ViT-vs-CNN benchmarking: small reported gaps on ChestX-ray14 and CheXpert-train should be discounted, while gaps on BraTS, ISIC, and the CheXpert held-out test set should be taken seriously.

## 9.4 Benchmark Tasks

The five datasets exercise four distinct task types relevant to this thesis:

1. **Binary classification.** PneumoniaMNIST, BreastMNIST, NoduleMNIST3D, VesselMNIST3D, SynapseMNIST3D, AdrenalMNIST3D (Yang et al., 2022, Table 2).
2. **Multi-class classification.** PathMNIST (9), DermaMNIST (7), OCTMNIST (4), BloodMNIST (8), TissueMNIST (8), Organ{A,C,S}MNIST (11), OrganMNIST3D (11), FractureMNIST3D (3), and ISIC 2018 Task 3 (7).
3. **Multi-label classification.** ChestMNIST (14), ChestX-ray14 (14), CheXpert (14). Each image can carry zero, one, or many positive labels.
4. **Ordinal regression.** RetinaMNIST (5-level diabetic-retinopathy severity) — a class of task often ignored in ViT-vs-CNN papers but clinically meaningful.
5. **Segmentation.** ISIC 2018 Task 1 (binary lesion mask, 2,594 training images), BraTS (3-region multi-class). Segmentation is the natural fit for U-Net-style CNNs and, more recently, Swin-UNETR and TransUNet hybrid architectures.
6. **Lesion attribute detection.** ISIC 2018 Task 2 — 5 dermoscopic attributes per pixel, evaluated as a Jaccard-style metric on pooled true positives / false positives / false negatives across the whole dataset (Codella et al., 2019, p. 4).

For a ViT-vs-CNN study, multi-label classification on chest X-rays (ChestX-ray14, CheXpert) and multi-class classification on MedMNIST are the most tractable. Segmentation comparisons (BraTS, ISIC Task 1) require additional architectural scaffolding (decoders) that conflate the backbone comparison.

## 9.5 Train/Val/Test Splits and Evaluation Metrics

**Splits.** All five resources provide official splits (Table 9.2). MedMNIST adopts source-dataset splits where available and falls back to a 7:1:2 random patient-level split (Yang et al., 2022, p. 3). ChestX-ray14's original 70:10:20 random split was patient-stratified in subsequent releases. CheXpert provides only train + 200-study validation + 500-study held-out test (test set is private and only accessible via the CodaLab leaderboard). ISIC 2018 separates internal versus external test partitions explicitly to measure generalization (Codella et al., 2019, Section 2.3). BraTS provides train + validation (with online evaluation) + held-out test in a 48-hour submission window (Bakas et al., 2019, Section 2.3.7).

**Table 9.2 — Official split sizes.**

| Dataset | Train | Val | Test |
|---|---|---|---|
| ChestMNIST (subset of NIH) | 78,468 | 11,219 | 22,433 |
| ChestX-ray14 (NIH official) | ~78,000 | ~11,000 | ~22,000 |
| CheXpert | 223,414 | 200 | 500 (private) |
| ISIC 2018 Task 3 | 10,015 | 193 | 1,512 (1,196 internal + 316 external) |
| BraTS 2018 | 285 | 66 | 191 |

**Metrics.** The metric choice is non-trivial.
- **Per-class AUC (ROC).** The default for multi-label X-ray work (Wang et al., 2017, Table 3; Irvin et al., 2019, Table 3). Threshold-free and tolerant of class imbalance.
- **Mean / macro AUC.** Used by MedMNIST as the headline metric across all 12 2D sub-datasets (Yang et al., 2022, Table 5).
- **Accuracy (ACC).** Reported alongside AUC by MedMNIST. Susceptible to imbalance.
- **Balanced accuracy (BACC).** Introduced in ISIC 2018 specifically because "dataset prevalence may not be reflective of real-world disease prevalence" (Codella et al., 2019, p. 4). Mean of per-class recalls.
- **Dice score.** Primary segmentation metric in BraTS — overlap measure $2|A \cap B|/(|A|+|B|)$ per sub-region (WT, TC, ET).
- **Hausdorff 95% distance.** Robustness measure on segmentation boundaries in BraTS (Bakas et al., 2019, Section 2.3.7).
- **Thresholded Jaccard.** ISIC 2018 Task 1 — Jaccard set to zero if it falls below 0.65, which "severely penalizes segmentations that fall outside an estimate of interobserver variability" (Codella et al., 2019, p. 7).
- **Macro F1.** Used for the auxiliary NLP-labeller evaluation in CheXpert and ChestX-ray14.

A thesis comparing ViT against CNN must report at minimum per-class AUC plus a macro aggregate; ignoring per-class behaviour can hide pathologies on which one architecture systematically underperforms (e.g., ChestX-ray14 Mass detection ran AUC 0.56 with ResNet-50, against 0.81 on Cardiomegaly — Wang et al., 2017, Table 3).

## 9.6 Comparison Table

**Table 9.3 — Master comparison of the five datasets.**

| Dataset | Modality | Size | Primary task | Classes | Year | Licence | Reported baseline (SOTA at publication) |
|---|---|---|---|---|---|---|---|
| MedMNIST v2 | 18 modalities | 708,069 (2D) + 9,998 (3D) | Classification (binary/multi-class/multi-label/ordinal) | 2–14 | 2022 | CC-BY / CC-BY-NC | ResNet-50 (224) avg AUC 0.923 on 2D, ResNet-50+3D avg AUC 0.863 on 3D (Yang et al., 2022, Tables 5–6) |
| ChestX-ray14 | Chest X-ray | 112,120 images / 30,805 patients | Multi-label classification + weakly-supervised localization | 14 (8 in original publication) | 2017 | NIH free | ResNet-50 weighted-CEL avg AUC 0.69 across 8 classes (Wang et al., 2017, Table 3) |
| CheXpert | Chest X-ray (frontal + lateral) | 224,316 images / 65,240 patients | Multi-label classification with uncertainty | 14 | 2019 | Stanford Research Use Agreement (non-commercial) | DenseNet-121 U-Ones AUC 0.858 on Atelectasis, 0.934 on Edema (Irvin et al., 2019, Table 3) |
| ISIC 2018 | Dermatoscopy | 12,500+ images (3 tasks) | Segmentation + attribute detection + 7-class classification | 7 (Task 3) | 2018 | CC-BY-NC (HAM10000) | Top BACC 0.885 (Task 3); Top Thresholded Jaccard 0.802 (Task 1) (Codella et al., 2019, Section 3) |
| BraTS 2018 | Multi-parametric MRI (T1, T1Gd, T2, FLAIR) | 542 volumes (2018) | 3-region semantic segmentation + 3-class survival prediction | 3 sub-regions; 3 survival classes | 2014– (longitudinal) | Free for research, citation required | NVIDIA (Myronenko 2018) won segmentation; VisionLab won survival at accuracy ~0.6 (Bakas et al., 2019, Tables 4–5) |

## 9.7 Recommended Datasets for a Masters Thesis Experiment

The thesis hardware budget is a Google Colab T4 GPU (16 GB VRAM, ~12-hour sessions).

**Tier 1 — core experiments.** *MedMNIST v2 2D subset.* 28x28 resolution lets every sub-dataset fit in T4 memory at batch 256+ for both ResNet-50 and ViT-Tiny/Small. Yang et al. (2022) benchmark all 12 2D datasets in well under an hour each. The modality diversity (X-ray, OCT, dermoscopy, pathology, ultrasound, microscopy) lets one thesis cover 12 tasks. *ISIC 2018 Task 3* (10,015 train, 7-class) at 224x224, balanced-accuracy metric, internal/external test split for generalization — fits T4 at batch 32 with ImageNet pre-training.

**Tier 2 — stretch.** *CheXpert.* Full 224k training takes ~16 hours per T4 epoch; a 50,000-image subset preserves multi-label and uncertainty structure in <8 hours. *ChestX-ray14.* Similar profile; recommended only if the thesis studies label-noise robustness.

**Tier 3 — avoid.** *BraTS 2018.* 3D mpMRI volumes (~240x240x155, 4 modalities). A single U-Net forward pass needs ~10 GB VRAM; Swin-UNETR end-to-end on T4 is impractical. Defensible substitute: **NoduleMNIST3D** from MedMNIST v2 (28x28x28).

**T4 compute illustration** (batch 32, ResNet-50 vs ViT-S/16, 224x224, 50 epochs): PathMNIST ~1.5 hr/arch, ISIC Task 3 ~25 min/arch, CheXpert 50k subset ~6–8 hr/arch, BraTS 2018 full 3D infeasible.

## 9.8 Pakistan-Specific Data Considerations

The five canonical datasets were collected in the US (NIH, Stanford), Europe and Australia (HAM10000), and a multi-institutional mix dominated by North America and Europe (BraTS). None are from Pakistan or comparable South Asian settings. This is a domain-shift problem for any thesis claiming Pakistani healthcare relevance.

**Tuberculosis.** Pakistan ranks fifth globally for TB burden (WHO, 2023), ~600,000 incident cases/year. Open TB chest X-ray datasets include Shenzhen (China, 662), Montgomery County (USA, 138), TBX11K (China, 11,000 with bounding boxes), and NIAID TB Portals (Belarus, Georgia, Moldova, Azerbaijan, Romania, Kazakhstan) — none Pakistani. The Qatar/Dhaka COVID-19 + TB collection (Chowdhury et al., 2020) is the closest South Asian source. The realistic Masters path: train on Shenzhen + Montgomery, evaluate on a small locally-collected Karachi cohort (Indus Hospital, Aga Khan University Hospital, or NICVD under IRB approval), and report the domain gap as a primary finding.

**Dengue and vector-borne disease imaging.** No open imaging dataset exists for dengue (primarily serologically diagnosed). Dengue-related imaging (chest X-ray pleural effusion, ultrasound ascites) exists only in private hospital archives. The thesis should name this gap rather than try to fill it.

**Local hospital data.** Pakistan has no open-data equivalent of the NIH release. Shaukat Khanum, Aga Khan University Hospital, Indus Hospital and Health Network, and NICVD hold large PACS archives, but sharing is governed case-by-case under the Pakistan Personal Data Protection Bill and institutional ethics committees. Any thesis citing local data must obtain explicit IRB clearance from NED University and the partnering hospital, or restrict claims to international datasets.

**Demographic representativeness.** The canonical datasets under-represent South Asian Fitzpatrick skin types (ISIC), thoracic anatomy (Stanford-only CheXpert; NIH-only ChestX-ray14), and glioma patterns (BraTS has only one Indian contributor — Tata Memorial Mumbai, from 2018). A ViT trained on these data may not generalize to Pakistani patients; measuring that gap is itself a worthwhile contribution.

**Recommended Pakistan-aware design:** (1) MedMNIST and ISIC 2018 as primary international benchmarks (Sections 9.6–9.7); (2) Shenzhen + Montgomery + TBX11K as a TB benchmark; (3) if permitted, collect a small (100–500 image) Karachi TB X-ray test set under IRB approval and use it *only* as an external generalization probe (in the spirit of ISIC's internal/external split — Codella et al., 2019, Section 2.3); (4) report the domain-shift drop as a headline result. Whether ViTs are more robust than CNNs to this shift is an open question this thesis can credibly contribute to.

---

## Bibliography

Bakas, S., Reyes, M., Jakab, A., Bauer, S., Rempfler, M., Crimi, A., et al. (2019). Identifying the Best Machine Learning Algorithms for Brain Tumor Segmentation, Progression Assessment, and Overall Survival Prediction in the BRATS Challenge. *arXiv preprint arXiv:1811.02629v3*.

Codella, N., Rotemberg, V., Tschandl, P., Celebi, M. E., Dusza, S., Gutman, D., Helba, B., Kalloo, A., Liopyris, K., Marchetti, M., Kittler, H., & Halpern, A. (2019). Skin Lesion Analysis Toward Melanoma Detection 2018: A Challenge Hosted by the International Skin Imaging Collaboration (ISIC). *arXiv preprint arXiv:1902.03368v2*.

Irvin, J., Rajpurkar, P., Ko, M., Yu, Y., Ciurea-Ilcus, S., Chute, C., Marklund, H., Haghgoo, B., Ball, R., Shpanskaya, K., Seekins, J., Mong, D. A., Halabi, S. S., Sandberg, J. K., Jones, R., Larson, D. B., Langlotz, C. P., Patel, B. N., Lungren, M. P., & Ng, A. Y. (2019). CheXpert: A Large Chest Radiograph Dataset with Uncertainty Labels and Expert Comparison. *Proceedings of the AAAI Conference on Artificial Intelligence*, 33(01), 590–597.

Wang, X., Peng, Y., Lu, L., Lu, Z., Bagheri, M., & Summers, R. M. (2017). ChestX-ray8: Hospital-scale Chest X-ray Database and Benchmarks on Weakly-Supervised Classification and Localization of Common Thorax Diseases. *2017 IEEE Conference on Computer Vision and Pattern Recognition (CVPR)*, 3462–3471.

Yang, J., Shi, R., Wei, D., Liu, Z., Zhao, L., Ke, B., Pfister, H., & Ni, B. (2022). MedMNIST v2 — A large-scale lightweight benchmark for 2D and 3D biomedical image classification. *Scientific Data*, 10(1), 41. (arXiv:2110.14795v2)

**Supporting references (cited inline but not in the primary five PDFs):**

Chowdhury, M. E. H., Rahman, T., Khandakar, A., Mazhar, R., Kadir, M. A., Mahbub, Z. B., Islam, K. R., Khan, M. S., Iqbal, A., Al-Emadi, N., Reaz, M. B. I., & Islam, M. T. (2020). Can AI Help in Screening Viral and COVID-19 Pneumonia? *IEEE Access*, 8, 132665–132676.

Oakden-Rayner, L. (2020). Exploring Large-Scale Public Medical Image Datasets. *Academic Radiology*, 27(1), 106–112.

Russakovsky, O., Deng, J., Su, H., Krause, J., Satheesh, S., Ma, S., Huang, Z., Karpathy, A., Khosla, A., Bernstein, M., Berg, A. C., & Fei-Fei, L. (2015). ImageNet Large Scale Visual Recognition Challenge. *International Journal of Computer Vision*, 115(3), 211–252.

World Health Organization. (2023). *Global Tuberculosis Report 2023*. WHO Press, Geneva.
