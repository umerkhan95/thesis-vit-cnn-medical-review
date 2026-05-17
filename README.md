# Comparative Analysis of Vision Transformers and Convolutional Neural Networks for Tuberculosis Detection from Chest Radiographs

> A Masters thesis literature review and empirical reproduction kit for NED University of Engineering and Technology, Karachi.

[![Python 3.11+](https://img.shields.io/badge/python-3.11+-blue.svg)](https://www.python.org/downloads/)
[![PyTorch 2.2](https://img.shields.io/badge/pytorch-2.2-orange.svg)](https://pytorch.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

---

## Overview

This repository accompanies a Masters thesis that compares Vision Transformer (ViT) and Convolutional Neural Network (CNN) architectures for tuberculosis detection from chest radiographs, with a focus on the Pakistani healthcare deployment context.

The repository contains three integrated work products:

1. **A structured literature review** of 50 peer-reviewed papers organized into 10 thematic chapters.
2. **A thesis proposal** that defines research questions, methodology, datasets, and a 6-month timeline.
3. **A reproducible experimental kit** consisting of Colab/Kaggle notebooks plus a local pipeline test script.

The thesis itself benchmarks 9 model variants (3 CNN + 3 ViT + 3 hybrid) at FLOP-matched compute budgets across three public TB chest X-ray datasets (Shenzhen, Montgomery County, TBX11K) and reports discrimination, calibration, interpretability, and carbon-cost metrics.

---

## Repository Structure

```
thesis-vit-cnn-medical-review/
|
|-- THESIS_PROPOSAL.md           # Full Masters proposal (14 sections, NED format)
|-- PROJECT_GUIDE.md             # High-level project guide
|-- CODE_README.md               # Notebook-specific usage notes
|
|-- 01_cnn_foundations/          # 5 papers (ResNet, VGG, DenseNet, Inception, MobileNet)
|-- 02_vit_foundations/          # 5 papers (Attention, ViT, Swin, DeiT, PVT)
|-- 03_efficient_architectures/  # 5 papers (EfficientNet, ConvNeXt, MobileViT, EfficientFormer, SqueezeNet)
|-- 04_medical_imaging_cnn/      # 5 papers (CheXNet, U-Net, skin cancer, COVID, brain tumor)
|-- 05_medical_imaging_vit/      # 5 papers (MedViT, TransUNet, Swin-UNet, MedT, UNETR)
|-- 06_hybrid_cnn_vit/           # 5 papers (CvT, CoAtNet, BoTNet, Mobile-Former, LeViT)
|-- 07_self_supervised_medical/  # 5 papers (SimCLR, MoCo, DINO, MAE, DINOv2)
|-- 08_transfer_learning_medical/# 5 papers (Transfusion, MedCLIP, MedSAM, RadImageNet, BiT)
|-- 09_dataset_benchmarks/       # 5 papers (MedMNIST, ChestX-ray14, CheXpert, ISIC, BraTS)
|-- 10_surveys_comparisons/      # 5 papers (Shamshad, Henry, Litjens, Raghu, Khan)
|
|-- reviews/                     # 10 chapter-length review markdown files (~40k words total)
|   |-- 01_cnn_foundations_review.md
|   |-- 02_vit_foundations_review.md
|   |-- 03_efficient_architectures_review.md
|   |-- 04_medical_imaging_cnn_review.md
|   |-- 05_medical_imaging_vit_review.md
|   |-- 06_hybrid_cnn_vit_review.md
|   |-- 07_self_supervised_review.md
|   |-- 08_transfer_learning_review.md
|   |-- 09_datasets_benchmarks_review.md
|   |-- 10_surveys_synthesis_review.md
|
|-- scripts/
|   |-- download_papers.sh       # Re-downloads all 50 PDFs from arXiv
|
|-- local_chunk_test.py          # Local pipeline test on PneumoniaMNIST chunk (verified)
|-- 01_data_setup.ipynb          # Colab notebook 1: dataset download + split
|-- 02_train.ipynb               # Colab notebook 2: train 6 models
|-- 03_evaluate.ipynb            # Colab notebook 3: AUC, ECE, Grad-CAM
|-- 04_compare.ipynb             # Colab notebook 4: comparison tables + figures
|
|-- build_review_paper.js        # Optional: generates Word .docx from review markdown
```

---

## Quick Start

### 1. Clone the repository

```bash
git clone https://github.com/umerkhan95/thesis-vit-cnn-medical-review.git
cd thesis-vit-cnn-medical-review
```

### 2. Download the 50 research papers (optional)

PDFs are excluded from version control. Re-download them with:

```bash
bash scripts/download_papers.sh
```

This pulls all 50 papers from arXiv directly into the `01_*` through `10_*` folders. Approximately 193 MB total.

### 3. Run the local pipeline test (verifies your environment)

```bash
pip install -r requirements.txt  # or: pip install torch torchvision timm medmnist scikit-learn
python local_chunk_test.py
```

This trains a ResNet-18 on a 200-image chunk of PneumoniaMNIST (same modality as TB chest X-rays) for 2 epochs and reports AUC. Expected runtime is approximately 45 seconds on an Apple Silicon Mac or modern Linux GPU.

A successful run prints `=== PIPELINE TEST: PASSED ===` and reaches a validation AUC above 0.8.

---

## Datasets

This thesis uses three public chest X-ray datasets and one optional local cohort.

| Dataset | Size | Labels | Source | License |
|---------|------|--------|--------|---------|
| Shenzhen Hospital CXR | 662 images | TB / Normal | NIH National Library of Medicine | Open |
| Montgomery County CXR | 138 images | TB / Normal | NIH National Library of Medicine | Open |
| TBX11K | 11,200 images | TB / Normal / Sick non-TB | Liu et al. 2020 (CVPR) | Research use |
| Pakistani local cohort | 100-500 (target) | TB / Normal | Optional, IRB pending | Restricted |

### How to download

#### Option A: Kaggle (recommended)

The Shenzhen and Montgomery datasets are bundled together at:

```
https://www.kaggle.com/datasets/kmader/pulmonary-chest-xray-abnormalities
```

To download programmatically:

1. Create a Kaggle account and generate an API token at `https://www.kaggle.com/account`.
2. Place the resulting `kaggle.json` in `~/.kaggle/` (Linux/Mac) or `%USERPROFILE%/.kaggle/` (Windows) with permissions `chmod 600 ~/.kaggle/kaggle.json`.
3. Run:

```bash
pip install kaggle
mkdir -p data_raw
kaggle datasets download -d kmader/pulmonary-chest-xray-abnormalities -p data_raw --unzip
```

#### Option B: NIH direct download

The Shenzhen archive is hosted at:

```
https://openi.nlm.nih.gov/imgs/collections/ChinaSet_AllFiles.zip
```

(Approximately 3.7 GB. The Montgomery archive at the matching NIH path is currently returning HTTP 404; use the Kaggle mirror instead.)

#### Option C: TBX11K (external test set)

TBX11K is available on the official project page:

```
https://mmcheng.net/tb/
```

Registration is required. Approximately 25 GB.

#### Option D: PneumoniaMNIST (for the local pipeline test)

PneumoniaMNIST is downloaded automatically by the `medmnist` Python package when you run `local_chunk_test.py`. No manual steps required.

### Filename label convention

Both Shenzhen and Montgomery encode the diagnosis in the filename:

```
CHNCXR_NNNN_X.png    # Shenzhen
MCUCXR_NNNN_X.png    # Montgomery
```

where `X = 0` means Normal and `X = 1` means TB. The notebooks parse this automatically.

---

## Running the Experiments

### Local quick test (verified, takes 45 seconds)

```bash
python local_chunk_test.py
```

Trains ResNet-18 on a 200-image PneumoniaMNIST chunk. Verifies that PyTorch, MPS or CUDA, timm, and the dataset pipeline all work on your machine before you commit to a full Colab run.

### Full Colab pipeline (4 notebooks)

The four notebooks are designed to run on Google Colab with a free T4 GPU or on Kaggle with a P100 (30 free GPU-hours per week).

| Notebook | Purpose | Runtime (T4) |
|----------|---------|--------------|
| `01_data_setup.ipynb` | Download Shenzhen and Montgomery, stratified 70/15/15 split | 5-10 min |
| `02_train.ipynb` | Train VGG-16, InceptionV3, ResNet-18, DenseNet-121, MobileNetV2, YOLO11n-cls | 1.5-2 hr |
| `03_evaluate.ipynb` | Compute AUC, accuracy, sens at 95% spec, ECE, ROC, calibration, Grad-CAM | 5-10 min |
| `04_compare.ipynb` | Generate comparison bar chart, metric heatmap, LaTeX table, discussion skeleton | < 1 min |

Steps:

1. Open https://colab.research.google.com
2. Upload `01_data_setup.ipynb` and run all cells. The notebook will prompt for Google Drive access.
3. If using Kaggle, upload your `kaggle.json` to `/content/kaggle.json` when prompted. Otherwise the notebook falls back to the NIH download.
4. After Notebook 1 completes, run Notebooks 2, 3, 4 in order. They all read from `MyDrive/TB_CNN_Review/`.

### Output artifacts

After running all four notebooks you will have:

```
MyDrive/TB_CNN_Review/
|-- data/{train,val,test}/{TB,Normal}/*.png
|-- checkpoints/{vgg16,inceptionv3,resnet18,densenet121,mobilenetv2,yolo11n}.pth
|-- results/
|   |-- test_metrics.csv
|   |-- training_summary.csv
|   |-- predictions.npz
|   |-- comparison_table.tex
|   |-- comparison_table.md
|   |-- discussion.md
|-- figures/
|   |-- roc_curves.png
|   |-- calibration.png
|   |-- gradcam_grid.png
|   |-- auc_comparison.png
|   |-- metric_heatmap.png
```

---

## Models Benchmarked

The thesis evaluates models at three FLOP-matched computational tiers.

| Tier | FLOPs (approx) | CNN | ViT | Hybrid |
|------|----------------|-----|-----|--------|
| Small | 2 GFLOPs | ResNet-18 | DeiT-Tiny | MobileViT-S |
| Medium | 8 GFLOPs | ResNet-50 | DeiT-Small | Swin-Tiny |
| Large | 16 GFLOPs | ConvNeXt-Base | ViT-Base/16 | CoAtNet-2 |

Each model is evaluated under three pretraining regimes:

1. ImageNet-1K supervised pretraining (baseline)
2. RadImageNet domain-specific pretraining (where available)
3. DINOv2 self-supervised pretraining (ViT variants only)

This produces up to 27 experimental conditions per dataset.

---

## Evaluation Metrics

The thesis reports six metric families:

1. **Discrimination:** AUC-ROC, AUC-PR
2. **Clinical operating point:** Sensitivity at 95% specificity, specificity at 95% sensitivity
3. **Calibration:** Expected Calibration Error (15 bins)
4. **Robustness:** Cross-dataset AUC drop (internal minus external)
5. **Interpretability:** Grad-CAM IoU with TBX11K bounding-box lesion annotations
6. **Efficiency:** Parameters, FLOPs, T4 GPU latency, Raspberry Pi 4 ARM CPU latency, kWh, kg CO2-equivalent (Pakistani grid intensity 390 g/kWh)

Statistical significance is established via paired bootstrap (10,000 resamples) with Bonferroni correction across pairwise model comparisons.

---

## Literature Review

The 10 review chapters live in `reviews/`. Each chapter:

- Reviews 5 papers in depth (problem, method, results, limitations)
- Includes a comparison table
- Connects findings back to the thesis research questions
- Has a per-chapter bibliography

Total: approximately 40,000 words of structured review prose.

The synthesis chapter (`10_surveys_synthesis_review.md`) builds a decision matrix for when to choose CNN, ViT, or hybrid architectures, and proposes the experimental design that the thesis executes.

---

## Thesis Proposal

`THESIS_PROPOSAL.md` contains the full proposal in NED University format:

1. Abstract
2. Problem Statement
3. Research Objectives (RO1-RO4)
4. Research Questions (RQ1-RQ4)
5. Scope and Limitations
6. Literature Review Summary
7. Methodology
8. Experimental Setup
9. Timeline (6 months)
10. Expected Contributions
11. Risk Analysis
12. Required Resources
13. References
14. Approval signatures

Total length: approximately 3,800 words. Print-ready.

---

## Hardware Requirements

| Use case | Minimum | Recommended |
|----------|---------|-------------|
| Local pipeline test | 4 GB RAM, any CPU | Apple Silicon Mac or Intel + NVIDIA |
| Full Colab pipeline | Google account | Colab Pro at PKR 3,000/month |
| Full Kaggle pipeline | Kaggle account | None (free P100, 30 hr/week) |
| Edge benchmark | Raspberry Pi 4 (4 GB) | Same |

Total estimated thesis cost: **PKR 38,000** (approximately USD 135) for compute and edge device.

---

## Acknowledgements

- arXiv for open-access preprints
- National Library of Medicine for Shenzhen and Montgomery datasets
- Yibo Liu and colleagues for TBX11K
- timm contributors for the model zoo
- MedMNIST authors for the lightweight benchmark suite used in the local test

---

## License

MIT License. See `LICENSE` for details.

Note that the reviewed research papers, the chest X-ray datasets, and the pretrained model weights are each subject to their own licenses. Consult the original sources before redistribution.

---

## Citation

If you use this repository in academic work, please cite the underlying thesis once published, and credit the original paper authors for any methods or results you build on.

```
@mastersthesis{thesis2026vitcnnmedical,
  title  = {Comparative Analysis of Vision Transformers and Convolutional Neural Networks
            for Tuberculosis Detection from Chest Radiographs},
  author = {[Author Name]},
  school = {NED University of Engineering and Technology},
  year   = {2026},
  month  = {November},
  type   = {Master's Thesis}
}
```

---

## Contact

Issues and pull requests are welcome via GitHub. For collaboration enquiries related to the Pakistani local validation cohort, contact the author directly.
