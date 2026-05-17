# TB CNN Review: Reproduction Code

Reproduction of five CNN foundations papers plus YOLO11-cls on the Shenzhen and Montgomery TB chest X-ray datasets. Designed for Google Colab or Kaggle (T4 GPU).

## Models compared

| Model | Source paper | Approximate parameters |
|-------|--------------|-----------------------|
| VGG-16 | Simonyan and Zisserman 2014 | 138 M |
| InceptionV3 (GoogLeNet line) | Szegedy et al. 2014 | 23 M |
| ResNet-18 | He et al. 2015 | 11 M |
| DenseNet-121 | Huang et al. 2016 | 7 M |
| MobileNetV2 | Howard et al. 2017 | 3.5 M |
| YOLO11n-cls (bonus) | Ultralytics 2024 | 1.5 M |

## Notebooks

| File | What it does | Approximate runtime on Colab T4 |
|------|--------------|---------------------------------|
| 01_data_setup.ipynb | Downloads Shenzhen and Montgomery, splits 70/15/15 stratified, organizes into ImageFolder format | 5 to 10 min |
| 02_train.ipynb | Trains all 5 CNN models plus YOLO11-cls | 1.5 to 2 hours |
| 03_evaluate.ipynb | Computes AUC, accuracy, sensitivity at 95 percent specificity, ECE, ROC curves, calibration plots, Grad-CAM | 5 to 10 min |
| 04_compare.ipynb | Generates comparison bar chart, metric heatmap, LaTeX and Markdown tables, discussion skeleton for the paper | Under 1 min |

## How to use

1. Open `01_data_setup.ipynb` in Colab.
2. Run all cells. If prompted, upload your `kaggle.json` to `/content/kaggle.json` for Kaggle download, otherwise NIH direct download will be used as fallback.
3. The notebook saves prepared data to Google Drive at `MyDrive/TB_CNN_Review/`. All later notebooks read from this same location.
4. Run `02_train.ipynb`, then `03_evaluate.ipynb`, then `04_compare.ipynb`.

## Output artifacts (written to `MyDrive/TB_CNN_Review/`)

- `checkpoints/` best model weights per architecture
- `results/test_metrics.csv` test AUC, accuracy, sens@95spec, ECE per model
- `results/training_summary.csv` best validation AUC and training time per model
- `results/predictions.npz` raw test probabilities for plotting
- `results/comparison_table.tex` LaTeX table ready for the review paper
- `results/comparison_table.md` Markdown table for Word paste
- `results/discussion.md` editable discussion skeleton
- `figures/roc_curves.png`
- `figures/calibration.png`
- `figures/gradcam_grid.png`
- `figures/auc_comparison.png`
- `figures/metric_heatmap.png`

## Common issues

- **Kaggle download fails.** Make sure `kaggle.json` is in `/content/` (not in `/content/drive/`). NIH fallback should work without authentication.
- **Out of memory training VGG-16.** Reduce batch size in Notebook 2 from 32 to 16.
- **YOLO training is slow.** YOLO downloads weights on first run. Subsequent runs are faster.
- **Grad-CAM fails on some model.** Adjust the `TARGET_LAYERS` mapping in Notebook 3. Different timm versions sometimes change internal attribute names.

## Notes on the comparison

This reproduction uses a single seed (42) per model for speed. For the final paper, repeat each training run with 3 to 5 seeds and report mean and standard deviation. The current setup is intended to produce a first-pass comparison in one Colab session.

The Shenzhen and Montgomery sets together contain roughly 800 labeled chest X-rays. This is small for deep learning, which is why all models use ImageNet pretrained weights and aggressive augmentation. Cross-dataset generalization to TBX11K is left as future work and is the subject of the empirical thesis that this review supports.
