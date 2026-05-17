# Files for the Review Paper Thesis

This folder now contains everything you need:

## Documents

The review paper Word document (`.docx`) has already been generated and is in your Claude chat downloads. The file is `NED_Review_Paper_ViT_CNN_Medical.docx`. Just drag it from your Downloads folder into this folder.

If you ever need to regenerate it from source, run:

```bash
cd /Users/umerkhan/code/thesis-vit-cnn-medical-review
npm install docx
node build_review_paper.js
```

This will create `NED_Review_Paper_ViT_CNN_Medical.docx` in the same folder. Edit `build_review_paper.js` first if you want to change wording.

## Notebooks for reproduction code

Four Colab/Kaggle notebooks for the empirical reproduction of 5 CNN papers plus YOLO11-cls on Shenzhen and Montgomery TB chest X-rays:

| Notebook | Purpose | Runtime on Colab T4 |
|----------|---------|--------------------|
| `01_data_setup.ipynb` | Download datasets, stratified 70/15/15 split | 5 to 10 min |
| `02_train.ipynb` | Train VGG-16, InceptionV3, ResNet-18, DenseNet-121, MobileNetV2, YOLO11n-cls | 1.5 to 2 hours |
| `03_evaluate.ipynb` | Compute AUC, accuracy, sens@95spec, ECE, ROC, calibration plots, Grad-CAM | 5 to 10 min |
| `04_compare.ipynb` | Generate comparison bar chart, heatmap, LaTeX table, discussion skeleton | Under 1 min |

See `CODE_README.md` for full usage instructions including Kaggle setup, output artifacts, and common issues.

## Workflow

1. Drop the `.docx` from Claude downloads into this folder.
2. Upload the 4 notebooks to Google Colab (one by one or via Drive sync).
3. Run notebook 1 first, which mounts Drive at `MyDrive/TB_CNN_Review/` and prepares the data.
4. Run notebooks 2, 3, 4 in order.
5. The results in `MyDrive/TB_CNN_Review/results/discussion.md` and `figures/` can be pasted directly into a new "Reproduction Results" section of the review paper (between Section 7 and Section 8).
