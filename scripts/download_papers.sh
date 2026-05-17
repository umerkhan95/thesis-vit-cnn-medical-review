#!/usr/bin/env bash
#
# download_papers.sh
#
# Re-downloads the 50 research papers used in this thesis literature review,
# organized into 10 thematic groups. All sources are arXiv (open access).
#
# Usage:
#   bash scripts/download_papers.sh
#
# Total download size: ~193 MB
# Time: 2-5 minutes depending on bandwidth

set -e
cd "$(dirname "$0")/.."
ROOT="$(pwd)"
echo "Downloading 50 papers to: $ROOT"

# Group 1: CNN Foundations
mkdir -p 01_cnn_foundations && cd 01_cnn_foundations
curl -sL -o 01_resnet_he2015.pdf            https://arxiv.org/pdf/1512.03385.pdf
curl -sL -o 02_vgg_simonyan2014.pdf         https://arxiv.org/pdf/1409.1556.pdf
curl -sL -o 03_densenet_huang2016.pdf       https://arxiv.org/pdf/1608.06993.pdf
curl -sL -o 04_inception_szegedy2014.pdf    https://arxiv.org/pdf/1409.4842.pdf
curl -sL -o 05_mobilenet_howard2017.pdf     https://arxiv.org/pdf/1704.04861.pdf
echo "  [1/10] CNN foundations done"
cd "$ROOT"

# Group 2: ViT Foundations
mkdir -p 02_vit_foundations && cd 02_vit_foundations
curl -sL -o 01_attention_vaswani2017.pdf    https://arxiv.org/pdf/1706.03762.pdf
curl -sL -o 02_vit_dosovitskiy2020.pdf      https://arxiv.org/pdf/2010.11929.pdf
curl -sL -o 03_swin_liu2021.pdf             https://arxiv.org/pdf/2103.14030.pdf
curl -sL -o 04_deit_touvron2020.pdf         https://arxiv.org/pdf/2012.12877.pdf
curl -sL -o 05_pvt_wang2021.pdf             https://arxiv.org/pdf/2102.12122.pdf
echo "  [2/10] ViT foundations done"
cd "$ROOT"

# Group 3: Efficient Architectures
mkdir -p 03_efficient_architectures && cd 03_efficient_architectures
curl -sL -o 01_efficientnet_tan2019.pdf     https://arxiv.org/pdf/1905.11946.pdf
curl -sL -o 02_convnext_liu2022.pdf         https://arxiv.org/pdf/2201.03545.pdf
curl -sL -o 03_mobilevit_mehta2021.pdf      https://arxiv.org/pdf/2110.02178.pdf
curl -sL -o 04_efficientformer_li2022.pdf   https://arxiv.org/pdf/2206.01191.pdf
curl -sL -o 05_squeezenet_iandola2016.pdf   https://arxiv.org/pdf/1602.07360.pdf
echo "  [3/10] Efficient architectures done"
cd "$ROOT"

# Group 4: Medical Imaging CNN
mkdir -p 04_medical_imaging_cnn && cd 04_medical_imaging_cnn
curl -sL -o 01_chexnet_rajpurkar2017.pdf    https://arxiv.org/pdf/1711.05225.pdf
curl -sL -o 02_unet_ronneberger2015.pdf     https://arxiv.org/pdf/1505.04597.pdf
curl -sL -o 03_skin_esteva2017.pdf          https://arxiv.org/pdf/1710.05006.pdf
curl -sL -o 04_covid_wang2020.pdf           https://arxiv.org/pdf/2003.09871.pdf
curl -sL -o 05_brain_havaei2017.pdf         https://arxiv.org/pdf/1505.03540.pdf
echo "  [4/10] Medical CNN done"
cd "$ROOT"

# Group 5: Medical Imaging ViT
mkdir -p 05_medical_imaging_vit && cd 05_medical_imaging_vit
curl -sL -o 01_medvit_manzari2023.pdf       https://arxiv.org/pdf/2302.09462.pdf
curl -sL -o 02_transunet_chen2021.pdf       https://arxiv.org/pdf/2102.04306.pdf
curl -sL -o 03_swinunet_cao2021.pdf         https://arxiv.org/pdf/2105.05537.pdf
curl -sL -o 04_medt_valanarasu2021.pdf      https://arxiv.org/pdf/2102.10662.pdf
curl -sL -o 05_unetr_hatamizadeh2021.pdf    https://arxiv.org/pdf/2103.10504.pdf
echo "  [5/10] Medical ViT done"
cd "$ROOT"

# Group 6: Hybrid CNN-ViT
mkdir -p 06_hybrid_cnn_vit && cd 06_hybrid_cnn_vit
curl -sL -o 01_cvt_wu2021.pdf               https://arxiv.org/pdf/2103.15808.pdf
curl -sL -o 02_coatnet_dai2021.pdf          https://arxiv.org/pdf/2106.04803.pdf
curl -sL -o 03_botnet_srinivas2021.pdf      https://arxiv.org/pdf/2101.11605.pdf
curl -sL -o 04_mobileformer_chen2021.pdf    https://arxiv.org/pdf/2108.05895.pdf
curl -sL -o 05_levit_graham2021.pdf         https://arxiv.org/pdf/2104.01136.pdf
echo "  [6/10] Hybrid CNN-ViT done"
cd "$ROOT"

# Group 7: Self-Supervised Learning
mkdir -p 07_self_supervised_medical && cd 07_self_supervised_medical
curl -sL -o 01_simclr_chen2020.pdf          https://arxiv.org/pdf/2002.05709.pdf
curl -sL -o 02_moco_he2019.pdf              https://arxiv.org/pdf/1911.05722.pdf
curl -sL -o 03_dino_caron2021.pdf           https://arxiv.org/pdf/2104.14294.pdf
curl -sL -o 04_mae_he2021.pdf               https://arxiv.org/pdf/2111.06377.pdf
curl -sL -o 05_dinov2_oquab2023.pdf         https://arxiv.org/pdf/2304.07193.pdf
echo "  [7/10] Self-supervised done"
cd "$ROOT"

# Group 8: Transfer Learning
mkdir -p 08_transfer_learning_medical && cd 08_transfer_learning_medical
curl -sL -o 01_transfusion_raghu2019.pdf    https://arxiv.org/pdf/1902.07208.pdf
curl -sL -o 02_medclip_wang2022.pdf         https://arxiv.org/pdf/2210.10163.pdf
curl -sL -o 03_medsam_ma2023.pdf            https://arxiv.org/pdf/2304.12306.pdf
curl -sL -o 04_radimagenet_mei2022.pdf      https://arxiv.org/pdf/2204.13653.pdf
curl -sL -o 05_bigtransfer_kolesnikov2019.pdf https://arxiv.org/pdf/1912.11370.pdf
echo "  [8/10] Transfer learning done"
cd "$ROOT"

# Group 9: Dataset Benchmarks
mkdir -p 09_dataset_benchmarks && cd 09_dataset_benchmarks
curl -sL -o 01_medmnist_yang2021.pdf        https://arxiv.org/pdf/2110.14795.pdf
curl -sL -o 02_chestxray14_wang2017.pdf     https://arxiv.org/pdf/1705.02315.pdf
curl -sL -o 03_chexpert_irvin2019.pdf       https://arxiv.org/pdf/1901.07031.pdf
curl -sL -o 04_isic_codella2019.pdf         https://arxiv.org/pdf/1902.03368.pdf
curl -sL -o 05_brats_menze2014.pdf          https://arxiv.org/pdf/1811.02629.pdf
echo "  [9/10] Datasets done"
cd "$ROOT"

# Group 10: Surveys
mkdir -p 10_surveys_comparisons && cd 10_surveys_comparisons
curl -sL -o 01_transformers_medical_shamshad2023.pdf https://arxiv.org/pdf/2201.09873.pdf
curl -sL -o 02_vit_medical_henry2022.pdf    https://arxiv.org/pdf/2211.10043.pdf
curl -sL -o 03_dl_medical_litjens2017.pdf   https://arxiv.org/pdf/1702.05747.pdf
curl -sL -o 04_cnn_vs_vit_raghu2021.pdf     https://arxiv.org/pdf/2108.08810.pdf
curl -sL -o 05_vit_survey_khan2021.pdf      https://arxiv.org/pdf/2101.01169.pdf
echo "  [10/10] Surveys done"
cd "$ROOT"

TOTAL=$(find . -maxdepth 2 -name "*.pdf" | wc -l | tr -d ' ')
echo ""
echo "Done. Total PDFs: $TOTAL / 50"
echo "All papers stored in 01_*/ through 10_*/ folders."
