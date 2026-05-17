# Chapter 4: CNNs Applied to Medical Imaging

*A critical review supporting "Vision Transformers vs Convolutional Neural Networks for Medical Image Classification"*
*NED University of Engineering & Technology, Karachi, Pakistan*

---

## 4.1 Why Medical Imaging Is Different

The five papers reviewed in this chapter — CheXNet (Rajpurkar et al., 2017), U-Net (Ronneberger et al., 2015), the ISIC 2017 dermoscopy challenge (Codella et al., 2018), COVID-Net (Wang, Lin & Wong, 2020), and the BRATS brain tumour CNN (Havaei et al., 2017) — span the first decade of deep learning applied to clinical image interpretation. Together they illustrate why medical imaging is *not* simply "ImageNet with different pictures." Five structural differences shape every architectural and training decision in this literature.

**(i) Small annotated datasets.** Whereas ImageNet provides 1.28 million labelled training images (Krizhevsky, Sutskever & Hinton, 2012), the BRATS 2013 training set used by Havaei et al. (2017) contains only 30 fully-annotated MRI volumes; Ronneberger et al. (2015) trained U-Net on the ISBI EM-segmentation challenge using just 30 images of 512x512 pixels; ISIC 2017 (Codella et al., 2018) offered 2,000 training dermoscopies; and Wang et al. (2020) had only 358 confirmed COVID-19 CXR images from 266 patients at initial release. Even CheXNet's "large" ChestX-ray14 (112,120 images from 30,805 patients) is two orders of magnitude smaller than ImageNet. This scarcity drives the field's reliance on transfer learning, aggressive data augmentation, and patch-based training.

**(ii) Severe class imbalance.** Pathology is rare relative to anatomy. Havaei et al. (2017) report that in BRATS MRI volumes healthy voxels comprise 98% of all voxels; necrosis (label 1) is 0.18%, edema 1.1%, non-enhancing tumour 0.12%, and enhancing tumour 0.38%. The COVIDx dataset (Wang et al., 2020) at release contained 358 COVID-positive CXR images against 5,538 non-COVID pneumonia and 8,066 normal cases — roughly a 1:38 minority ratio. The ISIC melanoma class (374 training images) is dwarfed by benign nevi (1,372). CheXNet's pneumonia class is similarly skewed. Naive cross-entropy training on such distributions yields a "majority-class predictor" that achieves high accuracy but useless sensitivity — hence the universal use of weighted losses, two-phase training, or AUC-based reporting.

**(iii) Multi-label and multi-finding pathology.** A single chest radiograph may simultaneously exhibit cardiomegaly, effusion, and consolidation; ChestX-ray14 labels each image with up to 14 thoracic pathologies (Wang et al., 2017, in Rajpurkar et al., 2017). CheXNet therefore replaces softmax with element-wise sigmoid and treats the problem as 14 independent binary classifications (Rajpurkar et al., 2017). This contrasts with ImageNet's mutually-exclusive 1000-way softmax.

**(iv) High stakes and asymmetric error cost.** A missed melanoma or missed COVID-19 case carries different cost than a false positive. Wang et al. (2020) explicitly specified design constraints of COVID-19 sensitivity >= 80% and positive predictive value (PPV) >= 80% during their generative-synthesis architecture search. Codella et al. (2018) reported specificity at fixed sensitivities of 82%, 89%, and 95% — sensitivity levels corresponding to dermatologist management performance, not the raw AUC alone. Accuracy is rarely the metric of clinical interest.

**(v) Multi-modality input.** Unlike natural images (RGB, three channels), medical images often arrive as stacks of physically distinct modalities. Havaei et al. (2017) feed BRATS MRIs as four-channel inputs (T1, T1-contrast, T2, FLAIR), each modality producing a "unique signature" for different tissue types. U-Net was demonstrated on electron microscopy, phase-contrast microscopy, and DIC microscopy (Ronneberger et al., 2015). Each modality has distinct intensity statistics, resolution, and artefact patterns; "ImageNet normalisation" is at best a useful initialiser and at worst a domain mismatch.

These five constraints — *small N, imbalance, multi-label, high stakes, multi-modality* — define the medical-imaging problem class and motivate every architectural choice that follows.

For a country like Pakistan, two further considerations weigh heavily. First, the diseases prioritised in the global literature (pneumonia, tuberculosis, melanoma, COVID-19, gliomas) are exactly those of high local burden — Pakistan accounted for an estimated 626,000 incident tuberculosis cases in 2022 (WHO Global TB Report, 2023) and consistently records the highest paediatric pneumonia mortality globally (UNICEF, 2023). Second, the World Health Organization estimate cited by Rajpurkar et al. (2017) that "two thirds of the global population lacks access to radiology diagnostics" is most acutely felt in low- and middle-income settings. CNN-based screening is therefore not an academic exercise but a potential public-health instrument.

---

## 4.2 Per-Paper Analysis

### 4.2.1 CheXNet — Rajpurkar et al. (2017)

**Clinical problem.** Binary pneumonia detection on frontal chest X-rays, extended to multi-label classification of 14 thoracic pathologies (atelectasis, cardiomegaly, effusion, infiltration, mass, nodule, pneumonia, pneumothorax, consolidation, edema, emphysema, fibrosis, pleural thickening, hernia).

**Model architecture.** A 121-layer DenseNet (Huang et al., 2016) initialised with ImageNet weights. The final fully-connected layer is replaced by a single-unit sigmoid for the binary task or a 14-unit sigmoid for the multi-label task. Dense connections and batch normalisation make 121 layers tractable.

**Dataset.** ChestX-ray14 (Wang et al., 2017): 112,120 frontal images from 30,805 unique patients, labelled by automatic NLP extraction from radiology reports. Patient-disjoint split into 28,744-patient training (98,637 images), 1,672-patient validation (6,351 images), and 389-patient test (420 images).

**Validation methodology.** Four board-certified Stanford radiologists (4, 7, 25, and 28 years of experience) annotated the 420-image test set without access to patient history or knowledge of disease prevalence. F1 score with 10,000-sample bootstrap 95% CIs was computed for each radiologist and for CheXNet against the other readers as ground truth. CheXNet achieved F1 = 0.435 (95% CI 0.387-0.481) versus radiologist mean F1 = 0.387 (0.330-0.442); the bootstrap difference (0.051, 95% CI 0.005-0.084) excluded zero, demonstrating statistical superiority.

**Clinical outcome.** CheXNet exceeded average radiologist F1 on pneumonia and surpassed all prior published AUROCs on the 14 ChestX-ray14 pathologies (e.g. pneumonia AUROC improved from 0.633 [Wang et al., 2017] and 0.713 [Yao et al., 2017] to 0.768; mass and emphysema improved by >0.05 AUROC).

**Limitations.** The authors themselves note three: only frontal views were available (~15% of accurate diagnoses require the lateral view, per Raoof et al., 2012); no patient history was provided to either model or readers; and the NLP-derived labels in ChestX-ray14 are weak — they reflect the text of the radiology report, not the underlying ground truth. A separate independent critique (Oakden-Rayner, 2019, post-publication) demonstrated that ChestX-ray14 labels are noisy and that "pneumonia" in particular is annotated inconsistently.

### 4.2.2 U-Net — Ronneberger, Fischer & Brox (2015)

**Clinical problem.** Pixel-wise semantic segmentation of biomedical structures: neuronal membranes in serial-section electron microscopy (EM), and cells in phase-contrast (PhC-U373) and differential-interference-contrast (DIC-HeLa) light microscopy.

**Model architecture.** A symmetric encoder-decoder ("U-shaped") fully convolutional network with 23 convolutional layers. The contracting path applies repeated 3x3 unpadded convolutions + ReLU + 2x2 max pool, doubling feature channels at each downsampling step (64 -> 128 -> 256 -> 512 -> 1024). The expansive path mirrors this with 2x2 up-convolutions and *skip connections* that concatenate cropped feature maps from the matching contracting level — preserving high-resolution localisation information that pure encoder-decoders lose. A final 1x1 convolution maps the 64-component feature vector at each pixel to class probabilities via per-pixel softmax.

**Dataset.** ISBI EM challenge (30 training images of 512x512 pixels, Drosophila first instar larva ventral nerve cord); ISBI cell tracking challenge 2015 — PhC-U373 (35 partially-annotated images) and DIC-HeLa (20 partially-annotated images).

**Validation methodology.** The EM challenge is evaluated by submission to a blinded online server which computes warping error, Rand error, and pixel error. Cell tracking is evaluated by Intersection-over-Union (IoU). U-Net averaged predictions over 7 rotated input versions.

**Clinical outcome.** Best-ever warping error of 0.000353 on EM (rank 1 in March 2015), eclipsing the prior best of Ciresan et al.'s sliding-window CNN (0.000420). IoU of 0.9203 (PhC-U373) and 0.7756 (DIC-HeLa), versus second-best 0.83 and 0.46 respectively. Training took ~10 hours on a single NVIDIA Titan GPU (6 GB).

**Limitations.** Unpadded convolutions force an "overlap-tile" inference strategy with mirror-padding at borders. The original U-Net is 2D-only — extension to 3D (3D U-Net, Cicek et al., 2016, and V-Net, Milletari et al., 2016) followed shortly. Pixel-wise softmax does not natively model neighbour dependencies, motivating later CRF- or attention-augmented variants.

### 4.2.3 ISIC 2017 Skin Lesion Challenge — Codella et al. (2018)

*(Note: the assigned filename references "Esteva 2017" but the PDF is the Codella et al. ISIC 2017 challenge summary. The Esteva et al. (2017) Nature paper — "Dermatologist-level classification of skin cancer with deep neural networks" — is cited extensively by Codella et al. and within CheXNet; both are discussed below for completeness.)*

**Clinical problem.** Three-task dermoscopic image analysis for melanoma: (1) binary lesion segmentation, (2) detection of four clinically-defined dermoscopic features (pigment network, negative network, streaks, milia-like cysts), and (3) three-class disease classification (melanoma, seborrheic keratosis, benign nevus).

**Model architecture.** The challenge itself is not a single architecture but a benchmark; the top-ranked entries were *ensembles of deep CNNs*. The segmentation winner used a fully-convolutional-deconvolutional ensemble (Yuan et al., 2017). The classification winner (Matsunaga et al., 2017) used a deep neural network ensemble augmented with additional weakly-labelled data. Diaz (2017) incorporated dermatologist knowledge via auxiliary pattern annotations.

**Dataset.** 2,000 training, 150 validation, and 600 test dermoscopy images from the International Skin Imaging Collaboration archive. Class distribution: melanoma (374 train / 30 val / 117 test), seborrheic keratosis (254 / 42 / 90), benign nevi (1,372 / 78 / 393).

**Validation methodology.** Segmentation evaluated by Jaccard index, Dice, and pixel accuracy; classification by AUC and by specificity at fixed sensitivity points (82%, 89%, 95% — corresponding to dermatologist management thresholds). Bootstrap CIs were not the primary device; rather, side-by-side comparison of 21 segmentation and 23 classification submissions provided a competitive ranking. 593 registrations, 46 finalised submissions.

**Clinical outcome.** Top segmentation Jaccard = 0.765; top classification average AUC = 0.911; with linear-SVM fusion across all submissions average AUC reached 0.926, exceeding any single submission. Five trends emerged: (1) all top entries used CNN ensembles; (2) seborrheic keratosis was easier than melanoma; (3) the best aggregate model was not best in any single class; (4) simple fusion (averaging, linear SVM) outperformed non-linear fusion; (5) collaborative fusions outperformed any individual algorithm.

**Limitations.** Dataset bias: ages, devices, ethnicities, and skin tones were not represented equally. Crucially for Pakistan and South Asia, the ISIC archive is dominated by Fitzpatrick skin types I-III; performance on skin types IV-VI is documented to be substantially worse (Daneshjou et al., 2022). Average-Jaccard segmentation metric obscures the 15-26% of images with clinically unacceptable segmentation. Models generated little interpretable evidence (Codella et al., 2018, sect. 5). Esteva et al. (2017) — the parent dermatologist-level paper — used 129,450 clinical images and an Inception-v3 backbone; it shares the same fundamental skin-tone limitation.

### 4.2.4 COVID-Net — Wang, Lin & Wong (2020)

**Clinical problem.** Three-class classification of frontal CXRs into Normal, non-COVID-19 pneumonia, and COVID-19 viral pneumonia, motivated by RT-PCR's documented sensitivity issues (Fang et al., 2020; Wikramaratna et al., 2020) and the relative accessibility of CXR — especially portable units — in resource-constrained settings.

**Model architecture.** A purpose-built CNN produced via human-machine collaborative design: human-driven prototyping (residual principles, three-class output head, sensitivity/PPV >= 80% constraints) followed by *generative synthesis* (Wong et al., 2018) machine search. The result is a heterogeneous architecture using a novel projection-expansion-projection-extension (PEPX) module (1x1 projection -> 1x1 expansion -> 3x3 depth-wise convolution -> 1x1 projection -> 1x1 extension) with selective long-range connectivity. Parameter count 11.75M, MACs 7.50G — substantially lighter than VGG-19 (20.37M, 89.63G) and ResNet-50 (24.97M, 17.75G).

**Dataset.** COVIDx: 13,975 CXR images from 13,870 patients aggregated from five open repositories — Cohen et al.'s COVID-19 Image Data Collection, Figure 1 COVID-19 dataset, ActualMed, RSNA Pneumonia Detection challenge, and the COVID-19 radiography database. At publication, 358 COVID-19 CXRs from 266 patients.

**Validation methodology.** Hold-out test set with reporting of overall accuracy, per-class sensitivity, and per-class positive predictive value (PPV). Explainability audit via GSInquire (Lin et al., 2019) to verify the model attended to lung regions and not embedded markup or artefacts — an important step given documented "shortcut learning" risks (Geirhos et al., 2020).

**Clinical outcome.** 93.3% overall accuracy (vs ResNet-50 90.6%, VGG-19 83.0%). COVID-19 sensitivity 91.0%, PPV 98.9%. Crucially the explainability audit confirmed lung-region attention rather than spurious cues. Open-sourced model and dataset (github.com/lindawangg/COVID-Net) enabled an avalanche of follow-up work (~30 derivative studies cited within the paper).

**Limitations.** The COVIDx dataset is heterogeneous in source, acquisition device, and patient demographics — Maguolo & Nanni (2021) and DeGrave, Janizek & Lee (2021) subsequently demonstrated that many COVID-19 CXR classifiers (including COVID-Net derivatives) learn dataset-source confounders rather than disease features. The authors themselves describe COVID-Net as "by no means a production-ready solution." Triage tool, not diagnostic device.

### 4.2.5 BRATS Brain Tumour Segmentation — Havaei et al. (2017)

**Clinical problem.** Voxel-wise multi-class segmentation of glioblastomas (both low- and high-grade) in multi-modal MRI into five labels: non-tumour, necrosis, edema, non-enhancing tumour, and enhancing tumour.

**Model architecture.** A *two-pathway CNN* (TwoPathCNN) with a *local* pathway (7x7 then 3x3 receptive fields focused on pixel-level detail) and a *global* pathway (single 13x13 receptive field capturing broader anatomical context). Maxout activations (Goodfellow et al., 2013) and dropout (Srivastava et al., 2014) provide regularisation. The final fully-connected layer is implemented *convolutionally* allowing 40x inference speed-up over patch-by-patch evaluation. Three cascaded variants (InputCascadeCNN, LocalCascadeCNN, MFCascadeCNN) feed a base CNN's output back into a second CNN at varying depths, providing label-context conditioning analogous to one mean-field iteration of a CRF.

**Training innovation: two-phase training.** Phase 1: balanced patch sampling (all classes equiprobable) trains the entire network on a uniform prior, preventing the 98% healthy voxels from dominating. Phase 2: re-train only the output layer on the *true* class frequency distribution, recalibrating output probabilities while preserving the rich representations learned in Phase 1. This is a clean alternative to weighted loss and arguably more principled than simple class weighting.

**Dataset.** BRATS 2013: 30 training brains (20 high-grade + 10 low-grade), 10 high-grade test brains, and a 25-subject leaderboard set (21 HG, 4 LG). Each brain provides four co-registered MRI modalities (T1, T1C, T2, FLAIR) after N4ITK bias correction and per-channel z-normalisation. Also validated on BRATS 2012 (5-fold) and BRATS 2015 (220 HG + 54 LG).

**Validation methodology.** Online BRATS evaluation server reporting per-region Dice, sensitivity, and specificity for three nested tumour regions (complete tumour, core, enhancing). Submission to public leaderboard.

**Clinical outcome.** InputCascadeCNN* achieved BRATS-2013 test Dice = 0.88 / 0.79 / 0.73 (complete / core / enhancing), surpassing the Tustison et al. 2013 challenge winner (0.87 / 0.78 / 0.74) and ranking second overall on the scoreboard at submission. Inference time per brain: 25 seconds to 3 minutes, ~30-200x faster than competing random-forest pipelines (Tustison et al. ~100 min; Meier ~6 min; Reza ~90 min). The fully-convolutional output layer is the speed-up engine.

**Limitations.** 2D slice-by-slice processing ignores 3D context — a limitation Cicek et al. (2016) and Milletari et al. (2016) addressed with 3D U-Net and V-Net. Hand-designed two-pathway architecture is task-specific and does not generalise without re-engineering. BRATS labels were generated by voted aggregation of prior algorithms in 2015 and inherit reader disagreement — particularly at the enhancing-tumour border, where Havaei et al. note ground-truth ambiguity directly limits achievable Dice.

---

## 4.3 Task Taxonomy Covered

The five papers collectively span the three canonical medical-vision tasks across four imaging modalities and four anatomical systems:

| Task type | Paper(s) | Modality | Anatomy |
|---|---|---|---|
| Image-level classification (multi-label) | CheXNet (Rajpurkar et al., 2017) | X-ray (2D, grayscale) | Thorax |
| Image-level classification (3-class) | COVID-Net (Wang et al., 2020); ISIC 2017 Part 3 (Codella et al., 2018) | X-ray; dermoscopy (RGB) | Thorax; skin |
| Semantic segmentation (binary) | U-Net (Ronneberger et al., 2015); ISIC 2017 Part 1 (Codella et al., 2018) | EM, light microscopy, dermoscopy | Cells / lesions |
| Semantic segmentation (multi-class) | BRATS CNN (Havaei et al., 2017); U-Net (cell-class variant) | MRI (4-channel) | Brain |
| Localised feature detection (weak) | ISIC 2017 Part 2 (Codella et al., 2018); CheXNet CAM heatmaps | Dermoscopy; CXR | Skin; thorax |
| Detection (bounding-box) | *not directly addressed* | — | — |

Notable omissions from this five-paper sample (but relevant to the wider thesis) include 3D volumetric CT classification (DeepLung, Liao et al., 2019), retinal fundus classification (Gulshan et al., 2016 — diabetic retinopathy), and digital pathology whole-slide analysis (Campanella et al., 2019). Detection — formally producing bounding boxes — is approached only via class activation maps (CAMs, Zhou et al., 2016) in CheXNet and superpixel-wise classification in ISIC Part 2.

---

## 4.4 Methodological Themes

Five training and design themes recur across all five papers and form the methodological canon of the 2015-2020 medical-CNN era.

**(1) Transfer learning from ImageNet.** CheXNet (Rajpurkar et al., 2017) initialises a 121-layer DenseNet with ImageNet weights — without which optimisation is "intractable." COVID-Net (Wang et al., 2020) likewise pretrains on ImageNet before fine-tuning on COVIDx. U-Net does *not* use ImageNet pretraining (its inputs are grayscale microscopy, distant from natural images), but compensates with extreme data augmentation. The empirical question of when ImageNet helps versus hurts in the medical domain was settled by Raghu et al. (2019), who found that ImageNet pretraining accelerates convergence but rarely improves final test performance on medical tasks where the source/target distribution gap is large.

**(2) Aggressive data augmentation.** U-Net's contribution is partly the explicit *elastic deformation* augmentation strategy: random displacement vectors on a 3x3 grid with sigma = 10 pixels, bicubically interpolated to per-pixel displacements. This produces tissue-realistic deformations and is "the key concept to train a segmentation network with very few annotated images" (Ronneberger et al., 2015, sect. 3.1). CheXNet uses horizontal flipping. COVID-Net adds translation, rotation, horizontal flip, zoom, and intensity shift. The ISIC top entries used aggressive colour augmentations to combat dermatoscope-device bias.

**(3) Class imbalance handling.** Three distinct strategies appear:

- *Weighted binary cross-entropy.* CheXNet (Rajpurkar et al., 2017) weights positive and negative classes by the inverse of their frequency in the training set: w+ = |N|/(|P|+|N|), w- = |P|/(|P|+|N|).
- *Pixel-weight maps.* U-Net (Ronneberger et al., 2015) pre-computes a per-pixel weight map w(x) = wc(x) + w0 * exp(-(d1(x)+d2(x))^2 / 2*sigma^2) that both balances class frequencies (wc) *and* up-weights the narrow background separating touching cells (the exponential term, with w0 = 10, sigma ~ 5 pixels). This trick is critical for separating instance boundaries.
- *Two-phase training.* Havaei et al. (2017) trains on balanced patches in Phase 1 then re-trains only the output layer on the natural class distribution. Effectively learns features uniformly then re-calibrates the prior.
- *Batch re-balancing.* COVID-Net uses a sampling strategy that promotes uniform infection-type distribution within each mini-batch (Wang et al., 2020, sect. 3.5).

**(4) Metric choice — AUC vs accuracy vs Dice.** None of the five papers reports raw accuracy as the primary metric; this is itself a discipline lesson. CheXNet reports F1 (binary) and AUROC (multi-label). COVID-Net reports per-class sensitivity and PPV (more clinically actionable than accuracy in a triage context). ISIC reports AUC plus specificity at fixed sensitivity points matching dermatologist operating curves. U-Net reports warping/Rand/pixel error plus IoU. Havaei et al. reports Dice (= F1), sensitivity, and specificity per anatomical region. The choice of metric is a clinical decision, not a machine-learning one — a point made forcefully by Reinke et al. (2024) and one the thesis should foreground when comparing ViTs to CNNs in Chapter 6.

**(5) Architectural innovation under data scarcity.** Four of five papers introduce a custom architectural element: U-Net's skip-connection encoder-decoder; Havaei et al.'s two-pathway CNN with local + global receptive fields; COVID-Net's PEPX module; CheXNet's choice of DenseNet (gradient-flow efficiency in deep networks). Only the ISIC challenge participants use ensembles of off-the-shelf backbones. The trend is *task-aware architecture design*, not pure scaling — a stark contrast to ViT-era papers (Dosovitskiy et al., 2021; Liu et al., 2021) which rely on scale + pretraining and reduce architecture engineering.

---

## 4.5 Clinical Validation Quality

Across the five papers, *machine-learning-grade validation* is uniformly strong (held-out test sets, patient-disjoint splits, public leaderboards, bootstrap CIs) but *clinical-grade validation* is uneven.

| Validation dimension | CheXNet | U-Net | ISIC 2017 | COVID-Net | BRATS CNN |
|---|---|---|---|---|---|
| Patient-disjoint split | Yes | N/A (challenge split) | Challenge split | Yes | Challenge split |
| External test cohort | No | No (single competition) | No (ISIC archive only) | Heterogeneous source aggregation, not external prospective | No |
| Reader study | Yes (4 radiologists, 420 images) | No | Implicit (dermatologist threshold benchmarks) | No | No |
| Prospective deployment | No | No | No | No | No |
| Regulatory clearance | No (research) | No (research) | No (research) | No (research) | No (research) |
| Explainability audit | CAM heatmaps | N/A (output is dense) | Most entries: none | GSInquire audit (lung-region verification) | Filter visualisation only |

Of the five, **CheXNet** has the strongest reader-study component — four practising academic radiologists with 4-28 years experience, statistical comparison with bootstrap CIs. However, all four radiologists are from the same institution (Stanford) and the test set is only 420 images. **COVID-Net** uniquely conducted an explainability audit to verify the model attended to lungs rather than to dataset-source artefacts. **ISIC 2017** benchmarks against dermatologist operating points but does not run a head-to-head reader study within the paper. **U-Net** and **BRATS CNN** validate against challenge leaderboards but not against human readers.

None of the five describes regulatory submission. Subsequent products in this space — Aidoc, Lunit INSIGHT CXR, Caption Health — required FDA 510(k) clearance with substantially larger prospective multi-site evaluations than any reviewed paper offers. The 2017 CONSORT-AI and SPIRIT-AI extensions (Liu et al., 2020) post-date all five papers; none of the reviewed work meets those reporting standards. **For Pakistan-relevant translation, none of the five datasets includes a Pakistani site, and only ChestX-ray14 has any documented South Asian sub-cohort. Generalisation should not be assumed.**

The Esteva et al. (2017) Nature paper — frequently cited as the canonical "dermatologist-level" deep learning result — also has acknowledged validation limitations: post-hoc analyses (Daneshjou et al., 2021; Han et al., 2018) showed substantial performance degradation on dark skin types, on photographs taken with smartphones instead of dermatoscopes, and on out-of-distribution lesion types.

---

## 4.6 Comparison Table

| Paper | Modality | Task | Architecture | Dataset (size) | Primary Metric | Reported Performance | Pakistan-Relevant Disease |
|---|---|---|---|---|---|---|---|
| Rajpurkar et al. (2017) — CheXNet | CXR (2D grayscale) | Multi-label classification (14 thoracic) | DenseNet-121, ImageNet init | ChestX-ray14: 112,120 images, 30,805 patients | AUROC (per class), F1 (pneumonia) | Pneumonia AUROC 0.768; F1 0.435 (radiologist avg 0.387) | **Pneumonia (leading cause of paediatric mortality in Pakistan)** |
| Ronneberger et al. (2015) — U-Net | EM & light microscopy | Binary / multi-class segmentation | Symmetric encoder-decoder, skip connections | ISBI EM: 30 images; PhC-U373: 35; DIC-HeLa: 20 | Warping error, IoU | Warping 0.000353 (rank 1); IoU 0.92 / 0.78 | Foundational architecture — used downstream for **TB segmentation** in Pakistani cohorts |
| Codella et al. (2018) — ISIC 2017 | Dermoscopy (RGB) | Segmentation + feature detection + 3-class classification | Ensembles of FCN / CNN | 2,000 train / 150 val / 600 test | Jaccard, AUC, specificity@sens | Seg Jaccard 0.765; classification AUC 0.911 (fusion 0.926) | Skin-cancer screening (lower absolute incidence in Pakistan but rising) |
| Wang, Lin & Wong (2020) — COVID-Net | CXR (2D grayscale) | 3-class classification (Normal / Pneumonia / COVID-19) | Bespoke CNN with PEPX modules + machine-driven design search | COVIDx: 13,975 images, 358 COVID+ | Accuracy, per-class sensitivity, PPV | 93.3% acc; COVID-19 sens 91.0%, PPV 98.9% | **COVID-19 (Pakistan recorded 1.5M+ cases); CXR most accessible modality in LMIC** |
| Havaei et al. (2017) — BRATS CNN | Multi-modal MRI (T1, T1c, T2, FLAIR) | Multi-class voxel segmentation (5 labels) | Two-pathway CNN + cascaded variants, two-phase training | BRATS 2013: 30 train / 10 test / 25 leaderboard | Dice, sensitivity, specificity per region | InputCascadeCNN* Dice 0.88 / 0.79 / 0.73 (complete / core / enhancing) | Glioma incidence in Pakistan understudied; MRI access limited but Aga Khan, Indus Hospital have capacity |

Two further metrics worth flagging across this table: (i) **dataset size grows exponentially across the five papers** (30 -> 2,000 -> 13,975 -> 30,000 -> 112,120), suggesting that the CNN-era trend was as much about data curation as architecture; (ii) **none of the five released a Pakistan-collected dataset, but four of the five tasks (pneumonia, COVID-19, skin lesions, brain tumour) are clinically active research areas in NED-Karachi-region teaching hospitals** (e.g. Aga Khan University Hospital's chest-radiograph TB work; SIUT's nephrology imaging; Liaquat National Hospital's CT work).

---

## 4.7 Gaps That ViTs Might Address

The CNN-era literature exhibits five structural gaps. Each is a potential locus of ViT (Vision Transformer) advantage and motivates the comparative analysis pursued in subsequent chapters of this thesis.

**(1) Limited long-range receptive field.** Every CNN reviewed here builds large receptive fields by stacking convolutions and pooling — but the *effective* receptive field is empirically much smaller than the theoretical one (Luo et al., 2016). Havaei et al. (2017) explicitly construct a two-pathway architecture precisely because a single 33x33 patch cannot capture both local detail and global anatomical context. CheXNet's pneumonia detection on a 224x224 image is mediated by 121 layers but still principally local in attention. Self-attention in ViTs (Dosovitskiy et al., 2021) provides global context in O(1) layer-depth, computing pairwise token interactions across the entire image at every block — directly addressing the two-pathway motivation. For multi-focal pneumonia, mid-frequency lesions in BRATS, or whole-slide pathology, this is a structural advantage.

**(2) Inductive bias mismatch with multi-modality medical data.** CNN locality and translation-equivariance priors fit natural photographs well but are weaker for multi-modal aligned inputs (the four BRATS MRI channels are not RGB-like; T1 and FLAIR carry physically distinct information). Transformers' permutation-equivariant token mixing imposes weaker priors and learns modality interactions from data — a potential advantage when training data are aligned multi-modal volumes (Hatamizadeh et al., 2022, UNETR/Swin UNETR).

**(3) Weak interpretability beyond CAM-style heatmaps.** CheXNet, COVID-Net, and BRATS CNN all rely on post-hoc CAM, Grad-CAM, or GSInquire-style explanations. These are coarse, often unfaithful, and have been criticised as confirmatory rather than diagnostic (Adebayo et al., 2018). Attention maps in ViTs are an *intrinsic* artefact of the architecture and (when handled with care — Abnar & Zuidema, 2020) provide more principled localisation. Whether they are *clinically* better remains open and is precisely the empirical question this thesis aims to address.

**(4) Data-efficiency cliff at small N.** ViTs were initially criticised for requiring vast pretraining datasets (JFT-300M in the original ViT). The medical-imaging community correctly noted this is incompatible with the BRATS-style 30-volume problem. Subsequent work — DeiT (Touvron et al., 2021), MAE (He et al., 2022), and especially self-supervised medical-imaging pretraining (DINOv2 medical adaptations, RAD-DINO, MedSAM) — has substantially closed this gap. The question for Chapter 6 is whether, *given modern pretraining*, ViTs equal or exceed CNN performance on small-N clinical datasets like BRATS 2013 or the COVIDx initial release.

**(5) Brittleness to dataset shortcuts and domain shift.** The COVID-Net story is instructive: high in-distribution accuracy followed by demonstrated source-confounder leakage (Maguolo & Nanni, 2021; DeGrave et al., 2021). The Esteva et al. (2017) and ISIC story is similar: in-distribution dermatologist-level performance, out-of-distribution skin-tone collapse (Daneshjou et al., 2022). The CNN literature handles this only weakly — explicit augmentation, occasional explainability audits, and rare external validation. Self-supervised pretraining at scale (with domain-diverse data) is one of the more promising mitigations and is tractable with ViT architectures. The thesis should explicitly evaluate **out-of-distribution robustness** as a comparison axis, not only in-distribution AUROC, especially for the Pakistan-deployment scenario where source-hospital characteristics will differ from training data.

**(6) Pakistan-specific deployment gap.** No reviewed paper trained on Pakistani-origin data; none reported Fitzpatrick IV-VI sub-cohort performance (relevant for ISIC and dermatology generally); none reported pulmonary tuberculosis as a target class despite TB being Pakistan's most pressing chest-imaging diagnostic challenge (Lakhani & Sundaram, 2017, cited within CheXNet, do address TB on a different dataset). A Masters thesis output at NED University should explicitly position any ViT/CNN benchmark against the *Pakistan deployment scenario*: small local datasets, prevalence of TB and dengue (the latter not addressed at all in this literature), multi-site acquisition heterogeneity, and absence of board-certified sub-specialty radiologists in district hospitals.

In sum, the CNN-era papers reviewed here are landmark demonstrations that deep learning *can* match or exceed human readers on narrow tasks under favourable conditions. They are not, however, the end of the story — and each named gap motivates a specific ViT comparison that subsequent chapters will execute.

---

## Bibliography

Abnar, S. & Zuidema, W. (2020). Quantifying attention flow in transformers. *ACL 2020*.

Adebayo, J. et al. (2018). Sanity checks for saliency maps. *NeurIPS 2018*.

Cicek, O. et al. (2016). 3D U-Net: learning dense volumetric segmentation from sparse annotation. *MICCAI 2016*.

Codella, N. C. F., Gutman, D., Celebi, M. E., Helba, B., Marchetti, M. A., Dusza, S. W., Kalloo, A., Liopyris, K., Mishra, N., Kittler, H. & Halpern, A. (2018). Skin Lesion Analysis Toward Melanoma Detection: A Challenge at the 2017 International Symposium on Biomedical Imaging (ISBI), Hosted by the International Skin Imaging Collaboration (ISIC). *ISBI 2018*. arXiv:1710.05006.

Daneshjou, R. et al. (2022). Disparities in dermatology AI performance on a diverse, curated clinical image set. *Science Advances*, 8(31).

DeGrave, A. J., Janizek, J. D. & Lee, S.-I. (2021). AI for radiographic COVID-19 detection selects shortcuts over signal. *Nature Machine Intelligence*, 3, 610-619.

Deng, J. et al. (2009). ImageNet: a large-scale hierarchical image database. *CVPR 2009*.

Dosovitskiy, A. et al. (2021). An image is worth 16x16 words: Transformers for image recognition at scale. *ICLR 2021*.

Esteva, A., Kuprel, B., Novoa, R. A., Ko, J., Swetter, S. M., Blau, H. M. & Thrun, S. (2017). Dermatologist-level classification of skin cancer with deep neural networks. *Nature*, 542(7639), 115-118.

Fang, Y. et al. (2020). Sensitivity of chest CT for COVID-19: comparison to RT-PCR. *Radiology*, 200432.

Geirhos, R. et al. (2020). Shortcut learning in deep neural networks. *Nature Machine Intelligence*, 2, 665-673.

Goodfellow, I. J. et al. (2013). Maxout networks. *ICML 2013*.

Gulshan, V. et al. (2016). Development and validation of a deep learning algorithm for detection of diabetic retinopathy in retinal fundus photographs. *JAMA*, 316(22), 2402-2410.

Hatamizadeh, A. et al. (2022). UNETR: Transformers for 3D medical image segmentation. *WACV 2022*.

Havaei, M., Davy, A., Warde-Farley, D., Biard, A., Courville, A., Bengio, Y., Pal, C., Jodoin, P.-M. & Larochelle, H. (2017). Brain tumor segmentation with deep neural networks. *Medical Image Analysis*, 35, 18-31. arXiv:1505.03540.

He, K. et al. (2022). Masked autoencoders are scalable vision learners. *CVPR 2022*.

Huang, G., Liu, Z., Weinberger, K. Q. & van der Maaten, L. (2017). Densely connected convolutional networks. *CVPR 2017*.

Krizhevsky, A., Sutskever, I. & Hinton, G. E. (2012). ImageNet classification with deep convolutional neural networks. *NeurIPS 2012*.

Lakhani, P. & Sundaram, B. (2017). Deep learning at chest radiography: automated classification of pulmonary tuberculosis by using convolutional neural networks. *Radiology*, 284(2), 574-582.

Lin, Z. Q. et al. (2019). Do explanations reflect decisions? A machine-centric strategy to quantify the performance of explainability algorithms. arXiv:1910.07387.

Liu, X. et al. (2020). Reporting guidelines for clinical trial reports for interventions involving artificial intelligence: the CONSORT-AI extension. *Nature Medicine*, 26, 1364-1374.

Luo, W., Li, Y., Urtasun, R. & Zemel, R. (2016). Understanding the effective receptive field in deep convolutional neural networks. *NeurIPS 2016*.

Maguolo, G. & Nanni, L. (2021). A critic evaluation of methods for COVID-19 automatic detection from X-ray images. *Information Fusion*, 76, 1-7.

Milletari, F., Navab, N. & Ahmadi, S.-A. (2016). V-Net: fully convolutional neural networks for volumetric medical image segmentation. *3DV 2016*.

Oakden-Rayner, L. (2019). Exploring large-scale public medical image datasets. *Academic Radiology*, 27(1), 106-112.

Raghu, M., Zhang, C., Kleinberg, J. & Bengio, S. (2019). Transfusion: understanding transfer learning for medical imaging. *NeurIPS 2019*.

Rajpurkar, P., Irvin, J., Zhu, K., Yang, B., Mehta, H., Duan, T., Ding, D., Bagul, A., Ball, R. L., Langlotz, C., Shpanskaya, K., Lungren, M. P. & Ng, A. Y. (2017). CheXNet: Radiologist-level pneumonia detection on chest X-rays with deep learning. arXiv:1711.05225.

Reinke, A. et al. (2024). Understanding metric-related pitfalls in image analysis validation. *Nature Methods*, 21, 182-194.

Ronneberger, O., Fischer, P. & Brox, T. (2015). U-Net: Convolutional networks for biomedical image segmentation. *MICCAI 2015*. arXiv:1505.04597.

Srivastava, N. et al. (2014). Dropout: a simple way to prevent neural networks from overfitting. *JMLR*, 15, 1929-1958.

Touvron, H. et al. (2021). Training data-efficient image transformers & distillation through attention (DeiT). *ICML 2021*.

UNICEF (2023). *Pneumonia in children: country profiles.* UNICEF Data.

Wang, L., Lin, Z. Q. & Wong, A. (2020). COVID-Net: A tailored deep convolutional neural network design for detection of COVID-19 cases from chest X-ray images. *Scientific Reports*, 10, 19549. arXiv:2003.09871.

Wang, X., Peng, Y., Lu, L., Lu, Z., Bagheri, M. & Summers, R. M. (2017). ChestX-ray8: Hospital-scale chest X-ray database and benchmarks on weakly-supervised classification and localization of common thorax diseases. *CVPR 2017*.

WHO (2023). *Global Tuberculosis Report 2023.* World Health Organization, Geneva.

Wikramaratna, P. S., Paton, R. S., Ghafari, M. & Lourenco, J. (2020). Estimating the false-negative test probability of SARS-CoV-2 by RT-PCR. *Eurosurveillance*, 25(50).

Wong, A., Shafiee, M. J., Chwyl, B. & Li, F. (2018). FermiNets: learning generative machines to generate efficient neural networks via generative synthesis. arXiv:1809.05989.

Yao, L. et al. (2017). Learning to diagnose from scratch by exploiting dependencies among labels. arXiv:1710.10501.

Zhou, B., Khosla, A., Lapedriza, A., Oliva, A. & Torralba, A. (2016). Learning deep features for discriminative localization. *CVPR 2016*.
