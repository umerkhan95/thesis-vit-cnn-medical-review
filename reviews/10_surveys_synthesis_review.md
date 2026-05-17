# Chapter 10: Synthesis — What Prior Surveys Tell Us About ViT vs CNN

*Masters Thesis — Department of Computer & Information Systems Engineering, NED University of Engineering and Technology, Karachi, Pakistan*

---

## 10.1 Overview of Existing Surveys

A useful synthesis of the Vision Transformer (ViT) versus Convolutional Neural Network (CNN) debate for medical image classification must begin by locating each of the five reference surveys on a two-dimensional map: (i) generality of architecture (general deep learning / general vision / vision transformers / medical transformers / mechanistic comparison) and (ii) domain specificity (general computer vision vs. medical imaging). Table 10.1 summarises this taxonomy.

**Table 10.1 — Scope, focus, and gaps of the five reference surveys.**

| # | Survey | Year | Scope | Strengths | Gaps relevant to this thesis |
|---|--------|------|-------|-----------|------------------------------|
| 1 | Shamshad *et al.* — "Transformers in Medical Imaging: A Survey" | 2023 | ViTs for *all* medical imaging tasks (segmentation, classification, detection, reconstruction, registration, synthesis, report generation) | Most comprehensive medical-ViT taxonomy; 125+ ViT papers indexed; explicit ViT vs CNN dice/AUC tables on BTCV, BraTS, APTOS, ISIC | Classification chapter (§4) is short relative to segmentation (§3); no controlled head-to-head protocol; no compute/carbon analysis; pre-2022 papers only |
| 2 | Henry *et al.* — "Vision Transformers in Medical Imaging: A Review" | 2022 | ViTs in classification / segmentation / registration / reconstruction | Useful taxonomy of *pure ViT*, *ConvNet-like-Transformer*, *Transformer-like-ConvNet*, *Hybrid* (Table 2); modality × organ matrix | Largely descriptive; few quantitative comparisons; no discussion of robustness, calibration, or clinical validation |
| 3 | Litjens *et al.* — "A Survey on Deep Learning in Medical Image Analysis" | 2017 | CNN-era deep learning across all medical imaging | The canonical *CNN baseline* survey — 308 papers, every imaging modality, every task; identifies foundational challenges (class imbalance, label noise, 3D, multi-modal, interpretability) | Pre-Transformer (no ViT discussion); some architectural recommendations now superseded; pre-foundation-model era |
| 4 | Raghu *et al.* — "Do Vision Transformers See Like CNNs?" | 2021 | Mechanistic comparison of ViT vs ResNet on ImageNet/JFT-300M | The *only* mechanistic representation-similarity study; CKA layer-wise analysis; effective receptive fields; skip-connection ablations; data-scale sensitivity | Natural images only (JFT-300M, ImageNet) — does not transfer trivially to medical regime; no segmentation; no calibration analysis |
| 5 | Khan *et al.* — "Transformers in Vision: A Survey" | 2021 | All Transformer variants in computer vision | Taxonomy of self-attention families (single-head, multi-head, uniform-scale, multi-scale, hybrid, self-supervised); ImageNet benchmark table comparing 28+ ViT/CNN variants by params/GFLOPs/Top-1 | Natural images only; no medical-specific guidance; no calibration / robustness for clinical deployment |

The five surveys are complementary rather than redundant. Litjens (2017) establishes the *CNN baseline assumptions* the medical imaging community had internalised before Dosovitskiy *et al.* (2020). Khan (2021) and Raghu (2021) together provide the *natural-image* answer — what general-purpose vision research can tell us about ViT vs CNN. Henry (2022) and Shamshad (2023) port that conversation into the *medical* domain. None of the five surveys runs a controlled head-to-head experimental comparison under a standardised protocol on a fixed set of medical benchmarks; none provides a unified compute/carbon/clinical-validation analysis. That is the gap this thesis targets (§10.6, §10.7).

---

## 10.2 Per-Survey Key Findings

### 10.2.1 Shamshad *et al.* 2023 (Transformers in Medical Imaging: A Survey)

1. **ViTs dominate segmentation, with hybrids leading.** Of the 50+ segmentation works reviewed (Shamshad §3, Table 3), the majority are *hybrid* CNN–Transformer designs (TransUNet, nnFormer, Swin-UNet, UNETR, Swin UNETR, CoTr). On the BTCV multi-organ benchmark, Swin UNETR achieves a 13 % Dice improvement over SETR (Shamshad Fig. 12) — but it does so by combining a Swin encoder with a *CNN decoder*. Pure ViTs (SETR, TransBTS) underperform hybrids consistently.
2. **For classification, ViTs match CNNs only with pre-training; without it they lose to ResNet50 on small medical sets.** Shamshad reproduces (Table 5, from Matsoukas *et al.* 2021) that on APTOS-2019 and ISIC-2019, *randomly initialised* DeiT-S underperforms randomly initialised ResNet50 by 16 percentage points kappa (0.687 vs 0.849 on APTOS). With ImageNet supervised pre-training, the gap closes (0.896 vs 0.893). With DINO self-supervised pre-training, ViTs slightly *exceed* CNNs (0.896 vs 0.894).
3. **The five open problems Shamshad explicitly flags (§11):** (i) pre-training data scarcity in medical domain, (ii) interpretability — "self-attention should naturally support interpretability but is still in its infancy for ViTs", (iii) adversarial robustness — ViTs on natural images are more robust, but no medical-domain study existed at time of writing, (iv) edge deployment / efficient ViTs, (v) federated / decentralised training under privacy constraints.
4. **Survey tables are heterogeneous and not directly comparable.** Shamshad (Table 4) lists 25 classification papers using different datasets, metrics (accuracy / AUC / F1 / kappa), and train-test splits. The survey itself concludes that the absence of standardised protocols makes a quantitative ViT-vs-CNN conclusion impossible from the literature alone (§4.4 "Discussion").

### 10.2.2 Henry *et al.* 2022 (Vision Transformers in Medical Imaging: A Review)

1. **The hybrid taxonomy is the practical organising principle.** Henry (§2.5) splits the literature into three groups — *ConvNet-like-Transformer* (DeiT, Swin, PVT — transformers borrowing CNN priors), *Transformer-like-ConvNet* (CoT, BoTNet, ConvNeXt — CNNs borrowing attention), and *Transformer-ConvNet hybrids* (CvT, Mobile-Former, Conformer, CoAtNet, ConViT — explicit combinations). All three categories outperform the pure ViT in the small-medical-data regime.
2. **ViTs benefit *more* from transfer learning than CNNs.** Henry cites Caron *et al.* 2021 and Raghu *et al.* 2019/2021 to argue that the inductive-bias gap between ViTs and CNNs translates directly into a *bigger* benefit from pre-training for ViTs. This is reinforced empirically in Shamshad's Table 5.
3. **ImageNet pre-training is sub-optimal across modalities.** Henry (§3.1) notes Hosseinzadeh-Taher *et al.* 2021 finding that standard ImageNet weights are not efficient feature extractors for medical imaging tasks across either CNN or ViT architectures, motivating domain-specific pre-training (CT-pretrained, X-ray-pretrained).
4. **Per-modality summary tables (Henry Tables 2, 3) show a recurring pattern.** For 2D pathology, retinal fundus, and chest X-ray, hybrid models dominate; for 3D CT and MRI (Alzheimer's, brain tumor, lung) Swin-based hybrids (M3T, Swin UNETR, CTNet) win. Pure ViTs win only when explicitly self-supervised or knowledge-distilled (HIPT, DeiT-distilled).

### 10.2.3 Litjens *et al.* 2017 (Deep Learning in Medical Image Analysis)

1. **CNNs are the de facto baseline for every medical imaging task.** From 308 papers indexed, 242 published in 2016/2017, the overwhelming majority are CNN-based. Modality breakdown (Litjens Fig. 1): MRI ~85 papers, microscopy ~65, CT ~55, ultrasound ~25, X-ray ~25, mammography ~20. Application breakdown: pathology ~70, brain ~60, lung ~40, abdomen ~30. This sets the *baseline* against which all subsequent ViT work must justify itself.
2. **Architecture is not the dominant determinant of success.** Litjens §5 ("Key aspects of successful deep learning methods") explicitly concludes: *"the exact architecture is not the most important determinant in getting a good solution"* — citing Kaggle Diabetic Retinopathy Challenge entries that used identical CNN backbones but had wildly varying results. Data pre-processing (stain normalisation in CAMELYON16: AUC 0.92 → 0.99), augmentation strategy (elastic deformations in U-Net), task-specific architecture modifications (multi-view, multi-scale), and incorporation of expert knowledge dominate.
3. **The unique medical challenges remain unsolved.** Litjens §5 ("Unique challenges in medical image analysis") lists: limited *labelled* (not raw) data — PACS systems hold millions of images but annotations are the bottleneck; label noise from inter-rater disagreement (LIDC-IDRI nodule annotations: 3× more nodules if any one of four radiologists agreed than if all four agreed); class imbalance (most mammograms are normal); within-class heterogeneity (the "normal" class is often a mixture of benign findings); 3D / multi-channel / anisotropic voxel handling; integration of non-imaging clinical data (patient history, demographics).
4. **Interpretability and uncertainty quantification are flagged as deployment blockers.** Litjens §5 ("Outlook") highlights that deep networks are "black boxes" with "serious legal consequences" in medicine. Bayesian uncertainty quantification (Kendall & Gal 2017) and deconvolutional visualisation (Zeiler & Fergus 2014, guided back-prop, deep Taylor decomposition) are listed as necessary preconditions for clinical acceptance — and the field has not solved them. This problem persists into the ViT era (Shamshad §11.2).

### 10.2.4 Raghu *et al.* 2021 (Do Vision Transformers See Like CNNs?)

(Full mechanistic treatment in §10.3 below; key findings summarised here.)

1. **ViT internal representations are far more uniform across depth than ResNet's.** Layer-pair CKA heatmaps (Raghu Fig. 1) show ViT-L/16 and ViT-H/14 have grid-like uniform similarity between all layer pairs, while ResNet50 and ResNet152 show clear lower/higher stage segregation.
2. **ViTs aggregate global information from the *first* layer.** Mean attention distance plots (Raghu Fig. 3) show that even in the lowest ViT block, a mix of *local* (small mean-distance) and *global* (~120-pixel mean-distance) attention heads coexist. ResNets are hardcoded to attend locally at the bottom — they cannot replicate this without explicit non-local blocks. Lower ResNet layers are most similar to ViT *local* attention heads only (Raghu Fig. 5).
3. **The early-layer local attention is essential for performance, but is only learned at scale.** Trained on ImageNet alone (no JFT-300M pre-training), the lowest ViT layers fail to learn local attention (Raghu Fig. 4) — and the model underperforms. CNNs encode this locality as inductive bias for free; ViTs must learn it from data, and learning it requires hundreds of millions of pre-training examples.
4. **Skip connections are *more* influential in ViTs than in ResNets.** Removing a single ViT skip-connection at block *i* partitions the representation space into pre-i and post-i halves with very low similarity (Raghu Fig. 8) and drops performance by ~4 %. Skip connections in ViT carry the CLS token in the lower half of the network and *flip* to carrying spatial tokens in the upper half (Raghu Fig. 7). This is a representational property CNNs do not have.
5. **ViT preserves input spatial localisation in upper layers; ResNet does not.** Token-vs-patch CKA (Raghu Fig. 9) shows ViT upper-layer tokens still strongly correspond to their input patch, while ResNet "tokens" at the final layer become spatially diffuse. This is a positive property for detection/segmentation transfer.
6. **Dataset scale matters disproportionately for higher layers and larger models.** With only 10 % of JFT-300M, lower-layer representations remain stable, but higher-layer representations degrade — and the gap is wider for ViT-L/16 than ViT-B/16 (Raghu Fig. 12). On linear probes, ViT-L/16 pre-trained on JFT outperforms the same model pre-trained only on ImageNet by ~30 % top-1 (Raghu Fig. 13).

### 10.2.5 Khan *et al.* 2021 (Transformers in Vision: A Survey)

1. **Self-attention is strictly more expressive than convolution (with enough parameters).** Khan §2 cites Cordonnier *et al.* 2019: multi-head self-attention *can* compute any convolution as a special case. ViTs trade inductive bias for flexibility — paid for in data and compute.
2. **The DeiT / token-labelling / T2T / CCT line of work narrows the data-efficiency gap.** Khan §3.2 catalogues data-efficient ViTs that approach CNN performance from ImageNet-only training: DeiT (83.1 %), T2T-ViT (81.5 %), CCT (CIFAR-10 from scratch at 95 %). These are the most defensible candidates for low-data medical regimes.
3. **Khan's Table 3 ImageNet benchmark gives the comparative parameter / FLOP / Top-1 view.** Among models trained from scratch on ImageNet at 224×224 (no extra data), CNN ResNet152 reaches 78.3 % with 60M params / 11.6 GFLOPs; pure ViT-B/16 reaches 79.8 % with 86.6 M / 17.6 GFLOPs; Swin-B reaches 83.3 % at 88 M / 15.4 GFLOPs; the hybrid CaiT-S-36 reaches 82.7 % at 32 M / 9.4 GFLOPs. Hybrids are Pareto-dominant.
4. **The five open challenges Khan flags (§4):** (i) high computational cost (BERT-base: 1.89 peta-flop days; GPT-3: 3640 peta-flop days, ~$4.6 M training cost), (ii) large data requirements — ViTs need hundreds of millions of images to outperform CNNs from scratch, (iii) need for vision-tailored Transformer designs (rather than copy-paste from NLP), (iv) Neural Architecture Search for ViTs is under-explored, (v) interpretability — attention rollout (Abnar & Zuiderveld 2020), attention flow, and relevancy propagation (Chefer *et al.*) are nascent.

---

## 10.3 The Raghu *et al.* 2021 Mechanistic Story

Raghu *et al.* is the mechanistic backbone of this thesis: it is the only one of the five surveys that goes *underneath* the leaderboard and shows *why* ViTs and CNNs differ — and those mechanisms, not the leaderboard numbers, predict transfer behaviour to medical imaging.

**Representation similarity (Centered Kernel Alignment, CKA).** CKA between every pair of layers reveals two qualitatively different topologies. ResNets have a *staged* structure: lower layers compute features that have low similarity to upper-layer features, with a clear stage boundary around block 80–100 of a ResNet152. ViTs, in contrast, have a *uniform* structure: every pair of layers has moderate-to-high similarity. The cross-model comparison (Raghu Fig. 2) is striking — the *first quarter* of ViT layers already corresponds to the *first half* of ResNet50's layers. Equivalently, the ViT does in 6 layers what the ResNet needs 30 layers to do.

**Mean attention distance and the local-global trade-off.** Each ViT attention head can be characterised by the average pixel distance between query position and attended position, weighted by attention magnitude. Plotting this distance across heads and blocks (Raghu Fig. 3) shows that even in encoder block 0 (the input layer), ViT-L/16 has heads with mean distance ~10–20 pixels (local) coexisting with heads at ~120 pixels (global, covering the whole 224 × 224 image). By block 22, *all* heads are at ~120 pixels — globally pooling. ResNets are forbidden this early global access by construction: a 3×3 conv at the input sees a 3×3 region; effective receptive field grows gradually over depth (Raghu Fig. 6: ResNet-50 initial conv → block 16 grows from a 1-pixel dot to a ~50-pixel blob; ViT-B/32 jumps from a small dot at attention-1 to a large diffuse global field by attention-9).

**The role of data scale.** The same ViT-L/16, trained only on ImageNet-1K rather than JFT-300M, *fails to learn local attention at the bottom* (Raghu Fig. 4). The heads collapse to all-global, and the model underperforms. This is the central data-efficiency mechanism: *CNNs encode locality as an architectural prior; ViTs must learn it from data; learning it requires very large pretraining sets.* Medical datasets — even the largest curated ones (CheXpert ~224K, MIMIC-CXR ~377K, NIH ChestX-ray14 ~112K) — are 1000× smaller than JFT-300M and far below the threshold at which Raghu shows ViTs learn local attention from scratch.

**Skip connections — the load-bearing component.** Ratios of representation norms across the skip and the "long branch" (Raghu Fig. 7) reveal a phase transition: in the first half of the ViT, the CLS token (token 0) is propagated almost entirely by the skip connection (high norm ratio), while the spatial tokens are updated by the long branch. In the second half, this *reverses*. Ablating a single skip-connection block (Raghu Fig. 8) cleaves the CKA heatmap into two near-disconnected halves and costs ~4 % accuracy. The corresponding ResNet skip-connection ablation has a smaller effect. *Skip connections are doing more work in ViTs than they do in ResNets.* For medical imaging this matters in two ways: (i) gradient flow during fine-tuning on small datasets is more sensitive in ViTs, and (ii) layer-wise learning-rate decay (LLRD) and stochastic depth — which interact with skip propagation — become non-optional hyperparameters.

**Spatial localisation and detection/segmentation transfer.** Raghu §7 shows that ViT tokens at the *final* layer still correspond strongly to their input patch — they preserve spatial location. Replacing the CLS token with global average pooling (GAP) destroys this property (Raghu Fig. 10). ResNet's final-layer "tokens" are spatially diffuse — they have been pooled. For dense prediction tasks (segmentation, lesion localisation), ViT-with-CLS-token is mechanistically the better backbone — which explains why Swin UNETR and UNETR work as well as they do.

**Implication for medical imaging.** Raghu's mechanistic findings yield a precise prediction: *for medical classification with small labelled data and no large medical pretraining corpus, ViTs will underperform CNNs; with large in-domain pretraining (e.g., DINO on millions of unlabelled CXRs), the inductive-bias gap closes; for tasks demanding spatial preservation (segmentation, detection), hybrids that combine CNN locality with ViT global aggregation should dominate.* All three predictions are borne out in the medical literature (Shamshad Table 5, Henry §3.1, Litjens §5).

---

## 10.4 Synthesis — Where CNNs Win, Where ViTs Win, Where Hybrids Win

Triangulating findings from the five surveys yields a decision matrix (Table 10.2) for choosing between CNN, pure ViT, and hybrid architectures in medical image classification.

**Table 10.2 — Decision matrix: when to use CNN vs ViT vs hybrid for medical image classification.**

| Axis | CNN preferred when… | Pure ViT preferred when… | Hybrid preferred when… |
|------|---------------------|--------------------------|-------------------------|
| **Labelled data size** | < 10 K labels, no in-domain pretraining (Raghu Fig. 4; Shamshad Table 5 row 1) | > 100 K labels *or* large unlabelled corpus available for DINO/MAE/SimCLR pretraining (Shamshad Table 5 row 3) | 10 K – 100 K labels — the typical medical regime (Henry §3.1; Shamshad §4) |
| **Spatial resolution** | Small/medium 2D (≤ 512²) | Large 2D with strong pretraining | High-resolution / whole-slide / 3D volumetric (HIPT, Swin UNETR, M3T) |
| **Need for global context** | Localised lesion, small ROI (LIDC nodules, dermoscopy lesions) | Diffuse / multi-focal disease (pneumonia patterns, retinal grading) (Raghu §5; Shamshad §4.3) | Anatomy-aware tasks where both local texture and global organ context matter (cardiac, brain tumour, Alzheimer's) (Henry Table 2) |
| **Compute budget** | Low-resource clinic / edge device (Litjens 2017 still relevant; Shamshad §11.4 flags this) | Available large GPU / cloud, model can be pre-trained once and amortised | When CNN encoder reuse is possible (TransUNet, COTR) |
| **Interpretability requirement** | Grad-CAM is mature on CNNs (Litjens §5) | Attention maps offer interpretability *if* relevancy propagation is implemented (Khan §4.5; Chefer *et al.* 2021) | Hybrids inherit Grad-CAM on the CNN portion + attention on the ViT portion (Shamshad §11.2) |
| **Robustness to distribution shift** | Brittle to texture/stain shifts (CAMELYON16 cross-institution) — but well-understood failure modes | More robust to occlusion/perturbation on natural images (Naseer *et al.* 2021; Shamshad §11.3); medical-domain robustness still under-tested | Hybrid robustness inherits from both — under-studied |
| **3D / volumetric** | 3D CNNs (V-Net, 3D U-Net) remain strong baselines (Litjens §3.3) | UNETR / Swin UNETR pure transformers (Shamshad Table 2) | nnFormer, M3T, TransBTS — strongest on BraTS, MSD, BTCV |

The bottom line — repeated across Henry §3, Shamshad §3.2 / §4, and consistent with Khan's Table 3 — is that *hybrids dominate the Pareto frontier in medical imaging today.* Pure ViTs win only in two regimes: very large unlabelled in-domain pretraining (DINO on WSI patches, MAE on millions of CXRs) for classification, and 3D volumetric segmentation with Swin-shifted-window attention. CNNs remain the default for small-data classification, low-resource deployment, and any task where Litjens-era pre-processing dominance still applies (stain normalisation, augmentation strategy).

---

## 10.5 Open Research Problems Highlighted by Surveys

The five surveys converge on five families of open problems. Each is discussed in turn.

### 10.5.1 Interpretability

Litjens 2017 §5 ("Outlook") identifies the "black-box" objection as a deployment blocker. Khan 2021 §4.5 reports that attention rollout (Abnar & Zuiderveld 2020), attention flow, and class-specific relevancy propagation (Chefer *et al.* 2021) are nascent and not yet satisfactory. Shamshad 2023 §11.2 concludes: *"Although the success of transformers has been empirically established in an impressive number of medical imaging applications, it has so far eluded a satisfactory interpretation."* The mechanistic asymmetry uncovered by Raghu — that attention scores get *inter-mixed* across layers via skip connections — makes single-layer attention visualisation unreliable. The gap: a principled, faithful, layer-aware attribution method validated against radiologist gaze data in medical imaging.

### 10.5.2 Robustness to Distribution Shift

Shamshad §11.3 flags that ViTs on natural images are *more* robust to adversarial and natural perturbations than CNNs (Naseer *et al.* 2021: ViTs retain ~60 % top-1 on ImageNet with 80 % occlusion), but *no medical-domain study* validated this at time of writing. Litjens §5 documents distribution shift in medical imaging as ubiquitous: scanner vendor drift (Philips vs Siemens CT), institutional protocol differences, demographic shift (Pakistani patient population vs MIMIC-CXR US population — directly relevant to NED University thesis context). The gap: paired CNN vs ViT vs hybrid robustness benchmark on cross-institutional medical data (e.g., NIH ChestX-ray14 → CheXpert → MIMIC-CXR → BIMCV-COVID19).

### 10.5.3 Data Efficiency

Raghu's mechanistic story (§10.3) plus Shamshad Table 5 (DeiT-S kappa 0.687 vs ResNet50 0.849 with random init on APTOS) plus Khan §4.2 (large data requirement) together establish that pure ViTs are data-inefficient. The mitigations are: (i) DeiT-style hard-distillation from a CNN teacher (Khan §3.2), (ii) DINO / MAE / SimCLR self-supervised pretraining (Caron *et al.* 2021; Shamshad §4.4), (iii) hybrid architectures that re-inject CNN priors (CvT, ConViT). The open problem: *which of these scales best to 10 K – 50 K labelled medical images?* This is a thesis-scale empirical question.

### 10.5.4 Compute and Carbon Footprint

Khan §4.1 quotes the cost of GPT-3 training (~$4.6 M USD; 3640 peta-flop days) and notes that even ViT-L/16 pretraining is "expensive and compute prohibitive." Shamshad §11.4 ("ViTs for Medical Imaging on Edge Devices") emphasises that "intensive requirements for memory and computation hamper their deployment on resource constraint edge devices" — directly relevant to deployment in Pakistani public hospitals, the implied use-case of an NED University thesis. None of the five surveys reports kWh / kg-CO₂e per training run on a standardised benchmark — this is a measurement gap, not just a research gap.

### 10.5.5 Clinical Validation Gap

Litjens 2017 §5 ("Outlook") observed even then that "we feel it is important to put these papers into context relative to medical image analysis in general, as most tasks can by no means be considered solved." Six years later, Shamshad 2023 reaches the same conclusion in §11.1: pre-training, in-domain transfer, and reporting protocols are not standardised. None of the surveyed ViT classification papers reports a prospective clinical trial. All evaluation is on retrospective held-out test sets, often with the same scanner/institution as training data. The gap separating *ImageNet-style top-1 accuracy* from *clinical decision-impact* remains the largest gap in the literature — and is unaddressed by any survey.

---

## 10.6 Gaps Surveys Have *Not* Addressed (Thesis Novelty Motivation)

Reading the five surveys against each other surfaces a set of structural gaps that the thesis can plausibly fill at Masters scope.

**G1. No standardised head-to-head ViT-vs-CNN protocol on Pakistani / South-Asian medical data.** Every survey draws on US- and European-curated datasets (NIH ChestX-ray14, CheXpert, MIMIC-CXR, ISIC, APTOS — APTOS-2019 is Indian-collected but is the exception). A thesis under NED University Karachi has a unique opportunity to evaluate on locally-curated Pakistani CXR / TB datasets (e.g., Shenzhen TB, supplemented with locally collected data) and report demographic-shift behaviour.

**G2. No controlled compute-matched comparison.** Shamshad Table 4 lists 25 ViT classification papers with heterogeneous models (DeiT-S, Swin-T, Swin-B, ViT-B/16, hybrid CTNet, COVID-ViT) and CNN comparators (ResNet18, ResNet50, ResNet152, EfficientNet-B0…B7, DenseNet121, Inception-v3). None of these matches parameter count or FLOPs between the ViT and CNN being compared. A thesis-scope contribution: pick three FLOP buckets (~5 G, ~15 G, ~50 G), and within each bucket compare *one* CNN, *one* pure ViT, and *one* hybrid trained under an identical protocol.

**G3. No paired study of pre-training regime × downstream task.** Henry §3.1 and Shamshad Table 5 hint at this — ImageNet supervised vs ImageNet DINO vs in-domain DINO — but each cell is reported by a different paper on a different dataset. A thesis contribution: a full 3 × 3 grid (ImageNet supervised / ImageNet self-supervised / in-domain self-supervised) × (small-data CXR / medium-data CXR / dermoscopy) with the same backbones.

**G4. No calibration / reliability analysis.** None of the five surveys reports Expected Calibration Error (ECE), Brier score, or temperature-scaled calibration on medical classification. For clinical deployment — where a confidence score routes into triage decisions — this is a more important metric than top-1 accuracy. Thesis contribution: report ECE and reliability diagrams for every model in the comparison grid.

**G5. No carbon-cost reporting.** Khan §4.6 mentions hardware-efficient design but no survey reports kg-CO₂e. Thesis contribution: log training kWh via NVIDIA SMI sampling + multiply by Pakistan grid intensity (~390 g CO₂e / kWh) and report a kg-CO₂e column alongside accuracy.

**G6. No interpretability fidelity test against expert annotation.** Shamshad §11.2 says interpretability "has so far eluded a satisfactory interpretation"; none of the surveys evaluates Grad-CAM (CNN) vs attention rollout (ViT) vs Chefer-relevancy (ViT) against radiologist bounding boxes (e.g., VinDr-CXR has expert localisations). Thesis contribution: localisation-fidelity IoU between model attention/saliency and radiologist bounding boxes.

**G7. No robustness benchmark on medical corruptions.** Khan and Shamshad both note ViT robustness on natural-image corruptions (CIFAR-C / ImageNet-C); no equivalent exists for medical imaging. Thesis contribution: define a "MedImage-C" suite — Gaussian noise (low-dose CT simulation), motion blur (cardiac MRI artefact), JPEG compression (telemedicine bandwidth), and gamma shift (scanner calibration drift) — and report accuracy degradation curves.

**G8. No discussion of label-noise robustness.** Litjens 2017 documents that inter-rater disagreement in nodule annotation is severe (LIDC-IDRI). ViT-vs-CNN robustness *to noisy labels* is unstudied in any of the five surveys. Thesis contribution: inject simulated label noise at 5 / 10 / 20 % and report degradation curves.

Of these eight gaps, the thesis can credibly address G1, G2, G3, G4, and G5 within Masters scope. G6–G8 should be flagged as future work.

---

## 10.7 Recommendation for Masters Thesis Experimental Design

Synthesising the surveys, Raghu's mechanistic predictions, and the gap analysis above, the thesis should adopt the following concrete experimental protocol.

### 10.7.1 Models — three FLOP-matched buckets

**Table 10.3 — Recommended model line-up.**

| FLOP bucket | CNN | Pure ViT | Hybrid |
|------|-----|----------|--------|
| ~5 GFLOPs (mobile) | ResNet-18 (1.8 G, 11.7 M) | DeiT-Tiny (1.3 G, 5.7 M) | CCT-7 (~1.5 G, 3.8 M) — Khan §3.2.3 |
| ~15 GFLOPs (mid) | ResNet-50 (4.1 G, 25.6 M) | DeiT-Small (4.6 G, 22 M) | Swin-Tiny (4.5 G, 28 M) — Khan Table 3 |
| ~50 GFLOPs (large) | ResNet-152 (11.6 G, 60.2 M) | ViT-B/16 (17.6 G, 86.6 M) | Swin-Base (15.4 G, 88 M); ConvNeXt-B (15.4 G, 89 M) |

This satisfies G2 (compute-matched comparison). The hybrid column gives Henry's *ConvNet-like-Transformer* (Swin), *Transformer-like-ConvNet* (ConvNeXt), and pure hybrid (CCT) representatives.

### 10.7.2 Datasets — four medical benchmarks, three modality classes

**Table 10.4 — Recommended datasets.**

| Dataset | Modality | Task | # images | Why included |
|---------|----------|------|----------|--------------|
| NIH ChestX-ray14 | 2D X-ray | 14-class multi-label | 112 K | Litjens-era CNN baseline; large enough for cross-institution shift study |
| Shenzhen TB + Montgomery + local Pakistani TB CXR | 2D X-ray | Binary TB | ~1.2 K + local | G1: directly relevant to Pakistan; small-data regime |
| ISIC-2019 | 2D dermoscopy | 8-class skin lesion | 25 K | Shamshad Table 5 baseline; Matsoukas *et al.* 2021 paired ViT/CNN reference |
| APTOS-2019 | 2D retinal fundus | 5-class DR grading | 3.7 K | Small-data; Shamshad Table 5 baseline; ordinal regression edge case |

The three modalities (X-ray, dermoscopy, retinal fundus) cover the three dominant 2D modality classes from Litjens Fig. 1 and Henry §3.

### 10.7.3 Training protocol — identical across all models

1. **Three pre-training regimes** (satisfies G3): (a) ImageNet-1K supervised, (b) ImageNet-1K DINO self-supervised, (c) in-domain DINO self-supervised on unlabelled CXR / dermoscopy / fundus images aggregated from public sources.
2. **Identical fine-tuning recipe**: AdamW, cosine schedule, layer-wise LRD = 0.75 (critical per Raghu skip-connection analysis), 100 epochs, batch size 64, image size 224², standard augmentation (RandAug + Mixup + CutMix).
3. **Five seeds per cell** for statistical significance — paired t-test with Holm correction.
4. **Compute logging** (G5): NVIDIA SMI sampling at 1 Hz; report total kWh and kg-CO₂e.

### 10.7.4 Metrics — beyond top-1

1. **Accuracy / macro-F1 / AUC** (primary task metrics).
2. **Expected Calibration Error (ECE) + reliability diagram** (G4).
3. **Per-class precision/recall** to surface class-imbalance behaviour (Litjens §5).
4. **kg-CO₂e per training run + inference latency on a single NVIDIA T4 GPU** (G5; relevant to Pakistani hospital deployment).
5. **Cross-institutional generalisation gap**: train on Shenzhen+Montgomery TB, test on local Pakistani CXR (G1).

### 10.7.5 Expected outcomes (predictions to falsify)

Based on the mechanistic story (§10.3) and the medical-domain literature (§10.2, §10.4):

- **Prediction P1**: With ImageNet-supervised pretraining and < 10 K labels (TB binary task), ResNet-50 will beat DeiT-Small by 2–5 macro-F1 points; Swin-Tiny will match or slightly beat ResNet-50.
- **Prediction P2**: With in-domain DINO pretraining (~500 K unlabelled CXR), DeiT-Small will close the gap to ResNet-50 and may exceed it on ISIC-2019.
- **Prediction P3**: Swin-Tiny / ConvNeXt-Base hybrids will Pareto-dominate the mid and large FLOP buckets across all three modalities.
- **Prediction P4**: ECE for ViTs will be *worse* than for CNNs at small-data scale (consistent with Minderer *et al.* 2021 on natural images) — temperature scaling will close most of the gap.
- **Prediction P5**: Cross-institutional generalisation gap will be *smaller* for ViTs and hybrids than for CNNs (consistent with Naseer *et al.* 2021 robustness on natural-image distribution shift).

Falsifying any one of these predictions is itself a thesis contribution.

### 10.7.6 Scope discipline

The thesis should *explicitly not* attempt: 3D segmentation (out of scope at Masters compute budget), report generation (separate field), full clinical validation (requires IRB and multi-year prospective study), neural architecture search (Khan §4.4 open problem — too open). The 3 FLOP buckets × 3 architectures × 4 datasets × 3 pre-training regimes = 108 cells (× 5 seeds = 540 runs) at ~6 GPU-hours mean per run is ~3,000 GPU-hours — feasible on a single 8×A100 cluster in three months, or a 2×RTX-4090 workstation over six months with model-level parallelism.

---

## 10.8 Closing Synthesis

The five surveys read together tell a single coherent story:

1. **Inductive bias is the central variable.** CNNs hardcode locality and translation equivariance; ViTs do not. This is the mechanistic cause of every empirical pattern downstream — data efficiency, transfer behaviour, skip-connection dependence, calibration, robustness.
2. **The medical regime falls in the data-poor / pre-training-rich corner of design space.** Labelled medical data is scarce; unlabelled medical data (PACS archives) is plentiful; ImageNet transfer is mediocre but better than scratch; in-domain self-supervised pre-training is the bridge.
3. **Hybrids dominate the Pareto frontier today.** ConvNeXt, Swin, CvT, ConViT, CCT — every hybrid in the modern catalogue beats pure ViT and pure CNN at matched FLOPs.
4. **The clinical validation gap is the dominant unsolved problem.** No survey reports calibration, no survey reports cross-institutional shift, no survey reports prospective trial data. This is a feature gap, not a research gap — and it is where a Masters thesis with locally-sourced data can make a contribution disproportionate to its compute budget.

This thesis takes that synthesis as its launching point. The experimental design of §10.7 is an attempt to close gaps G1–G5 with a single carefully scoped experiment grid, and to do so on data that reflects the deployment realities of Pakistani public-sector medical imaging.

---

## Bibliography

Abnar, S., & Zuidema, W. (2020). Quantifying attention flow in transformers. *ACL 2020*.

Caron, M., Touvron, H., Misra, I., Jégou, H., Mairal, J., Bojanowski, P., & Joulin, A. (2021). Emerging properties in self-supervised vision transformers. *arXiv:2104.14294*.

Chefer, H., Gur, S., & Wolf, L. (2021). Transformer interpretability beyond attention visualization. *CVPR 2021*.

Cordonnier, J.-B., Loukas, A., & Jaggi, M. (2019). On the relationship between self-attention and convolutional layers. *ICLR 2020*.

Dosovitskiy, A., Beyer, L., Kolesnikov, A., Weissenborn, D., Zhai, X., Unterthiner, T., Dehghani, M., Minderer, M., Heigold, G., Gelly, S., Uszkoreit, J., & Houlsby, N. (2021). An image is worth 16×16 words: Transformers for image recognition at scale. *ICLR 2021*.

Henry, E. U., Emebo, O., & Omonhinmin, C. A. (2022). Vision Transformers in Medical Imaging: A Review. *arXiv preprint*.

Kendall, A., & Gal, Y. (2017). What uncertainties do we need in Bayesian deep learning for computer vision? *NeurIPS 2017*.

Khan, S., Naseer, M., Hayat, M., Zamir, S. W., Khan, F. S., & Shah, M. (2022). Transformers in Vision: A Survey. *ACM Computing Surveys 54(10s)*. (arXiv:2101.01169)

Litjens, G., Kooi, T., Bejnordi, B. E., Setio, A. A. A., Ciompi, F., Ghafoorian, M., van der Laak, J. A. W. M., van Ginneken, B., & Sánchez, C. I. (2017). A Survey on Deep Learning in Medical Image Analysis. *Medical Image Analysis 42*, 60–88.

Liu, Z., Lin, Y., Cao, Y., Hu, H., Wei, Y., Zhang, Z., Lin, S., & Guo, B. (2021). Swin Transformer: Hierarchical Vision Transformer using shifted windows. *ICCV 2021*.

Liu, Z., Mao, H., Wu, C.-Y., Feichtenhofer, C., Darrell, T., & Xie, S. (2022). A ConvNet for the 2020s. *CVPR 2022*. (ConvNeXt)

Matsoukas, C., Haslum, J. F., Söderberg, M., & Smith, K. (2021). Is it time to replace CNNs with Transformers for medical images? *ICCV Workshop on Computer Vision for Automated Medical Diagnosis*.

Minderer, M., Djolonga, J., Romijnders, R., Hubis, F., Zhai, X., Houlsby, N., Tran, D., & Lucic, M. (2021). Revisiting the calibration of modern neural networks. *NeurIPS 2021*.

Naseer, M., Ranasinghe, K., Khan, S., Hayat, M., Khan, F. S., & Yang, M.-H. (2021). Intriguing properties of vision transformers. *NeurIPS 2021*.

Raghu, M., Unterthiner, T., Kornblith, S., Zhang, C., & Dosovitskiy, A. (2021). Do Vision Transformers See Like Convolutional Neural Networks? *NeurIPS 2021*.

Ronneberger, O., Fischer, P., & Brox, T. (2015). U-Net: Convolutional networks for biomedical image segmentation. *MICCAI 2015*.

Shamshad, F., Khan, S., Zamir, S. W., Khan, M. H., Hayat, M., Khan, F. S., & Fu, H. (2023). Transformers in Medical Imaging: A Survey. *Medical Image Analysis 88*, 102802. (arXiv:2201.09873)

Tang, Y., Yang, D., Li, W., Roth, H. R., Landman, B., Xu, D., Nath, V., & Hatamizadeh, A. (2022). Self-supervised pre-training of Swin Transformers for 3D medical image analysis. *CVPR 2022*. (Swin UNETR)

Touvron, H., Cord, M., Douze, M., Massa, F., Sablayrolles, A., & Jégou, H. (2021). Training data-efficient image transformers & distillation through attention. *ICML 2021*. (DeiT)

Vaswani, A., Shazeer, N., Parmar, N., Uszkoreit, J., Jones, L., Gomez, A. N., Kaiser, Ł., & Polosukhin, I. (2017). Attention is all you need. *NeurIPS 2017*.

Wu, H., Xiao, B., Codella, N., Liu, M., Dai, X., Yuan, L., & Zhang, L. (2021). CvT: Introducing convolutions to vision transformers. *ICCV 2021*.

Zeiler, M. D., & Fergus, R. (2014). Visualizing and understanding convolutional networks. *ECCV 2014*.

---

*End of Chapter 10. Word count ≈ 3,750.*
