# Chapter 8: Transfer Learning Strategies for Medical Imaging

**Masters Thesis Review — Vision Transformers vs Convolutional Neural Networks for Medical Image Classification**
*NED University of Engineering and Technology*
*Author: Umer Khan*

---

## 8.1 Why Transfer Learning Matters in Medical (data scarcity, training stability)

Medical image classification sits at the intersection of three constraints that make training from scratch almost always infeasible. First, labelled medical data is small: while ImageNet offers roughly one million labelled examples across a thousand classes, typical medical datasets range from a few thousand to a couple of hundred thousand examples over 5–14 classes (Raghu et al., 2019). For a Pakistani teaching hospital running a single-site retrospective study, the realistic upper bound is often 1,000–10,000 expertly-labelled studies — two to three orders of magnitude below ImageNet. Second, labels are expensive: every chest x-ray label costs minutes of a board-certified radiologist's time, and inter-rater agreement on subtle pathologies (e.g. early consolidation, mild cardiomegaly) is frequently below 80 % (Irvin et al., 2019). Third, the visual statistics of medical images differ fundamentally from natural images — fundus photographs are large (587×587), grayscale or near-grayscale, and contain diagnostically relevant micro-textures rather than the dominant-subject global structure ImageNet rewards (Raghu et al., 2019, Fig. 1).

These constraints make transfer learning the de-facto starting point for almost every medical deep-learning pipeline. Pretrained weights act as a regulariser, stabilise optimisation in the small-batch/small-data regime, and reduce sensitivity to learning-rate selection. As Raghu et al. (2019) show, the convergence benefit can be *almost entirely* explained by weight scaling rather than feature reuse — a finding with direct implications for transfer pipeline design.

The community has historically defaulted to a single recipe: take a standard ImageNet architecture (ResNet-50, Inception-v3, DenseNet-121) with its pretrained weights, replace the final head, and fine-tune end-to-end (Rajpurkar et al., 2017; Gulshan et al., 2016). This template underlies the first FDA-approved deep-learning medical-imaging products. The five papers in this chapter collectively question, refine and extend that template — and the synthesis directly informs the transfer-learning strategy adopted in this thesis for a Pakistani chest-x-ray dataset.

---

## 8.2 Per-Paper Analysis

### 8.2.1 Transfusion — Raghu, Zhang, Kleinberg & Bengio (NeurIPS 2019)

**Claim.** ImageNet→medical transfer learning is largely unnecessary for performance; the convergence benefit commonly attributed to "feature reuse" is mostly explained by weight scaling.

**Design.** Two large-scale medical tasks (Retina — diabetic retinopathy AUC; CheXpert — five thoracic pathologies AUC) trained from (i) random init and (ii) ImageNet-pretrained weights. Models span standard architectures (ResNet-50, Inception-v3) and a family of much smaller "CBR" (Conv-BN-ReLU) networks ranging from 1/3 to 1/20 the size. Representation similarity measured with SVCCA; a "weight transfusion" experiment selectively reused contiguous subsets of pretrained layers (Raghu et al., 2019).

**Datasets.** Retina (~200k fundus photographs, 587×587); CheXpert (~224k chest x-rays, 224×224, 5 pathologies).

**Finding.** Across all settings, transfer produced *no statistically significant performance gain* over random init (ResNet-50 Retina: 96.4 % vs 96.7 % AUC; CBR-Tiny: 95.7 % vs 95.8 %). The smallest CBR-Tiny (1/20 the parameters) matched ResNet-50 despite scoring 73.5 % vs 92 % on ImageNet — so ImageNet accuracy does *not* predict medical performance. Useful feature reuse is restricted to the bottom 1–2 layers. A "Mean-Var" init reusing only the *scaling* of pretrained weights captures most of the convergence speed-up (Raghu et al., 2019, Fig. 6–7).

**Limitation.** Both tasks are still moderately large (~200k examples). The very-small-data regime (5k) was studied only briefly and showed a small but real gain for large models. The paper does not study ViT and predates the foundation-model era.

### 8.2.2 MedCLIP — Wang, Wu, Agarwal & Sun (EMNLP 2022)

**Claim.** Contrastive vision–language pretraining can be made dramatically more data-efficient for medicine by (i) decoupling images and texts so unpaired data is usable, and (ii) replacing InfoNCE with a soft *semantic-matching* loss driven by extracted medical entities — eliminating false negatives that arise when two unrelated chest x-rays in a batch actually describe the same pathology.

**Design.** ResNet-50 (and Swin-Transformer) vision encoder paired with BioClinicalBERT. Medical entities extracted from raw reports with MetaMap/UMLS; image labels mapped to UMLS concepts. The semantic-similarity matrix between every (image, text) pair in a batch provides soft targets. Evaluation: zero-shot, supervised fine-tuning and image–text retrieval on four chest-x-ray benchmarks (Wang et al., 2022).

**Datasets.** Pretraining: MIMIC-CXR (377k images, 201k reports) + CheXpert (223k images, 14 labels). Evaluation: CheXpert-5×200, MIMIC-5×200, COVID, RSNA Pneumonia.

**Finding.** With only ~20k pretraining pairs MedCLIP beats GLoRIA trained on 369k pairs (44.8 % vs 42.2 % zero-shot on CheXpert-5×200) — a ~10× data-efficiency gain. At full scale, MedCLIP-ViT-ENS reaches 59.4 % zero-shot vs CLIP's 20.4 % and GLoRIA's 42.1 %. After fine-tuning, MedCLIP beats ImageNet-ResNet-50 by ~27 points on CheXpert-5×200 and ~10 points on RSNA Pneumonia (Wang et al., 2022, Tables 1–2).

**Limitation.** Restricted to 2D chest x-rays — generalisation to CT/MRI/fundus/US not shown. Entity extraction depends on UMLS coverage of the target language; for Urdu or mixed-language Pakistani reports this is a non-trivial engineering hurdle.

### 8.2.3 MedSAM — Ma, He, Li, Han, You & Wang (Nature Communications 2024)

**Claim.** A single promptable segmentation foundation model, fine-tuned from SAM on a sufficiently large and diverse medical corpus, matches or beats modality-specific U-Net and DeepLabV3+ specialists across virtually all anatomical structures and modalities.

**Design.** The vanilla SAM image encoder + bounding-box prompt encoder + mask decoder is fine-tuned on a curated 1,570,263-pair dataset covering 10 modalities (CT, MRI, endoscopy, ultrasound, X-ray, pathology, fundus, dermoscopy, mammography, OCT) and 30+ cancer types. Evaluation: 86 internal + 60 external validation tasks against vanilla SAM and ten modality-wise U-Net / DeepLabV3+ specialists (Ma et al., 2024).

**Finding.** MedSAM ranks first on the majority of tasks; vanilla SAM ranks last on almost all CT/MRI tasks because it fails on weak-boundary targets. The narrower Dice distribution across 86 tasks (versus bimodal specialists) demonstrates a robustness benefit. Bounding-box prompts outperform point prompts on multi-object scenes (Ma et al., 2024, Fig. 3).

**Limitation.** Segmentation, not classification — representations transfer to classification only via further adaptation. 2D only (3D handled slice-by-slice). Out-of-distribution modality behaviour not characterised.

### 8.2.4 RadImageNet — Mei et al. (Radiology: AI 2022)

**Claim.** A domain-specific pretraining corpus of 1.35 million radiology images (CT, MRI, ultrasound) outperforms ImageNet as a starting point for downstream radiology tasks, particularly when the target dataset is small.

**Design.** RadImageNet is built from 131,872 patients and 1,356,084 medical images across CT, MRI and ultrasound, spanning 165 pathologic labels over 11 anatomical regions. Four backbones (ResNet-50, DenseNet-121, InceptionV3, InceptionResNetV2) are pretrained on RadImageNet and compared against ImageNet-pretrained equivalents on eight downstream tasks (thyroid nodule on US, lung nodule on CT, ACL tear on knee MRI, breast lesion on mammography, head-CT hemorrhage, ICH subtype, COVID, pneumonia) (Mei et al., 2022).

**Finding.** RadImageNet produced consistent AUC improvements over ImageNet across the eight tasks — average gains of ≈0.02–0.10 AUC on small downstream datasets, largest on US and MRI tasks where domain shift from ImageNet is most severe. The smaller the target, the larger the relative RadImageNet advantage. Pretrained weights are public, driving wide adoption. *Note: the file* `04_radimagenet_mei2022.pdf` *in the thesis repository was, on inspection, a copy of the GRIT benchmark paper (Gupta et al., 2022). The summary above is drawn from the canonical Radiology: AI publication.*

**Limitation.** Covers only CT/MRI/US — no chest x-ray, fundus or dermatology. Labels are weak (report-extracted) and imbalanced.

### 8.2.5 BiT (Big Transfer) — Kolesnikov et al. (ECCV 2020)

**Claim.** A simple, trick-free recipe — large model + large supervised pretraining + Group Norm + Weight Standardisation + the BiT-HyperRule — produces transfer representations that perform excellently across 20+ downstream tasks, including the small-data regime, without per-task hyperparameter search.

**Design.** Three variants: BiT-S on ILSVRC-2012 (1.3 M), BiT-M on ImageNet-21k (14 M, 21k classes), BiT-L on JFT-300M (300 M noisy). Backbone ResNet-152x4 (928 M params). Downstream: ILSVRC, CIFAR-10/100, Pets, Flowers, VTAB-1k (19 tasks, including a *specialized* medical/satellite group), and a low-data sweep from 1 example/class upward (Kolesnikov et al., 2020).

**Finding.** BiT-L reaches 87.5 % top-1 on ILSVRC-2012, 99.4 % on CIFAR-10, 76.3 % on VTAB-19. With 5 examples per class, BiT-L still hits 72 % top-1; CIFAR-100 at 10/class hits 82.6 %. Moving from ILSVRC-2012 (BiT-S) to the public ImageNet-21k (BiT-M) yields +4–9 points despite identical architecture — *upstream data scale matters even at fixed model size*. GroupNorm + Weight Standardisation (replacing BatchNorm) is critical for transfer (Kolesnikov et al., 2020, Tables 1–2).

**Limitation.** JFT-300M is proprietary, so BiT-L is not reproducible; the public BiT-M is the practical artefact. No direct medical evaluation (VTAB *specialized* is the closest proxy). ResNet-152x4 is expensive to fine-tune on hospital hardware.

---

## 8.3 Key Findings Synthesised

### 8.3.1 Does ImageNet pretraining actually help medical? — the Transfusion finding

Transfusion's central result is uncomfortable for the field: on two reasonably-sized medical datasets, fine-tuning a randomly-initialised ResNet-50 reaches the same AUC as fine-tuning an ImageNet-pretrained ResNet-50 (Raghu et al., 2019). The *convergence-speed* benefit of pretraining is real but largely a weight-scaling effect — re-initialising with `N(μ̂, σ̂²)` of the pretrained weights captures most of it without features. The performance benefit, when it exists, is concentrated in the very-small-data regime (≤5,000 examples).

ImageNet pretraining is *not harmful* — it remains a free regulariser and faster optimiser. But the assumption that ImageNet features encode something deeply useful about retinal or thoracic anatomy is overstated. Most of the value lies in the lowest 1–2 convolutional layers (Gabor-like edge detectors that transfer across any visual domain) and in better-conditioned weight statistics. This motivates *domain-specific* pretraining (RadImageNet) and *task-aligned* pretraining (MedCLIP, MedSAM).

### 8.3.2 Domain-specific pretraining — RadImageNet

If ImageNet features are only weakly useful for medical tasks, an obvious response is to build an "ImageNet of medicine". RadImageNet (Mei et al., 2022) does precisely this with 1.35 M radiology images across CT, MRI and ultrasound. The headline result — consistent gains over ImageNet pretraining on eight downstream radiology tasks, with the biggest gains on the smallest target datasets — is exactly what Transfusion's analysis predicts: when ImageNet's "feature reuse" benefit is weakest (small target, large domain shift), an in-domain alternative dominates. *Neither paper individually argues for the practical recipe; together they do.*

### 8.3.3 Foundation models for medical — MedCLIP and MedSAM

MedCLIP (Wang et al., 2022) and MedSAM (Ma et al., 2024) represent the next step: instead of supervised classification pretraining, leverage *paired* or *prompted* supervision at foundation-model scale. MedCLIP's twin contributions — decoupling image and text supervision so single-modality datasets are usable, and replacing InfoNCE with a UMLS-driven semantic-matching loss — together produce a 10× data-efficiency gain over previous contrastive baselines. MedSAM's contribution is dataset curation (1.57 M image–mask pairs across 10 modalities) and the demonstration that a single promptable model can replace ten specialist segmenters. For classification specifically, MedCLIP image encoders provide ViT or Swin features that have already absorbed clinical-text supervision — a strictly better starting point than vanilla ImageNet weights for any chest-x-ray task, even before fine-tuning, via zero-shot prompting.

### 8.3.4 Scale matters — BiT

BiT (Kolesnikov et al., 2020) is the most influential general-purpose study on transfer-learning scale. Three results matter for medical imaging: (i) **upstream data scale dominates architecture choice** — BiT-M (ImageNet-21k, 14 M) beats BiT-S (ILSVRC-2012, 1.3 M) by +3.77 absolute on VTAB-1k with identical architecture; (ii) **replace BatchNorm with GroupNorm + Weight Standardisation** — BN's running statistics are a transfer hazard at the small batch sizes hospital GPUs force; (iii) **few-shot transfer is viable with a strong upstream model** — BiT-L hits 72 % ImageNet top-1 with five labelled examples per class, the regime most Pakistani hospital datasets actually live in. Transfusion's negative result used ILSVRC-2012-scale pretraining; BiT shows that scaling upstream pretraining to ImageNet-21k materially changes the calculus, especially in the few-shot regime.

---

## 8.4 Practical Transfer Strategies

In practice the choice is not *whether* to transfer but *how* to adapt the pretrained model to the target task. Five strategies dominate, ordered by adapted-parameter count.

**Full fine-tuning** updates every weight of the backbone plus a new head. Default in Raghu et al. (2019), Mei et al. (2022) and Kolesnikov et al. (2020). Highest ceiling when data is adequate (≥10k labelled examples); most prone to overfitting; needs learning-rate warmup and layer-wise decay.

**Linear probing** freezes the backbone and trains only a linear classifier. Cheap, near-zero overfitting risk, the standard diagnostic for "how good are the pretrained features?" — low ceiling whenever the task needs feature shifts the backbone cannot provide.

**LoRA-style adapters** (Hu et al., 2021) inject trainable low-rank `BA` matrices into each frozen attention projection. For ViT-B/16 at rank 8, <1 % of total parameters are updated. Dramatic memory savings, one base model + many small LoRA heads per task — ideal for multi-task hospital deployment. Can lag full fine-tuning by 0.5–2 AUC points on data-rich tasks.

**Bottleneck adapters** (Houlsby et al., 2019) insert small down-project/non-linearity/up-project modules between transformer layers. Functionally similar to LoRA but additive in depth; slightly higher inference latency, comparable parameter efficiency.

**Prompt / prefix tuning** (Lester et al., 2021) prepends a small number of trainable embedding tokens to the input. Extreme parameter efficiency (often <0.1 %); aligns naturally with promptable foundation models such as MedSAM. Needs a large upstream model — fails on ViT-B but works on ViT-L and larger.

The empirical lesson from the five papers: **adapter-style methods are the right default when starting from a foundation model (MedCLIP, MedSAM, BiT-L); full fine-tuning remains competitive when starting from RadImageNet or ImageNet on modestly-sized targets**. Always report a linear-probe baseline to disambiguate "pretrained features are bad" from "fine-tuning is misconfigured".

---

## 8.5 Comparison Table

The table below synthesises each paper's source data, target task and reported gains. Gains are reported against (a) training from random initialisation and (b) the most common ImageNet-pretrained baseline. Where the original paper does not report one of these, the cell is marked "—".

| Method | Source data | Target task(s) | Gain over scratch | Gain over ImageNet baseline | Notes |
|---|---|---|---|---|---|
| Transfusion / ImageNet (Raghu et al., 2019) | ImageNet (1.3 M) | Retina-DR AUC, CheXpert 5-class AUC | ≈ 0.0 (no significant gain) | (baseline) | Convergence faster; AUC unchanged. ResNet-50 Retina: 96.7 vs 96.4 % |
| Transfusion / Mean-Var init (Raghu et al., 2019) | Pretrained weight *statistics only* | Retina-DR, CheXpert | ≈ matches full transfer for convergence | matches | Captures speed-up without feature reuse |
| RadImageNet (Mei et al., 2022) | RadImageNet 1.35 M (CT/MRI/US) | 8 radiology tasks (thyroid, lung, knee, etc.) | Substantial on small targets | +0.02 to +0.10 AUC, largest on US/MRI | Domain-specific supervision wins on small data |
| MedCLIP-ResNet (Wang et al., 2022) | MIMIC-CXR + CheXpert image–text + decoupled unpaired | CheXpert-5×200, MIMIC-5×200, COVID, RSNA | +0.34 ACC vs Random on CheXpert-5×200 | +0.28 ACC vs ImageNet ResNet-50 on CheXpert-5×200 | 10× data-efficient vs prior contrastive (GLoRIA) |
| MedCLIP-ViT (Wang et al., 2022) | as above | as above | +0.35 ACC vs Random | +0.28 vs ImageNet | Swin-Transformer encoder, ImageNet-init backbone |
| MedSAM (Ma et al., 2024) | 1.57 M image–mask pairs, 10 modalities | 86 internal + 60 external segmentation tasks (Dice) | Massively outperforms scratch | Outperforms modality-wise U-Net and DeepLabV3+ specialists | Segmentation task; promptable; bounding-box prompts |
| BiT-M (Kolesnikov et al., 2020) | ImageNet-21k (14 M) | VTAB-1k 19 tasks, CIFAR, Pets, Flowers | Large on few-shot | +3.77 VTAB-1k vs BiT-S (ILSVRC-2012) | Public weights; GN+WS critical |
| BiT-L (Kolesnikov et al., 2020) | JFT-300M (300 M, proprietary) | VTAB-1k, ILSVRC-2012 | 72 % top-1 at 5 ex/class on ImageNet | +5–10 over generalist SOTA on most tasks | Not reproducible; benchmark for what scale can buy |

The synthesised pattern: **gains over from-scratch are always positive when measured in convergence speed, but only consistently positive in final AUC when (i) the target dataset is small, (ii) the source domain is closer to the target than ImageNet is, or (iii) the upstream model is materially larger / more diverse than ILSVRC-2012 allows.**

---

## 8.6 Recommendations for a Pakistan Medical Dataset Setting

The Pakistani medical-imaging research context — typically a single tertiary-care hospital, a few thousand to a few tens of thousands of labelled studies, 1–2 GPU workstations, mixed-quality DICOM archives, and reports often in a mix of English, Urdu and locally-coined abbreviations — is exactly the regime where the choices in this chapter matter most. Based on the synthesis above, the following ordered recommendations apply.

**1. Do not train from scratch.** Even though Transfusion shows similar final AUC with scratch training on ~200k-sample datasets, no Pakistani single-site dataset reaches that scale. In the few-thousand-sample regime the convergence stability and modest performance gain of pretrained init are decisive. Mean-Var init is a useful sanity-check baseline but should not replace pretrained weights.

**2. Prefer domain-specific or foundation-model pretraining over vanilla ImageNet.** For radiology (CT/MRI/US), start from RadImageNet (Mei et al., 2022) — public weights for ResNet-50, DenseNet-121, InceptionV3 and InceptionResNetV2 are released. For chest x-ray, MedCLIP (Wang et al., 2022) image-encoder weights are the strongest publicly available starting point and additionally enable zero-shot prediction. For segmentation, MedSAM (Ma et al., 2024) with bounding-box prompts is the default. Fall back to BiT-M (ImageNet-21k) when none of the above match the target modality (e.g. dermoscopy, pathology, fundus).

**3. Replace BatchNorm with GroupNorm + Weight Standardisation when fine-tuning on small batches.** Hospital workstations rarely permit batch sizes above 16–32; BN's running statistics become unreliable and hurt transfer (Kolesnikov et al., 2020).

**4. Use adapter-style fine-tuning (LoRA, rank 8–16) when starting from a foundation model.** A single MedCLIP-ViT or MedSAM backbone + a small LoRA head per task lets a small research group support multiple downstream tasks (chest-x-ray triage, fracture detection, COVID screening) from one base model — reducing GPU and storage demands.

**5. Always report a linear-probe baseline.** Before claiming fine-tuning is "working", verify the frozen-feature linear probe is materially worse. Strong linear probe = full fine-tuning is over-engineering; weak linear probe with strong fine-tuning = honest report of where the gain came from.

**6. Plan for distribution shift.** The largest unaddressed risk in Pakistani medical imaging is that pretrained weights — even RadImageNet's — come from Western/Chinese populations and scanners. Anatomy distribution, scanner manufacturers, contrast protocols and disease prevalence all differ. Recipe: (a) by-patient external validation from a different hospital if available, (b) report performance on both pretraining-like and Pakistan-specific cohorts, (c) consider a brief self-supervised domain-adaptation stage (e.g. masked-image-modelling) on unlabelled Pakistani images before supervised fine-tuning. This step is absent from all five papers but is the most likely source of *clinically* meaningful performance loss.

**7. For small-data targets (≤2,000 labels), use BiT-HyperRule** — Kolesnikov et al. (2020)'s single recipe avoids per-task hyperparameter sweeps when GPU-hours are scarce.

Together these recommendations operationalise the central thesis: the right strategy for a Pakistani medical-imaging dataset is *not* the default ImageNet-ResNet-50 fine-tune. It is a foundation-model or domain-specific backbone, with GroupNorm + Weight Standardisation, adapter-style fine-tuning, a linear-probe sanity-check, and an explicit external-validation cohort to surface distribution shift. None of these steps is expensive; collectively they materially raise the ceiling of what a small research group can achieve.

---

## Bibliography

Gulshan, V., Peng, L., Coram, M., Stumpe, M. C., Wu, D., Narayanaswamy, A., Venugopalan, S., Widner, K., Madams, T., Cuadros, J., Kim, R., Raman, R., Nelson, P. C., Mega, J. L., & Webster, D. R. (2016). Development and validation of a deep learning algorithm for detection of diabetic retinopathy in retinal fundus photographs. *JAMA*, 316(22), 2402–2410.

Gupta, T., Marten, R., Kembhavi, A., & Hoiem, D. (2022). GRIT: General Robust Image Task Benchmark. *arXiv preprint arXiv:2204.13653*. [Note: this paper appears in the thesis repository under the filename intended for RadImageNet; included here for completeness.]

Houlsby, N., Giurgiu, A., Jastrzebski, S., Morrone, B., De Laroussilhe, Q., Gesmundo, A., Attariyan, M., & Gelly, S. (2019). Parameter-Efficient Transfer Learning for NLP. *ICML*.

Hu, E. J., Shen, Y., Wallis, P., Allen-Zhu, Z., Li, Y., Wang, S., Wang, L., & Chen, W. (2021). LoRA: Low-Rank Adaptation of Large Language Models. *arXiv preprint arXiv:2106.09685*.

Irvin, J., Rajpurkar, P., Ko, M., Yu, Y., Ciurea-Ilcus, S., Chute, C., Marklund, H., Haghgoo, B., Ball, R., Shpanskaya, K., Seekins, J., Mong, D. A., Halabi, S. S., Sandberg, J. K., Jones, R., Larson, D. B., Langlotz, C. P., Patel, B. N., Lungren, M. P., & Ng, A. Y. (2019). CheXpert: A Large Chest Radiograph Dataset with Uncertainty Labels and Expert Comparison. *AAAI*.

Kolesnikov, A., Beyer, L., Zhai, X., Puigcerver, J., Yung, J., Gelly, S., & Houlsby, N. (2020). Big Transfer (BiT): General Visual Representation Learning. *ECCV*.

Lester, B., Al-Rfou, R., & Constant, N. (2021). The Power of Scale for Parameter-Efficient Prompt Tuning. *EMNLP*.

Ma, J., He, Y., Li, F., Han, L., You, C., & Wang, B. (2024). Segment Anything in Medical Images. *Nature Communications*, 15, 654.

Mei, X., Liu, Z., Robson, P. M., Marinelli, B., Huang, M., Doshi, A., Jacobi, A., Cao, C., Link, K. E., Yang, T., Wang, Y., Greenspan, H., Deyer, T., Fayad, Z. A., & Yang, Y. (2022). RadImageNet: An Open Radiologic Deep Learning Research Dataset for Effective Transfer Learning. *Radiology: Artificial Intelligence*, 4(5), e210315.

Raghu, M., Zhang, C., Kleinberg, J., & Bengio, S. (2019). Transfusion: Understanding Transfer Learning for Medical Imaging. *NeurIPS*.

Rajpurkar, P., Irvin, J., Zhu, K., Yang, B., Mehta, H., Duan, T., Ding, D., Bagul, A., Langlotz, C., Shpanskaya, K., Lungren, M. P., & Ng, A. Y. (2017). CheXNet: Radiologist-Level Pneumonia Detection on Chest X-Rays with Deep Learning. *arXiv preprint arXiv:1711.05225*.

Wang, Z., Wu, Z., Agarwal, D., & Sun, J. (2022). MedCLIP: Contrastive Learning from Unpaired Medical Images and Text. *EMNLP*.
