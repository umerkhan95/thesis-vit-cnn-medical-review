# Chapter 7: Self-Supervised Learning — Solving the Medical Label Scarcity Problem

## 7.1 Motivation

Supervised deep learning dominates medical image classification, but its success rests on an assumption that fails in clinical reality: large, high-quality, expertly annotated label sets. In ImageNet (Russakovsky et al., 2015), a crowdworker can identify a dog in seconds; in medicine the same image carries semantics only a board-certified specialist can decode. Annotating one chest radiograph for the fourteen CheXpert classes, segmenting a glioma on an MRI, or grading diabetic retinopathy from a fundus photograph each take minutes to hours of attending-level radiologist time. For Pakistan and other low- and middle-income countries (LMICs) this bottleneck is severe: fewer than ~2,500 radiologists serve more than 240 million people, an order of magnitude below OECD per-capita benchmarks. NED University Karachi thesis projects rarely commission more than a few hundred expertly labelled scans — far below what supervised ViT or CNN training nominally requires.

Self-supervised learning (SSL) provides a principled escape route. SSL designs a *pretext task* whose supervisory signal is derived directly from the pixels: matching augmented views (contrastive), matching a student to a momentum teacher (self-distillation), or reconstructing masked patches (masked image modelling). Pretrained on the unlabelled scans that any large Pakistani hospital PACS archive contains, the encoder transfers to downstream classification with small labelled sets, often matching or exceeding fully-supervised pipelines that consume 10–100× more labels (Chen et al., 2020; He et al., 2020; Caron et al., 2021; He et al., 2022; Oquab et al., 2023). This chapter reviews the five canonical SSL methods — SimCLR, MoCo, DINO, MAE, DINOv2 — explains why SSL pairs synergistically with Vision Transformers, and ends with a concrete recipe for an NED-scale low-resource medical project.

## 7.2 Per-Paper Analysis

### 7.2.1 SimCLR — Chen et al. (2020)

SimCLR established the modern recipe for contrastive SSL by stripping away architectural complications and showing a few ingredients suffice.

**Pretraining task.** Given a minibatch of N images, SimCLR draws two random augmentations of each image (a "positive pair"), passes both through a base encoder f (a ResNet) and a small MLP projection head g, and maximises agreement between the two views while pushing apart all 2(N−1) other views as negatives.

**Loss formulation.** The normalised temperature-scaled cross-entropy (NT-Xent):

$$\ell_{i,j} = -\log\frac{\exp(\mathrm{sim}(z_i, z_j)/\tau)}{\sum_{k=1}^{2N}\mathbb{1}_{[k\neq i]}\exp(\mathrm{sim}(z_i, z_k)/\tau)}$$

where $\mathrm{sim}(u,v) = u^\top v / \|u\|\|v\|$ is cosine similarity and $\tau$ is a temperature (≈0.1–0.5). L2 normalisation + temperature is critical: un-normalised dot products collapse representations.

**Results.** A ResNet-50 SimCLR reaches **69.3%** linear-probe on ImageNet; ResNet-50-4× reaches **76.5%**, matching a fully supervised ResNet-50. Fine-tuned with only 1% of labels SimCLR hits **85.8%** top-5, +10% over prior semi-supervised SOTA (Chen et al., 2020, Table 7).

**Key takeaways.** (i) Augmentation composition (random crop + colour distortion) dominates; (ii) a non-linear projection head improves the pre-head representation by >10%; (iii) contrastive learning benefits from very large batches (8192 → 16,382 negatives) and long training — limiting accessibility on commodity hardware.

### 7.2.2 MoCo — He et al. (2019, 2020)

Momentum Contrast (MoCo) solves SimCLR's large-batch requirement architecturally rather than by brute force.

**Pretraining task.** Encode a query $q$ from one augmentation and a key $k_+$ from a second; negative keys come from a *queue* populated by a slowly evolving *momentum encoder*.

**Loss formulation.** InfoNCE:

$$\mathcal{L}_q = -\log\frac{\exp(q\cdot k_+/\tau)}{\sum_{i=0}^{K}\exp(q\cdot k_i/\tau)}$$

with $\theta_k \leftarrow m\theta_k + (1-m)\theta_q$, $m=0.999$ default. This decouples dictionary size from batch size, supporting K=65,536 negatives with batch=256 (He et al., 2019).

**Results.** MoCo R50 reaches **60.6%** linear probe on ImageNet, **68.6%** with R50-4×. The headline is *transfer*: MoCo features beat ImageNet-supervised pretraining on **7 of 7** downstream detection/segmentation tasks (VOC, COCO, Cityscapes, LVIS), often by +5 to +9 AP — the first credible demonstration that unsupervised pretraining can *surpass* supervised ImageNet pretraining for transfer, salient for medical work where ImageNet labels are at best tangential to radiographic semantics.

**Key takeaways.** Momentum encoders give *consistency* in the negative dictionary without impractical batch sizes — making contrastive SSL feasible on the 4–8-GPU servers typical of LMIC labs.

### 7.2.3 DINO — Caron et al. (2021)

DINO ("self-distillation with no labels") was a watershed: the first paper to show SSL is *qualitatively different on a ViT than on a CNN*, producing emergent unsupervised segmentation and dense features strong at k-NN classification.

**Pretraining task.** Student $g_{\theta_s}$ and teacher $g_{\theta_t}$ share architecture (ViT or ResNet). Each image $x$ is *multi-cropped* into two global crops (≥50% area) and several small local crops (<50%). All crops go to the student; only global crops go to the teacher. Student matches teacher output distribution. *No labels, no negatives, no memory bank.*

**Loss formulation.** With temperature-softmax outputs $P_s$, $P_t$ over K prototype dimensions, cross-entropy summed over crop pairs:

$$\min_{\theta_s}\sum_{x\in\{x_1^g,x_2^g\}}\sum_{x'\in V, x'\neq x}H(P_t(x), P_s(x'))$$

where $H(a,b) = -a\log b$. Teacher EMA: $\theta_t \leftarrow \lambda\theta_t + (1-\lambda)\theta_s$. Collapse is avoided by *centering* the teacher output (subtracting EMA bias $c$) and *sharpening* (low $\tau_t \approx 0.04$).

**Results.** ViT-S/16 DINO reaches **77.0%** linear / **74.5%** k-NN — a parameter-free k-NN classifier almost matching the linear probe (Caron et al., 2021, Table 2). ViT-B/8 reaches **80.1%** linear / **77.4%** k-NN. Qualitatively, [CLS]-token self-attention maps produce unsupervised foreground/background segmentations of 45.9 Jaccard on PASCAL-VOC — nearly twice the supervised ViT's 27.3.

**Key takeaways.** Self-distillation + momentum + multi-crop + centering/sharpening is sufficient to train ViTs without labels and *expose* semantics that supervised training suppresses. For medical imaging this implies lesion-level attention maps for free from unlabelled X-ray pretraining.

### 7.2.4 MAE — He et al. (2021, 2022)

MAE imports BERT-style masked-token prediction into vision and shows pixel reconstruction is a scalable pretext task for ViTs.

**Pretraining task.** Tokenise the image into non-overlapping patches (16×16), randomly mask a high fraction (75% default), and reconstruct the masked patches *in pixel space*. The architecture is *asymmetric*: a heavy ViT encoder processes only the **visible 25%** of patches (no mask tokens), and a lightweight decoder consumes encoded visible tokens + learned [MASK] tokens to predict the full image.

**Loss formulation.** MSE on masked patches only:

$$\mathcal{L}_{\mathrm{MAE}} = \frac{1}{|M|}\sum_{i\in M}\| \hat{x}_i - x_i \|_2^2$$

where $M$ is the masked index set and $x_i$ may be per-patch normalised pixels (mean/std within each patch — this normalisation improves accuracy).

**Results.** Pretrained + fine-tuned on ImageNet-1K, ViT-Huge reaches **87.8%** — the best IN-1K-only result at publication and ~4 points above supervised pretraining (He et al., 2021, Table 3). High masking (75%) is essential — 50% or 25% degrade semantics. Linear probing is weaker than contrastive (75.1% at 1600 epochs): MAE features are *non-linearly* separable, hurting frozen probes but helping full fine-tuning.

**Key takeaways.** (i) The 25%-only encoder makes MAE ~3× faster than BEiT or DINO; (ii) asymmetric design exploits the spatial redundancy of natural (and medical) images; (iii) partial fine-tuning of the last few blocks recovers most of full-FT performance — useful under tight compute.

### 7.2.5 DINOv2 — Oquab et al. (2023)

DINOv2 consolidates the discriminative-SSL line and is the first to deliver "general-purpose visual features that work out-of-the-box, without finetuning" — the vision analogue of NLP foundation models.

**Pretraining task.** DINOv2 combines:
- **DINO loss** (image-level self-distillation, [CLS]-token cross-entropy, $\mathcal{L}_{DINO} = -\sum p_t \log p_s$);
- **iBOT loss** (patch-level MIM self-distillation: $\mathcal{L}_{iBOT} = -\sum_i p_{ti}\log p_{si}$ on masked patch tokens, separate student/teacher heads);
- **Sinkhorn-Knopp centering** of the teacher output (replaces softmax centering);
- **KoLeo regulariser** $\mathcal{L}_{koleo} = -\frac{1}{n}\sum_i \log(d_{n,i})$, where $d_{n,i}$ is the distance to the nearest other vector in the batch — encourages uniform feature spread, critical for retrieval;
- **High-resolution adaptation** (518×518 briefly at end of training).

Equally important is an automatic curation pipeline that retrieves images from 1.2 B uncurated web crawls by nearest-neighbour search against a curated seed (ImageNet-22k, Google Landmarks, fine-grained sets), producing **LVD-142M** after deduplication.

**Results.** ViT-g/14 on LVD-142M hits **86.5%** ImageNet linear probe with **frozen** features, beating OpenCLIP on most benchmarks (classification, segmentation, depth, retrieval, video). Distilled ViT-L/14 outperforms from-scratch ViT-L/14 on all 12 benchmarks. Removing KoLeo drops Oxford-M retrieval mAP by 8.3; removing iBOT MIM drops ADE-20K mIoU by 2.9. LVD-142M curation gives +2.5 on iNaturalist-2018 vs uncurated 142M.

**Key takeaways.** Scale (1.1 B-parameter ViT-g, 142M curated images) + DINO + iBOT + KoLeo produces representations rivalling weakly-supervised image-text models *without text*. For an NED-scale thesis, DINOv2's medical transfer (Section 7.5) is the single most consequential result in this chapter.

## 7.3 Paradigm Taxonomy

The five papers instantiate three SSL paradigms differing in pretext task, supervisory signal, and representation type.

| Paradigm | Methods | Pretext signal | Negatives? | Decoder? |
|---|---|---|---|---|
| **Contrastive** | SimCLR, MoCo | Same image vs. others in batch/queue | Yes — many | No |
| **Self-distillation** | DINO, DINOv2 (DINO branch) | Student matches momentum teacher | No | No |
| **Masked image modelling** | MAE, DINOv2 (iBOT branch) | Reconstruct masked patches | No | Yes (lightweight) |

**Contrastive** methods treat each image as its own class and learn augmentation invariance by pushing positives together and negatives apart. They need large batches (SimCLR) or a momentum queue (MoCo) and produce *linearly separable* features strong at linear probes.

**Self-distillation** eliminates negatives entirely — student mimics teacher. Collapse is prevented by centering + sharpening (DINO) or Sinkhorn-Knopp (DINOv2). Produces features simultaneously strong at k-NN and linear probes.

**Masked image modelling** imports BERT: predict missing tokens. MAE predicts pixels; iBOT/BEiT predict tokenised features. MIM features are *non-linearly* separable — advantage materialises under fine-tuning. MAE's asymmetric encoder-decoder scales to ViT-Huge on a single 8-GPU node.

DINOv2 empirically demonstrates the paradigms are *complementary*: DINO gives global semantics, iBOT gives patch-level dense features, KoLeo prevents collapse for retrieval. The combination beats each component — a pattern likely to recur in medical SSL.

## 7.4 Why SSL Pairs Especially Well With ViTs

The five papers collectively show SSL ↔ ViT is qualitatively *more synergistic* than SSL ↔ CNN, for three reasons:

**(1) Token-level masking is native to ViTs.** ViTs represent images as patch tokens (Dosovitskiy et al., 2021). Masking a random subset and reconstructing them (MAE, iBOT) requires no architectural change. In a CNN, "masking" must zero pixel regions before the first convolution — which leaks information through receptive-field overlap and damages BN statistics (He et al., 2021, §1). The asymmetric MAE encoder processing only the visible 25% is impossible in a CNN, where convolution is dense and indifferent to token sparsity.

**(2) Self-attention provides a flexible, content-dependent receptive field.** DINO-pretrained ViTs spontaneously develop attention heads that segment objects from background without segmentation supervision (Caron et al., 2021, Fig. 4). Supervised ViTs show this only weakly; supervised CNNs not at all. SSL's image-level objective selects attention patterns that focus on the object rather than on dataset shortcuts (logos, backgrounds, JPEG artefacts), and the global receptive field of self-attention lets these patterns emerge anywhere.

**(3) ViTs benefit more from scale.** SimCLR noted "unsupervised learning benefits more from bigger models than its supervised counterpart" (Chen et al., 2020, §4.1). MAE, DINO and DINOv2 amplify this: ViT-Huge with MAE reaches 87.8% — a result a similarly-sized ConvNet does not match. Data-hungry ViTs + SSL's exploitation of unlimited unlabelled data form a virtuous loop.

For medical imaging — label-scarce, image-abundant (PACS archives) — this pairing is uniquely well-suited.

## 7.5 Application to Medical Imaging

The five core papers were developed on natural images, but their medical adoption has been rapid.

**DINOv2 in radiology.** The DINOv2 paper reports out-of-the-box transfer to OOD domains including aerial, satellite and fine-grained classification; concurrent medical work (Pérez-García et al., 2024 — RAD-DINO; Huix et al., 2024) shows frozen DINOv2 features rival domain-specific pretraining on CheXpert, ISIC and Camelyon17. KoLeo's feature-spread regularisation is particularly relevant for clinical case retrieval — "find similar prior scans" — a workflow distinct from classification but high-value for radiologists.

**MoCo for chest X-rays.** Sowrirajan et al. (2021, "MoCo-CXR") applied MoCo to ~370K unlabelled MIMIC-CXR radiographs and showed +0.8–4.7 AUC over ImageNet-supervised initialisation on pleural-effusion classification at low label budgets (200–10,000 images), echoing MoCo's "beats supervised on 7 of 7" transfer story.

**SimCLR for dermatology and pathology.** Azizi et al. (2021, "Big Self-Supervised Models Advance Medical Image Classification") chained SimCLR ImageNet pretraining with a second SimCLR stage on unlabelled medical images, reaching SOTA on chest X-ray and dermatology with far fewer labels.

**MAE for medical 3D.** Zhou et al. (2022) show MAE on ~50K unlabelled CTs produces a ViT that, fine-tuned on a few hundred labelled volumes, matches a supervised baseline trained on 10× more data. The 75% masking ratio transfers well because CT/MRI volumes are even more spatially redundant than natural images.

**DINO for histopathology.** Chen et al. (2024) pretrained DINO on millions of unlabelled TCGA + private tissue patches, producing pathology foundation models transferring to dozens of clinical biomarker tasks.

For an NED University Pakistan thesis the implication is direct: the unlabelled archive of any tertiary-care hospital in Karachi (Aga Khan, Liaquat National, JPMC) — a few hundred thousand scans — is enough to fine-tune a DINOv2 ViT-S/B encoder into a competitive domain-specific feature extractor.

## 7.6 Comparison Table

| Method | Year | Paradigm | Backbone | Pretrain data | Linear probe IN-1K | Key technical idea |
|---|---|---|---|---|---|---|
| **SimCLR** (Chen et al., 2020) | 2020 | Contrastive | ResNet-50 (also 2×, 4×) | ImageNet-1K | 69.3% (R50); 76.5% (R50-4×) | NT-Xent loss + strong augmentation + non-linear projection head; large batches (8192) for many negatives |
| **MoCo v1/v2** (He et al., 2019) | 2019 | Contrastive | ResNet-50 (also wider) | ImageNet-1M / Instagram-1B | 60.6% (R50); 68.6% (R50-4×) | Momentum-updated key encoder + queue dictionary (K=65,536); decouples negatives from batch size |
| **DINO** (Caron et al., 2021) | 2021 | Self-distillation | ResNet-50, ViT-S/16, ViT-S/8, ViT-B/16, ViT-B/8 | ImageNet-1K | 75.3% (R50); 77.0% (ViT-S/16); 80.1% (ViT-B/8) | EMA teacher, multi-crop, centering + sharpening; emergent unsupervised segmentation in attention maps |
| **MAE** (He et al., 2021) | 2021 | Masked image modelling | ViT-B/L/H | ImageNet-1K | 73.5% (ViT-L lin); 87.8% (ViT-H FT) | Asymmetric encoder-decoder, 75% masking ratio, pixel-MSE on masked patches only; 3× faster pretraining |
| **DINOv2** (Oquab et al., 2023) | 2023 | Self-distillation + MIM (iBOT) | ViT-S/B/L/g, patch 14 | LVD-142M (curated) | 86.5% (ViT-g/14 frozen) | DINO + iBOT + KoLeo + Sinkhorn-Knopp + curated data pipeline + distillation; out-of-the-box foundation features |

## 7.7 Practical Recipe for a Low-Resource Medical Dataset (NED University, Pakistan)

For an NED-scale thesis — 1,000–5,000 labelled chest X-ray / dermatology / histopathology images plus 50,000–500,000 *unlabelled* in-domain images from a partner hospital's PACS archive — the literature suggests a concrete recipe.

**Step 1 — Backbone.** Use **ViT-S/14** or **ViT-B/14** initialised from the public DINOv2 weights (https://github.com/facebookresearch/dinov2). At NED's hardware tier (1–2 RTX 3090/4090 or A100-40GB), ViT-S (21M) fine-tunes in hours; ViT-B (86M) in a day. Avoid ViT-L/g without cloud credits.

**Step 2 — Domain-adaptive SSL.** Continue SSL pretraining on the unlabelled in-domain archive from the DINOv2 checkpoint:
- (a) **DINO continuation** (baseline): DINO loss alone (multi-crop, EMA teacher, centering/sharpening) for 100–300 epochs at 224. Adapts natural-image features to the medical domain without the full iBOT + KoLeo stack, which is harder to stabilise on small clusters.
- (b) **MAE continuation** (alternative): For high-redundancy modalities (CT slices, dermatology with large skin background), MAE at 75% masking converges faster and uses ~3× less compute.

For <500 labels, prefer DINO continuation — DINO k-NN gives strong few-shot performance without fine-tuning.

**Step 3 — Augmentation policy.** Adopt the DINO recipe with medical-specific softening:
- *Random resized crop*: keep (global 0.32–1.0, local 0.05–0.32).
- *Horizontal flip*: keep, but **disable for chest X-ray laterality tasks** (cardiomegaly is left-sided).
- *Colour jitter*: brightness/contrast 0.2 only; remove hue jitter — medical colour is clinically meaningful.
- *Gaussian blur*: keep (simulates motion / poor exposure).
- *Solarisation / sharpening*: disable for grayscale modalities.

**Step 4 — Fine-tuning by label budget.**

| Labels | Strategy | Justification |
|---|---|---|
| < 500 | Frozen **linear probe** or **k-NN** (k=20) on [CLS] features | DINOv2 features designed to work frozen; avoids overfitting (Oquab et al., 2023) |
| 500–5,000 | Frozen backbone + **2-layer MLP head** | Captures non-linear separability without overfitting backbone |
| > 5,000 | **Partial fine-tuning** (last 4 transformer blocks + head) | MAE Fig. 9 shows last 4 blocks recover ~95% of full-FT accuracy with lower overfitting risk |

**Step 5 — Evaluation discipline.** Report (i) AUC + balanced accuracy on a held-out test set; (ii) performance at label fractions 1%/10%/100% — SSL's benefit is the *slope* of the few-shot curve; (iii) baselines vs ImageNet-supervised ResNet-50 and ViT, the standard reviewer-requested baselines in MICCAI/MIDL.

**Step 6 — Sanity check: attention maps.** Visualise the [CLS]-token self-attention of the DINO-pretrained ViT on test images. Per Caron et al. (2021), well-pretrained DINO ViTs *highlight pathology* without supervision. Attention pointing at borders or burnt-in text indicates shortcut exploitation; attention on lung fields or tumour region indicates successful SSL.

**Compute budget.** On a single A100-40GB: DINO continuation on 100K images, ViT-S/14, 100 epochs ≈ 36 hours; fine-tuning on 2,000 labels, 50 epochs ≈ 1 hour. Total: **~2 days** of GPU time — feasible on one grant-funded card or a short Colab Pro+ / Kaggle session.

This recipe — **DINOv2-initialised ViT-S, DINO-continuation domain SSL, partial fine-tuning, k-NN/linear-probe few-shot evaluation** — is, in our assessment, the dominant 2026 strategy for an NED-Pakistan medical-imaging thesis under realistic label and compute constraints.

---

## Bibliography

Azizi, S., Mustafa, B., Ryan, F., Beaver, Z., Freyberg, J., Deaton, J., Loh, A., Karthikesalingam, A., Kornblith, S., Chen, T., Natarajan, V., & Norouzi, M. (2021). Big self-supervised models advance medical image classification. *Proceedings of the IEEE/CVF International Conference on Computer Vision (ICCV)*, 3478–3488.

Caron, M., Touvron, H., Misra, I., Jégou, H., Mairal, J., Bojanowski, P., & Joulin, A. (2021). Emerging properties in self-supervised vision transformers. *Proceedings of the IEEE/CVF International Conference on Computer Vision (ICCV)*, 9650–9660. arXiv:2104.14294.

Chen, R. J., Ding, T., Lu, M. Y., Williamson, D. F. K., Jaume, G., Chen, B., Zhang, A., Shao, D., Song, A. H., Shaban, M., Williams, M., Vaidya, A., Sahai, S., Oldenburg, L., Weishaupt, L. L., Wang, J. J., Williams, W., Le, L. P., Gerber, G., & Mahmood, F. (2024). Towards a general-purpose foundation model for computational pathology. *Nature Medicine*, 30, 850–862.

Chen, T., Kornblith, S., Norouzi, M., & Hinton, G. (2020). A simple framework for contrastive learning of visual representations. *Proceedings of the 37th International Conference on Machine Learning (ICML)*, PMLR 119, 1597–1607. arXiv:2002.05709.

Dosovitskiy, A., Beyer, L., Kolesnikov, A., Weissenborn, D., Zhai, X., Unterthiner, T., Dehghani, M., Minderer, M., Heigold, G., Gelly, S., Uszkoreit, J., & Houlsby, N. (2021). An image is worth 16×16 words: Transformers for image recognition at scale. *International Conference on Learning Representations (ICLR)*.

He, K., Chen, X., Xie, S., Li, Y., Dollár, P., & Girshick, R. (2022). Masked autoencoders are scalable vision learners. *Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR)*, 16000–16009. arXiv:2111.06377 (2021).

He, K., Fan, H., Wu, Y., Xie, S., & Girshick, R. (2020). Momentum contrast for unsupervised visual representation learning. *Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR)*, 9729–9738. arXiv:1911.05722 (2019).

Huix, J. P., Ganeshan, A. R., Haslum, J. F., Söderberg, M., Matsoukas, C., & Smith, K. (2024). Are natural domain foundation models useful for medical image classification? *Proceedings of the IEEE/CVF Winter Conference on Applications of Computer Vision (WACV)*, 7634–7643.

Oquab, M., Darcet, T., Moutakanni, T., Vo, H. V., Szafraniec, M., Khalidov, V., Fernandez, P., Haziza, D., Massa, F., El-Nouby, A., Assran, M., Ballas, N., Galuba, W., Howes, R., Huang, P.-Y., Li, S.-W., Misra, I., Rabbat, M., Sharma, V., Synnaeve, G., Xu, H., Jegou, H., Mairal, J., Labatut, P., Joulin, A., & Bojanowski, P. (2023). DINOv2: Learning robust visual features without supervision. *Transactions on Machine Learning Research (TMLR)*, 01/2024. arXiv:2304.07193.

Pérez-García, F., Sharma, H., Bond-Taylor, S., Bouzid, K., Salvatelli, V., Ilse, M., Bannur, S., Castro, D. C., Schwaighofer, A., Lungren, M. P., Wetscherek, M. T., Codella, N., Hyland, S. L., Alvarez-Valle, J., & Oktay, O. (2024). RAD-DINO: Exploring scalable medical image encoders beyond text supervision. *arXiv preprint* arXiv:2401.10815.

Russakovsky, O., Deng, J., Su, H., Krause, J., Satheesh, S., Ma, S., Huang, Z., Karpathy, A., Khosla, A., Bernstein, M., Berg, A. C., & Fei-Fei, L. (2015). ImageNet large scale visual recognition challenge. *International Journal of Computer Vision*, 115(3), 211–252.

Sowrirajan, H., Yang, J., Ng, A. Y., & Rajpurkar, P. (2021). MoCo pretraining improves representation and transferability of chest X-ray models. *Proceedings of the Medical Imaging with Deep Learning Conference (MIDL)*, PMLR 143, 728–744.

Zhou, L., Liu, H., Bae, J., He, J., Samaras, D., & Prasanna, P. (2022). Self pre-training with masked autoencoders for medical image classification and segmentation. *IEEE International Symposium on Biomedical Imaging (ISBI)*, 1–4.

Zhou, J., Wei, C., Wang, H., Shen, W., Xie, C., Yuille, A., & Kong, T. (2022). iBOT: Image BERT pre-training with online tokenizer. *International Conference on Learning Representations (ICLR)*.
