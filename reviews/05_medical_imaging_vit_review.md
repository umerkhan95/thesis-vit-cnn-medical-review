# Chapter 5: Vision Transformers Applied to Medical Imaging

## 5.1 Why Adopt ViTs in Medical (Global Context, Long-Range Dependencies, Multi-modal Fusion, Scaling)

Medical image analysis has been dominated by CNNs — particularly the U-Net family — for nearly a decade [Ronneberger et al., 2015]. Yet by 2020 a consistent failure mode had become impossible to ignore: convolutions are intrinsically local. A stacked dilated kernel still has a bounded effective receptive field, and the texture, shape and size of pathology vary widely across patients, scanners and protocols. As Chen et al. observe, CNN encoders "generally yield weak performance especially for target structures that show large inter-patient variation in terms of texture, shape and size" [Chen et al., 2021]. Manzari et al. extend the argument to classification: medical backgrounds are scattered and the discriminative cue sits in a global context that a locally biased CNN under-weights, often making texture-driven decisions that collapse under distribution shift [Manzari et al., 2023].

The Vision Transformer (ViT) of Dosovitskiy et al. flipped this constraint by treating an image as a sequence of patch tokens with multi-head self-attention (MHSA), so every token can attend to every other token at every layer. For medical images this is attractive for four reasons. First, **long-range dependency modelling**: ventricle boundaries in neonatal ultrasound, ground-glass opacities in chest CT, and tumour-to-organ relations can only be resolved by aggregating spatially distant evidence [Valanarasu et al., 2021; Hatamizadeh et al., 2021]. Second, **global context for ambiguous backgrounds** lets the network jointly reason about foreground and large low-contrast regions, suppressing false positives [Manzari et al., 2023]. Third, **multi-modal fusion**: the token abstraction is modality-agnostic, so CT, multi-channel MRI (FLAIR/T1/T1gd/T2), X-ray, OCT, ultrasound and histopathology project into a shared sequence space — UNETR exploits this for 4-channel brain MRI [Hatamizadeh et al., 2021]. Fourth, **transferability and scaling**: ImageNet-pretrained transformers transfer well as encoders, and unlike CNNs they keep benefiting from data and parameters [Chen et al., 2021; Cao et al., 2021].

These claims are not free. Self-attention is quadratic in token count, medical training sets are small (hundreds to a few thousand annotated volumes), and the inductive biases that make CNNs sample-efficient (locality, translation equivariance) are precisely what ViTs discard. The five papers reviewed here — MedViT [Manzari et al., 2023], TransUNet [Chen et al., 2021], Swin-UNet [Cao et al., 2021], Medical Transformer (MedT) [Valanarasu et al., 2021] and UNETR [Hatamizadeh et al., 2021] — together define the design space through which ViTs are being domesticated for clinical imaging.

## 5.2 Per-Paper Analysis

### 5.2.1 MedViT — Robust Hybrid Transformer for Classification [Manzari et al., 2023]

**Problem.** Generalised classification across 12 heterogeneous 2D modalities (chest X-ray, OCT, dermoscopy, blood/tissue/path microscopy, abdominal CT) with adversarial robustness — non-negotiable for safety-critical diagnosis.

**ViT adaptation.** A four-stage hierarchical hybrid in the spirit of CvT/CMT. Each stage contains an *Efficient Convolution Block* (ECB) followed by a *Local Transformer Block* (LTB). The ECB injects locality via Multi-Head Convolutional Attention (MHCA, a grouped 3×3 + 1×1 conv replacing the token mixer) and a Locally Feed-Forward Network (LFFN, 3×3 depth-wise conv between two 1×1 projections). The LTB combines Efficient Self-Attention (ESA, with average-pooled K and V to cut quadratic cost) with an MHCA branch, concatenated before the LFFN — jointly mixing low-frequency (attention) and high-frequency (conv) signals.

**Medical-specific trick.** The *Patch Momentum Changer* (PMC) interpolates per-channel mean/variance of one image's feature map onto the normalised tokens of another with mixed labels. This pushes the network toward shape/style rather than texture, directly addressing the adversarial texture-bias problem; applied only at stage 1 where it empirically helped most.

**Dataset.** MedMNIST-v2 (12 datasets, 708,000+ images) [Yang et al., 2021].

**Results.** MedViT-S: 94.2 % average AUC / 85.1 % average ACC, beating ResNet-50@224 by ~1.9 AUC and Google AutoML by 1.5 AUC. MedViT-T* (with PMC) lifts FGSM accuracy on TissueMNIST from 9.6 % (ResNet-18) to 48.0 % and PGD from 9.0 % to 39.2 % — 4–5× more robust under attack.

**Limitations.** Evaluation is only on 28×28 → 224×224 upsampled MedMNIST; no native-resolution radiographs, no 3D, no segmentation. Robustness is demonstrated against gradient attacks, not natural scanner/demographic shift.

### 5.2.2 TransUNet — Transformers Make Strong Encoders [Chen et al., 2021]

**Problem.** Multi-organ abdominal CT (Synapse, 8 organs) and cardiac MRI (ACDC, 3 structures), where U-Net struggles on small irregular organs (pancreas, gallbladder).

**ViT adaptation.** A hybrid R50-ViT encoder: ResNet-50 extracts a feature map; the 1/16-resolution feature is tokenised and passed through 12 ViT layers. Intermediate ResNet maps at 1/2, 1/4 and 1/8 are routed through U-Net skip connections to a *Cascaded Upsampler* (CUP) decoder. This was the first transformer-based medical segmentation framework and made CNN-then-Transformer with skip connections canonical.

**Medical-specific trick.** Patches come from CNN features, not raw pixels — the transformer sees semantically rich tokens while the decoder recovers boundaries from low-level CNN cues, remedying the "transformer-only loses fine details" failure mode.

**Dataset.** Synapse Multi-Atlas (30 CT, 8 organs); ACDC (100 cardiac MRI).

**Results.** On Synapse, 77.48 % DSC / 31.69 mm HD — +1.91 DSC over R50-AttnUNet, +8.67 over V-Net. A pure ViT-CUP baseline scores only 67.86 % DSC, so CNN skip-connections add ~10 DSC.

**Limitations.** 2D slice-by-slice (no inter-slice context); R50 + ViT is memory-hungry at 512×512; small-organ DSC (gallbladder 63.13 %, pancreas 55.86 %) lags large organs badly.

### 5.2.3 Swin-UNet — Pure Transformer U-Shape [Cao et al., 2021]

**Problem.** Same Synapse / ACDC benchmarks; the question: *can we drop convolutions entirely?*

**ViT adaptation.** Every conv layer of U-Net is replaced with Swin Transformer blocks. The encoder uses 4×4 patches, four hierarchical stages with W-MSA / SW-MSA (window + shifted-window MHSA) and patch-merging downsampling. The decoder mirrors the encoder using a novel *Patch Expanding* layer that performs 2× upsampling by tensor reshape rather than transposed conv or bilinear interpolation. Skip connections concatenate at 1/4, 1/8, 1/16 scales [Cao et al., 2021].

**Medical-specific trick.** Patch expanding is parameter-light and preserves the token grid the next Swin block expects, beating bilinear interp by +3 DSC and transposed conv by +1.5 DSC. Encoder initialised from ImageNet-pretrained Swin-Tiny.

**Dataset.** Synapse (18 train / 12 test); ACDC (70/10/20).

**Results.** 79.13 % DSC / 21.55 HD on Synapse — **+1.65 DSC and –10.14 mm HD over TransUNet**. On ACDC, 90.00 % DSC vs TransUNet 89.71 %, R50-ViT 87.57 %.

**Limitations.** Authors note the model is "severely affected by pre-training" — ImageNet-Swin-T is a suboptimal start and medical pre-training is left as future work. Strictly 2D; scaling from tiny to base barely moves DSC (79.13 → 79.25), signalling data-limited capacity.

### 5.2.4 Medical Transformer (MedT) — Gated Axial Attention [Valanarasu et al., 2021]

**Problem.** Segmentation under severe scarcity — brain ventricle ultrasound (1,300), gland histology GlaS (165), MoNuSeg nuclei (44). Standard ViTs need millions of images to learn positional encodings; medical sets are 3–4 orders of magnitude smaller.

**ViT adaptation.** Two innovations. (i) *Gated Axial-Attention*: building on axial attention (factorising 2D attention into height- and width-axis 1D attentions, *O(h²w²) → O(hw(h+w))*), MedT adds four learnable scalars *G_Q, G_K, G_V1, G_V2* that gate the contribution of relative positional encodings to Q, K, V. When encodings are unreliable (small data) the gates drive their influence toward zero. (ii) *Local-Global (LoGo)*: a shallow global branch processes the whole image, a deeper local branch processes 16 non-overlapping I/4 × I/4 patches, and outputs are summed before the segmentation head.

**Medical-specific trick.** The whole design is data-efficient by construction — axial factorisation reduces attention parameters; gating prevents broken positional priors from poisoning attention; LoGo keeps the global branch shallow (anti-overfit) while the local branch sees high-resolution detail.

**Dataset.** Brain US (1,300); GlaS (165); MoNuSeg (44).

**Results.** F1 / IoU: Brain US 88.84 / 81.34 (Res-UNet 87.50 / 79.61); GlaS 81.02 / 69.61 (Res-UNet 78.83 / 65.95); MoNuSeg 79.55 / 66.17 (Res-UNet 79.49 / 66.07) — a **1.3–4.8 % F1 lift** over the best CNN baseline.

**Limitations.** Only small 2D datasets; no Synapse comparison; gating scalars are not analysed for what value they converge to.

### 5.2.5 UNETR — 3D Volumetric Transformer Encoder [Hatamizadeh et al., 2021]

**Problem.** Volumetric 3D segmentation on BTCV (13 abdominal organs) and MSD brain tumour (4-channel MRI) and spleen. Slicing 3D volumes into 2D loses inter-slice context; full 3D CNNs have aggressive locality.

**ViT adaptation.** UNETR tokenises the 3D volume directly: a *H × W × D × C* input is divided into non-overlapping 16×16×16 patches, projected to 768-d tokens, and processed by a 12-layer ViT. Intermediate outputs at layers 3, 6, 9, 12 are reshaped to spatial tensors and routed through a *CNN-based decoder* with deconvolutions and 3×3×3 convolutions in a U-Net skip pattern. The decoder is convolutional because, as the authors note, "transformers are unable to properly capture localised information, despite their great capability of learning global context."

**Medical-specific trick.** Direct 3D tokenisation captures volumetric context 2D ViT methods miss; 16³ patches keep the sequence length tractable (a 96³ crop yields 216 tokens). Loss is soft-Dice + cross-entropy.

**Dataset.** BTCV (30 CT, 13 organs); MSD brain tumour (484 multi-modal MRI); MSD spleen (41 CT).

**Results.** BTCV Standard leaderboard: **0.856 Dice, new SOTA**, beating CoTr (0.844), TransUNet (0.811), SETR. Free Competition: 0.891 Dice vs nnU-Net 0.888. MSD brain whole-tumour: 0.789 vs TransUNet 0.706 (+8.3); MSD spleen: 0.964 vs TransUNet 0.950. Inference time 12.08 s/volume — only nnU-Net is faster, ~2× faster than other transformer methods.

**Limitations.** 92.58 M parameters and 41.19 GFLOPs — heavier than 3D U-Net (19.07 M). ImageNet pre-training did not help. Fixed patch resolution throughout forfeits Swin-style hierarchical multi-scale.

## 5.3 Architectural Adaptations

The five papers crystallise four orthogonal adaptation axes.

**Dimensionality (2D vs 3D).** Four of five (MedViT, TransUNet, Swin-UNet, MedT) operate on 2D slices. Only UNETR tokenises native 3D patches. Its sequence length scales as *N = HWD/P³*, so it uses *P = 16* and a 96³ crop to stay tractable — but 2.7–8.3 Dice-point gains on MSD brain sub-regions over 2D transformer methods confirm volumetric tokenisation is worth the cost [Hatamizadeh et al., 2021].

**Hierarchical Features.** TransUNet and Swin-UNet both adopt the U-shaped hierarchy. TransUNet outsources it to a ResNet-50 stem (CNN does the pyramid, ViT does the bottleneck); Swin-UNet builds the hierarchy *inside* the transformer via patch-merging and shifted windows. MedViT uses a 4-stage pyramid (stride 4/8/16/32) for classification. UNETR breaks the trend: its transformer keeps fixed resolution and the decoder rebuilds the pyramid from intermediate layers z₃, z₆, z₉, z₁₂.

**Gating and Local–Global Attention.** MedT's gated relative positional encodings and LoGo two-branch design address data scarcity directly — conceptually related to Swin's shifted windows but with an explicit reliability gate. MedViT's MHCA is a different flavour of locality injection: grouped convolutions replace attention in early stages where the receptive field is small and attention is wasteful.

**Hybrid vs Pure Designs.** TransUNet (CNN encoder + ViT bottleneck + CNN decoder), MedViT (CNN-Transformer hybrid blocks) and UNETR (ViT encoder + CNN decoder) are explicit hybrids. Swin-UNet is the strongest *pure-transformer* claim — even its upsampler is patch-rearranged. MedT is pure-attention (axial) but its gating is essentially a band-aid for small-data attention.

## 5.4 Performance vs CNN Baselines Reported in Each Paper

| Paper | Task | Best CNN baseline | Best ViT result | Δ |
|---|---|---|---|---|
| MedViT [Manzari 2023] | MedMNIST-2D avg ACC | ResNet-50@224 82.1 % | MedViT-S 85.1 % | **+3.0 %** |
| MedViT | MedMNIST-2D avg AUC | ResNet-50@224 92.3 % | MedViT-S 94.2 % | **+1.9 AUC** |
| MedViT | TissueMNIST FGSM adv. ACC | ResNet-18 9.6 % | MedViT-T* 48.0 % | **+38.4 %** |
| MedViT | RetinaMNIST AUC | Google AutoML 0.750 | MedViT-S 0.773 | **+2.3 AUC** |
| TransUNet [Chen 2021] | Synapse DSC | R50-AttnUNet 75.57 | TransUNet 77.48 | **+1.91 DSC** |
| TransUNet | Synapse HD (mm, ↓) | R50-AttnUNet 36.97 | TransUNet 31.69 | **–5.28 mm** |
| TransUNet | Synapse vs pure ViT-CUP | ViT-CUP 67.86 DSC | TransUNet 77.48 | **+9.62 DSC** |
| Swin-UNet [Cao 2021] | Synapse DSC | U-Net 76.85 | Swin-UNet 79.13 | **+2.28 DSC** |
| Swin-UNet | Synapse HD (mm, ↓) | Att-UNet 36.02 | Swin-UNet 21.55 | **–14.47 mm** |
| Swin-UNet | ACDC DSC | R50 U-Net 87.55 | Swin-UNet 90.00 | **+2.45 DSC** |
| MedT [Valanarasu 2021] | Brain US F1 | Res-UNet 87.50 | MedT 88.84 | **+1.34 F1** |
| MedT | GlaS F1 | Res-UNet 78.83 | MedT 81.02 | **+2.19 F1** |
| MedT | MoNuSeg F1 | Res-UNet 79.49 | MedT 79.55 | **+0.06 F1** |
| UNETR [Hatamizadeh 2021] | BTCV Standard Dice | nnU-Net (baseline) | UNETR 0.856 | **SOTA on leaderboard** |
| UNETR | MSD Brain WT Dice | UNet 0.766 | UNETR 0.789 | **+2.3 Dice** |
| UNETR | MSD Brain TC Dice | UNet 0.664 | UNETR 0.761 | **+9.7 Dice** |
| UNETR | MSD Spleen Dice | UNet 0.953 | UNETR 0.964 | **+1.1 Dice** |

Two patterns deserve emphasis. First, ViT gains are largest where global context matters most — small irregular organs (gallbladder, pancreas), heterogeneous tumour cores, and Hausdorff distance (edge-sensitive) where Swin-UNet's –14.47 mm drop is dramatic. Second, the smallest gain (MedT on MoNuSeg, +0.06 F1) occurs on the smallest dataset (44 images), reinforcing the data-efficiency caveat.

## 5.5 Data Efficiency Tricks

Sample efficiency is the defining tension in medical ViT work; each paper attacks it differently.

**ImageNet pre-training.** TransUNet and Swin-UNet both initialise encoders from ImageNet (R50 + ViT-B/16; Swin-Tiny). Swin-UNet's authors flag this as suboptimal and call for end-to-end medical pre-training [Cao et al., 2021]. UNETR found that ImageNet weights did *not* help its 3D encoder, since 3D patch projections cannot be initialised from 2D. MedViT and MedT train from scratch and compensate via architecture (hybrid locality) and gating respectively.

**Hybrid CNN-Transformer.** TransUNet, MedViT and UNETR hybridise explicitly for two reasons: (i) inductive bias — CNNs carry locality and translation equivariance for free; (ii) low-level feature recovery — CNN skip-connections (TransUNet) and CNN decoders (UNETR) inject high-resolution detail that pure transformers cannot recover. MedViT's ECB is the most fine-grained hybrid, mixing conv and attention *within* every transformer block.

**Augmentation and regularisation.** Standard rotation/flip everywhere. MedViT's PMC, a feature-space CutMix that swaps per-channel moments between training images at token level, contributed 1.5–3.1 % ACC on OCT, Tissue, Retina and PathMNIST and was the largest single driver of adversarial robustness [Manzari et al., 2023]. UNETR uses 90/180/270° rotation, flip, scale and intensity shifts plus 4-fold ensembling. MedT's LoGo is itself a form of multi-scale augmentation.

**Gated positional encoding.** MedT's four gating scalars per attention head modulate the relative positional bias; on unreliable encodings the gates converge toward zero, disabling broken positional priors rather than letting them poison attention [Valanarasu et al., 2021].

**Patch resolution as a regulariser.** UNETR's ablation shows reducing patches from 32³ to 16³ improves spleen Dice by 1.1 % and brain by 0.8 % — finer tokens give more positions to attend to, at cubic memory cost.

## 5.6 Comparison Table

| Paper | Task | Dataset | ViT Variant | Key Metric | vs CNN Baseline |
|---|---|---|---|---|---|
| MedViT [Manzari 2023] | 2D Classification (12 modalities) | MedMNIST-v2 (708k images) | Hybrid CNN+ViT, 4-stage pyramid, ECB+LTB blocks, PMC aug | 94.2 % avg AUC / 85.1 % avg ACC; FGSM robust ACC 48.0 % | ResNet-50: 92.3 AUC / 82.1 ACC; ResNet-18 FGSM 9.6 % → +38.4 % |
| TransUNet [Chen 2021] | 2D Multi-organ + Cardiac Segmentation | Synapse (30 CT, 8 organs); ACDC (100 MRI) | R50-ViT-B/16 encoder + CUP decoder + 3 skip-connections | 77.48 DSC / 31.69 HD (Synapse) | R50-AttnUNet 75.57 DSC / 36.97 HD → +1.91 DSC, –5.28 HD |
| Swin-UNet [Cao 2021] | 2D Multi-organ + Cardiac Segmentation | Synapse; ACDC | Pure Swin Transformer U-shape with patch-expanding upsampler | 79.13 DSC / 21.55 HD (Synapse); 90.00 DSC (ACDC) | TransUNet 77.48 / 31.69 → +1.65 DSC, –10.14 HD; U-Net 76.85 → +2.28 |
| MedT [Valanarasu 2021] | 2D Segmentation under data scarcity | Brain US (1,300); GlaS (165); MoNuSeg (44) | Gated axial-attention + LoGo (local-global) two-branch | F1 88.84 / 81.02 / 79.55 on three datasets | Res-UNet 87.50 / 78.83 / 79.49 → +1.34 / +2.19 / +0.06 F1 |
| UNETR [Hatamizadeh 2021] | 3D Volumetric Segmentation | BTCV (30 CT, 13 organs); MSD brain (484 MRI); MSD spleen (41 CT) | 12-layer ViT-B/16 on 16³ 3D patches + CNN U-Net-style decoder | 0.856 BTCV Dice (SOTA leaderboard); 0.789 / 0.585 / 0.761 brain WT/ET/TC | nnU-Net 0.888 (Free Competition baseline); +1.5 % avg Dice on brain over UNet, +9.7 % on TC |

## 5.7 Unresolved Issues

**Compute and memory.** Transformer-based medical models remain expensive. UNETR has 92.58 M parameters and 41.19 GFLOPs; TransUNet 96.07 M [Hatamizadeh et al., 2021]. 3D nnU-Net by contrast is 19.07 M parameters at 412.65 GFLOPs — fewer parameters but more FLOPs from dense conv. Quadratic self-attention forces every paper into a compromise: TransUNet attends only at 1/16 resolution; Swin-UNet uses windows; MedT axially factorises; UNETR uses large 16³ patches; MedViT pools K, V. None achieves full-resolution and full-volume attention simultaneously, and edge deployment (point-of-care ultrasound, mobile X-ray) is still out of reach.

**Interpretability.** MedViT shows Grad-CAM overlays focusing more tightly on the lesion than ResNet-18 [Manzari et al., 2023], but attention rollout is noisy and no paper presents a clinically validated interpretability protocol (e.g., radiologist agreement on attention maps). For regulated diagnostic devices this blocks FDA 510(k) and EU CE-MDR pathways that increasingly require explainability.

**Robustness.** Only MedViT stress-tests against FGSM/PGD adversarial attacks [Manzari et al., 2023]. The segmentation papers report no robustness numbers under realistic medical perturbations — Gaussian noise simulating low-dose CT, motion blur, scanner-induced contrast shift, multi-site distribution drift. Bortsova et al. showed medical CNNs are highly fragile under imperceptible perturbation; whether transformers inherit or escape this is unestablished.

**Validation gap.** Four of five papers report on small held-out splits (12 cases Synapse, 20 ACDC) from single-site, single-protocol datasets. No paper reports external validation across hospitals, scanners or countries. For deployment in Pakistan, where CT/MRI vendor mixes differ from US/EU benchmarks and disease prevalence (TB, HCC) skews differently, this gap is decisive.

**Pre-training strategy.** Swin-UNet flags ImageNet pre-training as suboptimal [Cao et al., 2021]; UNETR finds no benefit in 3D [Hatamizadeh et al., 2021]. A medical-image equivalent of JFT-300M — self-supervised pre-training on millions of unlabelled DICOMs — was an open problem at publication and only partially closed since (MoCo-CXR, SMIT, SwinMM).

**Architectural convergence.** The field has *not* converged. Pure ViT (Swin-UNet, MedT), hybrid (TransUNet, MedViT), and ViT-encoder-CNN-decoder (UNETR) all post wins on different benchmarks. The design space (patch size, attention factorisation, pre-training corpus, decoder choice) has not been systematically swept. The claim "ViTs beat CNNs in medical imaging" must be qualified: *some* ViTs beat *some* CNNs on *some* benchmarks under *some* training budgets, and the typical 1–3 % margin sits well within the variance introduced by data partitioning and augmentation.

---

## Bibliography

Cao, H., Wang, Y., Chen, J., Jiang, D., Zhang, X., Tian, Q., & Wang, M. (2021). Swin-Unet: Unet-like pure transformer for medical image segmentation. *arXiv preprint arXiv:2105.05537*.

Chen, J., Lu, Y., Yu, Q., Luo, X., Adeli, E., Wang, Y., Lu, L., Yuille, A. L., & Zhou, Y. (2021). TransUNet: Transformers make strong encoders for medical image segmentation. *arXiv preprint arXiv:2102.04306*.

Dosovitskiy, A., Beyer, L., Kolesnikov, A., Weissenborn, D., Zhai, X., Unterthiner, T., Dehghani, M., Minderer, M., Heigold, G., Gelly, S., et al. (2021). An image is worth 16×16 words: Transformers for image recognition at scale. *International Conference on Learning Representations (ICLR)*.

Hatamizadeh, A., Tang, Y., Nath, V., Yang, D., Myronenko, A., Landman, B., Roth, H. R., & Xu, D. (2021). UNETR: Transformers for 3D medical image segmentation. *arXiv preprint arXiv:2103.10504*. (Published at WACV 2022.)

Isensee, F., Jaeger, P. F., Kohl, S. A. A., Petersen, J., & Maier-Hein, K. H. (2021). nnU-Net: a self-configuring method for deep learning-based biomedical image segmentation. *Nature Methods*, 18(2), 203–211.

Liu, Z., Lin, Y., Cao, Y., Hu, H., Wei, Y., Zhang, Z., Lin, S., & Guo, B. (2021). Swin Transformer: Hierarchical vision transformer using shifted windows. *Proceedings of the IEEE/CVF International Conference on Computer Vision (ICCV)*, 10012–10022.

Manzari, O. N., Ahmadabadi, H., Kashiani, H., Shokouhi, S. B., & Ayatollahi, A. (2023). MedViT: A robust vision transformer for generalized medical image classification. *Computers in Biology and Medicine*, 157, 106791. (Preprint: arXiv:2302.09462.)

Ronneberger, O., Fischer, P., & Brox, T. (2015). U-Net: Convolutional networks for biomedical image segmentation. *Medical Image Computing and Computer-Assisted Intervention (MICCAI)*, LNCS 9351, 234–241.

Touvron, H., Cord, M., Douze, M., Massa, F., Sablayrolles, A., & Jégou, H. (2021). Training data-efficient image transformers & distillation through attention. *International Conference on Machine Learning (ICML)*, 10347–10357.

Valanarasu, J. M. J., Oza, P., Hacihaliloglu, I., & Patel, V. M. (2021). Medical Transformer: Gated axial-attention for medical image segmentation. *Medical Image Computing and Computer-Assisted Intervention (MICCAI)*, Springer LNCS 12901, 36–46. (Preprint: arXiv:2102.10662.)

Vaswani, A., Shazeer, N., Parmar, N., Uszkoreit, J., Jones, L., Gomez, A. N., Kaiser, Ł., & Polosukhin, I. (2017). Attention is all you need. *Advances in Neural Information Processing Systems (NeurIPS)*, 30.

Wang, H., Zhu, Y., Green, B., Adam, H., Yuille, A., & Chen, L.-C. (2020). Axial-DeepLab: Stand-alone axial-attention for panoptic segmentation. *European Conference on Computer Vision (ECCV)*, 108–126.

Yang, J., Shi, R., Wei, D., Liu, Z., Zhao, L., Ke, B., Pfister, H., & Ni, B. (2021). MedMNIST v2: A large-scale lightweight benchmark for 2D and 3D biomedical image classification. *arXiv preprint arXiv:2110.14795*. (Published in *Scientific Data*, 2023.)
