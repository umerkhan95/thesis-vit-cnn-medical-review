# Chapter 6: Hybrid CNN-ViT Architectures

## 6.1 Motivation

The first five years of deep learning for vision were dominated by convolutional neural networks (CNNs), and the period from 2020 onwards has been shaped by the rise of the Vision Transformer (ViT) (Dosovitskiy et al., 2021). Each family carries a distinct set of inductive priors that translate directly into very different behaviours on real datasets. Convolutions impose **locality, weight sharing, translation equivariance, and spatial subsampling** — properties that, as Wu et al. (2021) emphasise in CvT, allow CNNs to learn shift-, scale- and distortion-invariant low-level features with very little data. Self-attention, in contrast, offers **dynamic, content-dependent weighting, an unconstrained (global) receptive field, and the capacity to model arbitrary long-range dependencies** (Vaswani et al., 2017; Srinivas et al., 2021). Dai et al. (2021) phrase the trade-off succinctly: convolution has a strong inductive bias and therefore generalises well from small data but is capacity-limited, whereas self-attention has high model capacity but generalises poorly when data is scarce.

The empirical consequence has been well documented. ViT trained only on ImageNet-1k underperforms similarly-sized ResNets by several percentage points and only catches up when pretrained on JFT-300M (Dosovitskiy et al., 2021; Dai et al., 2021). Conversely, deep CNNs eventually saturate as datasets grow into the hundreds of millions of images because their static, input-independent filters cannot exploit the additional diversity (Dai et al., 2021). This complementarity motivates a third design family — **hybrid CNN–ViT architectures** — that aim to combine convolutional locality at early stages with self-attention global reasoning at later stages, or to interleave the two within a single block. The hypothesis is that hybrids inherit (i) the data efficiency and fast convergence of CNNs and (ii) the global context modelling and scaling behaviour of Transformers.

This chapter reviews five influential hybrid designs from 2021 — **CvT** (Wu et al., 2021), **CoAtNet** (Dai et al., 2021), **BoTNet** (Srinivas et al., 2021), **Mobile-Former** (Chen et al., 2021) and **LeViT** (Graham et al., 2021) — analyses their fusion strategies, summarises ImageNet evidence, and discusses why hybrids are particularly attractive for medical image classification, where datasets are typically small but global context (organ-level anatomy, lesion-to-background reasoning) is clinically essential.

## 6.2 Per-Paper Analysis

### 6.2.1 CvT — Convolutional vision Transformer (Wu et al., 2021)

**Problem.** Vanilla ViT (Dosovitskiy et al., 2021) treats an image as a 1D sequence of non-overlapping patches and discards the 2D spatial structure that CNNs exploit through receptive fields and pooling. As a consequence ViT underperforms similar-sized ResNets on ImageNet-1k unless pretrained on JFT-300M, and it requires explicit positional embeddings that limit input resolution flexibility (Wu et al., 2021).

**Hybrid design.** CvT introduces convolutions in two precise places within the Transformer backbone. First, the **Convolutional Token Embedding** replaces the linear patch embedding by an overlapping 2D convolution with stride; this is applied at the start of each of three stages, producing a CNN-like pyramidal hierarchy in which token count decreases and channel dimension increases between stages. Second, the **Convolutional Projection** replaces the position-wise linear projection used to compute Q, K, V inside Multi-Head Self-Attention (MHSA) with a depthwise-separable s×s convolution applied on a re-shaped 2D token map. A stride-2 "squeezed" convolutional projection is used for K and V (but stride 1 for Q), reducing token count fourfold and hence MHSA cost.

**Fusion location.** Convolutions sit *inside* every Transformer block (projection) and at the boundary of each stage (token embedding). Attention remains the principal mixing operator. Because spatial structure is preserved, **positional embeddings are dropped entirely** without degradation.

**Results.** CvT-13 (20 M params, 4.5 GFLOPs) reaches 81.6 % top-1 on ImageNet-1k, surpassing DeiT-B (86 M, 17.6 G) by 0.5 % with 63 % fewer parameters. CvT-W24 pretrained on ImageNet-22k achieves **87.7 %** top-1 without JFT data, surpassing ViT-L/16 by 2.5 % (Wu et al., 2021, Table 3).

**Limitations.** The hierarchical design is hand-crafted; convolutional projection adds bandwidth pressure on small accelerators; FLOPs reductions do not always translate to wall-clock speedups; and gains on dense-prediction tasks are reported only modestly.

### 6.2.2 CoAtNet — Marrying Convolution and Attention for All Data Sizes (Dai et al., 2021)

**Problem.** ViT enjoys higher capacity than ConvNets but generalises worse on small data. Ad-hoc hybrids exist but are unprincipled. Dai et al. ask: *how should convolution and attention be optimally combined inside a block, and how should blocks be vertically stacked?*

**Hybrid design.** CoAtNet provides two principled answers. (i) At the **block level**, depthwise convolution and relative self-attention are unified by summing a *global* static convolution kernel `w_{i-j}` with the dynamic attention logit `x_iᵀx_j` *before* the softmax, producing a "pre-normalisation relative attention" that is simultaneously translation-equivariant, input-adaptive and globally connected (Table 1 in the paper). (ii) At the **network level**, a five-stage layout `S0–S4` is searched among `C-C-C-C`, `C-C-C-T`, `C-C-T-T` and `C-T-T-T` (C = MBConv, T = Transformer). Generalisation tests on ImageNet-1k and capacity tests on JFT show that `C-C-T-T` strictly dominates in generalisation–capacity–transfer trade-offs, and is therefore the adopted layout.

**Fusion location.** Convolution dominates early stages (S0, S1, S2 are MBConv with squeeze-excitation), Transformers with relative attention dominate later stages (S3, S4). Within those Transformer stages, a depthwise convolution is *fused* into attention via the relative-attention parameterisation — it is more than a serial cascade.

**Results.** CoAtNet-3 reaches **84.5 %** top-1 on ImageNet-1k only and **87.6 %** with ImageNet-21k pretraining. CoAtNet-7 with JFT-3B reaches **90.88 %**, then a new state-of-the-art, with 1.5× less computation than ViT-G/14 (Dai et al., 2021, Table 5).

**Limitations.** Squeezed-attention is replaced by full quadratic attention in S3/S4 — memory scales with the spatial size at those stages; local-attention variants were tried but proved inefficient on TPU. The paper restricts itself to classification, leaving detection and segmentation for follow-up.

### 6.2.3 BoTNet — Bottleneck Transformers for Visual Recognition (Srinivas et al., 2021)

**Problem.** CNNs capture local patterns well but struggle to model the *long-range* dependencies that matter for instance segmentation and large-image classification. Pure-attention models (SASA, Axial-SASA, ViT) are difficult to implement efficiently for high-resolution input (1024×1024 in COCO).

**Hybrid design.** BoTNet performs an exceptionally minimal modification: it takes a standard ResNet-50/101/152 and **replaces only the 3×3 spatial convolutions in the final three bottleneck blocks (`c5` stack) with Multi-Head Self-Attention (MHSA) layers with 2D relative position encodings**. No hyperparameter, no normalisation, no optimiser is changed. Srinivas et al. demonstrate that a ResNet bottleneck whose 3×3 conv is replaced by MHSA is *structurally equivalent* to a Transformer block with a bottleneck residual, hence the name *Bottleneck Transformer*.

**Fusion location.** Strictly **serial late-stage**: convolutions handle stages c1–c4 (downsampling and local pattern extraction), self-attention handles c5 only, operating on the smallest, most semantic feature maps (14×14 or 32×32). The receptive field is global within the attended stage.

**Results.** On COCO instance segmentation with Mask R-CNN, BoT50 outperforms R50 by +1.2 mask AP (37.7 → 38.9 in the 3× schedule) with **1.2× fewer parameters** (20.8 M vs 25.5 M). BoT200 with 1280×1280 input reaches 49.7 box AP / 44.4 mask AP (Srinivas et al., 2021, Table 6). On ImageNet, BoT-S1-50 reaches 79.1 % top-1 in the improved schedule (200 epochs, RandAugment); larger T7 reaches **84.7 %** with 1.64× faster compute than EfficientNet-B7 (Table 10, Figure 5).

**Limitations.** Gains on ImageNet at 224×224 are small until scale jitter and longer training are added; this confirms that BoTNet's global-attention contribution is most useful at *high resolution*. Memory remains quadratic in spatial size within `c5`, so scaling to even larger feature maps becomes infeasible.

### 6.2.4 Mobile-Former — Bridging MobileNet and Transformer (Chen et al., 2021)

**Problem.** Hybrid designs at the time stacked convolutions and attention **in series**. For mobile / low-FLOP budgets (25 M–500 M MAdds), this serial design is inefficient: the Transformer is forced to operate on a long sequence of tokens from the convolutional stem, blowing up its quadratic cost.

**Hybrid design.** Mobile-Former is the only **parallel two-branch** design among the five. The *Mobile* branch is a stack of MobileNetV2/V3 inverted-residual blocks with dynamic ReLU (Chen et al., 2020) that processes the full HW×C feature map. The *Former* branch is a tiny Transformer (post-LN MHA + FFN, expansion 2) operating on **only M ≤ 6 globally-initialised learnable tokens**. A **two-way light-weight cross-attention bridge** connects them at every block:

- *Mobile → Former* (eqn. 1): tokens attend to image features (Q = tokens, K/V = image); projections on the image side are *removed* to save compute.
- *Former → Mobile* (eqn. 2): image features attend to tokens (Q = image, K/V = tokens); the query projection on the image side is removed.

This asymmetric removal of projections is critical — it makes the bridge consume <20 % of the total budget.

**Fusion location.** Continuous, bidirectional, token-level fusion at every block. Convolution and attention are not serially chained; they run in parallel and exchange information through the bridge.

**Results.** Mobile-Former-294M reaches **77.9 %** top-1 on ImageNet, outperforming MobileNetV3-1.0× (75.2 %) at similar FLOPs and beating LeViT (76.6 %) by 1.3 % at 17 % less computation (Chen et al., 2021, Table 3). On COCO RetinaNet detection, Mobile-Former gains +8.6 AP over MobileNetV3 backbones; an end-to-end Mobile-Former DETR variant outperforms DETR by 1.1 AP using 48 % of the FLOPs.

**Limitations.** Parameter-heavy classification head (Former + bridge add params even though FLOPs are low). At very small image sizes, Former and bridge dominate latency because their PyTorch implementations are less optimised than convolutions. The fixed M ≤ 6 token count is a bottleneck on tasks with many distinct global concepts.

### 6.2.5 LeViT — a Vision Transformer in ConvNet's Clothing (Graham et al., 2021)

**Problem.** ViT and DeiT (Touvron et al., 2021) are optimised for accuracy, not throughput. On commodity hardware (1 CPU thread, 1 GPU, ARM Graviton) they are 2–5× slower than EfficientNet at comparable accuracy. Graham et al. ask explicitly: *can we build a ViT-flavoured family that wins the speed-accuracy Pareto front?*

**Hybrid design.** LeViT re-introduces five conv-style design principles into ViT:

1. A **4-layer 3×3 convolutional patch stem** (stride 2 each) replaces ViT's single 16×16 conv, producing a 14×14 token map with ~184 MFLOPs (vs 1042 MFLOPs for ResNet-18 first 10 layers).
2. A **three-stage pyramid** with shrinking attention blocks (subsampled queries) between stages, mirroring ResNet's spatial-reduction pattern.
3. **No classification token** — final pooling is average pooling over BCHW activations.
4. **BatchNorm instead of LayerNorm** (fused into preceding convs at inference, ~2× GPU speedup).
5. **Learnable per-head attention bias** (function of pixel offset `|x−x'|, |y−y'|`) replaces positional embeddings.
6. **Smaller K than V** (D ∈ {16, 32}, V has 2D channels) to compress KV memory traffic.

**Fusion location.** Serial, **early conv → late attention**, but with attention operating on small (14×14, 7×7, 4×4) maps. Convolutions only appear in the patch extractor; the rest is attention + 1×1-conv MLPs.

**Results.** LeViT-128S (305 MFLOPs, 7.8 M params) reaches 76.6 % at **12 880 im/s** on GPU and 131 im/s on Intel CPU — at iso-accuracy, **5× faster than EfficientNet-B0** on CPU and 1.3× faster on GPU (Graham et al., 2021, Table 3). LeViT-384 reaches 82.6 % — on par with DeiT-Small but at half the FLOPs.

**Limitations.** LeViT does not exceed the absolute top-1 of CoAtNet or CvT-W24; its niche is *speed*, not accuracy. The attention bias is fixed-resolution and does not generalise to variable input sizes without retraining.

## 6.3 Fusion Strategies Taxonomy

The five papers collectively span the design space of CNN–Transformer fusion. Six axes are useful for classification.

**Axis 1 — Position of attention in the network depth (early ↔ late).** BoTNet (`c5` only) and LeViT (after a 4-conv stem) place attention *late*. CvT and CoAtNet interleave it from S3 onward. Mobile-Former runs attention *throughout*, in parallel with convolution.

**Axis 2 — Serial vs Parallel.** BoTNet, LeViT and (largely) CvT and CoAtNet are *serial*: conv blocks feed attention blocks. **Mobile-Former is the only fully parallel design**, with two co-evolving streams linked by a bidirectional bridge.

**Axis 3 — Token-level vs feature-map-level fusion.** CvT and CoAtNet operate on *token maps* but preserve 2D geometry between stages (token map is re-shaped to BCHW for convolution). BoTNet keeps full BCHW feature maps and adds MHSA on top. LeViT uses BCHW everywhere. Mobile-Former uniquely fuses across two different representations — BCHW features in *Mobile* and a tiny M×d token bag in *Former* — via cross-attention.

**Axis 4 — Depthwise convolution inside attention.** CvT explicitly replaces the linear Q/K/V projection with **depthwise-separable s×s convolutions**. CoAtNet fuses a static depthwise kernel directly into the attention logit through *relative attention* (eqn. 3 of the paper). BoTNet keeps standard 1×1 projections; LeViT uses 1×1 convs + BatchNorm; Mobile-Former applies depthwise convolution only in the Mobile branch.

**Axis 5 — Positional information.** Each paper handles position differently:

| Paper          | Position mechanism                                          |
|----------------|-------------------------------------------------------------|
| CvT            | None — overlapping conv token embedding implicitly encodes it |
| CoAtNet        | Input-independent relative attention bias `f(i−j)` (à la T5)   |
| BoTNet         | 2D relative position encodings (qrᵀ + qkᵀ)                    |
| Mobile-Former  | None on Mobile; tokens are randomly initialised globals       |
| LeViT          | Per-head learnable attention bias `B^h_{|x−x'|, |y−y'|}`       |

**Axis 6 — Spatial down-sampling.** All five adopt a CNN-style **hierarchical pyramid** (channels up, resolution down) — the strongest single trend in 2021 hybrid design and a clear repudiation of ViT's isotropic 16×16 patch design.

These axes are summarised in Table 6.1.

**Table 6.1 — Fusion strategy axes for the five reviewed hybrids.**

| Model         | Conv location                | Attn location           | Serial / Parallel | Depthwise conv in attn? | Position encoding              | Hierarchical? |
|---------------|------------------------------|-------------------------|-------------------|-------------------------|--------------------------------|---------------|
| CvT           | Stage stems + inside attn proj | Inside every block S1–S3 | Serial            | Yes (DW separable Q/K/V) | Implicit (overlap conv)        | Yes (3 stages) |
| CoAtNet       | S0–S2 (MBConv + SE)          | S3–S4 (relative MHSA)   | Serial + fused logit | Yes (kernel in logit)  | Relative bias `f(i−j)`         | Yes (5 stages) |
| BoTNet        | c1–c4 (ResNet bottlenecks)   | c5 only (3 MHSA blocks) | Serial            | No                      | 2D relative (qrᵀ + qkᵀ)        | Yes (ResNet)   |
| Mobile-Former | Mobile branch (MBConv+DY-ReLU) | Former branch (≤6 tokens) | Parallel (two-way bridge) | Yes (in Mobile only) | None (learnable tokens)        | Yes            |
| LeViT         | 4-layer 3×3 stem only        | All three stages        | Serial            | No (1×1 + BN)           | Per-head attention bias        | Yes (3 stages) |

## 6.4 Inductive Bias Trade-offs

Dai et al. (2021) provide the clearest empirical decomposition of the inductive-bias debate. They train five layouts (`C-C-C-C`, `C-C-C-T`, `C-C-T-T`, `C-T-T-T`, `ViT_REL`) with identical parameter budgets and observe two regimes (Figure 1 of CoAtNet):

- **Small-data (ImageNet-1k) generalisation:** `C-C-C-C ≈ C-C-C-T ≥ C-C-T-T > C-T-T-T ≫ ViT_REL`. More convolution stages → better generalisation. The pure-Transformer `ViT_REL` collapses.
- **Large-data (JFT-300M) capacity:** `C-C-T-T ≈ C-T-T-T > ViT_REL > C-C-C-T > C-C-C-C`. More Transformer stages → higher attainable capacity. Pure-conv `C-C-C-C` saturates earliest.

The conclusion is striking: **the optimal convolution-to-attention ratio is data-size dependent**. `C-C-T-T` is the only layout that lies on both Pareto fronts, which is why CoAtNet, CvT and LeViT all converge on a similar structural choice — three to four conv-heavy early stages followed by two attention-heavy late stages.

A second axis is the **per-block fusion intensity**. CvT and CoAtNet inject convolution *inside* attention (DW projection or relative-bias kernel), which Dai et al. argue improves generalisation "for free" because it re-introduces translation equivariance into the otherwise translation-blind attention operator. The CvT ablation (Table 8) corroborates: 0 conv-projection stages → 80.6 % top-1; 3 conv-projection stages → 81.6 %, a +1.0 % improvement at near-zero parameter cost.

Self-attention's strengths — **input-adaptive weighting and unrestricted receptive field** (Table 1 of CoAtNet) — only pay off when *enough* training signal is available to fit a non-static kernel. The flexibility cost is real: ViT requires JFT-300M to match ResNets on ImageNet (Dosovitskiy et al., 2021); BoTNet's pure-attention contribution only emerges past 83 % accuracy or 1024×1024 input (Srinivas et al., 2021); Mobile-Former needs explicit dynamic-ReLU parameter sharing across the bridge to make the small Transformer budget worthwhile (Chen et al., 2021, Table 4).

In summary, hybrids achieve a *favourable* point on the bias-flexibility curve: the convolutional early stages provide a strong prior that ensures the model can be trained from random initialisation on modest data, while the attention-heavy late stages keep the door open for scaling. This is the central case for adopting hybrids in domains — like medical imaging — where data is scarce yet global context matters.

## 6.5 Comparison Table

**Table 6.2 — ImageNet-1k results of the five hybrids and key reference points.** Accuracies are top-1 on ImageNet-1k validation at 224² unless otherwise noted. "Pretrain" indicates additional data beyond ImageNet-1k. Latency / throughput is reported by the authors; hardware differs (TPU-v3 for CoAtNet, V100 GPU + Intel + ARM for LeViT, etc.) so cross-paper latency must be interpreted directionally, not absolutely.

| Model              | Hybrid strategy                              | Params (M) | FLOPs (G) | ImageNet-1k top-1 (%) | Pretrain        | Latency / throughput note |
|--------------------|----------------------------------------------|------------|-----------|-----------------------|-----------------|---------------------------|
| CvT-13             | Conv token-embed + DW-conv Q/K/V             | 20.0       | 4.5       | 81.6                  | ImageNet-1k     | ≈ DeiT-S speed             |
| CvT-21             | as above (deeper)                            | 32.0       | 7.1       | 82.5                  | ImageNet-1k     | -                          |
| CvT-W24 ↑384       | wide variant @ 384²                          | 277        | 193       | **87.7**              | ImageNet-22k    | SOTA without JFT (2021)    |
| CoAtNet-0          | C-C-T-T, rel-attn + MBConv fused             | 25         | 4.2       | 81.6                  | ImageNet-1k     | -                          |
| CoAtNet-3          | as above (larger)                            | 168        | 34.7      | 84.5                  | ImageNet-1k     | -                          |
| CoAtNet-3 (21K→1K) | 21K pretrain                                 | 168        | 34.7      | 87.6                  | ImageNet-21k    | -                          |
| CoAtNet-7          | scaled to JFT-3B                             | 2 440      | 2 586     | **90.88**             | JFT-3B          | 1.5× less compute than ViT-G |
| BoT50              | ResNet-50 with MHSA in c5                    | 20.8       | ≈4.3      | 78.3 (200 ep, RandAug) | ImageNet-1k    | 20 % fewer params than R50 |
| BoT-S1-50          | stride-1 MHSA in c5                          | 20.8       | 4.3       | 79.1                  | ImageNet-1k     | 1.64× faster than EffNet-B7 at iso-acc (T7) |
| BoTNet T7          | scaled hybrid                                | 75         | 45.8      | **84.7**              | ImageNet-1k     | 1.64× compute speedup      |
| Mobile-Former-26M  | Parallel MobileNet ↔ Former (≤6 tokens)      | 3.2        | 0.026     | 64.0                  | ImageNet-1k     | Low-FLOP regime            |
| Mobile-Former-294M | as above                                     | 11.4       | 0.294     | **77.9**              | ImageNet-1k     | Beats MobileNetV3 +1.3 % @ 0.83× FLOPs |
| Mobile-Former-508M | as above (larger)                            | 14.0       | 0.508     | 79.3                  | ImageNet-1k     | -                          |
| LeViT-128S         | 4-conv stem + pyramid attn                   | 7.8        | 0.305     | 76.6                  | ImageNet-1k     | 12 880 im/s GPU, 131 im/s CPU |
| LeViT-256          | as above (deeper)                            | 18.9       | 1.12      | 81.6                  | ImageNet-1k     | 6 582 GPU im/s              |
| LeViT-384          | as above                                     | 39.1       | 2.35      | **82.6**              | ImageNet-1k     | ½ FLOPs of DeiT-S @ same acc |
| **References**     |                                              |            |           |                       |                 |                            |
| ResNet-50          | Pure CNN                                     | 25         | 4.1       | 76.2                  | -               | -                          |
| EfficientNet-B7    | Pure CNN (NAS)                               | 66         | 37        | 84.7                  | -               | -                          |
| ViT-B/16           | Pure ViT                                     | 86         | 17.6 (224²) | 77.9                | ImageNet-21k    | -                          |
| DeiT-B             | ViT + distillation                           | 86         | 17.6      | 81.8                  | ImageNet-1k     | -                          |
| Swin-B             | Window-based ViT (hybrid-like)               | 88         | 47        | 84.2                  | ImageNet-1k     | -                          |

Three patterns deserve emphasis. First, **every hybrid beats its closest pure-ViT counterpart at comparable budget on ImageNet-1k** (CvT-13 > DeiT-B by 0.5 % at 1/3 the params; LeViT-384 ≈ DeiT-S at ½ FLOPs; Mobile-Former-294M > LeViT at 0.83× FLOPs). Second, **the headline SOTA numbers from this 2021 cohort are held by CoAtNet** (90.88 % with JFT-3B) and **CvT-W24** (87.7 % without JFT). Third, **the speed-accuracy frontier on CPU and edge hardware is owned by LeViT and Mobile-Former** — both of which are explicit speed-first designs.

## 6.6 Relevance to Medical Imaging

Medical image classification combines three properties that map almost perfectly onto the hybrid CNN-ViT design philosophy:

**(1) Small data.** Public medical datasets — CheXpert (224 K studies), MIMIC-CXR (377 K), ISIC dermatology (≈ 70 K), HAM10000 (10 K), various histopathology corpora (TCGA WSIs) — are several orders of magnitude smaller than JFT-300M. Pure ViT consistently underperforms in this regime (Matsoukas et al., 2021; Liu et al., 2021). The inductive-bias evidence assembled by CoAtNet predicts directly that a hybrid with several convolutional early stages will outperform a pure ViT trained from random initialisation on, say, 50 K dermoscopic images.

**(2) Global context matters clinically.** Many diagnostic tasks require relating distant regions: in chest radiography, mediastinal contour interacts with lung-field opacities; in histopathology a tumour bud cannot be classified without the surrounding stroma; in retinal fundus images, micro-aneurysm grading depends on vessel topology across the whole image. CNNs at typical input resolution see this only through stacked convolutions; self-attention models it natively. The BoTNet finding — that pure-attention gains widen at high resolution and on small objects — is directly relevant to chest X-rays (1024² typical) and digital slides (multi-megapixel).

**(3) Compute budgets are real.** Medical AI is increasingly deployed on point-of-care devices (ultrasound carts, portable X-ray units, smartphones for dermatology triage) and inside hospital firewalls with constrained GPU access. The CPU-friendly Pareto front established by LeViT (12 880 im/s on V100, 131 im/s on Xeon) and Mobile-Former (294M FLOPs, beats MobileNetV3) is exactly what is needed for embedded medical inference.

**Predicted ordering for medical use-cases (qualitative).**

- *Dermatology / pathology patch classification, small dataset (10 K–100 K):* CvT and CoAtNet-0/1 are likely first picks — strong inductive bias, hierarchical, modest size. The translation-equivariance preserved by the depthwise-separable convolutional projection (CvT) or the relative-attention kernel fusion (CoAtNet) is helpful when augmentation budgets are limited.
- *High-resolution radiology (chest X-ray 1024², mammography):* BoTNet's design is attractive because the global-attention block sits on c5 where the feature map is small enough for full attention, while c1–c4 efficiently digest the high-resolution input. Srinivas et al. show large gains on small-object segmentation in COCO — analogous to nodule / lesion detection in radiology.
- *Edge / mobile dermatology and point-of-care ultrasound:* Mobile-Former and LeViT dominate. Mobile-Former's parallel design lets a tiny global-context Transformer (≤ 6 tokens) reason about whole-image structure (skin background, illumination) while the MobileNet branch does the heavy local feature extraction — a natural fit for triage apps.
- *Whole-slide pathology with ImageNet-22k transfer:* CoAtNet-3 (87.6 %) and CvT-W24 (87.7 %) are the strongest backbones because their generalisation gap is small and they transfer cleanly when fine-tuned on 21K then on a slide corpus.

**Caveats.** Several published benchmarks (Matsoukas et al., 2021; Mehta et al., 2022; van Sonsbeek and Worring, 2022) report that hybrids' margin over well-tuned CNNs on medical data is task-dependent. Domain-specific pretraining (RadImageNet, BiomedCLIP) often matters more than architecture choice. The architectural choice should therefore be made jointly with the pretraining strategy: hybrids amplify the value of large-scale pretraining, but cannot substitute for it. Distillation (DeiT, LeViT) and domain-adaptive fine-tuning are essential complements.

In conclusion, the 2021 hybrid wave demonstrates that the binary "CNN vs ViT" framing was always a false dichotomy. The most useful question for medical imaging research is not *which* family but *at what stage and via what fusion mechanism* to inject each inductive bias. Of the five papers reviewed, CoAtNet provides the deepest theoretical justification, CvT the cleanest plug-and-play backbone, BoTNet the cheapest high-resolution upgrade for existing ResNet pipelines, Mobile-Former the most innovative parallel design for edge deployment, and LeViT the strongest speed-accuracy operating point on commodity hardware. All five remain relevant reference points for medical-imaging architecture choices in 2025–2026.

---

## Bibliography

Chen, Y., Dai, X., Chen, D., Liu, M., Dong, X., Yuan, L., & Liu, Z. (2021). *Mobile-Former: Bridging MobileNet and Transformer*. arXiv:2108.05895.

Chen, Y., Dai, X., Liu, M., Chen, D., Yuan, L., & Liu, Z. (2020). *Dynamic ReLU*. ECCV.

Dai, Z., Liu, H., Le, Q. V., & Tan, M. (2021). *CoAtNet: Marrying Convolution and Attention for All Data Sizes*. NeurIPS. arXiv:2106.04803.

Dosovitskiy, A., Beyer, L., Kolesnikov, A., Weissenborn, D., Zhai, X., Unterthiner, T., Dehghani, M., Minderer, M., Heigold, G., Gelly, S., Uszkoreit, J., & Houlsby, N. (2021). *An Image is Worth 16×16 Words: Transformers for Image Recognition at Scale*. ICLR. arXiv:2010.11929.

Graham, B., El-Nouby, A., Touvron, H., Stock, P., Joulin, A., Jégou, H., & Douze, M. (2021). *LeViT: a Vision Transformer in ConvNet's Clothing for Faster Inference*. ICCV. arXiv:2104.01136.

He, K., Zhang, X., Ren, S., & Sun, J. (2016). *Deep Residual Learning for Image Recognition*. CVPR.

Howard, A., Sandler, M., Chu, G., Chen, L.-C., Chen, B., Tan, M., Wang, W., Zhu, Y., Pang, R., Vasudevan, V., Le, Q. V., & Adam, H. (2019). *Searching for MobileNetV3*. ICCV.

Liu, Z., Lin, Y., Cao, Y., Hu, H., Wei, Y., Zhang, Z., Lin, S., & Guo, B. (2021). *Swin Transformer: Hierarchical Vision Transformer using Shifted Windows*. ICCV.

Matsoukas, C., Haslum, J. F., Söderberg, M., & Smith, K. (2021). *Is it Time to Replace CNNs with Transformers for Medical Images?* ICCV Workshop on Computer Vision for Automated Medical Diagnosis.

Mehta, S., Rastegari, M. (2022). *MobileViT: Light-weight, General-purpose, and Mobile-friendly Vision Transformer*. ICLR.

Sandler, M., Howard, A., Zhu, M., Zhmoginov, A., & Chen, L.-C. (2018). *MobileNetV2: Inverted Residuals and Linear Bottlenecks*. CVPR.

Srinivas, A., Lin, T.-Y., Parmar, N., Shlens, J., Abbeel, P., & Vaswani, A. (2021). *Bottleneck Transformers for Visual Recognition*. CVPR. arXiv:2101.11605.

Tan, M., & Le, Q. V. (2019). *EfficientNet: Rethinking Model Scaling for Convolutional Neural Networks*. ICML.

Touvron, H., Cord, M., Douze, M., Massa, F., Sablayrolles, A., & Jégou, H. (2021). *Training Data-Efficient Image Transformers & Distillation Through Attention* (DeiT). ICML.

van Sonsbeek, T., & Worring, M. (2022). *Transformers in Medical Computer Vision*. arXiv preprint.

Vaswani, A., Shazeer, N., Parmar, N., Uszkoreit, J., Jones, L., Gomez, A. N., Kaiser, Ł., & Polosukhin, I. (2017). *Attention is All You Need*. NeurIPS.

Wu, H., Xiao, B., Codella, N., Liu, M., Dai, X., Yuan, L., & Zhang, L. (2021). *CvT: Introducing Convolutions to Vision Transformers*. ICCV. arXiv:2103.15808.

---

*Chapter 6 of "Vision Transformers vs Convolutional Neural Networks for Medical Image Classification" — Masters thesis review, Department of Computer & Information Systems Engineering, NED University of Engineering & Technology, Karachi, Pakistan.*
