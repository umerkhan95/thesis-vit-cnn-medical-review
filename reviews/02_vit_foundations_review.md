# Chapter 2: Vision Transformer Foundations

## 2.1 From NLP to Vision

The Transformer architecture was originally proposed for natural language
processing by [Vaswani et al. 2017] in the seminal paper *Attention Is All
You Need*. Prior sequence-to-sequence models, dominated by recurrent neural
networks (RNNs), Long Short-Term Memory networks (LSTMs) and gated recurrent
units (GRUs), aligned computation to symbol positions, which inherently
serialised training and made it difficult to model long-range dependencies.
The Transformer eliminated recurrence and convolution entirely, relying
instead on *self-attention* to draw global dependencies between any pair of
input tokens in O(1) sequential operations. Within three years, the same
architecture had been scaled to >100B parameters in language models and
achieved state-of-the-art on essentially every NLP benchmark.

The motivation for porting this success to vision was twofold. First, the
quadratic-cost-but-massively-parallel nature of self-attention maps
naturally onto modern accelerators (TPUs, A100 GPUs), suggesting that
sufficiently scaled vision models could overtake convolutional networks
(CNNs). Second, CNNs encode strong inductive biases — translation
equivariance and locality — which, while data-efficient, may constrain the
hypothesis space and prevent the model from learning genuinely global
relationships such as long-range texture context, anatomical co-occurrence
in medical scans, or scene-level semantics. The fundamental research
question — *can a near-vanilla Transformer compete with CNN backbones on
image classification?* — was answered affirmatively by [Dosovitskiy et al.
2020], igniting the Vision Transformer (ViT) line of work that this chapter
reviews.

## 2.2 Per-Paper Analysis

### 2.2.1 Attention Is All You Need [Vaswani et al. 2017]

**Problem.** Recurrent sequence-transduction networks cannot be parallelised
across positions, and information must traverse O(n) steps to relate
distant tokens, making long-range dependency learning expensive and
unstable.

**Method.** The Transformer is a stacked encoder-decoder of N = 6 layers,
each composed of (i) multi-head self-attention and (ii) a position-wise
feed-forward network, with residual connections and layer normalisation
wrapping every sub-layer. The fundamental operation is *scaled dot-product
attention* over packed query, key and value matrices Q, K, V:

```
Attention(Q, K, V) = softmax( Q K^T / sqrt(d_k) ) V        (Eq. 2.1)
```

where d_k is the key dimension and the scaling factor 1/sqrt(d_k) prevents
the dot products from growing in magnitude and driving the softmax into
saturated low-gradient regions. *Multi-head* attention performs h = 8
parallel attention functions on linearly projected subspaces:

```
MultiHead(Q, K, V) = Concat(head_1, ..., head_h) W^O
head_i              = Attention(Q W_i^Q, K W_i^K, V W_i^V)  (Eq. 2.2)
```

with d_k = d_v = d_model / h = 64. Because attention is order-invariant,
*sinusoidal positional encodings* are added to the input embeddings:

```
PE(pos, 2i)   = sin( pos / 10000^(2i/d_model) )
PE(pos, 2i+1) = cos( pos / 10000^(2i/d_model) )            (Eq. 2.3)
```

allowing relative offsets to be expressed as linear functions of position.

**Results.** On WMT 2014 English-German, the *big* Transformer achieved
28.4 BLEU (>2 BLEU over the previous best including ensembles); on
English-French, 41.8 BLEU after 3.5 days on 8 P100 GPUs — a fraction of the
training cost of ConvS2S or GNMT ensembles. The model also generalised to
English constituency parsing (91.3 F1 with 4 layers, WSJ-only training).

**Limitation.** Self-attention has O(n^2 · d) per-layer complexity, which
becomes prohibitive for long sequences. For images naively treated as
pixel sequences (e.g. 224 × 224 = 50,176 tokens), the memory cost is
infeasible, foreshadowing the patch-tokenisation trick later adopted by
ViT.

### 2.2.2 An Image is Worth 16×16 Words: Vision Transformer [Dosovitskiy et al. 2020]

**Problem.** Whether a pure Transformer — without convolution-specific
inductive biases of locality and translation equivariance — can match CNN
backbones on image classification, and what data scale this requires.

**Method.** An input image x ∈ R^(H×W×C) is reshaped into N = HW/P^2
non-overlapping patches x_p ∈ R^(N×(P^2·C)) of size P × P (typically
16 × 16). Each patch is flattened and linearly projected to a D-dimensional
*patch embedding* via a trainable matrix E ∈ R^((P^2·C) × D). A learnable
`[class]` token z_0^0 = x_class is prepended (BERT-style) so its
final-layer state z_L^0 represents the image. Learnable 1-D position
embeddings E_pos ∈ R^((N+1) × D) encode position. The forward pass is:

```
z_0     = [ x_class ; x_p^1 E ; x_p^2 E ; ... ; x_p^N E ] + E_pos
z'_l    = MSA( LN(z_{l-1}) ) + z_{l-1},      l = 1..L
z_l     = MLP( LN(z'_l)    ) + z'_l,         l = 1..L
y       = LN( z_L^0 )                                       (Eq. 2.4)
```

where MSA is multi-head self-attention (Eq. 2.2) and the MLP has a GELU
non-linearity. Three variants are proposed: ViT-Base (12 layers, D = 768,
86M params), ViT-Large (24 layers, D = 1024, 307M params) and ViT-Huge
(32 layers, D = 1280, 632M params).

**Results.** When pre-trained on the in-house JFT-300M (303M images,
18k classes), ViT-H/14 reaches **88.55% top-1 on ImageNet**, **90.72%** on
ImageNet-ReaL, **94.55%** on CIFAR-100 and **77.63%** on the 19-task VTAB
suite, matching or surpassing the BiT-L ResNet152x4 and Noisy-Student
EfficientNet-L2 baselines while using **substantially less pre-training
compute (≈2.5k TPUv3-core-days versus 9.9k–12.3k)**.

**Limitation.** When pre-trained only on ImageNet-1k (1.3M images), ViT
*underperforms* a comparable ResNet by several points; ImageNet-21k (14M
images) closes the gap; JFT-300M is required to exceed it. ViT is therefore
strongly data-hungry — a critical issue for medical imaging where datasets
of 300M labelled scans simply do not exist.

### 2.2.3 Swin Transformer: Hierarchical Vision Transformer using Shifted Windows [Liu et al. 2021]

**Problem.** ViT produces a single low-resolution feature map and computes
attention globally with O((hw)^2) complexity in the number of patches,
making it (a) unsuitable as a backbone for dense prediction (detection,
segmentation) which needs multi-scale features and high-resolution feature
maps, and (b) computationally intractable for high-resolution images.

**Method.** Swin builds a *hierarchical* representation analogous to a CNN
pyramid. The image is split into 4 × 4 patches and processed in four
stages. After each stage, a *patch merging* layer concatenates 2 × 2
neighbouring patch features and applies a linear projection, halving spatial
resolution while doubling channels, yielding feature maps at strides 4, 8,
16 and 32 — directly compatible with FPNs and U-Nets.

The key innovation is *Window-based Multi-head Self-Attention* (W-MSA).
Self-attention is computed inside non-overlapping M × M windows (M = 7 by
default). Complexity per layer drops from O(4hwC^2 + 2(hw)^2 C) (global
MSA) to O(4hwC^2 + 2M^2 hwC) — linear in image size hw. To allow
information to flow *between* windows without paying the global cost, Swin
introduces *Shifted Window MSA* (SW-MSA): in consecutive blocks, the window
partition is shifted by (⌊M/2⌋, ⌊M/2⌋) pixels. Two successive Swin blocks
compute:

```
ẑ^l   = W-MSA(  LN(z^{l-1}) ) + z^{l-1}
z^l   = MLP (  LN(ẑ^l)     ) + ẑ^l
ẑ^{l+1} = SW-MSA( LN(z^l)  ) + z^l
z^{l+1} = MLP (  LN(ẑ^{l+1}) ) + ẑ^{l+1}                  (Eq. 2.5)
```

Attention inside a window includes a learnable *relative position bias*
B ∈ R^(M^2 × M^2):

```
Attention(Q, K, V) = softmax( Q K^T / sqrt(d) + B ) V       (Eq. 2.6)
```

An efficient *cyclic-shift* batching trick implements the shifted partition
without padding.

**Results.** Swin-L (197M params, ImageNet-22k pre-training) reaches
**87.3% top-1 on ImageNet-1k**. As a detection backbone, Swin-L with
HTC++ obtains **58.7 box AP / 51.1 mask AP on COCO test-dev** (+2.7 / +2.6
over the previous SOTA). On ADE20K semantic segmentation it achieves
**53.5 mIoU val**, +3.2 over SETR. The shifted-window scheme adds only
≈3% latency over W-MSA while restoring cross-window modelling.

**Limitation.** Window sizes and stage counts remain hyperparameters; the
shifted-window mechanism introduces implementation complexity (cyclic shift,
mask generation) absent from vanilla ViT. The hierarchical design also
reintroduces some convolution-like locality bias that may or may not be
desirable for ultra-long-range medical image dependencies.

### 2.2.4 Training Data-Efficient Image Transformers and Distillation Through Attention [Touvron et al. 2020]

**Problem.** ViT's reliance on JFT-300M makes it impractical for most
research groups and for domains where huge labelled datasets do not exist
(notably medicine). Can a Transformer reach competitive ImageNet accuracy
when trained *only* on ImageNet-1k, on a single workstation?

**Method.** Architecturally DeiT is identical to ViT-B but is trained with
(i) strong data augmentation (RandAugment, Mixup, CutMix, random erasing,
repeated augmentation), (ii) heavy regularisation (stochastic depth, label
smoothing, weight decay), and (iii) AdamW with a cosine schedule. The core
methodological contribution is *distillation through attention*. A
*distillation token* z_dist (analogous to the class token) is appended to
the patch sequence. After the final Transformer block, its representation
is fed to a separate linear classifier whose target is the *hard* label
predicted by a teacher network:

```
L_global^hardDistill = 0.5 · L_CE( ψ(Z_s), y     )
                     + 0.5 · L_CE( ψ(Z_s), y_t   )          (Eq. 2.7)
```

where y_t = argmax_c Z_t(c) is the teacher's argmax decision. *Hard*
distillation is shown to outperform classical *soft* (KL-divergence)
distillation:

```
L_global = (1-λ) · L_CE( ψ(Z_s), y )
         + λ τ^2 · KL( ψ(Z_s/τ), ψ(Z_t/τ) )                 (Eq. 2.8)
```

Three variants are proposed: DeiT-Ti (5M params), DeiT-S (22M, ResNet-50
class) and DeiT-B (86M).

**Results.** DeiT-B (no distillation) reaches **81.8% top-1 on ImageNet-1k**
training only on ImageNet — already matching ViT-B pre-trained on JFT.
With distillation from a RegNetY-16GF teacher, DeiT-B⚗ (224) reaches
**83.4%** and DeiT-B⚗ at 384 resolution reaches **85.2%**, outperforming
the JFT-300M-trained ViT-L at a fraction of the compute (53 GPU-hours on 8
GPUs). Crucially, *the best teacher is a CNN, not another Transformer*,
because the CNN's inductive bias is transferred through distillation.

**Limitation.** Distillation requires a strong pre-trained teacher; the
hard-label scheme couples the student to the teacher's idiosyncrasies. The
gain over plain ImageNet-1k training depends on heavy augmentation that may
distort medical images.

### 2.2.5 Pyramid Vision Transformer: A Versatile Backbone for Dense Prediction Without Convolutions [Wang et al. 2021]

**Problem.** ViT's columnar (single-scale, 16- or 32-stride) output is
mismatched to dense-prediction pipelines (RetinaNet, Mask R-CNN, Semantic
FPN, DETR) that consume multi-scale feature pyramids. Using ViT directly
with 4 × 4 patches exhausts GPU memory.

**Method.** PVT is a *pure-Transformer* backbone with a CNN-style four-stage
pyramid producing feature maps F_1, F_2, F_3, F_4 of strides 4, 8, 16, 32.
A *progressive shrinking* patch-embedding layer at the start of each stage
reduces spatial dimensions. To make high-resolution attention tractable,
PVT replaces standard MHA with *Spatial-Reduction Attention* (SRA): keys
and values are spatially down-sampled by a reduction ratio R_i before
attention:

```
SR(x)   = Norm( Reshape(x, R_i) · W^S )
head_j  = Attention( Q W_j^Q, SR(K) W_j^K, SR(V) W_j^V )
SRA(Q, K, V) = Concat(head_0, ..., head_{N_i}) W^O          (Eq. 2.9)
```

The attention itself is the standard scaled dot product
softmax(q·k^T / sqrt(d_head)) v. SRA reduces the cost of attention on K, V
by a factor of R_i^2, making 4 × 4 patches at stage 1 feasible.

**Results.** PVT-Large (61M params) achieves **81.7% top-1 on ImageNet-1k**.
As a detection backbone, PVT-Small + RetinaNet reaches **40.4 AP on COCO
val2017**, surpassing ResNet-50 + RetinaNet (36.3 AP) by +4.1 points with
fewer parameters. PVT-Large + RetinaNet (3× + multi-scale) reaches
**43.4 AP**, beating ResNeXt-101-64×4d while using 30% fewer parameters.
Combined with DETR, PVT enables the first entirely convolution-free
object-detection pipeline (34.7 AP, +2.4 over ResNet-50 DETR). On ADE20K
with Semantic FPN, PVT-Large reaches **42.1 mIoU**, +1.9 over
ResNeXt-101-64×4d.

**Limitation.** Image-classification accuracy is comparable to but not
dramatically better than DeiT/Swin; SRA's down-sampling discards
fine-grained K/V information that may matter for small lesions in medical
imaging; relative position bias is not used (added in PVTv2).

## 2.3 Key Mechanisms

### 2.3.1 Scaled Dot-Product and Multi-Head Self-Attention

Every model in this chapter is built on the same primitive defined in
Eq. 2.1 and lifted to multiple heads in Eq. 2.2. In an L-layer Transformer
the per-layer complexity is O(n^2 d) where n is the token count and d the
model dimension, versus O(k n d^2) for a convolution of kernel k and O(n d^2)
for a recurrent layer [Vaswani et al. 2017, Table 1]. Crucially, the
*maximum path length* between any two positions in self-attention is O(1),
versus O(n) for recurrent and O(log_k n) for dilated convolutional layers —
this is the structural reason ViT-class models learn long-range image
dependencies that escape CNN receptive fields.

### 2.3.2 Positional Encoding

Because attention is permutation-equivariant, position must be injected
explicitly. Three schemes dominate the literature:

| Scheme | First used | Note |
|---|---|---|
| Sinusoidal fixed (Eq. 2.3) | Vaswani 2017 | Generalises to longer sequences |
| Learnable 1-D | ViT, DeiT | Simpler, performs comparably for fixed input size |
| Learnable 2-D / relative bias | Swin (Eq. 2.6), PVT | Aware of image topology, transferable across resolutions via bi-cubic interpolation |

[Dosovitskiy et al. 2020] report that ViT learns row–column structure from
1-D embeddings alone, but Swin's relative bias yields +1.2% top-1 over
absolute embeddings.

### 2.3.3 Patch Tokenisation

ViT-style patch embedding is a P × P convolution with stride P, mapping an
H × W × 3 image to N = HW/P^2 tokens of dimension D. Patch size trades off
sequence length (compute) against spatial granularity (accuracy). For 224 ×
224 input and P = 16, N = 196 — far smaller than treating each pixel as a
token. Smaller patches (P = 4 in Swin, PVT) preserve more spatial detail at
the cost of longer sequences, motivating the windowed / spatially reduced
attention schemes.

### 2.3.4 Hierarchical Feature Maps

Swin and PVT both reintroduce a CNN-style pyramid. The justifications are
(i) dense-prediction heads (FPN, U-Net) expect multi-scale features, and
(ii) attention complexity is contained by either local windows (Swin) or
spatial reduction of K, V (PVT). The price is that two of the four
"transformer-native" properties — single resolution and pure global
attention — are sacrificed. For medical imaging this trade-off is usually
favourable: lesions occupy widely varying scales (a tumour may be 5% of the
image or 50%), making multi-resolution features essential.

### 2.3.5 Knowledge Distillation

DeiT's *distillation token* (Eq. 2.7) is a transformer-native distillation
scheme: a dedicated token interacts with patch tokens through self-attention
and is supervised by the teacher's hard label. This differs from classical
soft distillation (Eq. 2.8) by (a) using the argmax decision rather than
the temperature-softened logits, and (b) introducing a second classifier
head rather than averaging logits. Empirically, hard distillation gains
+1.2% over soft distillation, and DeiT⚗ ensembling the two heads gains
another +0.5%.

## 2.4 The Data-Hunger Problem and Its Solutions

The recurring narrative across these five papers is that the Transformer's
weak inductive bias is both its blessing (it can learn anything, given
enough data) and its curse (it requires enough data to learn it). Three
quantitative anchors:

1. **ViT-L/16 on ImageNet-1k from scratch ≈ 76.5% top-1**, *worse* than a
   ResNet-152 of similar compute.
2. **ViT-L/16 pre-trained on JFT-300M ≈ 87.8% top-1** — better than every
   CNN benchmark at the time.
3. **DeiT-B with ImageNet-1k + distillation = 83.4% top-1**, removing the
   JFT requirement entirely.

The literature offers four complementary remedies, summarised below:

| Remedy | Paper(s) | Mechanism |
|---|---|---|
| Massive supervised pre-training | ViT | 14M (I21k) → 300M (JFT) images |
| Strong augmentation + regularisation | DeiT, Swin | RandAug, Mixup, CutMix, repeated aug, stochastic depth |
| Knowledge distillation | DeiT | CNN teacher transfers inductive bias via attention token |
| Architectural inductive bias | Swin, PVT | Hierarchy + locality (windows) or spatial reduction |
| Self-supervised pre-training | ViT §4.6 (preliminary), MAE/DINO (later) | Masked-patch prediction; closes gap on ImageNet-1k |

For medical imaging, where labelled datasets typically range from 10^3 to
10^5 images, three of these matter most: distillation from a CNN teacher
already trained on ImageNet, architectural priors that re-introduce
locality (Swin, PVT), and self-supervised pre-training on unlabelled medical
scans.

## 2.5 Comparison Table

| Model | Year | Params (B variant) | ImageNet-1k Top-1 | Pre-training data | Key innovation |
|---|---|---|---|---|---|
| Transformer (NLP) [Vaswani et al. 2017] | 2017 | 65M (base) / 213M (big) | — (BLEU 28.4 / 41.8) | WMT EN-DE / EN-FR | Scaled dot-product + multi-head self-attention; replaces recurrence |
| ViT-B/16 [Dosovitskiy et al. 2020] | 2020 | 86M | 77.9 (I1k) / 84.0 (I21k) / 85.3 (JFT) | I1k / I21k (14M) / JFT-300M | Image as 16 × 16 patch sequence; near-vanilla Transformer in vision |
| ViT-H/14 [Dosovitskiy et al. 2020] | 2020 | 632M | **88.55** (JFT) | JFT-300M | Scale demonstration |
| DeiT-B [Touvron et al. 2020] | 2020 | 86M | 81.8 | ImageNet-1k only | Data-efficient training recipe |
| DeiT-B⚗ ↑384 [Touvron et al. 2020] | 2020 | 87M | **85.2** | ImageNet-1k only | Distillation token + hard distillation from CNN teacher |
| Swin-B [Liu et al. 2021] | 2021 | 88M | 83.5 (I1k) / 86.4 (I22k) | I1k / I22k | Shifted-window MSA; hierarchical pyramid; linear complexity |
| Swin-L [Liu et al. 2021] | 2021 | 197M | **87.3** (I22k) | ImageNet-22k | Scale demonstration of hierarchical ViT |
| PVT-Large [Wang et al. 2021] | 2021 | 61M | 81.7 | ImageNet-1k | Progressive shrinking pyramid + Spatial-Reduction Attention |

Notes: I1k = ImageNet-1k (1.28M imgs, 1k classes); I21k/I22k = ImageNet-21k/22k
(14M imgs); JFT-300M = Google's in-house 303M-image dataset.

## 2.6 Implications for Medical Imaging Adoption

Four properties of medical image classification create a particularly
demanding test bed for the architectures reviewed above.

**(1) Scarce labelled data.** Public medical datasets are several orders of
magnitude smaller than JFT-300M. ChestX-ray14 has ≈112k images, ISIC-2019
dermoscopy ≈25k, BraTS MRI ≈2k, and many institution-specific datasets fall
below 1k labelled cases. Naive ViT pre-training is therefore impossible.
This squarely positions DeiT-style distillation, Swin/PVT-style
architectural priors, and self-supervised pre-training (MAE, DINO, SimMIM
applied to ImageNet or to unlabelled radiology archives) as the *practical*
entry points for clinical adoption. In particular, [Touvron et al. 2020]'s
demonstration that the best teacher is a CNN aligns well with the strong
existing inventory of ImageNet-pretrained ResNets and EfficientNets routinely
used in medical literature.

**(2) High native resolution.** Histopathology whole-slide images can exceed
100k × 100k pixels, mammograms are typically 4k × 3k, and CT/MR volumes
add a third dimension. The O(n^2) scaling of vanilla ViT attention makes
direct application infeasible at native resolution. Swin's window-based
attention (O(M^2 hw)) and PVT's spatial-reduction attention (O((hw)^2 / R^2))
both reduce complexity to *linear* in pixel count, which is what permits
their use as backbones for radiology and pathology pipelines.

**(3) Multi-scale lesions.** Pathology demands attention to micron-scale
nuclear features and millimetre-scale tissue architecture in the same
image. CT lung-nodule detection sees nodules of 3–30 mm against a
30 × 30 cm field. The hierarchical pyramids of Swin and PVT — generating
feature maps at strides 4, 8, 16 and 32 — map directly onto multi-scale
detection and segmentation heads (Mask R-CNN, U-Net, FPN, DETR) that
clinicians have been using with CNN backbones for years.

**(4) Long-range anatomical context.** Unlike natural images where the
object of interest is usually centred and roughly object-sized, a single
medical scan often requires *global* reasoning (e.g. comparing a suspicious
lesion to the contralateral organ, or correlating apical and basal lung
opacities). The O(1) maximum path length of self-attention [Vaswani et al.
2017, Table 1] is exactly the property a CNN's bounded receptive field
lacks. Even ViT — despite limitations elsewhere — demonstrates in
[Dosovitskiy et al. 2020, Fig. 7-right] that *some attention heads attend
to most of the image already in the lowest layers*, a property that
intuitively suits whole-organ reasoning.

Taken together, the foundations laid by [Vaswani et al. 2017],
[Dosovitskiy et al. 2020], [Touvron et al. 2020], [Liu et al. 2021] and
[Wang et al. 2021] provide the architectural and methodological vocabulary
required for the subsequent medical-imaging adaptations reviewed in later
chapters of this thesis. ViT establishes the patch-tokenisation paradigm
that all medical ViTs inherit; DeiT supplies the data-efficient training
recipe and distillation token now standard in medical ViT papers; Swin and
PVT supply the hierarchical, dense-prediction-friendly backbones that
underpin TransUNet, Swin-UNETR, Swin-Unet and most modern medical
segmentation models.

---

## Bibliography

[Vaswani et al. 2017] Vaswani, A., Shazeer, N., Parmar, N., Uszkoreit, J.,
Jones, L., Gomez, A. N., Kaiser, Ł., & Polosukhin, I. (2017). *Attention Is
All You Need*. In Advances in Neural Information Processing Systems 30
(NIPS 2017), Long Beach, CA, USA. arXiv:1706.03762.

[Dosovitskiy et al. 2020] Dosovitskiy, A., Beyer, L., Kolesnikov, A.,
Weissenborn, D., Zhai, X., Unterthiner, T., Dehghani, M., Minderer, M.,
Heigold, G., Gelly, S., Uszkoreit, J., & Houlsby, N. (2020). *An Image is
Worth 16×16 Words: Transformers for Image Recognition at Scale*. In
International Conference on Learning Representations (ICLR 2021).
arXiv:2010.11929.

[Liu et al. 2021] Liu, Z., Lin, Y., Cao, Y., Hu, H., Wei, Y., Zhang, Z.,
Lin, S., & Guo, B. (2021). *Swin Transformer: Hierarchical Vision
Transformer using Shifted Windows*. In Proceedings of the IEEE/CVF
International Conference on Computer Vision (ICCV 2021), pp. 10012–10022.
arXiv:2103.14030.

[Touvron et al. 2020] Touvron, H., Cord, M., Douze, M., Massa, F.,
Sablayrolles, A., & Jégou, H. (2020). *Training Data-Efficient Image
Transformers & Distillation Through Attention*. In Proceedings of the
38th International Conference on Machine Learning (ICML 2021), PMLR 139:
10347–10357. arXiv:2012.12877.

[Wang et al. 2021] Wang, W., Xie, E., Li, X., Fan, D.-P., Song, K.,
Liang, D., Lu, T., Luo, P., & Shao, L. (2021). *Pyramid Vision
Transformer: A Versatile Backbone for Dense Prediction Without
Convolutions*. In Proceedings of the IEEE/CVF International Conference
on Computer Vision (ICCV 2021), pp. 568–578. arXiv:2102.12122.
