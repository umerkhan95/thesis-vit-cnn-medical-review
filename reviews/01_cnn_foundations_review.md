# Chapter 1: CNN Foundations

## 1.1 Overview

Between 2012 and 2017, convolutional neural networks (CNNs) became the default architecture for image recognition. The catalyst was AlexNet's 2012 ILSVRC win, but the chapter that followed was defined by a single axis of design pressure: how to make networks *deeper* without prohibitive cost in optimization difficulty, parameter count, or inference latency. The five architectures examined here represent distinct answers. VGG [Simonyan & Zisserman 2014] established that uniformly stacked 3×3 convolutions could replace large filters and that depth itself was the dominant accuracy lever. GoogLeNet/Inception [Szegedy et al. 2014] argued the opposite — efficient *width* via multi-scale parallel branches with 1×1 reductions — to bound FLOPs while increasing representational capacity. ResNet [He et al. 2015] resolved the optimization barrier exposed by VGG-style stacking through identity shortcuts, enabling networks of 100–1000+ layers and winning ILSVRC 2015. DenseNet [Huang et al. 2016] generalized shortcuts into all-to-all concatenation within blocks, matching ResNet at roughly one-third the parameters. MobileNet [Howard et al. 2017] decoupled spatial filtering from channel mixing via depthwise separable convolutions, producing models small enough for on-device inference. Together these papers define the design vocabulary — depth, skip connectivity, factorization, dense reuse, separable convolution — that every later architecture, including Vision Transformers, either inherits or explicitly rejects.

## 1.2 Per-Paper Analysis

### 1.2.1 VGG [Simonyan & Zisserman 2014]

**Problem.** Following AlexNet, ILSVRC 2013 entries chased accuracy by tuning the first-layer receptive field and dense multi-scale evaluation. The role of *depth* as an independent design variable had not been isolated. The paper asks: holding every other choice fixed, how far can ILSVRC accuracy be pushed by adding weight layers? Prior small-filter work (Ciresan et al., 2011; Goodfellow et al., 2014) had only been demonstrated on small datasets, leaving the question open at ImageNet scale.

**Method.** The authors fix the template to stacked 3×3 convolutions with stride 1 and padding 1, interleaved with 2×2 max-pooling and terminated by three FC layers and a softmax, then sweep depth from 11 to 19 weight layers (configurations A–E). The justification is that a stack of three 3×3 convolutions has the same effective receptive field as a 7×7 layer but with ~55% fewer parameters (3·3²C² = 27C² versus 7²C² = 49C²) and two additional non-linearities. Config C also probes 1×1 convolutions as a parameter-light way to inject non-linearity without enlarging the receptive field. Training uses SGD with momentum 0.9, weight decay 5·10⁻⁴, dropout 0.5 on FC layers, and multi-scale training crops (S ∈ [256, 512]).

**Results.** On ILSVRC-2012 validation, VGG-19 with multi-scale training reaches 24.8% top-1 / 7.5% top-5; single-model VGG-19 test error of 7.1% beats GoogLeNet's 7.9% by 0.9 points. The team secured 2nd in ILSVRC-2014 classification and 1st in localization. The ablation shows error decreasing monotonically from A (29.6% top-1) to D (25.6%), validating depth as the dominant driver. Config C is *worse* than D despite added non-linearity, indicating spatial context matters more than non-linearity at fixed depth.

**Limitations.** VGG's central weakness is parameter and memory cost. With 138M parameters — 121M of which sit in the first two FC-4096 layers — VGG-16 is 4–8× heavier than ResNet-152 and 32× heavier than MobileNet-1.0, yet less accurate. Training required 2–3 weeks on a 4-GPU system. Accuracy saturates at 19 layers: pushing deeper produces the *degradation* problem later diagnosed by [He et al. 2015]. VGG poses the question — what stops us going deeper than 19? — without providing the answer.

### 1.2.2 GoogLeNet/Inception [Szegedy et al. 2014]

**Problem.** Naively scaling width or depth hits two coupled walls: parameter count grows quadratically with chained filter banks, inflating overfitting risk, and compute grows quadratically while many learned weights drift to zero, wasting the budget. The authors frame this through Arora et al.'s result that an optimal sparse topology can be constructed layer-by-layer from activation correlations, but anchor it to the constraint that GPU hardware is inefficient on sparse operations. The problem: approximate a sparse multi-scale architecture using dense building blocks that current hardware runs fast.

**Method.** The Inception module places 1×1, 3×3, and 5×5 convolutions plus a 3×3 max-pool in *parallel* on the same input, then concatenates their outputs. To bound compute, a 1×1 "reduction" convolution precedes each expensive branch, projecting channels into a low-dimensional bottleneck. The 1×1 convolutions serve dual duty: dimension reduction and ReLU non-linearity injection. GoogLeNet stacks nine such modules over a conventional convolutional stem, replaces the FC head with global average pooling (improving top-1 by 0.6%), and adds two *auxiliary classifiers* at intermediate layers (4a, 4d) to inject gradient signal during training (weighted 0.3, discarded at inference).

**Results.** GoogLeNet wins ILSVRC-2014 classification with 6.67% top-5 error (7-model ensemble) — a 56.5% relative reduction over AlexNet's 2012 entry; single-model top-5 is 7.89%. The architecture uses 12× *fewer* parameters than AlexNet (~6.8M vs 60M) while being more accurate, and was designed under a 1.5 G multiply-add inference budget. On ILSVRC-2014 detection, the same backbone reaches 43.9% mAP, nearly double the 22.6% of the 2013 winner.

**Limitations.** The architecture is structurally complex and brittle: hyperparameters were arrived at through manual search guided loosely by Hebbian/sparsity intuition. The authors acknowledge openly that "whether [the design's quality] can be attributed to the guiding principles … is still questionable." Auxiliary classifiers were later shown (Inception-v3) to provide regularization more than gradient flow. Modules are hand-engineered per stage and resist straightforward depth scaling. The 22-layer ceiling indicates width-via-branches alone does not solve the optimization problem at greater depth.

### 1.2.3 ResNet [He et al. 2015]

**Problem.** VGG and GoogLeNet had both stopped at 19–22 layers. Deeper was not blocked by overfitting — both training *and* test error *increased* when plain networks were deepened from 18 to 56 layers on CIFAR-10. This "degradation problem" is counterintuitive: a deeper network can in principle represent any shallower network by setting added layers to identity, so it should never have higher training error. The empirical fact that SGD cannot find such solutions implies the optimization landscape, not capacity, is the bottleneck. The paper redesigns the building block so that very deep nets (50, 101, 152, even 1202 layers) become as easy to optimize as shallow ones.

**Method.** Instead of learning the desired mapping H(x), each stack learns the *residual* F(x) := H(x) − x, recovering H(x) = F(x) + x via an identity *shortcut connection* that bypasses the stack. The hypothesis is that if the optimal mapping is closer to identity than to zero (empirically true for many layers), driving F toward zero is easier than fitting an identity through stacked nonlinearities. Identity shortcuts add zero parameters and negligible compute. Two block flavors are used: a 2-layer "basic" block (3×3, 3×3) for ResNet-18/34, and a 3-layer "bottleneck" block (1×1 reduce → 3×3 → 1×1 expand) for ResNet-50/101/152. The architecture inherits VGG's 3×3 philosophy and adds batch normalization after every convolution.

**Results.** Plain 34-layer networks have higher training and validation error than plain 18-layer ones, replicating the degradation. With residual connections, ResNet-34 beats ResNet-18 by 2.8% top-1 and beats plain-34 by 3.5%. ResNet-152 has only 11.3 G FLOPs — *lower* than VGG-19's 19.6 G — yet achieves 4.49% top-5 single-model error. An ensemble reaches 3.57% top-5, winning ILSVRC 2015 classification, detection, localization, and COCO 2015 detection and segmentation. The backbone yields a 28% relative mAP gain on COCO over VGG-16 in Faster R-CNN. On CIFAR-10, a 110-layer ResNet trains stably and a 1202-layer net still converges (though it overfits to 7.93% versus 6.43% for the 110-layer).

**Limitations.** The 1202-layer experiment shows depth must be matched to data scale. Bottleneck blocks save compute but compress information through 1×1 projections, hurting fine-grained tasks. Identity shortcuts require dimension-matched inputs and outputs; whenever channel count or spatial resolution changes, a projection shortcut (1×1 conv) is needed, partially undermining the "zero parameter" claim. Additive merging sums prior-layer information rather than preserving it — which DenseNet later argues impedes pure information flow.

### 1.2.4 DenseNet [Huang et al. 2016]

**Problem.** ResNet showed that short paths via additive identity shortcuts dramatically ease optimization, and stochastic depth (Huang et al., 2016) demonstrated that many residual layers contribute little and can be randomly dropped during training. The authors interpret these together: ResNet's gains come from creating *short paths* between distant layers, but additive identity is one specific — and potentially suboptimal — way to do this. Summation combines rather than concatenates prior-layer contributions and forces each layer to carry its own copy of features rather than reusing those already computed. The question: can maximally-short connectivity with explicit feature reuse yield more accurate and more parameter-efficient networks?

**Method.** Within a *dense block*, every layer receives the concatenation of *all preceding* feature maps as input and passes its own feature maps to all subsequent layers, yielding L(L+1)/2 connections in an L-layer block instead of L. Each layer is a BN-ReLU-Conv(3×3) composite producing only k feature maps (the "growth rate," typically k=12 or k=32), since prior features need not be re-learned. *Transition layers* (BN-ReLU-Conv(1×1)-AvgPool(2×2)) between blocks change spatial resolution and optionally compress channels (θ=0.5 yields DenseNet-C). A 1×1 bottleneck before each 3×3 conv (DenseNet-B) caps input feature count at 4k. The combination is DenseNet-BC.

**Results.** On CIFAR-10+, DenseNet-BC (L=190, k=40) reaches 3.46% error versus ResNet-1001's 4.62% with ~one-third the parameters (25.6M vs 10.2M for the 1001-layer pre-activation ResNet). On ImageNet, DenseNet-201 (20M) matches a 101-layer ResNet (>40M); DenseNet-264 reaches 22.15% top-1 / 6.12% top-5. DenseNet-BC achieves the same accuracy as pre-activation ResNet with ~3× fewer parameters. Without data augmentation the gap widens (CIFAR-10: 5.19% vs ResNet's 13.63%), suggesting inherent regularization from dense connectivity — attributed to implicit deep supervision, since every layer has direct access to final-loss gradients through at most two or three transition layers.

**Limitations.** Parameter efficiency hides a memory cost: naive implementations store all concatenated feature maps as activations, causing GPU memory to scale quadratically with depth. The authors release a memory-efficient implementation, but the issue limits batch size for very deep DenseNets. Hyperparameters were tuned for ResNets, so DenseNet results are likely conservative. On the largest ImageNet models the parameter-efficiency edge narrows: DenseNet-264 (33M) is only marginally better than ResNet-152 in top-5 error, suggesting dense connectivity dominates at mid-scale.

### 1.2.5 MobileNet [Howard et al. 2017]

**Problem.** By 2017 the top-1 ImageNet axis had pulled mainstream architectures toward parameter counts (VGG-16: 138M; ResNet-152: 60M) and FLOPs (VGG-16: 15.3 G) infeasible for on-device inference on phones, embedded boards, or self-driving perception loops. Prior efficient-network work either *compressed* pretrained models (pruning, quantization, Huffman coding, distillation) or trained small networks from scratch with limited rigor (SqueezeNet). The paper asks whether a single architecture family, parameterized by two scalar knobs, can let practitioners dial in latency/accuracy tradeoffs without re-architecting per device.

**Method.** MobileNet replaces every standard convolution (after the first) with a *depthwise separable convolution*: a depthwise 3×3 conv applies one filter per input channel (filtering only, no cross-channel mixing), followed by a 1×1 pointwise conv that linearly combines channels. This factorization reduces compute by 1/N + 1/D_K² — roughly 8–9× for 3×3 kernels — at small accuracy cost. The body has 28 such layers, all batch-normed and ReLU-activated, with stride-2 depthwise convolutions for downsampling. Two global hyperparameters tune the trade-off: a *width multiplier* α ∈ {1.0, 0.75, 0.5, 0.25} thinning channels uniformly (quadratic compute reduction), and a *resolution multiplier* ρ lowering input resolution from 224 to {192, 160, 128}. Notably, 95% of MobileNet's compute and 75% of its parameters live in 1×1 convolutions, mapping directly to GEMM kernels without im2col reordering.

**Results.** MobileNet-1.0-224 reaches 70.6% top-1 with 569M mult-adds and 4.2M parameters — comparable to GoogLeNet's 69.8% (1550M, 6.8M) and only 1.1 points below VGG-16's 71.5% (15.3G, 138M), i.e., 27× less compute and 32× fewer parameters than VGG-16. MobileNet-0.5-160 gives 60.2% at 76M mult-adds, 4% better than SqueezeNet at 22× less compute. Ablations show width multiplier dominates resolution multiplier on the compute frontier, and making MobileNet *thinner* (lower α) is 3% better than making it *shallower* at matched compute. Transfer: 83.3% on Stanford Dogs (near-Inception-V3 at 1/9 compute); PlaNet within 1% of full model at 1/10 parameters; competitive COCO detection with SSD and Faster-RCNN.

**Limitations.** The factorization sacrifices ~1% top-1 versus a full-convolution MobileNet (71.7% → 70.6%), and the gap widens against heavier models. Depthwise convolutions are memory-bandwidth-bound on most accelerators, so mult-add reductions don't always translate to proportional wall-clock speedups on hardware that lacks optimized depthwise kernels. The architecture has no skip connections, limiting how deep it can be extended; MobileNet-V2 reintroduces inverted residuals to address this. The two-knob design space is coarser than later learned scaling (EfficientNet's compound scaling).

## 1.3 Architectural Insights

The five papers surface five orthogonal architectural primitives that together define the modern CNN design space.

**Depth as the dominant capacity lever.** VGG's controlled sweep [Simonyan & Zisserman 2014] isolated depth from other variables and showed monotonic improvement from 11 to 19 layers. Stacks of small 3×3 convolutions parameterize the same receptive field with fewer weights and more non-linearities than single large filters. Depth became the primary scaling axis until the degradation problem reset consensus at 19–22 layers.

**Skip / shortcut connections.** ResNet's identity shortcut [He et al. 2015] addresses degradation by preconditioning the optimization landscape: residual mappings F(x) := H(x) − x with small responses are easier for SGD to learn than the equivalent H(x) from scratch. The identity shortcut adds no parameters, no compute, and no risk of being "closed" (unlike Highway Networks' gated shortcuts). Skip connections are now the single most important structural primitive in deep CNNs — and are also the mechanism by which Vision Transformer encoder blocks stay trainable at depth.

**Dense connectivity and feature reuse.** DenseNet [Huang et al. 2016] generalizes shortcuts from "skip-one-block" to "skip-every-block-within-stage" and replaces summation with concatenation. Each layer produces only k *new* feature maps (the growth rate), yielding parameter efficiency, and every layer is at most ~3 transition steps from the final loss, giving implicit deep supervision and regularization on small datasets. The cost is activation memory, not parameters.

**Factorization via parallel multi-scale branches.** Inception modules [Szegedy et al. 2014] factor a wide layer into parallel paths of differing receptive fields (1×1, 3×3, 5×5, pool), each preceded by a 1×1 channel bottleneck — the first widely-deployed example of *cross-channel* factorization separate from VGG's spatial factorization. The 1×1 convolution emerges as a foundational primitive — dimension reduction in Inception, projection shortcuts in ResNet, transitions in DenseNet, pointwise mixing in MobileNet — that no later architecture does without.

**Depthwise separable convolution.** MobileNet [Howard et al. 2017] takes factorization to its extreme by decomposing spatial filtering from channel mixing. A 3×3 depthwise conv filters each channel independently; a 1×1 pointwise conv then linearly combines channels. Theoretical compute drops by roughly k², at ~1% top-1 cost. This factorization underpins MobileNet-V2/V3, EfficientNet, Xception, and the patch-projection-plus-MLP block of MLP-Mixer.

Modern architectures combine these primitives: ResNeXt fuses ResNet shortcuts with Inception-style grouped branches; EfficientNet stacks MobileNet's depthwise separable inverted residuals with ResNet shortcuts and compound scaling; ConvNeXt re-derives a Transformer-like macro design from these primitives. Recognizing that ViTs *retain* the skip-connection primitive while *replacing* the spatial-filtering primitive (convolution → self-attention) clarifies exactly which CNN inheritances ViTs preserve and which they reject.

## 1.4 Relevance to Medical Imaging

Medical image classification — chest X-ray triage, dermoscopic lesion grading, histopathology tiles, retinal fundus assessment — inherits the ImageNet design legacy by default: most public baselines fine-tune an ImageNet-pretrained CNN. Which architectural traits actually transfer, and which fail, is non-trivial.

**Traits that transfer well.** Depth and skip connections transfer cleanly because medical images exhibit hierarchical structure: edges → textures → lesion morphology → diagnostic patterns. ResNet-50 and DenseNet-121 are the *de facto* baselines on CheXNet, ChestX-ray14, ISIC, and MURA because their skip connections enable stable transfer learning from ImageNet onto datasets 10²–10⁴× smaller. DenseNet's feature reuse offers a second-order advantage on small medical datasets: fewer parameters reduce overfitting risk, and implicit deep supervision regularizes against the noisy labels common in radiology corpora. Inception-style multi-scale processing is conceptually well-suited — pathological findings span microcalcifications (~100 µm) to tumor masses (~cm) — but in practice auxiliary classifiers and hand-engineered module heuristics translate poorly: medical datasets are too small to benefit from extra gradient injection, and the module's brittleness to retuning has made it less popular than ResNet/DenseNet in clinical pipelines. MobileNet-class architectures matter for point-of-care deployment — handheld ultrasound, mobile dermoscopy, kiosk-based retinal screening in low-resource settings such as rural Sindh and Khyber Pakhtunkhwa — where inference must run on smartphone-class hardware; the α and ρ multipliers map directly to clinical latency/accuracy requirements.

**Traits that fail or transfer poorly.** VGG's parameter cost makes it a poor medical backbone: 138M parameters overfit on datasets of 10⁴–10⁵ images, and its FC head is incompatible with variable input sizes common in whole-slide pathology. ResNet's bottleneck blocks compress channel information through 1×1 projections, attenuating fine-grained spatial cues critical for sub-millimeter lesion boundaries; pre-activation variants and DenseNet partially address this. More fundamentally, *all five CNNs* impose a strong locality prior through fixed receptive-field growth — well-matched to natural images but misaligned with medical tasks that require long-range context (bilateral lung comparison in chest X-rays, distant metastasis indicators in CT, global tissue architecture in histopathology). This locality limitation is precisely the gap Vision Transformers exploit.

## 1.5 Critical Comparison Table

| Model | Year | Depth (layers) | Parameters | ImageNet Top-1 | ImageNet Top-5 | FLOPs (G) | Key Innovation |
|---|---|---|---|---|---|---|---|
| VGG-16 [Simonyan & Zisserman 2014] | 2014 | 16 | 138M | 71.5% | 91.6% | 15.3 | Uniform 3×3 stacking; depth as primary lever |
| VGG-19 [Simonyan & Zisserman 2014] | 2014 | 19 | 144M | 71.9% | 92.7% | 19.6 | Deeper 3×3 stack; accuracy saturates |
| GoogLeNet/Inception-v1 [Szegedy et al. 2014] | 2014 | 22 | 6.8M | 69.8% | 93.3% | 1.5 | Parallel multi-scale module; 1×1 bottleneck |
| ResNet-50 [He et al. 2015] | 2015 | 50 | 25.6M | 75.3% | 92.2% | 3.8 | Identity shortcut; bottleneck block |
| ResNet-152 [He et al. 2015] | 2015 | 152 | 60.2M | 78.6% | 94.3% | 11.3 | Extreme depth via residual learning |
| DenseNet-121 [Huang et al. 2016] | 2016 | 121 | 8.0M | 74.98% | 92.29% | 2.9 | All-to-all concatenation; feature reuse |
| DenseNet-201 [Huang et al. 2016] | 2016 | 201 | 20.0M | 77.42% | 93.66% | 4.3 | Deeper dense blocks with compression |
| DenseNet-264 [Huang et al. 2016] | 2016 | 264 | 33.3M | 77.85% | 93.88% | 5.8 | Maximum-depth dense variant |
| MobileNet-1.0-224 [Howard et al. 2017] | 2017 | 28 | 4.2M | 70.6% | 89.5% | 0.57 | Depthwise separable conv; tunable α, ρ |
| MobileNet-0.5-160 [Howard et al. 2017] | 2017 | 28 | 1.32M | 60.2% | — | 0.076 | Aggressive width/resolution scaling |

Notes: Top-1 figures are each paper's single-model single-crop ILSVRC-2012 validation result, except VGG where 10-crop top-1 is reported for consistency with downstream literature. ResNet-152's headline single-model top-5 is 4.49% (ensemble: 3.57% — ILSVRC 2015 winning entry).

## 1.6 Gaps Setting Up the Need for ViTs

Across the five papers, three structural limitations remain unresolved and motivate the shift to attention-based architectures.

**Locality as an architectural constraint.** Every CNN reviewed here builds global context only through *stacking* — receptive field grows by O(layers × kernel_size). Seeing a 224×224 image globally requires 60+ convolutional layers of 3×3 kernels (before downsampling). Long-range dependency modelling is thus fundamentally indirect: information at one corner can only influence the other after passing through every intermediate spatial location. For medical tasks requiring comparison of distant regions (bilateral mammographic symmetry, global tissue architecture in WSI patches, multi-organ co-localization in CT), this is a significant inductive-bias mismatch. Self-attention removes the limitation by allowing every patch to attend to every other patch in O(1) layers.

**Implicit data efficiency — and its ceiling.** CNNs encode translation equivariance, local connectivity, and hierarchical compositionality directly into the architecture. This is a powerful prior at moderate scale (10⁴–10⁶ images) and the primary reason CNNs dominate medical imaging where labels are scarce. But at ImageNet-21k or JFT-300M scale, the same prior becomes a *ceiling*: there is no mechanism to *unlearn* a poorly-fitting bias and replace it with a learned one. Vision Transformers, with weaker spatial priors, scale better with data — a property that matters as medical foundation models (RadImageNet, MedCLIP, BiomedCLIP) trained on millions of images mature.

**Architectural specialization versus unification.** Each CNN solves a specific axis (depth, width, efficiency, parameter count) with a specific primitive (shortcut, parallel branches, dense reuse, separable conv). Combining axes — a network simultaneously deep, parameter-efficient, and mobile-deployable — requires hand-crafted hybrids (ResNeXt, EfficientNet, ConvNeXt). The Transformer block is *a single uniform primitive* (multi-head self-attention + MLP + residuals) whose properties scale via depth, width, and head count without architectural redesign. This uniformity is what made the Transformer dominant first in language, then in vision, and is now being explored as the foundation for unified vision-language medical models.

These three gaps — locality, data-scale ceiling, and architectural fragmentation — set the stage for Chapter 2's review of Vision Transformer foundations, where each is addressed by replacing the convolution primitive with self-attention while retaining the skip-connection primitive that ResNet [He et al. 2015] established as essential for training deep networks.

---

## Bibliography

```bibtex
@inproceedings{he2015resnet,
  author    = {He, Kaiming and Zhang, Xiangyu and Ren, Shaoqing and Sun, Jian},
  title     = {Deep Residual Learning for Image Recognition},
  booktitle = {Proceedings of the IEEE Conference on Computer Vision and Pattern Recognition (CVPR)},
  year      = {2016},
  note      = {arXiv:1512.03385, 2015},
  pages     = {770--778},
  publisher = {IEEE},
  affiliation = {Microsoft Research}
}

@inproceedings{simonyan2014vgg,
  author    = {Simonyan, Karen and Zisserman, Andrew},
  title     = {Very Deep Convolutional Networks for Large-Scale Image Recognition},
  booktitle = {International Conference on Learning Representations (ICLR)},
  year      = {2015},
  note      = {arXiv:1409.1556, 2014},
  affiliation = {Visual Geometry Group, University of Oxford}
}

@inproceedings{huang2016densenet,
  author    = {Huang, Gao and Liu, Zhuang and van der Maaten, Laurens and Weinberger, Kilian Q.},
  title     = {Densely Connected Convolutional Networks},
  booktitle = {Proceedings of the IEEE Conference on Computer Vision and Pattern Recognition (CVPR)},
  year      = {2017},
  note      = {arXiv:1608.06993, 2016},
  pages     = {4700--4708},
  publisher = {IEEE},
  affiliation = {Cornell University, Tsinghua University, Facebook AI Research}
}

@inproceedings{szegedy2014inception,
  author    = {Szegedy, Christian and Liu, Wei and Jia, Yangqing and Sermanet, Pierre and Reed, Scott and Anguelov, Dragomir and Erhan, Dumitru and Vanhoucke, Vincent and Rabinovich, Andrew},
  title     = {Going Deeper with Convolutions},
  booktitle = {Proceedings of the IEEE Conference on Computer Vision and Pattern Recognition (CVPR)},
  year      = {2015},
  note      = {arXiv:1409.4842, 2014},
  pages     = {1--9},
  publisher = {IEEE},
  affiliation = {Google Inc.}
}

@article{howard2017mobilenet,
  author    = {Howard, Andrew G. and Zhu, Menglong and Chen, Bo and Kalenichenko, Dmitry and Wang, Weijun and Weyand, Tobias and Andreetto, Marco and Adam, Hartwig},
  title     = {MobileNets: Efficient Convolutional Neural Networks for Mobile Vision Applications},
  journal   = {arXiv preprint arXiv:1704.04861},
  year      = {2017},
  affiliation = {Google Inc.}
}
```
