# Chapter 3: Efficient Architectures for Resource-Constrained Settings

## 3.1 Motivation

Deep visual recognition has accumulated accuracy gains at monotonically rising computational cost. GPipe reaches 84.3% ImageNet top-1 with 557M parameters and a specialised pipeline-parallel training library (Huang et al., 2018); ViT-L/16 needs 305M parameters and 191 GFLOPs (Liu et al., 2022). These are unobjectionable in a hyperscaler data centre and a non-starter for medical imaging in low- and middle-income countries (LMICs).

Three constraints govern deployment in a Pakistani tertiary care hospital in Karachi, a district hospital in Multan, or a rural camp in Tharparkar. **Compute**: inference rarely runs on a GPU — more typically an x86 workstation, refurbished laptop, ARM tablet, or smartphone. **Memory**: on-chip SRAM on embedded SoCs is in single-digit MB; the Xilinx Vertex-7 FPGA cited by Iandola et al. (2016) caps at 8.5 MB with no off-chip path, ruling out a 240 MB AlexNet checkpoint. **Energy**: clinics with intermittent power cannot afford a model that drains a battery in one screening shift. From these emerges what this chapter labels the **efficiency trilemma**: any architecture must bound parameter count, FLOPs, and *real* on-device latency simultaneously. Optimising one in isolation is largely meaningless — Ma et al. (2018) and Mehta and Rastegari (2021) note that FLOPs are a poor latency proxy because they ignore memory access cost, parallelism, and kernel coverage.

Medical classification sharpens this with sample efficiency (Pakistani public-hospital datasets are hundreds to low thousands of studies, not 14M images) and point-of-care inference, elevating ARM CPU latency and quantization-friendliness over peak GPU throughput.

This chapter reviews five architectures spanning 2016–2022: SqueezeNet (Iandola et al., 2016), EfficientNet (Tan and Le, 2019), MobileViT (Mehta and Rastegari, 2021), ConvNeXt (Liu et al., 2022), and EfficientFormer (Li et al., 2022).

## 3.2 Per-Paper Analysis

### 3.2.1 SqueezeNet (Iandola et al., 2016)

**Problem.** AlexNet's 240 MB checkpoint cannot fit on most FPGAs and is prohibitive for over-the-air updates. Post-hoc compression (Han et al., 2015) achieves 9×–35× shrinkage, but Iandola et al. ask whether the *architecture itself* can be redesigned to be small without sacrificing accuracy.

**Method.** Three design strategies: (i) replace 3×3 with 1×1 filters (9× parameter saving per filter), (ii) reduce input channels to remaining 3×3 filters via *squeeze* layers, (iii) delay downsampling to preserve activation map size for accuracy. Operationalised in the **Fire module**: a 1×1 squeeze layer feeds an expand layer of mixed 1×1 and 3×3 convolutions (Iandola et al., 2016, §3.2). SqueezeNet stacks eight Fire modules between a 7×7 stem and a 1×1 classifier head, eliminating fully connected layers (after Network-in-Network, Lin et al., 2013).

**Results.** Uncompressed SqueezeNet matches AlexNet (57.5% top-1 / 80.3% top-5) at 4.8 MB — a 50× parameter reduction. Deep Compression at 6-bit and 33% sparsity shrinks to 0.47 MB — 510× reduction at no accuracy cost (Iandola et al., 2016, Table 2). Simple ResNet-style bypass around half the Fire modules lifts top-1 by 2.9 points to 60.4% at zero parameter cost (Iandola et al., 2016, Table 3).

**Limitation.** Accuracy ceiling is AlexNet-level. By 2019 baselines shifted to 76–80% top-1, so SqueezeNet is uncompetitive on raw accuracy. Its lasting contributions are the Fire module factorisation and the demonstration that small architectures remain compressible — the two are not substitutes.

### 3.2.2 EfficientNet (Tan and Le, 2019)

**Problem.** ConvNets are historically scaled along one dimension — depth (He et al., 2016), width (Zagoruyko and Komodakis, 2016), or resolution (Huang et al., 2018). Tan and Le show empirically that single-dimension scaling saturates around 80% top-1 in all three axes (Tan and Le, 2019, Figure 3).

**Method.** **Compound scaling** ties depth, width, and resolution through one coefficient ϕ: depth *d* = α^ϕ, width *w* = β^ϕ, resolution *r* = γ^ϕ, subject to α·β²·γ² ≈ 2. Constants α=1.2, β=1.1, γ=1.15 are grid-searched on EfficientNet-B0, itself produced by NAS using ACC(m)·[FLOPs(m)/T]^w as objective (Tan and Le, 2019, §4). B0 uses MBConv blocks (Sandler et al., 2018) with squeeze-and-excitation (Hu et al., 2018). B1–B7 sweep ϕ.

**Results.** EfficientNet-B0 reaches 77.1% top-1 at 5.3M parameters / 0.39 GFLOPs, dominating ResNet-50 (76.0%, 26M, 4.1 GFLOPs) by nearly 11× in FLOPs at higher accuracy (Tan and Le, 2019, Table 2). B7 attains 84.3% with 66M parameters versus GPipe's 84.3% at 557M — 8.4× reduction. Compound scaling alone contributes a 2.5% accuracy gain at fixed FLOPs over best single-dimension scaling (Tan and Le, 2019, Figure 8). On Intel Xeon CPU, B1 runs 5.7× faster than ResNet-152 at comparable accuracy.

**Limitation.** Compound scaling assumes a good baseline. EfficientNet's depthwise-separable MBConv, while FLOP-efficient, is poorly served by mobile compilers — depthwise convolution is bandwidth-bound on ARM CPUs and EfficientNet's measured iPhone latency lags its FLOP advantage (Li et al., 2022; Mehta and Rastegari, 2021).

### 3.2.3 MobileViT (Mehta and Rastegari, 2021)

**Problem.** Lightweight CNNs (MobileNetV3, ShuffleNetV2) saturate at 2.5M parameters / 70–74% top-1 (Mehta and Rastegari, 2021, Figure 6). Pure ViTs at the same budget underperform — DeiT at 5.7M parameters is 3% below MobileNetV3. Hybrids (BoTNet, ConViT, PiT) close the gap but are heavy, need advanced augmentation, and are hyperparameter-sensitive.

**Method.** The **MobileViT block** replaces *local processing* in a convolution with *global processing* via a transformer while preserving the unfold/process/fold pipeline. Input X ∈ ℝ^(H×W×C) is processed by an n×n convolution (local) and 1×1 projection, then unfolded into N non-overlapping flattened patches X_U ∈ ℝ^(P×N×d) where transformers learn inter-patch relationships (Mehta and Rastegari, 2021, Eq. 1). The result folds back to (H,W,d), projects to C, and concatenates with the input via 1×1 fusion. Because each patch pixel already encodes a local neighbourhood from the prior n×n conv, inter-patch attention gives every pixel an effective receptive field of H×W (Figure 4). The macro network interleaves MobileNetV2 blocks for downsampling with MobileViT blocks at spatial resolutions 32², 16², 8² using L={2,4,3} transformer layers and d={96,120,144}.

**Results.** MobileViT-S reaches 78.4% top-1 at 5.6M parameters with basic augmentation and a simple 300-epoch recipe — 3.2% over MobileNetV3 and 6.2% over DeiT at comparable budget. MobileViT-XS at 2.3M parameters hits 74.8%, beating ShuffleNetV2 by 5.4% and MobileNetV3 by 7.4% (Figure 6b). On MS-COCO with SSDLite, MobileViT-S delivers 27.7 mAP at 5.7M parameters versus ResNet-50/SSD's 25.2 at 22.9M. With DeepLabv3 on PASCAL VOC, MobileViT-S reaches 79.1 mIoU at 6.4M parameters versus 80.5 for ResNet-101 at 58.2M — a 9× parameter reduction with 1.4-point mIoU gap.

**Limitation.** iPhone 12 latency is 7.28 ms — slower than MobileNetV2's 0.92 ms (Table 3). Authors attribute this to absent compiler support for transformer kernels; GPUs close the gap because CUDA fused-attention kernels exist.

### 3.2.4 EfficientFormer (Li et al., 2022)

**Problem.** MobileViT is slower than MobileNetV2 on iPhone. Li et al. (2022) ask whether this is intrinsic — *can a pure transformer ever run at MobileNet speed?* — and answer yes via per-operator latency analysis.

**Method.** On-device profiling of MobileNetV2, ResNet50, MobileViT, DeiT-S, LeViT-256, and PoolFormer on iPhone 12 / CoreML (Figure 2) yields four observations: (1) large-kernel patch embedding is a bottleneck (replace with stacked 3×3 stride-2 convs); (2) Reshape — not MHSA — dominates LeViT latency, motivating a **dimension-consistent** design keeping features as 4D tensors until the final stages; (3) CONV-BN folds at inference and beats LN-Linear; (4) GELU is well supported on iPhone 12, HardSwish surprisingly slow. **EfficientFormer** applies CONV-BN-based MetaBlocks `MB^4D` (Pool token mixer + 1×1 conv-BN-GELU MLP) in stages 1–3 and CONV-free `MB^3D` with global MHSA only in stage 4 (Figure 3). A **latency-driven slimming** procedure with per-device latency lookup table and Gumbel softmax gradient-searches channel widths and the MB^4D/MB^3D switch depth (§4.2).

**Results.** EfficientFormer-L1 achieves 79.2% top-1 at 1.6 ms iPhone NPU — MobileNetV2×1.4 speed with 4.5% higher accuracy; 40% lower latency than EfficientNet-B0 with 2.1% higher accuracy (Table 1). L7 at 7.0 ms reaches 83.3%, 4.6× faster than EfficientNet-B5 at near-identical accuracy. As Mask-RCNN backbone, L3 beats ResNet50 by +3.4 AP^box and +3.7 AP^mask at comparable compute.

**Limitation.** The design is hardware-conditioned. The lookup table is iPhone 12 / CoreML; a different compiler (TFLite, NCNN) may not realise the same latency. The slimming is single-objective gradient search and may miss Pareto points enumeration would find.

### 3.2.5 ConvNeXt (Liu et al., 2022)

**Problem.** Swin Transformers (Liu et al., 2021) outperform ResNets and were read as evidence for intrinsic attention superiority. Liu et al. (2022) ask the inverse: how much of Swin's advantage comes from *modernised design choices* (training recipe, macro structure, kernel size, normalisation) rather than attention itself?

**Method.** A ResNet-50 is incrementally "modernised" at roughly constant FLOPs (Figure 2): (i) modern training (AdamW, 300 epochs, Mixup, CutMix, RandAugment, Stochastic Depth, Label Smoothing) lifts ResNet-50 from 76.1% to 78.8%; (ii) macro design — stage compute ratio (3,4,6,3)→(3,3,9,3) and a 4×4 stride-4 "patchify" stem — to 79.4–79.5%; (iii) ResNeXt-style depthwise conv + widening to 96 channels to 80.5%; (iv) inverted bottlenecks to 80.6%; (v) 7×7 depthwise kernels to 80.6%; (vi) micro design (ReLU→GELU, fewer activations and norms, BN→LN, separate 2×2 stride-2 downsampling with LN) to 82.0%. ConvNeXt-T matches Swin-T's 81.3% at the same 4.5 GFLOPs with higher throughput and lower memory.

**Results.** ConvNeXt-T at 29M / 4.5 GFLOPs reaches 82.1% (vs. Swin-T 81.3%) at 774.7 images/s on V100 (vs. 757.9) (Table 1). ConvNeXt-XL with ImageNet-22K pre-training attains 87.8%, beating Swin-L at equal scale. On COCO, ConvNeXt-T gives 46.2 AP^box vs. Swin-T's 46.0; on ADE20K, ConvNeXt-B gives 49.9 mIoU vs. Swin-B's 49.7. All purely convolutional — no shifted window attention, no relative position bias.

**Limitation.** Not designed for mobile. ConvNeXt-T (4.5 GFLOPs) is comparable to EfficientFormer-L3 (3.9 GFLOPs) but targets server throughput and ImageNet-22K scaling, not millisecond on-device latency. The paper acknowledges depthwise convolution is slower and more memory-hungry than dense convolution at the same FLOPs — the problem Li et al. (2022) confront directly.

## 3.3 Design Patterns

Five recurring patterns emerge:

1. **Filter factorisation as parameter prior.** SqueezeNet's strategies (replace 3×3 with 1×1; restrict 3×3 input channels) are the earliest systematic statement. MobileNetV1/V2's depthwise-separable convolution pushes it further, decomposing k×k×C×C' into k×k×1 depthwise plus 1×1×C×C' pointwise, reducing parameters and FLOPs by ~k² (Howard et al., 2017; Sandler et al., 2018). EfficientNet inherits this through MBConv, MobileViT through its MV2 downsampling blocks.

2. **Compound scaling.** Tan and Le's α·β²·γ²≈2 constraint preserves FLOP doubling per ϕ. The principle generalises to any architecture with FLOPs ∝ d·w²·r².

3. **Modernising CNNs with transformer ideas.** ConvNeXt's borrowings — patchify stem (4×4 stride-4 non-overlapping convolution), inverted bottlenecks (Transformer MLP-style), 7×7 depthwise kernels (a "global" convolutional receptive field), GELU, LayerNorm, fewer activations — collectively lift ResNet-50 by ~6 points without a single attention operator. The deeper claim: the CNN-vs-ViT gap was as much *training recipe* as *architecture*.

4. **Hybrid token mixing.** MobileViT is a depthwise-style operator with convolutional local mixing and transformer inter-patch mixing. EfficientFormer stages the hybrid — pooling locally at high resolutions, MHSA only at the smallest resolution where quadratic cost amortises. The general pattern — local mixer early, global mixer late — recurs in CoAtNet (Dai et al., 2021) and LeViT (Graham et al., 2021).

5. **Latency-aware over FLOP-aware design.** The progression from EfficientNet's ACC·[FLOPs/T]^w NAS objective to EfficientFormer's direct latency-driven slimming reflects recognition that FLOPs and latency decorrelate on mobile. Memory access, Reshape, normalisation type (BN vs LN), and activation choice (GELU vs HardSwish, compiler-dependent) dominate millisecond latency in ways FLOPs cannot predict (Li et al., 2022; Ma et al., 2018).

## 3.4 Mobile/Edge Deployment Considerations

**ARM CPU.** The de-facto inference target is a smartphone or tablet using ARM Cortex-A cores via XNNPACK, NNAPI, or CoreML. Dense convolution kernels are highly optimised (Winograd, NEON SIMD); depthwise convolution is bandwidth-bound, with arithmetic intensity collapsing because each filter has only one channel of useful work per input pixel. Hence EfficientNet-B0's 0.39 GFLOPs does not translate to proportionate wall-clock: Li et al. (2022) measure B0 at 2.7 ms NPU / 14.5 ms CPU on iPhone 12, while ResNet50 at 4.1 GFLOPs takes 3.0 ms NPU / 29.4 ms CPU — a 10× FLOP gap but only 1.1× NPU latency gap.

**Latency vs FLOPs.** Three operators dominate the gap: (i) Reshape (~40% of LeViT's iPhone latency, Li et al., 2022, Figure 2); (ii) LayerNorm (10–20% of network latency because statistics must be collected at inference, unlike BN which folds into the preceding conv); (iii) GELU vs HardSwish, where compiler version matters (HardSwish ran 11.9 ms on LeViT-256 vs. 4.5 ms with GELU — Observation 4).

**Quantization-friendliness.** SqueezeNet's 510× compression via 6-bit Deep Compression illustrates compressibility of small architectures. The corollary: BN-based architectures quantize to INT8 cleanly (the affine transform absorbs into conv weights) while LN-based architectures resist static quantization (per-token statistics). EfficientFormer's CONV-BN in 4D stages and LN only in its 3D MHSA tail (§4.1) is explicitly motivated by this asymmetry.

**Compiler coverage.** PyTorch's `nn.MultiheadAttention` compiles to CUDA cleanly but produces sub-optimal CoreML graphs because Apple lacks fused attention kernels (Mehta and Rastegari, 2021, §4.3). For Pakistan-deployable inference this matters when targeting iOS clinic tablets or NCNN-Android pipelines: transformer hybrids reach near-CNN speed only when the compiler has fused-attention support.

## 3.5 Comparison Table

Numbers below aggregate self-reported figures from the five primary papers, with iPhone 12 NPU latencies harmonised through Li et al. (2022, Table 1). All ImageNet top-1 figures are single-crop at 224×224 unless noted.

| Model | Params (M) | FLOPs (G) | ImageNet Top-1 (%) | iPhone 12 NPU Latency (ms) | Year / Source |
|---|---|---|---|---|---|
| SqueezeNet (uncompressed) | 1.25 | 0.83 | 57.5 | n/a | Iandola et al., 2016 |
| SqueezeNet + Deep Compression | 0.12 | 0.83 | 57.5 | n/a | Iandola et al., 2016 |
| MobileNetV2×1.0 | 3.5 | 0.3 | 71.8 | 1.3 | Li et al., 2022 |
| MobileNetV2×1.4 | 6.1 | 0.6 | 74.7 | 1.6 | Li et al., 2022 |
| MobileViT-XXS | 1.3 | 0.4 | 69.0 | ~7 (CPU) | Mehta & Rastegari, 2021 |
| MobileViT-XS | 2.3 | 0.7 | 74.8 | 7.2 | Mehta & Rastegari, 2021; Li et al., 2022 |
| MobileViT-S | 5.6 | 1.8 | 78.4 | 7.28 (CPU) | Mehta & Rastegari, 2021 |
| EfficientNet-B0 | 5.3 | 0.39 | 77.1 | 2.7 | Tan & Le, 2019; Li et al., 2022 |
| EfficientNet-B1 | 7.8 | 0.70 | 79.1 | — | Tan & Le, 2019 |
| EfficientNet-B3 | 12.0 | 1.8 | 81.6 | 6.6 | Tan & Le, 2019; Li et al., 2022 |
| EfficientNet-B5 | 30.0 | 9.9 | 83.6 | 23.0 | Tan & Le, 2019; Li et al., 2022 |
| EfficientNet-B7 | 66 | 37 | 84.3 | — | Tan & Le, 2019 |
| ResNet-50 (modern recipe) | 25.6 | 4.1 | 78.5 | 3.0 | Li et al., 2022 |
| EfficientFormer-L1 | 12.3 | 1.3 | 79.2 | **1.6** | Li et al., 2022 |
| EfficientFormer-L3 | 31.3 | 3.9 | 82.4 | 3.0 | Li et al., 2022 |
| EfficientFormer-L7 | 82.1 | 10.2 | 83.3 | 7.0 | Li et al., 2022 |
| ConvNeXt-T | 29 | 4.5 | 82.1 | — (server only) | Liu et al., 2022 |
| ConvNeXt-S | 50 | 8.7 | 83.1 | — | Liu et al., 2022 |
| ConvNeXt-B | 89 | 15.4 | 83.8 | — | Liu et al., 2022 |
| ConvNeXt-XL (IN-22K) | 350 | 60.9 | 87.0 | — | Liu et al., 2022 |

Two findings dominate. First, FLOPs and latency rank-correlate weakly across families: EfficientNet-B0 at 0.39 GFLOPs is slower (2.7 ms) than EfficientFormer-L1 at 1.3 GFLOPs (1.6 ms) on the same iPhone NPU — the MBConv depthwise convolution does not amortise to the compiler. Second, the 2022 accuracy-latency Pareto frontier is dominated by EfficientFormer in the 1.5–10 ms regime and by ConvNeXt (server) above 12 ms. SqueezeNet sits off the frontier on accuracy but remains uniquely small at 0.47 MB compressed.

## 3.6 Which to Pick for Low-Compute Medical Inference

Three deployment scenarios anchor the choice for Pakistani medical imaging.

**Scenario 1: Mobile screening (smartphone — dermatology, oral cancer, TB chest X-ray triage).** Hardware is mid-range Android or iPhone SE-class. Criterion is latency-at-accuracy; the answer is **EfficientFormer-L1 or MobileViT-XS**. EfficientFormer-L1 hits 79.2% top-1 at 1.6 ms iPhone NPU — fast enough that a clinician swiping 100 dermoscopy images sees no perceptible delay (Li et al., 2022). MobileViT-XS is an alternative when the target CoreML version lacks Reshape optimisations, because its transformer blocks are smaller (d=96/120/144). Both transfer well to detection and segmentation, which matters since medical screening rarely stops at classification — lesion localisation is part of the same workflow (Mehta and Rastegari, 2021, §4.2).

**Scenario 2: Workstation diagnostic support (radiology PACS terminal, no GPU).** Hardware is x86 workstation; latency budget is forgiving (sub-second per study) but accuracy paramount. The answer is **EfficientNet-B3** or **ConvNeXt-T**. EfficientNet-B3 (81.6% / 12M / 1.8 GFLOPs) has been the most-cited medical imaging backbone since 2020, with smooth downward compound-scaling to B0 under memory pressure. ConvNeXt-T (82.1% / 29M / 4.5 GFLOPs) is stronger when ImageNet-22K checkpoints are available and the workstation has 8+ GB RAM — its convolutional inductive biases give superior small-dataset generalisation versus pure ViTs of similar capacity (Liu et al., 2022, §3.2).

**Scenario 3: Embedded / FPGA edge devices (USG probes, portable retinal cameras).** On-chip memory binds and post-training quantization is non-negotiable. Use **SqueezeNet + Deep Compression** when AlexNet-level accuracy suffices (binary triage: "any retinopathy / no retinopathy", "abnormal / normal chest X-ray"), or **MobileNetV2 with INT8 quantization** when 70%+ ImageNet-equivalent accuracy is needed. SqueezeNet's 0.47 MB compressed footprint fits FPGA on-chip SRAM. For these targets, BN-only architectures (no LayerNorm, no GELU) are preferred; ConvNeXt and EfficientFormer's `MB^3D` blocks need quantization-aware retraining to deploy.

**General recommendation.** For a generic 2026 Pakistani medical AI application — training on a single 24 GB GPU, CPU-workstation inference — the recommendation is **ConvNeXt-T pre-trained on ImageNet-22K, fine-tuned with the modern recipe (AdamW, RandAugment, Mixup, Stochastic Depth, 300 epochs)**. Convolutional sample efficiency under small medical datasets, fully-convolutional design (no positional embedding interpolation at non-square medical resolutions), Swin-T-competitive accuracy, and a public pre-trained checkpoint together match every operational constraint of a Pakistani tertiary deployment. The remaining gap — addressed in subsequent chapters — is medical-domain pre-training (RadImageNet, BiomedCLIP), which yields larger gains than any architectural choice within the efficient family. Architecture choice determines deployable accuracy under hardware constraints; achievable accuracy depends on the upstream data regime.

---

## Bibliography

Dai, Z., Liu, H., Le, Q. V., & Tan, M. (2021). CoAtNet: Marrying convolution and attention for all data sizes. *Advances in Neural Information Processing Systems*, 34.

Graham, B., El-Nouby, A., Touvron, H., Stock, P., Joulin, A., Jégou, H., & Douze, M. (2021). LeViT: A vision transformer in ConvNet's clothing for faster inference. *Proceedings of the IEEE/CVF International Conference on Computer Vision*.

Han, S., Mao, H., & Dally, W. J. (2015). Deep compression: Compressing deep neural networks with pruning, trained quantization and Huffman coding. *International Conference on Learning Representations*.

He, K., Zhang, X., Ren, S., & Sun, J. (2016). Deep residual learning for image recognition. *Proceedings of the IEEE Conference on Computer Vision and Pattern Recognition*, 770–778.

Howard, A. G., Zhu, M., Chen, B., Kalenichenko, D., Wang, W., Weyand, T., Andreetto, M., & Adam, H. (2017). MobileNets: Efficient convolutional neural networks for mobile vision applications. *arXiv preprint arXiv:1704.04861*.

Hu, J., Shen, L., & Sun, G. (2018). Squeeze-and-excitation networks. *Proceedings of the IEEE Conference on Computer Vision and Pattern Recognition*, 7132–7141.

Huang, Y., Cheng, Y., Bapna, A., Firat, O., Chen, M. X., Chen, D., Lee, H., Ngiam, J., Le, Q. V., Wu, Y., & Chen, Z. (2018). GPipe: Efficient training of giant neural networks using pipeline parallelism. *Advances in Neural Information Processing Systems*, 32.

Iandola, F. N., Han, S., Moskewicz, M. W., Ashraf, K., Dally, W. J., & Keutzer, K. (2016). SqueezeNet: AlexNet-level accuracy with 50x fewer parameters and <0.5MB model size. *arXiv preprint arXiv:1602.07360*.

Li, Y., Yuan, G., Wen, Y., Hu, J., Evangelidis, G., Tulyakov, S., Wang, Y., & Ren, J. (2022). EfficientFormer: Vision transformers at MobileNet speed. *Advances in Neural Information Processing Systems*, 35.

Lin, M., Chen, Q., & Yan, S. (2013). Network in network. *arXiv preprint arXiv:1312.4400*.

Liu, Z., Lin, Y., Cao, Y., Hu, H., Wei, Y., Zhang, Z., Lin, S., & Guo, B. (2021). Swin Transformer: Hierarchical vision transformer using shifted windows. *Proceedings of the IEEE/CVF International Conference on Computer Vision*, 10012–10022.

Liu, Z., Mao, H., Wu, C.-Y., Feichtenhofer, C., Darrell, T., & Xie, S. (2022). A ConvNet for the 2020s. *Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition*, 11976–11986.

Ma, N., Zhang, X., Zheng, H.-T., & Sun, J. (2018). ShuffleNet V2: Practical guidelines for efficient CNN architecture design. *Proceedings of the European Conference on Computer Vision*, 116–131.

Mehta, S., & Rastegari, M. (2021). MobileViT: Light-weight, general-purpose, and mobile-friendly vision transformer. *International Conference on Learning Representations 2022*.

Sandler, M., Howard, A., Zhu, M., Zhmoginov, A., & Chen, L.-C. (2018). MobileNetV2: Inverted residuals and linear bottlenecks. *Proceedings of the IEEE Conference on Computer Vision and Pattern Recognition*, 4510–4520.

Tan, M., & Le, Q. (2019). EfficientNet: Rethinking model scaling for convolutional neural networks. *Proceedings of the 36th International Conference on Machine Learning, PMLR 97*.

Vaswani, A., Shazeer, N., Parmar, N., Uszkoreit, J., Jones, L., Gomez, A. N., Kaiser, Ł., & Polosukhin, I. (2017). Attention is all you need. *Advances in Neural Information Processing Systems*, 30.

Zagoruyko, S., & Komodakis, N. (2016). Wide residual networks. *Proceedings of the British Machine Vision Conference*.
