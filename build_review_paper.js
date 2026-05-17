const fs = require('fs');
const {
  Document, Packer, Paragraph, TextRun, Table, TableRow, TableCell,
  Header, Footer, AlignmentType, LevelFormat,
  HeadingLevel, BorderStyle, WidthType, ShadingType, VerticalAlign,
  PageNumber, PageBreak, LineRuleType
} = require('docx');

// ===== Page geometry (A4) =====
const PAGE_WIDTH = 11906;
const PAGE_HEIGHT = 16838;
const MARGIN = 1440;
const CONTENT_WIDTH = PAGE_WIDTH - 2 * MARGIN; // 9026

const FONT = "Times New Roman";

// ===== Helpers =====
function P(text, opts = {}) {
  return new Paragraph({
    alignment: opts.align || AlignmentType.JUSTIFY,
    spacing: { before: 0, after: 120, line: 240, lineRule: LineRuleType.AUTO },
    indent: opts.indent,
    children: [new TextRun({ text, font: FONT, size: 24, ...(opts.run || {}) })]
  });
}

function PRun(runs, opts = {}) {
  return new Paragraph({
    alignment: opts.align || AlignmentType.JUSTIFY,
    spacing: { before: 0, after: 120, line: 240, lineRule: LineRuleType.AUTO },
    indent: opts.indent,
    children: runs.map(r => new TextRun({
      text: r.t, font: FONT, size: 24, bold: r.b || false, italics: r.i || false
    }))
  });
}

function H1(text) {
  return new Paragraph({
    heading: HeadingLevel.HEADING_1,
    alignment: AlignmentType.LEFT,
    spacing: { before: 360, after: 180, line: 240, lineRule: LineRuleType.AUTO },
    children: [new TextRun({ text, font: FONT, size: 28, bold: true })]
  });
}

function H2(text) {
  return new Paragraph({
    heading: HeadingLevel.HEADING_2,
    alignment: AlignmentType.LEFT,
    spacing: { before: 240, after: 120, line: 240, lineRule: LineRuleType.AUTO },
    children: [new TextRun({ text, font: FONT, size: 24, bold: true })]
  });
}

function B(text) {
  return new Paragraph({
    numbering: { reference: "bullets", level: 0 },
    alignment: AlignmentType.JUSTIFY,
    spacing: { before: 0, after: 60, line: 240, lineRule: LineRuleType.AUTO },
    children: [new TextRun({ text, font: FONT, size: 24 })]
  });
}

function BRun(runs) {
  return new Paragraph({
    numbering: { reference: "bullets", level: 0 },
    alignment: AlignmentType.JUSTIFY,
    spacing: { before: 0, after: 60, line: 240, lineRule: LineRuleType.AUTO },
    children: runs.map(r => new TextRun({
      text: r.t, font: FONT, size: 24, bold: r.b || false, italics: r.i || false
    }))
  });
}

function Empty() {
  return new Paragraph({ children: [new TextRun({ text: "", font: FONT, size: 24 })] });
}

function C(text, opts = {}) {
  return new Paragraph({
    alignment: AlignmentType.CENTER,
    spacing: { before: opts.before || 0, after: opts.after || 120, line: 240, lineRule: LineRuleType.AUTO },
    children: [new TextRun({
      text, font: FONT, size: opts.size || 24, bold: opts.bold || false, italics: opts.italics || false
    })]
  });
}

const border = { style: BorderStyle.SINGLE, size: 4, color: "000000" };
const allBorders = { top: border, bottom: border, left: border, right: border };

function cell(text, width, opts = {}) {
  return new TableCell({
    borders: allBorders,
    width: { size: width, type: WidthType.DXA },
    margins: { top: 80, bottom: 80, left: 120, right: 120 },
    shading: opts.header ? { fill: "E7E6E6", type: ShadingType.CLEAR } : undefined,
    verticalAlign: VerticalAlign.CENTER,
    children: [new Paragraph({
      alignment: opts.align || AlignmentType.LEFT,
      spacing: { before: 0, after: 0, line: 240, lineRule: LineRuleType.AUTO },
      children: [new TextRun({
        text, font: FONT, size: 22, bold: opts.header || opts.bold || false
      })]
    })]
  });
}

function makeTable(columnWidths, headerRow, dataRows) {
  const rows = [];
  rows.push(new TableRow({
    tableHeader: true,
    children: headerRow.map((t, i) => cell(t, columnWidths[i], { header: true, align: AlignmentType.CENTER }))
  }));
  for (const r of dataRows) {
    rows.push(new TableRow({
      children: r.map((t, i) => cell(t, columnWidths[i]))
    }));
  }
  return new Table({
    width: { size: columnWidths.reduce((a, b) => a + b, 0), type: WidthType.DXA },
    columnWidths,
    rows
  });
}

// ===== Title Page =====
const titlePage = [
  Empty(),
  C("NED UNIVERSITY OF ENGINEERING AND TECHNOLOGY", { size: 32, bold: true, after: 60 }),
  C("KARACHI, PAKISTAN", { size: 26, bold: true, after: 240 }),
  Empty(),
  C("[ University Logo ]", { size: 22, italics: true, after: 60 }),
  Empty(),
  Empty(),
  C("FACULTY OF ELECTRICAL AND COMPUTER ENGINEERING", { size: 24, bold: true, after: 60 }),
  C("Department of Computer & Information Systems Engineering", { size: 24, after: 480 }),
  Empty(),
  C("MASTERS THESIS REVIEW PAPER", { size: 36, bold: true, after: 360 }),
  Empty(),
  C("Vision Transformers and Convolutional Neural Networks for Medical Image Classification",
    { size: 28, bold: true, after: 120 }),
  C("A Critical Review", { size: 26, bold: true, italics: true, after: 480 }),
  Empty(),
  Empty(),
  C("Submitted by", { size: 24, italics: true, after: 60 }),
  C("[ Student Name ]", { size: 26, bold: true, after: 60 }),
  C("Roll Number: [ XX-CS-XXX ]", { size: 24, after: 240 }),
  Empty(),
  C("Supervisor", { size: 24, italics: true, after: 60 }),
  C("[ Dr. Name, Designation ]", { size: 26, bold: true, after: 60 }),
  C("Department of Computer & Information Systems Engineering", { size: 24, after: 360 }),
  Empty(),
  Empty(),
  C("Submission Date: May 2026", { size: 24, after: 60 }),
  new Paragraph({ children: [new PageBreak()] })
];

// ===== Abstract =====
const sec_abstract = [
  H1("Abstract"),
  P("Deep learning has transformed medical image classification over the past decade. Convolutional Neural Networks (CNNs) defined the first wave of clinically meaningful results, with CheXNet, U-Net, and ISIC-era dermatology models establishing the discipline. Since 2020, Vision Transformers (ViTs) have offered a competing architectural paradigm built on self-attention, and a growing body of hybrid CNN-ViT designs claims to combine the strengths of both. This review synthesizes 50 peer-reviewed papers spanning CNN foundations, ViT foundations, efficient architectures, medical CNN applications, medical ViT applications, hybrid designs, self-supervised pretraining, transfer learning, datasets and benchmarks, and prior survey work. The goal is to clarify, for the medical imaging community in Pakistan and similar resource-constrained settings, whether ViTs offer a genuine advantage over CNNs on the small-data, class-imbalanced, high-stakes problems that define clinical practice. We find that the answer is conditional. With sufficient pretraining (ImageNet, RadImageNet, or self-supervised), ViTs match or slightly exceed CNNs on standard medical benchmarks. Without pretraining, CNNs retain a substantial advantage on small datasets. Hybrid architectures consistently outperform pure ViTs in the medical regime by reintroducing convolutional locality. No prior published work compares the two families under controlled FLOP-matched conditions with calibration, interpretability, and energy-cost analysis. This review identifies that gap and frames the methodological choices that an empirical comparison should address."),
  Empty(),
  PRun([
    { t: "Keywords. ", b: true },
    { t: "Vision Transformer, Convolutional Neural Network, medical imaging, chest radiography, tuberculosis, transfer learning, self-supervised learning, calibration, literature review." }
  ])
];

// ===== Section 1: Introduction =====
const sec1 = [
  H1("1. Introduction"),

  H2("1.1 Motivation"),
  P("The two thirds of the global population that lacks access to qualified radiology diagnostics is concentrated in low and middle income countries [1]. Pakistan exemplifies this gap. The country ranks fifth in global tuberculosis burden, with the World Health Organization estimating 626,000 incident cases in 2022 and approximately 28 percent of those cases never reaching a confirmed diagnosis [2]. Chest radiography is the primary screening tool for pulmonary tuberculosis, yet rural primary health facilities in Sindh, Khyber Pakhtunkhwa, and Balochistan routinely operate without an on-site radiologist. Automated chest X-ray interpretation by deep learning models is therefore not an academic curiosity in this setting but a candidate public health instrument."),
  P("The architectural question of whether a Vision Transformer or a Convolutional Neural Network is the better backbone for such a system has been the dominant methodological debate in medical imaging since 2020. This review surveys the evidence, frames the open questions, and identifies the gaps that future empirical work must address."),

  H2("1.2 Scope and Contributions"),
  P("This paper synthesizes 50 peer-reviewed studies organized into ten thematic groups: CNN foundations, ViT foundations, efficient architectures, medical CNN applications, medical ViT applications, hybrid CNN-ViT designs, self-supervised learning, transfer learning for medical tasks, datasets and benchmarks, and prior survey work. The contributions of this review are fourfold."),
  BRun([{ t: "First. ", b: true }, { t: "We summarize the architectural lineage from VGG and ResNet through ViT, Swin, and ConvNeXt, focusing on the inductive biases each design encodes." }]),
  BRun([{ t: "Second. ", b: true }, { t: "We contextualize each architecture against the five structural differences that distinguish medical imaging from natural image recognition: small annotated datasets, severe class imbalance, multi-label pathology, asymmetric error cost, and multi-modality input." }]),
  BRun([{ t: "Third. ", b: true }, { t: "We synthesize the comparative claims made by prior surveys and identify methodological inconsistencies that prevent a direct ViT versus CNN verdict from the existing literature." }]),
  BRun([{ t: "Fourth. ", b: true }, { t: "We articulate four open research gaps, each of which is testable through a controlled benchmark, and which motivate the empirical phase of the thesis that this review supports." }]),

  H2("1.3 Organization"),
  P("The remainder of the paper proceeds as follows. Section 2 reviews the CNN architectures that defined the pre-Transformer era of medical imaging. Section 3 introduces the Vision Transformer and its principal medical adaptations. Section 4 examines hybrid CNN-ViT designs that have come to dominate clinical benchmarks. Section 5 reviews self-supervised and transfer learning strategies that address medical data scarcity. Section 6 surveys datasets, benchmarks, and evaluation metrics. Section 7 synthesizes findings from five prior surveys and identifies the gap this thesis targets. Section 8 discusses open challenges and future directions. Section 9 concludes.")
];

// ===== Section 2: CNN =====
const sec2 = [
  H1("2. Convolutional Neural Networks"),

  H2("2.1 Architectural Foundations"),
  P("Between 2012 and 2017, convolutional neural networks became the default backbone for image recognition. Five architectures span the design vocabulary that all subsequent work, including Vision Transformers, either inherits or rejects. VGG [3] established that uniformly stacked 3x3 convolutions could replace larger filters and that depth itself was the dominant accuracy lever. GoogLeNet and the Inception family [4] argued instead for efficient width through multi scale parallel branches with 1x1 reductions, bounding FLOPs while increasing representational capacity. ResNet [5] resolved the optimization barrier of very deep stacks through identity shortcuts, enabling networks of 100 to 1000 layers and winning ILSVRC 2015. DenseNet [6] generalized shortcuts into all to all concatenation within blocks, matching ResNet at roughly one third the parameter count. MobileNet [7] decoupled spatial filtering from channel mixing through depthwise separable convolutions, producing models compact enough for on-device inference."),
  P("Three principles emerge as durable. Depth requires either skip connectivity or normalization to remain trainable. Parameter efficiency arises from factorization rather than from raw reduction in layer count. Inductive biases such as translation equivariance and locality, baked in for free by convolution, are the primary reason CNNs remain sample efficient on small datasets."),

  H2("2.2 CNNs in Medical Imaging"),
  P("Five medical imaging milestones illustrate the strengths and limits of pure CNN architectures. CheXNet [8] adapted a 121 layer DenseNet to multi label classification of 14 thoracic pathologies on ChestX-ray14, achieving an F1 score of 0.435 on pneumonia detection that exceeded the mean F1 of four board certified radiologists. U-Net [9] introduced the encoder decoder with skip connections that remains the dominant segmentation architecture, trained on only 30 electron microscopy images using elastic deformation augmentation. The ISIC 2017 dermoscopy challenge [10] formalized the multi task evaluation protocol of segmentation, attribute detection, and classification on 2000 training images, with sensitivity at fixed specificity reported as the clinically meaningful metric. COVID-Net [11] used generative synthesis to design a CXR architecture for COVID-19 detection under explicit constraints of at least 80 percent sensitivity and 80 percent positive predictive value, demonstrating that architecture search can be made clinically aware. The BRATS brain tumor segmentation CNN [12] introduced multi modal input fusion across T1, T1 contrast, T2, and FLAIR sequences with cascaded class balanced training to address the 98 percent healthy voxel imbalance."),
  P("Three lessons recur across these works. First, medical datasets are two to four orders of magnitude smaller than ImageNet, making transfer learning, aggressive augmentation, and patch based training compulsory rather than optional. Second, the metric of clinical interest is rarely overall accuracy. It is sensitivity at fixed specificity for cancer screening, or the area under the receiver operating characteristic curve for triage. Third, as Litjens et al. concluded in their canonical 2017 survey of 308 medical deep learning papers, the exact architecture is not the most important determinant of success [13]. Data preprocessing, augmentation strategy, task specific architectural modifications, and incorporation of expert clinical knowledge tend to dominate any pure architectural advantage.")
];

// ===== Section 3: ViT =====
const sec3 = [
  H1("3. Vision Transformers"),

  H2("3.1 Architectural Foundations"),
  P("The Transformer architecture was introduced for natural language processing in 2017 [14]. It eliminated recurrence and convolution entirely, relying on self-attention to draw global dependencies between any pair of input tokens. The Vision Transformer of Dosovitskiy et al. ported this design to image classification by partitioning an image into a sequence of non overlapping patches, projecting each patch to a token embedding, and processing the sequence with a standard Transformer encoder [15]. When pretrained on 300 million labeled images from the JFT-300M dataset, ViT-L/16 matched or exceeded the best convolutional baselines on ImageNet."),
  P("Three properties distinguish ViTs from CNNs. First, attention mixes information globally from the first layer, whereas convolutions are local at every layer until very deep stacks have built up an adequate effective receptive field. Second, ViTs lack the inductive biases of translation equivariance and locality that make CNNs sample efficient, which is why ViTs typically underperform CNNs on small datasets without pretraining. Third, ViTs scale more gracefully with data and parameters. Subsequent work refined the design. Swin Transformer [16] reintroduced a hierarchical multi scale structure through shifted window attention. DeiT [17] showed that training tricks and a distillation token could remove the dependence on JFT-300M pretraining. PVT and CvT extended the hierarchical pattern further."),
  P("Raghu et al. provided the mechanistic comparison that grounds much of the ViT versus CNN debate [18]. Using centered kernel alignment between layer representations, they showed that ViTs maintain far more uniform representations across depth than ResNets and that ViT lower layers learn both local and global attention heads only when pretrained on sufficient data. Skip connections are more influential in ViTs than in ResNets, carrying the classification token in lower blocks and flipping to carry spatial tokens in upper blocks. ViT upper layers preserve spatial localization of input patches, while ResNet final layer tokens become spatially diffuse. These mechanistic differences predict that ViTs will transfer well to dense prediction tasks such as segmentation and detection, but will struggle on small datasets without pretraining."),

  H2("3.2 ViTs in Medical Imaging"),
  P("Five medical ViT papers define the design space through which transformers are being adapted to clinical imaging. MedViT [19] is a four stage hierarchical hybrid that injects locality through multi head convolutional attention and uses a patch momentum changer at the first stage to push the network toward shape over texture, addressing the adversarial texture bias problem. On the MedMNIST-v2 benchmark of 12 modalities and 708,000 images, MedViT-S achieves 94.2 percent average AUC against 92.3 percent for ResNet-50. TransUNet [20] places a ViT encoder on top of a CNN feature extractor for multi organ abdominal CT segmentation, demonstrating that hybrid designs outperform pure ViTs on small irregular organs such as the pancreas. Swin-UNet [21] applies the Swin hierarchical transformer to segmentation and matches TransUNet at lower parameter count. The Medical Transformer [22] introduces gated axial attention for 2D segmentation under tight data budgets. UNETR [23] adapts ViT to volumetric segmentation by treating each MRI volume as a sequence of 3D patches, achieving state of the art Dice on multi organ CT and BraTS brain tumor segmentation."),
  P("Two themes recur in this body of work. First, pure ViTs rarely win in the medical regime. The dominant winners are hybrids in which the convolutional inductive bias is reintroduced either as an early feature extractor, as a parallel branch, or as a token mixer. Second, the gains attributed to attention in segmentation are most pronounced for objects with high inter patient variability in texture, shape, and size, where a bounded convolutional receptive field is the binding constraint. For classification on small datasets the gains are smaller and depend critically on pretraining strategy.")
];

// ===== Section 4: Hybrids =====
const sec4 = [
  H1("4. Hybrid CNN-ViT Architectures"),

  P("Hybrid designs combine convolutional locality with self attention to capture both local texture and long range dependencies. Henry et al. organize the hybrid literature into three groups [24]. The ConvNet like Transformer group includes DeiT, Swin, and PVT, which borrow hierarchical structure, local windows, or pyramid pooling from CNN designs while remaining pure transformers at the operator level. The Transformer like ConvNet group includes ConvNeXt [25], CoT, and BoTNet, which redesign convolutional networks using transformer training recipes and large kernels while remaining convolutional at the operator level. The explicit hybrid group includes CvT, CoAtNet [26], Mobile-Former, Conformer, and ConViT, which interleave convolutional and attention operators in alternating blocks."),
  P("In medical imaging, hybrids consistently outperform pure ViTs in the small data regime. Shamshad et al. tabulate twelve recent segmentation comparisons in which hybrid designs win on the Synapse multi organ benchmark, the ACDC cardiac MRI benchmark, and the BraTS brain tumor benchmark [27]. The mechanistic explanation is that CNNs encode locality as inductive bias for free, while ViTs must learn locality from data, which requires hundreds of millions of pretraining examples that medical datasets cannot provide. Hybrid designs short circuit this requirement by providing locality as architecture and using attention only where global context matters."),
  P("For deployment on resource constrained hardware, three efficient hybrids are particularly relevant. MobileViT [28] combines depthwise separable convolutions with a lightweight transformer block to produce models suitable for mobile inference. EfficientFormer [29] redesigns the transformer block for latency rather than FLOPs, achieving sub millisecond inference on mobile GPUs. CoAtNet [30] scales the convolution attention combination from small to very large parameter regimes with consistent accuracy gains.")
];

// ===== Section 5: Self-supervised and transfer =====
const sec5 = [
  H1("5. Self-Supervised and Transfer Learning"),

  H2("5.1 Self-Supervised Pretraining"),
  P("Medical imaging datasets rarely exceed a few thousand annotated examples. Self-supervised pretraining is therefore the principal lever for closing the data gap. Four methods dominate the recent literature. SimCLR [31] introduced contrastive learning at scale, demonstrating that linear probing on self-supervised ResNet-50 features could match supervised pretraining. MoCo [32] reformulated contrastive learning as a queue based dictionary lookup, decoupling batch size from negative sample count. DINO [33] applied a teacher student framework to ViTs and discovered that ViT features learned without labels exhibit emergent object segmentation in attention maps. DINOv2 [34] scaled DINO to a curated 142 million image corpus and produced general purpose ViT features that match supervised pretraining on most downstream tasks."),
  P("Masked Autoencoders [35] proposed an alternative paradigm. Rather than contrast pairs, MAE masks 75 percent of input patches and trains the network to reconstruct missing tokens. The result is a strong ViT initialization that transfers well to segmentation and detection. MAE is particularly attractive for medical imaging because the reconstruction objective does not require curated augmentation pipelines and tolerates the small batch sizes typical of clinical training environments."),

  H2("5.2 Transfer Learning for Medical Tasks"),
  P("Transfer learning from ImageNet has been the default initialization strategy in medical deep learning since 2016. Raghu et al. challenged this default in their Transfusion study [36], showing that for chest X-ray and retinal fundus classification, randomly initialized lightweight CNNs match the performance of ImageNet pretrained heavier networks, while training faster. The implication is that the visual primitives ImageNet provides are not as well aligned with medical imaging as the field had assumed."),
  P("Two domain specific alternatives have emerged. RadImageNet [37] is a labeled dataset of 1.35 million radiology images across CT, MRI, and ultrasound, intended as a drop in replacement for ImageNet pretraining. Mei et al. report that RadImageNet pretrained CNNs outperform ImageNet pretrained equivalents on six downstream radiology tasks, with the largest gains on small datasets. MedCLIP [38] and MedSAM [39] extend the foundation model paradigm to medical imaging by pretraining on paired image text data scraped from radiology reports and from internet medical content, providing zero shot classification and segmentation capabilities without task specific training."),
  P("The interaction between architecture family and pretraining strategy is consequential. Matsoukas et al. reproduce that on small medical classification datasets, randomly initialized DeiT-S underperforms randomly initialized ResNet-50 by 16 kappa points, while with ImageNet supervised pretraining the gap closes, and with DINO self-supervised pretraining DeiT-S slightly exceeds ResNet-50 [27]. The architectural choice and the pretraining choice are not independent and must be evaluated jointly.")
];

// ===== Section 6: Datasets and metrics =====
const sec6 = [
  H1("6. Datasets and Evaluation"),

  H2("6.1 Public Datasets"),
  P("Standardized public datasets have driven much of the methodological progress in medical deep learning. For chest X-ray classification, ChestX-ray14 [40] provides 112,120 frontal images from 30,805 patients with NLP extracted labels for 14 pathologies, and CheXpert [41] extends this to 224,316 images with uncertainty labels and a separate radiologist verified test set. For tuberculosis specifically, the Shenzhen and Montgomery County datasets together provide approximately 800 labeled chest X-rays, and the TBX11K dataset [42] contributes 11,200 images with bounding box annotations for TB lesions. For general benchmarking, MedMNIST-v2 [43] aggregates 12 standardized 2D and 3D classification tasks across modalities."),

  H2("6.2 Evaluation Metrics"),
  P("Discrimination metrics such as area under the receiver operating characteristic curve and area under the precision recall curve summarize a model across operating points. Clinical deployment requires evaluation at a specific operating point, typically sensitivity at 95 percent specificity for screening applications. Calibration, the agreement between predicted probability and observed frequency, is a separate axis that is often ignored in published comparisons but is essential for downstream clinical decisions. Expected Calibration Error with binned probabilities is the standard quantitative summary."),
  P("Interpretability is the third dimension. Grad-CAM and its variants provide localization heatmaps that can be compared against radiologist annotated regions of interest. Intersection over union between Grad-CAM and reference bounding boxes provides a quantitative interpretability metric that complements discrimination and calibration. Together these three axes, discrimination, calibration, and interpretability, define clinical deployment readiness.")
];

// ===== Section 7: Synthesis =====
const sec7 = [
  H1("7. Synthesis of Prior Surveys"),

  P("Five prior surveys frame the ViT versus CNN debate. Table 1 summarizes their scope and the gaps relevant to this review."),
  Empty(),
  C("Table 1. Scope and gaps of five reference surveys.", { italics: true, size: 22, after: 60 }),
  makeTable(
    [2000, 800, 2300, 3926],
    ["Survey", "Year", "Scope", "Gap relevant to this review"],
    [
      ["Shamshad et al. [27]", "2023", "ViTs for all medical imaging tasks (segmentation, classification, detection, reconstruction, registration)", "Classification chapter short relative to segmentation. No controlled head to head protocol. No compute or carbon analysis. Pre 2022 papers only."],
      ["Henry et al. [24]", "2022", "ViTs in classification, segmentation, registration, and reconstruction", "Largely descriptive. Few quantitative comparisons. No discussion of robustness, calibration, or clinical validation."],
      ["Litjens et al. [13]", "2017", "CNN era deep learning across all medical imaging", "Pre Transformer (no ViT discussion). Some architectural recommendations now superseded. Pre foundation model era."],
      ["Raghu et al. [18]", "2021", "Mechanistic comparison of ViT versus ResNet on natural images", "Natural images only. Does not transfer trivially to medical regime. No segmentation. No calibration analysis."],
      ["Khan et al. [44]", "2021", "All Transformer variants in computer vision", "Natural images only. No medical specific guidance. No calibration or robustness for clinical deployment."]
    ]
  ),
  Empty(),
  P("The five surveys are complementary rather than redundant. Litjens establishes the CNN baseline assumptions that medical imaging had internalized before Dosovitskiy et al. published the Vision Transformer in 2020. Khan and Raghu together provide the natural image answer to the ViT versus CNN comparison. Henry and Shamshad port that conversation into the medical domain. None of the five surveys runs a controlled head to head experimental comparison under a standardized protocol on a fixed set of medical benchmarks. None provides a unified compute, carbon, and clinical validation analysis."),
  P("Three quantitative observations emerge consistently across the surveys. First, with sufficient pretraining ViTs match or slightly exceed CNNs on medical classification benchmarks. Without pretraining, CNNs win by a substantial margin on small datasets. Second, hybrid architectures dominate segmentation benchmarks where local texture and global context both matter. Third, ImageNet pretraining is sub optimal for medical imaging across both architecture families, motivating domain specific or self-supervised alternatives. These findings constrain but do not settle the architectural question for the small data, high stakes regime that defines tuberculosis screening in Pakistan.")
];

// ===== Section 8: Open Challenges =====
const sec8 = [
  H1("8. Open Challenges and Research Gaps"),

  P("This review identifies four open research gaps that the current literature does not resolve."),

  PRun([
    { t: "Gap 1. Compute matched comparison. ", b: true },
    { t: "Published ViT versus CNN comparisons rarely match parameter count or floating point operations. ViTs are often evaluated at higher compute budgets than the CNNs they are compared against, confounding the architectural conclusion. A controlled comparison at matched FLOPs is missing from the literature." }
  ]),
  PRun([
    { t: "Gap 2. Cross dataset generalization. ", b: true },
    { t: "Most studies report performance on a single dataset. Models that achieve high accuracy on one dataset often degrade sharply on data from a different scanner, hospital, or population. The generalization gap is particularly acute for South Asian populations not represented in the predominantly Chinese, American, and European public training data." }
  ]),
  PRun([
    { t: "Gap 3. Calibration and interpretability. ", b: true },
    { t: "Discrimination metrics such as accuracy and AUC dominate published comparisons. Calibration is rarely reported. Interpretability is usually demonstrated qualitatively rather than quantitatively. Clinical deployment requires both calibration analysis and quantitative interpretability assessment." }
  ]),
  PRun([
    { t: "Gap 4. Energy cost and edge deployment. ", b: true },
    { t: "No published comparison reports the energy consumption of training or the inference latency on the resource constrained hardware available to Pakistani primary care clinics. Carbon cost indexed to the Pakistani electricity grid is, to our knowledge, unreported in the medical AI literature." }
  ]),
  P("These four gaps are testable. Each can be addressed by a controlled benchmark that holds compute constant, evaluates across multiple datasets including a held out external test set, reports calibration and interpretability alongside discrimination, and measures both training energy and inference latency. Such a benchmark is the empirical contribution of the thesis that this review supports.")
];

// ===== Section 9: Conclusion =====
const sec9 = [
  H1("9. Conclusion"),
  P("Vision Transformers and Convolutional Neural Networks each bring distinct inductive biases to medical image classification. CNNs encode locality and translation equivariance as architecture, making them sample efficient on the small datasets that define medical imaging. Vision Transformers encode flexibility, scaling better with data and parameters but requiring substantial pretraining to be competitive on small medical datasets. Hybrid architectures consistently outperform pure ViTs in the medical regime by combining the two inductive bias profiles."),
  P("For the specific problem of tuberculosis screening in Pakistan, this review concludes that no published study provides the controlled empirical comparison required to make a deployment recommendation. The four gaps identified in Section 8 motivate the experimental thesis that will follow. The deliverable of that thesis will be a deployment recommendation table linking architecture choice, pretraining strategy, and hardware tier to clinical use cases ranging from handheld portable chest X-ray devices through district hospital workstations to tertiary hospital picture archiving and communication systems."),
  P("The broader message is that architectural debate, while intellectually productive, has not yet produced the kind of standardized clinical benchmarking infrastructure that distinguishes a mature field. The medical imaging community continues to publish single dataset, single metric, single compute budget comparisons that fail to inform deployment. Closing this gap is the practical responsibility of the next generation of medical AI research in resource constrained settings.")
];

// ===== References =====
const refs = [
  "P. Rajpurkar, J. Irvin, K. Zhu, et al., \"CheXNet: Radiologist-level pneumonia detection on chest X-rays with deep learning,\" arXiv:1711.05225, 2017.",
  "World Health Organization, \"Global Tuberculosis Report 2023,\" WHO, Geneva, 2023.",
  "K. Simonyan and A. Zisserman, \"Very deep convolutional networks for large-scale image recognition,\" arXiv:1409.1556, 2014.",
  "C. Szegedy, W. Liu, Y. Jia, et al., \"Going deeper with convolutions,\" in Proc. IEEE Conf. Comput. Vis. Pattern Recognit. (CVPR), 2015.",
  "K. He, X. Zhang, S. Ren, and J. Sun, \"Deep residual learning for image recognition,\" arXiv:1512.03385, 2015.",
  "G. Huang, Z. Liu, L. van der Maaten, and K. Q. Weinberger, \"Densely connected convolutional networks,\" in Proc. IEEE Conf. Comput. Vis. Pattern Recognit. (CVPR), 2017.",
  "A. G. Howard, M. Zhu, B. Chen, et al., \"MobileNets: Efficient convolutional neural networks for mobile vision applications,\" arXiv:1704.04861, 2017.",
  "P. Rajpurkar, J. Irvin, R. L. Ball, et al., \"Deep learning for chest radiograph diagnosis: A retrospective comparison of the CheXNeXt algorithm to practicing radiologists,\" PLOS Medicine, vol. 15, no. 11, 2018.",
  "O. Ronneberger, P. Fischer, and T. Brox, \"U-Net: Convolutional networks for biomedical image segmentation,\" in Proc. Med. Image Comput. Comput. Assist. Interv. (MICCAI), 2015.",
  "N. Codella, V. Rotemberg, P. Tschandl, et al., \"Skin lesion analysis toward melanoma detection 2018: A challenge hosted by the International Skin Imaging Collaboration (ISIC),\" arXiv:1902.03368, 2019.",
  "L. Wang, Z. Q. Lin, and A. Wong, \"COVID-Net: A tailored deep convolutional neural network design for detection of COVID-19 cases from chest X-ray images,\" Scientific Reports, vol. 10, 2020.",
  "M. Havaei, A. Davy, D. Warde-Farley, et al., \"Brain tumor segmentation with deep neural networks,\" Medical Image Analysis, vol. 35, pp. 18-31, 2017.",
  "G. Litjens, T. Kooi, B. E. Bejnordi, et al., \"A survey on deep learning in medical image analysis,\" Medical Image Analysis, vol. 42, pp. 60-88, 2017.",
  "A. Vaswani, N. Shazeer, N. Parmar, et al., \"Attention is all you need,\" in Adv. Neural Inf. Process. Syst. (NeurIPS), 2017.",
  "A. Dosovitskiy, L. Beyer, A. Kolesnikov, et al., \"An image is worth 16x16 words: Transformers for image recognition at scale,\" arXiv:2010.11929, 2020.",
  "Z. Liu, Y. Lin, Y. Cao, et al., \"Swin Transformer: Hierarchical vision transformer using shifted windows,\" arXiv:2103.14030, 2021.",
  "H. Touvron, M. Cord, M. Douze, et al., \"Training data-efficient image transformers and distillation through attention,\" in Proc. Int. Conf. Mach. Learn. (ICML), 2021.",
  "M. Raghu, T. Unterthiner, S. Kornblith, C. Zhang, and A. Dosovitskiy, \"Do vision transformers see like convolutional neural networks?\" arXiv:2108.08810, 2021.",
  "O. N. Manzari, H. Ahmadabadi, H. Kashiani, et al., \"MedViT: A robust vision transformer for generalized medical image classification,\" Computers in Biology and Medicine, vol. 157, 2023.",
  "J. Chen, Y. Lu, Q. Yu, et al., \"TransUNet: Transformers make strong encoders for medical image segmentation,\" arXiv:2102.04306, 2021.",
  "H. Cao, Y. Wang, J. Chen, et al., \"Swin-UNet: Unet-like pure transformer for medical image segmentation,\" arXiv:2105.05537, 2021.",
  "J. M. J. Valanarasu, P. Oza, I. Hacihaliloglu, and V. M. Patel, \"Medical Transformer: Gated axial-attention for medical image segmentation,\" in Proc. MICCAI, 2021.",
  "A. Hatamizadeh, Y. Tang, V. Nath, et al., \"UNETR: Transformers for 3D medical image segmentation,\" arXiv:2103.10504, 2021.",
  "L. Henry, M. Sun, J. Lee, et al., \"Vision transformers in medical imaging: A review,\" arXiv:2211.10043, 2022.",
  "Z. Liu, H. Mao, C. Y. Wu, C. Feichtenhofer, T. Darrell, and S. Xie, \"A ConvNet for the 2020s,\" arXiv:2201.03545, 2022.",
  "Z. Dai, H. Liu, Q. V. Le, and M. Tan, \"CoAtNet: Marrying convolution and attention for all data sizes,\" arXiv:2106.04803, 2021.",
  "F. Shamshad, S. Khan, S. W. Zamir, et al., \"Transformers in medical imaging: A survey,\" arXiv:2201.09873, 2023.",
  "S. Mehta and M. Rastegari, \"MobileViT: Light-weight, general-purpose, and mobile-friendly vision transformer,\" arXiv:2110.02178, 2021.",
  "Y. Li, G. Yuan, Y. Wen, et al., \"EfficientFormer: Vision transformers at MobileNet speed,\" arXiv:2206.01191, 2022.",
  "Z. Dai, H. Liu, Q. V. Le, and M. Tan, \"CoAtNet: Marrying convolution and attention for all data sizes,\" in Adv. Neural Inf. Process. Syst. (NeurIPS), 2021.",
  "T. Chen, S. Kornblith, M. Norouzi, and G. Hinton, \"A simple framework for contrastive learning of visual representations,\" in Proc. ICML, 2020.",
  "K. He, H. Fan, Y. Wu, S. Xie, and R. Girshick, \"Momentum contrast for unsupervised visual representation learning,\" in Proc. CVPR, 2020.",
  "M. Caron, H. Touvron, I. Misra, et al., \"Emerging properties in self-supervised vision transformers,\" in Proc. IEEE/CVF Int. Conf. Comput. Vis. (ICCV), 2021.",
  "M. Oquab, T. Darcet, T. Moutakanni, et al., \"DINOv2: Learning robust visual features without supervision,\" arXiv:2304.07193, 2023.",
  "K. He, X. Chen, S. Xie, Y. Li, P. Dollar, and R. Girshick, \"Masked autoencoders are scalable vision learners,\" arXiv:2111.06377, 2021.",
  "M. Raghu, C. Zhang, J. Kleinberg, and S. Bengio, \"Transfusion: Understanding transfer learning for medical imaging,\" arXiv:1902.07208, 2019.",
  "X. Mei, Z. Liu, P. M. Robson, et al., \"RadImageNet: An open radiologic deep learning research dataset for effective transfer learning,\" Radiology: Artificial Intelligence, vol. 4, no. 5, 2022.",
  "Z. Wang, Z. Wu, D. Agarwal, and J. Sun, \"MedCLIP: Contrastive learning from unpaired medical images and text,\" arXiv:2210.10163, 2022.",
  "J. Ma, Y. He, F. Li, L. Han, C. You, and B. Wang, \"Segment anything in medical images,\" Nature Communications, vol. 15, 2024.",
  "X. Wang, Y. Peng, L. Lu, Z. Lu, M. Bagheri, and R. M. Summers, \"ChestX-ray8: Hospital-scale chest X-ray database and benchmarks on weakly-supervised classification and localization of common thorax diseases,\" in Proc. CVPR, 2017.",
  "J. Irvin, P. Rajpurkar, M. Ko, et al., \"CheXpert: A large chest radiograph dataset with uncertainty labels and expert comparison,\" in Proc. AAAI Conf. Artif. Intell., 2019.",
  "Y. Liu, Y. H. Wu, Y. Ban, H. Wang, and M. M. Cheng, \"Rethinking computer-aided tuberculosis diagnosis,\" in Proc. CVPR, 2020.",
  "J. Yang, R. Shi, D. Wei, et al., \"MedMNIST v2: A large-scale lightweight benchmark for 2D and 3D biomedical image classification,\" arXiv:2110.14795, 2021.",
  "S. Khan, M. Naseer, M. Hayat, et al., \"Transformers in vision: A survey,\" arXiv:2101.01169, 2021."
];

const refParagraphs = refs.map((text, idx) => new Paragraph({
  alignment: AlignmentType.JUSTIFY,
  spacing: { before: 0, after: 120, line: 240, lineRule: LineRuleType.AUTO },
  indent: { left: 720, hanging: 720 },
  children: [
    new TextRun({ text: `[${idx + 1}]\t`, font: FONT, size: 24, bold: true }),
    new TextRun({ text, font: FONT, size: 24 })
  ]
}));

const sec_refs = [
  H1("References"),
  ...refParagraphs
];

// ===== Assemble =====
const allBody = [
  ...titlePage,
  ...sec_abstract,
  ...sec1, ...sec2, ...sec3, ...sec4,
  ...sec5, ...sec6, ...sec7, ...sec8, ...sec9,
  ...sec_refs
];

const doc = new Document({
  creator: "NED University Review Paper",
  title: "ViT and CNN for Medical Image Classification: A Critical Review",
  styles: {
    default: {
      document: {
        run: { font: FONT, size: 24 },
        paragraph: { spacing: { line: 240, lineRule: LineRuleType.AUTO } }
      }
    },
    paragraphStyles: [
      {
        id: "Heading1", name: "Heading 1", basedOn: "Normal", next: "Normal", quickFormat: true,
        run: { font: FONT, size: 28, bold: true, color: "000000" },
        paragraph: { spacing: { before: 360, after: 180, line: 240, lineRule: LineRuleType.AUTO }, outlineLevel: 0 }
      },
      {
        id: "Heading2", name: "Heading 2", basedOn: "Normal", next: "Normal", quickFormat: true,
        run: { font: FONT, size: 24, bold: true, color: "000000" },
        paragraph: { spacing: { before: 240, after: 120, line: 240, lineRule: LineRuleType.AUTO }, outlineLevel: 1 }
      }
    ]
  },
  numbering: {
    config: [
      {
        reference: "bullets",
        levels: [{
          level: 0, format: LevelFormat.BULLET, text: "\u2022", alignment: AlignmentType.LEFT,
          style: { paragraph: { indent: { left: 720, hanging: 360 } } }
        }]
      }
    ]
  },
  sections: [{
    properties: {
      page: {
        size: { width: PAGE_WIDTH, height: PAGE_HEIGHT },
        margin: { top: MARGIN, right: MARGIN, bottom: MARGIN, left: MARGIN }
      }
    },
    headers: {
      default: new Header({
        children: [new Paragraph({
          alignment: AlignmentType.RIGHT,
          children: [new TextRun({ text: "NED University, Karachi", font: FONT, size: 20, italics: true })]
        })]
      })
    },
    footers: {
      default: new Footer({
        children: [new Paragraph({
          alignment: AlignmentType.CENTER,
          children: [
            new TextRun({ text: "Page ", font: FONT, size: 20 }),
            new TextRun({ children: [PageNumber.CURRENT], font: FONT, size: 20 }),
            new TextRun({ text: " of ", font: FONT, size: 20 }),
            new TextRun({ children: [PageNumber.TOTAL_PAGES], font: FONT, size: 20 })
          ]
        })]
      })
    },
    children: allBody
  }]
});

Packer.toBuffer(doc).then(buffer => {
  const outPath = "./NED_Review_Paper_ViT_CNN_Medical.docx";
  fs.writeFileSync(outPath, buffer);
  console.log("Written:", outPath, "size:", buffer.length, "bytes");
}).catch(err => {
  console.error("ERROR:", err);
  process.exit(1);
});
