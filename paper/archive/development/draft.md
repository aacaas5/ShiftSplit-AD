# ShiftSplit-AD: Separating Domain Shift from Defects in Foundation-Feature Visual Anomaly Detection

> **Superseded working note.** The maintained manuscript is `paper/main.tex`. This Markdown draft predates the verified 2023--2026 novelty review and must not be used as the current Related Work or novelty statement.

## Abstract

Visual anomaly detection systems based on frozen foundation-model features often rely on the distance between test patch embeddings and a memory of normal training features. Although this strategy performs strongly under matched conditions, domain variation can also increase feature residuals and may therefore be confused with true defects. This work investigates whether domain-related and defect-related residual evidence can be partially separated through structured residual decomposition.

We introduce ShiftSplit-AD, a simple training-free framework that decomposes the patch residual matrix into low-rank and row-sparse components. The method is motivated by the hypothesis that broad, correlated residual variation can arise from domain shift, while spatially concentrated residual evidence may better preserve anomalous regions. Extensive diagnostic experiments show that this interpretation is only partially valid: genuine defects may also contain low-rank structure, creating a trade-off between shift suppression and defect preservation.

On MVTec AD, sparse-only ShiftSplit substantially improves robustness for the Bottle category under Gaussian noise, increasing image-level AUROC from 0.7421 to 0.9865, but it does not consistently outperform the raw residual baseline across other categories where the baseline is already highly robust. On the real-domain-shift AeBAD-S benchmark, however, sparse-only ShiftSplit improves AUROC from 0.6780 to 0.7294 and AUPRC from 0.8052 to 0.8465. Paired bootstrap analysis over 5,000 resamples gives a 95% confidence interval of [0.0238, 0.0808] for the AUROC improvement and [0.0170, 0.0650] for the AUPRC improvement. Defect-type analysis further shows improvements for ablation, fracture, and groove anomalies, while performance decreases for breakdown defects.

These results suggest that structured residual decomposition can improve anomaly ranking when domain shift strongly contaminates foundation-feature residuals, but aggressive sparse filtering can remove useful defect information when the original representation is already well separated. ShiftSplit-AD therefore provides both a lightweight robustness mechanism and an empirical study of the tension between domain-shift suppression and defect preservation in foundation-feature anomaly detection.

---

## 1. Introduction

Industrial visual anomaly detection aims to identify defective samples while learning primarily or exclusively from normal training examples. Modern approaches increasingly rely on strong pretrained visual representations, where test images are embedded into a feature space and compared against a memory of normal examples.

A central difficulty is that a large feature difference does not necessarily indicate a defect. Changes in illumination, viewpoint, acquisition conditions, sensor noise, or background can also move otherwise normal samples away from the training distribution. A nearest-normal anomaly detector may therefore interpret benign domain shift as anomalous evidence.

This work studies the residual between a test patch representation and its nearest normal feature. For test patch feature z_i and nearest normal memory feature m_i*, the residual is

r_i = z_i - m_i*.

Stacking the residual vectors of all image patches gives the residual matrix

R in R^(P x D),

where P is the number of spatial patches and D is the feature dimension.

We ask the following research question:

**Can structured decomposition of foundation-feature residuals reduce domain-shift-induced false anomaly evidence while preserving sensitivity to unseen defects?**

To investigate this question, we propose ShiftSplit-AD, which models the residual matrix approximately as

R ≈ L + S,

where L is a low-rank component and S is a row-sparse component.

The original intuition is that broad and correlated changes caused by acquisition shift may be absorbed into L, whereas localized defect evidence may remain in S. Our experiments show that this interpretation is useful but incomplete: real anomalies may also strongly contribute to L. This leads to a fundamental trade-off between suppressing domain-induced residual structure and preserving true defect information.

### Contributions

The main contributions of this work are:

1. We formulate visual anomaly detection under domain shift as a residual-structure problem in frozen foundation-feature space.

2. We propose ShiftSplit-AD, a lightweight training-free low-rank and row-sparse decomposition of nearest-normal patch residuals.

3. We perform controlled diagnostic experiments covering synthetic corruption severity, random-seed stability, symmetric domain shift, component ablations, scoring-rule ablations, false-positive inflation, and failure-case visualization.

4. We show that sparse-only residual scoring can strongly improve robustness when the raw detector is substantially affected by domain shift, including a gain from 0.6780 to 0.7294 AUROC on AeBAD-S.

5. We provide paired bootstrap confidence intervals showing that the AeBAD-S improvement remains positive across resampled test sets.

6. We identify an important limitation: sparse decomposition can reduce performance when the raw foundation-feature detector is already robust because genuine defect structure may also lie in the low-rank component.

---

## 2. Related Work

### 2.1 Industrial Visual Anomaly Detection

TODO:
- PatchCore
- PaDiM
- SPADE
- nearest-neighbor feature-memory methods
- recent industrial anomaly detection methods

### 2.2 Foundation Models for Anomaly Detection

TODO:
- DINO / DINOv2 feature representations
- CLIP-based anomaly detection
- recent foundation-model anomaly detection work
- training-free / few-shot methods

### 2.3 Domain Shift and Robust Anomaly Detection

TODO:
- domain generalization
- real acquisition shift
- robustness to corruptions
- AeBAD and related benchmarks

### 2.4 Low-Rank and Sparse Decomposition

TODO:
- robust PCA
- nuclear-norm regularization
- sparse residual decomposition
- structured sparsity

NOTE:
All literature references must be verified before final submission. Do not add unverified citations.

---

## 3. Method

### 3.1 Foundation Feature Extraction

We use a frozen DINOv2-small encoder.

Each input image is represented by a grid of patch embeddings

Z = {z_1, ..., z_P}.

In the current implementation,

P = 256

corresponding to a 16 x 16 patch grid, and each patch embedding has dimension

D = 384.

No task-specific fine-tuning is performed.

### 3.2 Normal Memory Bank

All normal training images are passed through the frozen encoder.

Their patch embeddings are stored in a normal memory bank

M = {m_1, ..., m_N}.

For every test patch z_i, the nearest normal feature is selected according to Euclidean distance:

m_i* = argmin_(m in M) ||z_i - m||_2.

### 3.3 Raw Residual Anomaly Detection

The patch residual is

r_i = z_i - m_i*.

The raw patch anomaly score is

a_i^R = ||r_i||_2.

The residual vectors are stacked into

R in R^(P x D).

Image-level scores are produced using a top-k mean over patch anomaly scores. The final experiments use top-5 mean scoring.

### 3.4 ShiftSplit Residual Decomposition

ShiftSplit decomposes the residual matrix into

R ≈ L + S,

where:

- L is a low-rank component,
- S is a row-sparse component.

We optimize the regularized objective

min_(L,S)
1/2 ||R - L - S||_F^2
+ lambda_L ||L||_*
+ lambda_S sum_i ||S_i||_2.

The nuclear norm ||L||_* encourages low-rank structure.

The row-wise group sparsity term

sum_i ||S_i||_2

encourages anomaly evidence to be concentrated in a subset of spatial patches.

The optimization is implemented through alternating proximal updates:

1. singular-value soft thresholding for L;
2. row-wise group shrinkage for S.

The exploratory configuration used throughout the locked evaluation is

lambda_L = 10,
lambda_S = 8,
iterations = 20.

### 3.5 Sparse-Only ShiftSplit Score

For sparse component row S_i, the patch anomaly score is

a_i^S = ||S_i||_2.

The image score is the top-5 mean over patch scores.

### 3.6 Low-Rank / Sparse Fusion

We additionally investigate

a_i(alpha)
=
alpha ||S_i||_2
+
(1 - alpha) ||L_i||_2.

Bottle is used as the development category to select alpha = 0.75.

This fusion weight is then locked before evaluation on held-out MVTec categories and AeBAD-S.

---

## 4. Experimental Setup

### 4.1 Datasets

#### MVTec AD

Five categories are used:

- Bottle
- Cable
- Hazelnut
- Metal Nut
- Wood

Bottle serves as the main development category.

Cable, Hazelnut, Metal Nut, and Wood are treated as held-out categories when evaluating the fixed fusion rule.

#### AeBAD-S

AeBAD-S is used as the real-domain-shift benchmark.

Normal training images:

521

Normal memory size:

133,376 x 384 patch features.

Test images:

1,639 total.

Normal test images:

490.

Defect categories:

- ablation
- breakdown
- fracture
- groove

### 4.2 Synthetic Domain Shifts

Controlled synthetic shifts include:

- brightness
- contrast
- Gaussian blur
- Gaussian pixel noise

Gaussian noise is evaluated across multiple severities and random seeds.

### 4.3 Metrics

We report:

- image-level AUROC
- image-level AUPRC
- pixel-level AUROC where localization is evaluated
- pixel-level AUPRC
- false-positive rate
- bootstrap confidence intervals

### 4.4 Statistical Evaluation

AeBAD-S confidence intervals are estimated with non-parametric bootstrap resampling.

For direct method comparisons, paired bootstrap resampling uses identical sampled image indices for both methods.

A total of 5,000 paired bootstrap resamples is used for the final AeBAD-S comparison.

---

## 5. Results

### 5.1 Bottle Development Results

Using top-5 mean image scoring:

Clean Bottle:

Raw AUROC = 1.0000

S-only ShiftSplit AUROC = 0.9825

Gaussian noise, std = 20:

Raw AUROC = 0.7421

S-only ShiftSplit AUROC = 0.9865

Thus, ShiftSplit yields

Delta AUROC = +0.2444

under this synthetic shift.

### 5.2 Multi-Category Generalization

Across Bottle, Cable, Hazelnut, Metal Nut, and Wood:

Mean clean AUROC:

Raw = 0.9912

S-only ShiftSplit = 0.9272

Mean Gaussian-noise AUROC:

Raw = 0.9386

S-only ShiftSplit = 0.9118

The large Bottle improvement therefore does not generalize uniformly to categories for which the raw detector is already highly robust.

### 5.3 Held-Out Fusion Evaluation

The fusion rule alpha = 0.75 is selected on Bottle and then fixed.

Across the four held-out categories:

Clean mean AUROC:

Raw = 0.9890

S-only = 0.9133

Fusion = 0.9740

Noise mean AUROC:

Raw = 0.9877

S-only = 0.8931

Fusion = 0.9626

Fusion recovers much of the performance lost by sparse-only scoring but still does not consistently outperform the raw detector.

### 5.4 Real Domain Shift on AeBAD-S

Overall AeBAD-S results:

| Method | AUROC | AUPRC |
| --- | ---: | ---: |
| Raw | 0.6780 | 0.8052 |
| Fusion 0.75 | 0.7084 | 0.8253 |
| S-only ShiftSplit | **0.7294** | **0.8465** |

S-only ShiftSplit improves:

AUROC:

0.6780 -> 0.7294

Delta AUROC = +0.0514

AUPRC:

0.8052 -> 0.8465

Delta AUPRC = +0.0412

### 5.5 Bootstrap Confidence Intervals

S-only ShiftSplit:

AUROC = 0.7294
95% CI = [0.7034, 0.7556]

AUPRC = 0.8465
95% CI = [0.8240, 0.8686]

Raw:

AUROC = 0.6780
95% CI = [0.6493, 0.7064]

AUPRC = 0.8052
95% CI = [0.7792, 0.8328]

### 5.6 Paired Bootstrap Improvement

S-only ShiftSplit minus Raw:

AUROC difference:

+0.0514

95% CI:

[+0.0238, +0.0808]

AUPRC difference:

+0.0412

95% CI:

[+0.0170, +0.0650]

All 5,000 AUROC bootstrap resamples produced a positive improvement.

For AUPRC, 99.94% of bootstrap resamples produced a positive improvement.

### 5.7 AeBAD-S Defect-Type Breakdown

AUROC:

| Defect | Raw | S-only | Delta |
| --- | ---: | ---: | ---: |
| Ablation | 0.5356 | **0.6610** | +0.1254 |
| Breakdown | **0.8894** | 0.7796 | -0.1098 |
| Fracture | 0.5914 | **0.7110** | +0.1195 |
| Groove | 0.6329 | **0.7379** | +0.1050 |

AUPRC:

| Defect | Raw | S-only | Delta |
| --- | ---: | ---: | ---: |
| Ablation | 0.2497 | **0.3776** | +0.1278 |
| Breakdown | **0.7931** | 0.6803 | -0.1129 |
| Fracture | 0.4695 | **0.6385** | +0.1690 |
| Groove | 0.4088 | **0.5838** | +0.1750 |

ShiftSplit improves three of the four AeBAD-S defect types but reduces performance for breakdown.

### 5.8 Localization Limitation

On clean MVTec Bottle defects:

Raw pixel AUROC:

0.9765

ShiftSplit pixel AUROC:

0.8641

Raw pixel AUPRC:

0.7083

ShiftSplit pixel AUPRC:

0.3561

This shows that sparse-only scoring improves robustness in some shifted settings but substantially reduces precise spatial localization.

---

## 6. Analysis and Discussion

### 6.1 Low Rank Is Not Equivalent to Domain Shift

Initial singular-value diagnostics showed that both synthetic noise and real defects can produce spectrally concentrated residual matrices.

Defects can even require fewer singular components than noise to explain 90% of residual energy.

Therefore, the simple assumption

domain shift = low rank

and

defect = non-low-rank

is not supported.

### 6.2 Spatial Concentration Is More Informative

The sparse component suppresses broad residual activity caused by strong domain variation.

This is particularly effective when normal shifted samples exhibit broadly elevated residual scores.

However, defect structure can also be distributed across multiple patches and may therefore be partially removed.

### 6.3 Shift Suppression vs Defect Preservation

The experiments reveal a central trade-off:

**Shift suppression**
versus
**Defect-information preservation**

When raw feature residuals are heavily contaminated by domain variation, sparse-only ShiftSplit can improve anomaly ranking substantially.

When raw features are already highly discriminative, decomposition may remove useful anomaly structure and reduce performance.

### 6.4 Why Breakdown Behaves Differently

AeBAD-S breakdown defects achieve strong performance with the raw residual detector:

Raw AUROC = 0.8894.

S-only ShiftSplit reduces this to:

0.7796.

This suggests that breakdown anomaly evidence is strongly represented in residual structure that is partially absorbed by the low-rank component.

Further qualitative analysis should investigate this failure mode.

---

## 7. Limitations

This study has several limitations.

First, the low-rank and sparse decomposition parameters were initially selected through exploratory Bottle experiments and are not learned adaptively.

Second, the sparse-only anomaly score is not universally superior. Several MVTec categories show reduced performance when the raw detector is already strong.

Third, localization quality decreases substantially because genuine defect structure may also be assigned to the low-rank component.

Fourth, the study currently evaluates one frozen foundation-model backbone, DINOv2-small.

Fifth, although AeBAD-S provides real domain variation, additional real-shift datasets would further strengthen the generality of the conclusions.

Finally, the current method uses full normal patch memories rather than a highly optimized or compressed retrieval structure.

---

## 8. Conclusion

This work investigated whether domain shift and defect evidence can be separated in frozen foundation-feature residual space.

ShiftSplit-AD decomposes nearest-normal patch residuals into low-rank and row-sparse components and uses the sparse residual for robust anomaly scoring.

The method does not universally improve anomaly detection. Instead, its benefit depends on the extent to which domain variation contaminates the raw residual representation.

On AeBAD-S, sparse-only ShiftSplit improves AUROC from 0.6780 to 0.7294 and AUPRC from 0.8052 to 0.8465, with paired bootstrap confidence intervals remaining strictly positive for both improvements.

However, multi-category MVTec experiments and localization analysis show that aggressive sparse filtering can remove useful defect information when the raw representation is already well separated.

These findings highlight a broader challenge in robust visual anomaly detection: suppressing domain-induced residual structure without discarding true anomaly evidence.

Future work should investigate adaptive decomposition, data-driven component weighting, stronger compressed-memory baselines, additional foundation backbones, and further real-domain-shift benchmarks.

---

## References

TODO: Build verified bibliography from primary papers only.

Required citation groups:

1. DINOv2
2. PatchCore
3. PaDiM
4. SPADE
5. AeBAD
6. Robust PCA / Principal Component Pursuit
7. recent 2023-2026 foundation-model anomaly detection
8. recent domain-shift anomaly-detection methods
9. CLIP-based anomaly detection
10. recent industrial anomaly-detection benchmarks

Do not submit until all citations are verified.
