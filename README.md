# ShiftSplit-AD

## Separating Domain Shift from Defects in Foundation-Feature Visual Anomaly Detection

**ShiftSplit-AD** is a research-oriented visual anomaly detection project that studies a practical failure mode of frozen foundation-feature anomaly detectors:

> **How can we distinguish a true defect from a benign domain shift when both produce large deviations from normal feature memory?**

The project uses frozen **DINOv2-small** patch embeddings, nearest-neighbor matching against a normal feature memory, and structured decomposition of the resulting residual matrix into **low-rank** and **row-sparse** components.

The goal is not to claim that domain shift is always low-rank or that defects are always sparse.

Instead, this repository investigates when residual decomposition can suppress nuisance variation and when it accidentally removes useful defect information.

---

# Paper

The latest compiled research manuscript is available here:

[**View the latest ShiftSplit-AD paper (PDF)**](paper/main.pdf)

LaTeX source:

```text
paper/main.tex
```

Bibliography:

```text
paper/references.bib
```

Paper sections:

```text
paper/sections/
```

Paper figures:

```text
paper/figures/
```

An arXiv-ready source package is maintained under:

```text
paper/arxiv/
```

Current manuscript status:

> **Independent research manuscript / preprint in preparation.**

This work is **not currently claimed as peer reviewed, conference accepted, journal accepted, or published on arXiv**.

---

# Author

**MUHAMATHU AMEER ALI AACAAS MUHAMATH**

Department of Electrical Engineering  
University of Moratuwa  
Moratuwa, Sri Lanka

Email:

```text
muhamathmaaa.23@uom.lk
```

---

# Research Question

Modern industrial anomaly detection systems often use strong pretrained visual representations.

A common approach is:

1. extract patch features from normal training images,
2. store them in a normal-memory bank,
3. extract patch features from a test image,
4. compare each test patch to its nearest normal feature,
5. use the distance as anomaly evidence.

This works well when the test distribution looks similar to the training distribution.

However, the same distance can also increase because of:

- illumination changes,
- viewpoint changes,
- background changes,
- blur,
- camera noise,
- scale variation,
- alignment changes,
- sensor variation,
- other acquisition-domain differences.

This creates the core ambiguity:

> **Does a large feature residual correspond to a real defect, or only to benign domain shift?**

ShiftSplit-AD studies whether the **structure of the residual matrix itself** can help answer this question.

---

# Core Idea

For every test image:

```text
Input image
    ↓
Frozen DINOv2-small
    ↓
16 × 16 patch embeddings
    ↓
Nearest-normal feature matching
    ↓
Residual matrix R
    ↓
Low-rank + row-sparse decomposition
    ↓
Sparse score or low-rank/sparse fusion
    ↓
Top-5 patch aggregation
    ↓
Image anomaly score
```

The method is entirely post-hoc after normal-memory construction.

It does not require:

- anomaly labels during training,
- fine-tuning DINOv2,
- language prompts,
- target-domain normal calibration images,
- an additional learned classifier.

---

# Frozen Foundation Features

The current implementation uses:

```text
Backbone:
DINOv2-small
```

Each image is represented using a:

```text
16 × 16 patch grid
```

which gives:

```text
256 patch embeddings
```

Each patch embedding has:

```text
384 dimensions
```

Therefore the test-image feature matrix contains:

\[
256 \times 384
\]

feature values before residual matching.

---

# Normal Feature Memory

Normal training images are passed through frozen DINOv2.

All patch embeddings extracted from those normal images are stored in a memory bank:

\[
\mathcal{M}
\]

For each test patch feature \(z_i\), the closest normal feature is found using Euclidean distance:

\[
m_i^*
=
\arg\min_{m\in\mathcal{M}}
\|z_i-m\|_2
\]

The residual is:

\[
r_i
=
z_i-m_i^*
\]

The standard raw patch anomaly score is:

\[
a_i^R
=
\|r_i\|_2
\]

A large residual means that the test patch differs strongly from the closest normal feature.

The problem is that this difference may be caused by either:

```text
real defect
```

or:

```text
benign domain shift
```

---

# Residual Matrix

The patch residuals are stacked row by row:

\[
R
=
\begin{bmatrix}
r_1^\top \\
r_2^\top \\
\vdots \\
r_P^\top
\end{bmatrix}
\]

with:

\[
R
\in
\mathbb{R}^{256\times384}
\]

Each row corresponds to one spatial patch.

Each column corresponds to one feature dimension.

This residual matrix is the object that ShiftSplit-AD analyzes.

---

# ShiftSplit Decomposition

ShiftSplit approximates:

\[
R
\approx
L+S
\]

where:

- \(L\) is a low-rank component,
- \(S\) is a row-sparse component.

The optimization objective is:

\[
\min_{L,S}
\frac{1}{2}
\|R-L-S\|_F^2
+
\lambda_L\|L\|_*
+
\lambda_S
\sum_{i=1}^{P}\|S_i\|_2
\]

where:

- \(\|R-L-S\|_F^2\) measures reconstruction error,
- \(\|L\|_*\) is the nuclear norm,
- \(\sum_i \|S_i\|_2\) is a row-group sparsity penalty.

The current fixed exploratory parameters are:

```text
lambda_L = 10
lambda_S = 8
iterations = 20
```

---

# Low-Rank Component

The low-rank component is encouraged using singular-value soft thresholding.

Intuitively, if many patch residuals share correlated directions in feature space, they can be represented using relatively few dominant singular directions.

However:

> **Low-rank does not mean domain shift.**

Real defects can also create strongly correlated residual patterns.

This was confirmed experimentally.

---

# Row-Sparse Component

The sparse term uses a row-wise group penalty.

Instead of encouraging individual feature values to become sparse, it encourages entire patch residual rows to become inactive.

The idea is that only some spatial patches may retain strong residual evidence.

Patch score:

\[
a_i^S
=
\|S_i\|_2
\]

This is referred to as:

```text
S-only scoring
```

---

# Fusion Score

ShiftSplit also evaluates a low-rank/sparse fusion:

\[
a_i(\alpha)
=
\alpha\|S_i\|_2
+
(1-\alpha)\|L_i\|_2
\]

The development experiments selected:

```text
alpha = 0.75
```

This value was selected using MVTec Bottle and then fixed for later held-out experiments.

It is **not claimed to be universally optimal**.

---

# Image-Level Scoring

For final experiments, patch scores are converted to a single image score using the mean of the top five patch scores:

\[
S_{\text{image}}
=
\frac{1}{5}
\sum_{i\in\text{Top-5}}
a_i
\]

Current setting:

```text
Top-k = 5
```

This was also selected during exploratory Bottle development.

---

# Important Scientific Interpretation

The original intuition was approximately:

```text
broad / correlated residual evidence
        ↓
low-rank component

localized residual evidence
        ↓
row-sparse component
```

The experiments show that this interpretation is useful only as a tendency.

The following statement is **not supported**:

```text
domain shift = low rank
defect       = sparse
```

Real defects can also have:

- strong low-rank structure,
- correlated feature residuals,
- broad spatial support.

Therefore the central finding of this project is better described as:

\[
\boxed{
\text{Shift suppression}
\leftrightarrow
\text{Defect-information preservation}
}
\]

Sparse filtering can suppress nuisance evidence, but it can also suppress genuine defect evidence.

---

# Development Protocol

The development process is intentionally documented transparently.

MVTec Bottle was used heavily for:

- residual diagnostics,
- decomposition parameter exploration,
- top-k scoring selection,
- fusion-weight selection,
- synthetic corruption experiments,
- localization experiments.

Specifically:

```text
lambda_L = 10
lambda_S = 8
top-k    = 5
alpha    = 0.75
```

were influenced by Bottle development experiments.

Therefore:

> Bottle results should be interpreted as development/diagnostic results rather than untouched generalization.

After these choices were fixed, the following were evaluated without further tuning:

- Cable
- Hazelnut
- Metal Nut
- Wood
- AeBAD-S

---

# Datasets

## MVTec AD

The project currently uses five MVTec AD categories:

```text
Bottle
Cable
Hazelnut
Metal Nut
Wood
```

Downloaded normal-training counts:

| Category | Normal Training Images |
|---|---:|
| Bottle | 209 |
| Cable | 224 |
| Hazelnut | 391 |
| Metal Nut | 220 |
| Wood | 247 |

Total test-image counts:

| Category | Test Images |
|---|---:|
| Bottle | 83 |
| Cable | 150 |
| Hazelnut | 110 |
| Metal Nut | 115 |
| Wood | 79 |

MVTec datasets are **not redistributed through this repository**.

---

## AeBAD-S

AeBAD-S is the main real-domain-shift evaluation.

Current executed setup:

```text
Normal training images:
521

Normal-memory shape:
133,376 × 384

Total test images:
1,639

Normal test images:
490

Anomalous test images:
1,149
```

Defect distribution:

| Defect Type | Images |
|---|---:|
| Ablation | 169 |
| Breakdown | 329 |
| Fracture | 389 |
| Groove | 262 |

AeBAD-S contains real acquisition variation and therefore provides stronger evidence than synthetic corruption alone.

The dataset itself is not redistributed through this repository.

---

# Main AeBAD-S Result

The principal real-domain-shift result is:

| Method | AUROC | AUPRC |
|---|---:|---:|
| Raw residual | 0.6780 | 0.8052 |
| Fusion (\(\alpha=0.75\)) | 0.7084 | 0.8253 |
| **S-only ShiftSplit-AD** | **0.7294** | **0.8465** |

Therefore:

```text
AUROC:
0.6780 → 0.7294

Improvement:
+0.0514
```

and:

```text
AUPRC:
0.8052 → 0.8465

Improvement:
+0.0412
```

---

# Paired Bootstrap Analysis

Direct method comparison uses:

```text
5,000 paired bootstrap resamples
```

The same image indices are sampled for both methods in each bootstrap replicate.

For:

```text
S-only - Raw
```

the AUROC difference is:

\[
+0.0514
\]

with 95% interval:

\[
[0.0238,\;0.0808]
\]

The AUPRC difference is:

\[
+0.0412
\]

with 95% interval:

\[
[0.0170,\;0.0650]
\]

All saved AUROC bootstrap differences were positive.

Approximately:

```text
99.94%
```

of saved AUPRC differences were positive.

These are empirical bootstrap frequencies and should **not** be interpreted as proof that the true probability of non-improvement is exactly zero.

---

# AeBAD-S Defect-Type Results

Performance is heterogeneous across defect morphology.

## AUROC

| Defect Type | Raw | S-only | Difference |
|---|---:|---:|---:|
| Ablation | 0.5356 | **0.6610** | +0.1254 |
| Breakdown | **0.8894** | 0.7796 | -0.1098 |
| Fracture | 0.5914 | **0.7110** | +0.1195 |
| Groove | 0.6329 | **0.7379** | +0.1050 |

## AUPRC

| Defect Type | Raw | S-only |
|---|---:|---:|
| Ablation | 0.2497 | **0.3776** |
| Breakdown | **0.7931** | 0.6803 |
| Fracture | 0.4695 | **0.6385** |
| Groove | 0.4088 | **0.5838** |

ShiftSplit improves three defect groups:

```text
Ablation
Fracture
Groove
```

but performs significantly worse on:

```text
Breakdown
```

This is an important negative result.

It shows that the decomposition can remove feature structure that is useful for detecting some defect types.

---

# Held-Out MVTec Evaluation

After Bottle development, the following categories were evaluated without retuning:

```text
Cable
Hazelnut
Metal Nut
Wood
```

Mean image AUROC:

| Method | Clean | Gaussian Noise std=20 |
|---|---:|---:|
| **Raw residual** | **0.9890** | **0.9877** |
| S-only ShiftSplit | 0.9133 | 0.8931 |
| Fusion (\(\alpha=0.75\)) | 0.9740 | 0.9626 |

This is one of the most important findings of the project.

ShiftSplit does **not** universally improve performance.

When raw DINO residuals are already highly discriminative, sparse filtering can remove useful defect evidence.

Fusion recovers much of the loss, but still remains below raw scoring on average.

---

# Five-Category MVTec Summary

Across all five evaluated categories:

```text
Bottle
Cable
Hazelnut
Metal Nut
Wood
```

mean clean AUROC:

```text
Raw:
0.9912

S-only:
0.9272
```

mean Gaussian-noise AUROC:

```text
Raw:
0.9386

S-only:
0.9118
```

Bottle is the major exception where sparse filtering produces a strong robustness improvement.

---

# Bottle Synthetic-Noise Result

Bottle development produced a strong result under Gaussian noise:

```text
Noise standard deviation:
20
```

Top-5 image AUROC:

| Method | Clean | Noise |
|---|---:|---:|
| Raw DINO-NN | **1.0000** | 0.7421 |
| S-only ShiftSplit | 0.9825 | **0.9865** |

Noise improvement:

\[
0.7421
\rightarrow
0.9865
\]

Difference:

\[
+0.2444
\]

This experiment motivated the deeper investigation of residual decomposition.

---

# Noise Severity Analysis

Across eight noise seeds, Bottle results showed stable improvement.

Mean raw AUROC:

```text
Noise std 10:
0.5862

Noise std 20:
0.6452

Noise std 30:
0.5875
```

Mean S-only AUROC:

```text
Noise std 10:
0.9522

Noise std 20:
0.9576

Noise std 30:
0.9472
```

This indicates that the observed Bottle robustness gain was not caused by a single random noise realization.

---

# Symmetric Shift Experiment

A separate protocol applies the same shift to both normal and defective test images.

For Gaussian noise std=20:

```text
Raw AUROC:
0.7262

S-only AUROC:
0.9198
```

This experiment reduces the concern that the improvement is purely an artifact of applying noise only to normal images.

---

# False-Positive Inflation Diagnostic

A clean-normal threshold was calibrated to approximately:

```text
5% false-positive rate
```

Under Gaussian noise std=20:

```text
Raw false-positive rate:
1.00

S-only false-positive rate:
0.05
```

This experiment is exploratory and uses a limited Bottle test-normal sample.

It should not be interpreted as an unbiased deployment estimate.

Its purpose is to demonstrate how strongly domain shift can inflate raw nearest-neighbor residual evidence.

---

# Residual SVD Diagnostic

The number of singular components required to explain 90% of residual spectral energy was approximately:

```text
Clean normal:
67.55

Noisy normal:
48.10

Real defect:
42.92
```

This is important because:

```text
real defects were at least as spectrally concentrated
as the synthetic shift
```

Therefore:

> singular-value concentration alone cannot distinguish domain shift from real defects.

This directly rejects the simplistic assumption that low rank means benign domain shift.

---

# Spatial Concentration Diagnostic

The average number of patches required to explain 80% of residual energy was:

```text
Clean normal:
158.5

Noisy normal:
173.9

Real defect:
142.4
```

In this Bottle development setting, Gaussian noise produces broader spatial residual evidence than real defects.

This provides one explanation for why row-wise sparse filtering suppresses noise effectively.

However, this is only a tendency.

It is not a universal property.

---

# Component Ablation

On Bottle:

## Clean

```text
Raw R:
1.0000

Low-rank L:
1.0000

Sparse S:
0.9825

Remainder E:
0.5325
```

## Gaussian noise std=20

```text
Raw R:
0.7421

Low-rank L:
0.6325

Sparse S:
0.9865

Remainder E:
0.5079
```

The sparse component performs extremely well under Bottle noise.

However, the low-rank component also contains strong real-defect information.

This explains why completely discarding \(L\) can hurt other categories and localization.

---

# Localization Evaluation

Image-level robustness does not automatically translate to better localization.

On clean MVTec Bottle defects:

| Method | Pixel AUROC | Pixel AUPRC |
|---|---:|---:|
| Raw residual | **0.9815** | **0.7357** |
| S-only ShiftSplit | 0.8964 | 0.3951 |

These values are means of the saved per-image localization metrics.

The drop is substantial.

This provides further evidence that genuine defect information can be assigned to the low-rank component.

---

# Qualitative Analysis

The paper includes qualitative residual maps for:

```text
Clean normal
Noisy normal
Real defect
```

showing:

```text
Raw residual R
Low-rank component L
Sparse component S
```

The noisy normal example produces broad raw activity that is largely suppressed from the sparse component.

The real defect also shows strong low-rank structure.

This visualization is intentionally diagnostic.

It should not be interpreted as evidence that the components have universal semantic meaning.

---

# PatchCore-Style Baseline

The repository contains a:

```text
PatchCore-style DINO coreset
```

comparison.

This is **not a canonical PatchCore reproduction**.

The implementation changes the feature backbone and does not reproduce every component of the original PatchCore system.

Therefore the project intentionally refers to it as:

```text
PatchCore-style DINO coreset
```

rather than claiming full PatchCore reproduction.

---

# Experimental Coverage

This repository includes experiments for:

- DINOv2 feature extraction
- normal-memory construction
- nearest-neighbor anomaly scoring
- brightness shift
- contrast shift
- Gaussian blur
- Gaussian noise
- noise severity sweep
- multiple noise seeds
- symmetric domain shift
- residual SVD analysis
- spatial concentration analysis
- ShiftSplit decomposition
- parameter exploration
- top-k scoring ablation
- component ablation
- false-positive inflation
- PatchCore-style coreset comparison
- localization evaluation
- qualitative failure-case visualization
- multi-category MVTec evaluation
- held-out fusion evaluation
- AeBAD-S real-domain-shift evaluation
- marginal bootstrap confidence intervals
- paired bootstrap comparison
- AeBAD-S defect-type analysis
- paper-ready figure generation

---

# Current Repository Structure

```text
ShiftSplit-AD/
│
├── .gitignore
├── README.md
├── requirements.txt
├── pytest.ini
│
├── baselines/
│
├── configs/
│
├── data/
│
├── docs/
│
├── evaluation/
│
├── experiments/
│
├── models/
│
├── notebooks/
│
├── paper/
│   ├── main.tex
│   ├── main.pdf
│   ├── references.bib
│   ├── sections/
│   ├── figures/
│   └── arxiv/
│
├── results/
│
├── sample_images/
│
├── scripts/
│
├── tests/
│
└── utils/
```

The following local directories may also exist but should not be committed:

```text
.venv/
.pytest_cache/
datasets/
tmp/
```

---

# Directory Guide

## `models/`

Core model-related implementation.

Examples include:

```text
DINOv2 feature extraction
normal-memory handling
ShiftSplit decomposition
```

---

## `baselines/`

Baseline anomaly-detection implementations.

Includes the raw DINO nearest-neighbor baseline and related comparison code.

---

## `data/`

Dataset loaders and data-processing utilities.

Includes:

```text
MVTec loading
AeBAD loading
synthetic shift generation
```

---

## `evaluation/`

Evaluation utilities such as:

```text
AUROC
AUPRC
localization metrics
```

---

## `scripts/`

Executable experiment and analysis scripts.

These scripts cover:

```text
memory construction
evaluation
bootstrap analysis
ablation
residual diagnostics
figure generation
```

---

## `experiments/`

Experiment-specific configuration, outputs, or development artifacts.

---

## `configs/`

Configuration files used by experiment scripts.

---

## `notebooks/`

Exploratory notebooks used during development and analysis.

Notebook results should be interpreted as exploratory unless reproduced by the final scripts.

---

## `results/`

Saved experiment outputs.

May include:

```text
tables
CSV results
figures
publication figures
metrics
```

Large memory-bank files should remain ignored by Git.

---

## `sample_images/`

Small images used for examples or demonstrations where licensing permits.

Datasets themselves should not be placed here.

---

## `tests/`

Automated tests for reusable components.

---

## `utils/`

General utility functions shared across the project.

---

## `docs/`

Additional research documentation.

Recommended documentation includes:

```text
METHOD.md
EXPERIMENTS.md
REPRODUCIBILITY.md
```

---

## `paper/`

Research manuscript.

Main paper:

```text
paper/main.pdf
```

Main LaTeX source:

```text
paper/main.tex
```

---

# Installation

Clone:

```bash
git clone https://github.com/aacaas5/ShiftSplit-AD.git
cd ShiftSplit-AD
```

Create virtual environment:

```powershell
python -m venv .venv
```

Activate on Windows:

```powershell
.\.venv\Scripts\Activate.ps1
```

Upgrade pip:

```powershell
python -m pip install --upgrade pip
```

Install dependencies:

```powershell
pip install -r requirements.txt
```

---

# Main Dependencies

The project uses packages including:

```text
torch
torchvision
transformers
numpy
pandas
scipy
scikit-learn
matplotlib
Pillow
opencv-python
tqdm
PyYAML
pytest
accelerate
```

Exact requirements should be taken from:

```text
requirements.txt
```

---

# Hardware Used During Development

The experiments were developed and executed using GPU acceleration.

Primary development environment:


```text
Python:
3.12.10

PyTorch:
2.13.0+cu130

CUDA:
enabled

GPU:
NVIDIA GeForce RTX 5060 Laptop GPU
```

The code should also be adaptable to other CUDA-capable systems, although runtime and memory usage may differ.

---

# Core Reproducibility Parameters

```text
Backbone:
DINOv2-small

Patch grid:
16 × 16

Patches per image:
256

Feature dimension:
384

Nearest-neighbor metric:
Euclidean distance

Image aggregation:
Top-5 mean

ShiftSplit lambda_L:
10

ShiftSplit lambda_S:
8

ShiftSplit iterations:
20

Fusion alpha:
0.75
```

---

# Reproducibility Notes

The current project is research-oriented rather than a finalized software package.

Before reproducing experiments:

1. install dependencies,
2. download the required datasets separately,
3. place datasets under the expected local directory structure,
4. build normal-feature memory banks,
5. execute the corresponding evaluation scripts,
6. save outputs under `results/`.

The exact command paths should follow the scripts available in:

```text
scripts/
```

and documentation under:

```text
docs/
```

---

# Dataset Policy

This repository does **not** redistribute:

```text
MVTec AD
AeBAD
```

or other externally licensed datasets.

Users must obtain them from their official providers and comply with the respective dataset licenses and terms.

---

# Large File Policy

The repository should not track:

```text
datasets/
.venv/
results/memory_banks/
*.pt
*.pth
*.ckpt
*.zip
*.tar
*.tar.gz
*.tar.xz
```

These files can be very large and are either reproducible artifacts or externally distributed resources.

---

# Research Integrity

This repository intentionally preserves both positive and negative findings.

Positive evidence includes:

- strong Bottle robustness under Gaussian noise,
- improved AeBAD-S overall AUROC,
- improved AeBAD-S overall AUPRC,
- positive paired-bootstrap intervals,
- improvement on three AeBAD-S defect groups.

Negative evidence includes:

- worse held-out MVTec mean performance,
- AeBAD-S Breakdown degradation,
- significant Bottle localization degradation,
- evidence that defects also contain low-rank structure,
- dependence of some design choices on Bottle development.

These results are reported together intentionally.

The project does not selectively present only the cases where ShiftSplit performs better.

---

# Limitations

Current limitations include:

## One Foundation Backbone

The experiments currently use only:

```text
DINOv2-small
```

Results may depend on representation quality and preprocessing.

---

## Partial MVTec Coverage

Only five MVTec categories are currently evaluated.

The full 15-category benchmark has not been reproduced.

---

## Development Dependence

Bottle was used extensively during exploratory development.

This includes:

```text
lambda selection
top-k selection
fusion-weight selection
diagnostics
```

Therefore Bottle should not be treated as an untouched test category.

---

## Fixed Hyperparameters

The decomposition currently uses fixed:

```text
lambda_L
lambda_S
iteration count
fusion alpha
```

These parameters do not adapt automatically to:

```text
category
domain
defect scale
shift severity
memory quality
```

---

## Localization Degradation

Sparse-only scoring strongly degrades Bottle localization.

This suggests that some spatial defect evidence is removed with correlated residual structure.

---

## Global Nearest-Neighbor Matching

Nearest-neighbor retrieval does not enforce spatial correspondence.

A test patch can potentially match a normal-memory patch from another object location.

This may improve tolerance to some pose variation but can also suppress spatially meaningful anomalies.

---

## Exact Memory Retrieval Cost

The method currently uses exact nearest-neighbor search.

A large normal patch memory can make retrieval computationally expensive.

Chunked distance computation reduces peak memory usage but does not change the asymptotic computational cost.

---

## Limited Real-Shift Evaluation

AeBAD-S is the main real-domain-shift benchmark.

More real acquisition-shift datasets are needed before making broader deployment claims.

---

## Limited Strong Baseline Comparison

The current study focuses primarily on analyzing the residual-decomposition mechanism.

Several recent domain-shift and subspace-based anomaly-detection methods are discussed in the paper but are not reproduced under the same protocol.

A broader peer-reviewed comparison would strengthen future versions.

---

# What This Project Does Not Claim

ShiftSplit-AD does **not** currently claim:

```text
state-of-the-art anomaly detection
universal robustness improvement
universal defect/domain separation
perfect domain invariance
theoretical recovery guarantees
canonical PatchCore reproduction
peer-reviewed acceptance
arXiv publication
```

The research question is narrower:

> Can the structure of nearest-normal frozen-feature residuals be used to suppress some domain-induced anomaly evidence without learning a new detector?

The experiments show that the answer is:

> **sometimes, but only when nuisance structure and useful defect structure are sufficiently different.**

---

# Key Takeaway

The most important conclusion from this project is not that low-rank/sparse decomposition perfectly separates domain shift and defects.

Instead:

> **Residual decomposition acts as a reweighting mechanism.**

When domain shift creates broad residual evidence, sparse filtering can strongly reduce false anomaly activity.

When useful defect information is also broad or correlated, the same filtering can hurt detection and localization.

Therefore future work should focus on **adaptive balancing** rather than fixed component selection.

---

# Future Work

Potential research directions include:

- adaptive \(L/S\) fusion,
- image-dependent fusion weights,
- shift-severity estimation,
- normal-domain calibration,
- localization-preserving decomposition,
- spatially constrained retrieval,
- approximate nearest-neighbor search,
- memory compression,
- additional DINO variants,
- alternative foundation models,
- full MVTec evaluation,
- MVTec AD2 evaluation,
- additional real-domain-shift datasets,
- stronger modern anomaly-detection baselines,
- theoretically motivated parameter selection,
- uncertainty-aware anomaly scoring.

---

# Paper Build

To rebuild the manuscript:

```powershell
cd paper
pdflatex main.tex
bibtex main
pdflatex main.tex
pdflatex main.tex
```

Latest compiled manuscript:

[**paper/main.pdf**](paper/main.pdf)

---

# arXiv Source Package

The self-contained preprint source package is intended to live at:

```text
paper/arxiv/
```

Expected structure:

```text
paper/arxiv/
├── main.tex
├── references.bib
├── sections/
├── figures/
├── README.txt
└── main.pdf
```

The arXiv package should compile from inside that directory without requiring:

```text
datasets/
results/
external CSV files
model checkpoints
memory banks
Python scripts
absolute Windows paths
```

---

# Publication Status

Current status:

```text
Independent research manuscript
Preprint in preparation
```

Not currently claimed as:

```text
peer reviewed
conference accepted
journal accepted
published on arXiv
```

If a public arXiv identifier becomes available later, it can be added here.

---

# Citation

Citation information will be added after public preprint release.

Until then, the project may be referred to as:

```text
ShiftSplit-AD:
Separating Domain Shift from Defects in
Foundation-Feature Visual Anomaly Detection
```

---

# Repository

GitHub:

```text
https://github.com/aacaas5/ShiftSplit-AD
```

---

# License

Source-code licensing is governed by the repository license.

External datasets, pretrained models, and third-party resources retain their original licenses and terms.

This repository does not claim ownership of:

```text
MVTec AD
AeBAD
DINOv2 pretrained weights
other third-party resources
```

---

# Contact

For questions related to this research:

**MUHAMATHU AMEER ALI AACAAS MUHAMATH**

Department of Electrical Engineering  
University of Moratuwa  
Moratuwa, Sri Lanka

```text
muhamathmaaa.23@uom.lk
```

---

# Summary

ShiftSplit-AD investigates a specific robustness problem in industrial visual anomaly detection:

```text
Normal-memory distance
        ≠
Defect evidence only
```

Domain shift can also enlarge frozen-feature residuals.

ShiftSplit-AD therefore studies the structure of those residuals through:

```text
R ≈ L + S
```

and tests whether sparse or fused residual evidence can improve robustness.

The current evidence is intentionally mixed:

```text
AeBAD-S:
improvement

Bottle Gaussian noise:
large improvement

Held-out MVTec:
degradation

Bottle localization:
degradation

AeBAD Breakdown:
degradation
```

That mixed result is the main scientific finding.

The method can be useful when domain variation strongly contaminates raw anomaly evidence, but reliable deployment requires a better mechanism for preserving genuine defect structure while suppressing nuisance variation.