# ShiftSplit-AD Method

## Problem setting

ShiftSplit-AD studies one-class visual anomaly detection when the acquisition conditions at test time may differ from those used to collect normal training images. It is a training-free post-processing method: the visual encoder is frozen, and no anomalous test image is added to the normal memory.

The method does **not** assume that low-rank structure is synonymous with domain shift or that sparse structure is synonymous with a defect. Its purpose is to study whether residual structure can suppress nuisance evidence without discarding defect evidence.

## Frozen patch representation

A frozen `facebook/dinov2-small` encoder maps each image to a 16 by 16 grid of patch tokens. There are therefore $P=256$ patch embeddings, each with dimension $D=384$:

$$
z_i \in \mathbb{R}^{384}, \qquad i=1,\ldots,256.
$$

Patch embeddings from normal training images form a category-specific memory bank

$$
\mathcal{M} \subset \mathbb{R}^{384}.
$$

## Nearest-normal residuals

For every test patch, exact Euclidean nearest-neighbor retrieval selects

$$
m_i^* = \arg\min_{m \in \mathcal{M}} \lVert z_i-m\rVert_2.
$$

The patch residual and raw anomaly score are

$$
r_i = z_i-m_i^*, \qquad a_i^R=\lVert r_i\rVert_2.
$$

Stacking spatial rows gives the per-test-image residual matrix

$$
R=[r_1^T;\ldots;r_P^T]\in\mathbb{R}^{256\times384}.
$$

## Low-rank and row-sparse decomposition

ShiftSplit computes an approximate decomposition $R\approx L+S$ through

$$
\min_{L,S}
\frac{1}{2}\lVert R-L-S\rVert_F^2
+\lambda_L\lVert L\rVert_*
+\lambda_S\sum_{i=1}^{P}\lVert S_i\rVert_2.
$$

The nuclear norm encourages correlated residual activity to concentrate in a low-dimensional component. The $\ell_{2,1}$ row-group penalty encourages only a subset of spatial patches to remain active in $S$. Starting from zeros, the implementation alternates

$$
L \leftarrow \operatorname{SVT}_{\lambda_L}(R-S)
$$

and

$$
S_i \leftarrow
\left(1-\frac{\lambda_S}{\lVert(R-L)_i\rVert_2}\right)_+(R-L)_i.
$$

The fixed manuscript configuration is $\lambda_L=10$, $\lambda_S=8$, and 20 iterations. The remainder $E=R-L-S$ can be inspected diagnostically but is not the final sparse score.

## Scoring

S-only patch scores are

$$
a_i^S=\lVert S_i\rVert_2.
$$

The optional fusion score is

$$
a_i(\alpha)=\alpha\lVert S_i\rVert_2+(1-\alpha)\lVert L_i\rVert_2,
$$

with the locked fusion weight $\alpha=0.75$. Final image-level experiments average the five largest patch scores.

## Interpretation and limitations

The decomposition components are structural variables, not identifiable semantic classes. Correlated defects may enter $L$, broad defects may be suppressed by S-only scoring, and localized acquisition artifacts may enter $S$. The empirical result is therefore a suppression-versus-preservation trade-off rather than a universal separation law.

Exact nearest-neighbor retrieval also scales with memory size. Chunking controls peak memory but does not change the asymptotic amount of comparison work.
