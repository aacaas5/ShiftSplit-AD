# Limitations

- The study uses one frozen backbone, DINOv2-small.
- Bottle informed decomposition parameters, top-5 aggregation, and fusion weight.
- Only four additional MVTec categories were treated as held out.
- AeBAD-S represents one real acquisition-shift setting.
- S-only scoring degrades held-out MVTec averages, AeBAD-S breakdown detection, and Bottle localization.
- The decomposition parameters do not adapt to category, shift, defect scale, or memory quality.
- Low-rank and row-sparse components do not have guaranteed shift/defect semantics.
- The 16 by 16 patch grid and bilinear upsampling limit localization precision.
- Exact nearest-neighbor memory is computationally expensive.
- The PatchCore-style DINO coreset diagnostic is not a canonical PatchCore reproduction.

See `paper/sections/07_limitations.tex` for the manuscript discussion.
