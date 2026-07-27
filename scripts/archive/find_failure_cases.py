import argparse
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image
from evaluation.localization_metrics import upsample_anomaly_map
from utils.experiment import ExperimentContext, add_common_arguments


def main():
    parser=argparse.ArgumentParser(); add_common_arguments(parser); parser.add_argument("--count",type=int,default=5); args=parser.parse_args()
    context=ExperimentContext(args.config,args.force_recompute); good,defects=context.samples(); records=[]
    for condition,samples,shift,severity in [("shifted_normal",good,"noise",20),("defect",defects,"clean",None)]:
        for sample in samples:
            parts=context.components(context.residual(sample,shift,severity)); raw=float(torch.linalg.vector_norm(parts["R"],dim=1).max()); sparse=float(torch.linalg.vector_norm(parts["S"],dim=1).max())
            records.append((condition,raw,sparse,sample,parts))
    chosen=sorted([x for x in records if x[0]=="shifted_normal"],key=lambda x:x[1],reverse=True)[:args.count]
    chosen+=sorted([x for x in records if x[0]=="defect"],key=lambda x:x[1])[:args.count]
    output=Path("results/figures/failure_cases"); output.mkdir(parents=True,exist_ok=True)
    for index,(kind,raw_score,sparse_score,sample,parts) in enumerate(chosen):
        image=Image.open(sample["image_path"]).convert("RGB"); components=[("R",parts["R"]),("L",parts["L"]),("S",parts["S"]),("E",parts["E"])]
        fig,axes=plt.subplots(1,6 if sample["mask_path"] else 5,figsize=(15,3)); axes[0].imshow(image); axes[0].set_title(kind.replace("_"," "))
        for axis,(name,matrix) in zip(axes[1:],components):
            values=torch.linalg.vector_norm(matrix,dim=1); side=int(len(values)**.5); axis.imshow(values.reshape(side,side)); axis.set_title(name)
        if sample["mask_path"]: axes[-1].imshow(context.dataset.load_mask(sample),cmap="gray"); axes[-1].set_title("mask")
        for axis in axes: axis.axis("off")
        fig.suptitle(f"Raw={raw_score:.2f}, ShiftSplit={sparse_score:.2f}"); fig.tight_layout(); fig.savefig(output/f"{index:02d}_{kind}_{sample['image_path'].stem}.png",dpi=200); plt.close(fig)


if __name__ == "__main__": main()
