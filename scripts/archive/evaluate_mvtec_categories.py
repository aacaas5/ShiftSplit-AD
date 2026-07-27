import argparse
import warnings
from pathlib import Path
import torch
from PIL import Image
from baselines.dino_knn import DINONearestNeighbor
from data.datasets import MVTEC_CATEGORIES, MVTecDataset
from evaluation.metrics import calculate_auroc
from models.dino_features import DINOFeatureExtractor
from models.shiftsplit import ShiftSplit
from utils.experiment import make_shift
from utils.io import save_csv


def main():
    parser=argparse.ArgumentParser(); parser.add_argument("--categories",nargs="*"); parser.add_argument("--all-available",action="store_true")
    parser.add_argument("--root",default="datasets/mvtec"); parser.add_argument("--shifts",nargs="+",default=["clean"]); args=parser.parse_args()
    requested=MVTEC_CATEGORIES if args.all_available else (args.categories or ["bottle"]); extractor=DINOFeatureExtractor(); split=ShiftSplit(); rows=[]
    for category in requested:
        memory_path=Path("results/memory_banks")/f"{category}_dino.pt"
        if category=="bottle" and not memory_path.exists(): memory_path=Path("results/normal_memory.pt")
        try: dataset=MVTecDataset(args.root,category)
        except FileNotFoundError as error: warnings.warn(str(error)); continue
        if not memory_path.exists(): warnings.warn(f"Missing {memory_path}; run scripts.build_mvtec_memory"); continue
        detector=DINONearestNeighbor(torch.load(memory_path,map_location="cpu"))
        severities={"clean":None,"brightness":1.5,"contrast":1.5,"blur":2,"noise":20}
        for condition in args.shifts:
            if condition not in severities: raise ValueError(f"Unsupported shift: {condition}")
            transform=make_shift(condition,severities[condition],42); labels=[]; raw=[]; sparse=[]
            for sample in dataset.get_test_samples():
                image=transform(Image.open(sample["image_path"]).convert("RGB")); features=extractor.extract_patch_features_from_image(image); result=detector.score(features,8192); parts=split.decompose(result["residuals"])
                labels.append(sample["label"]); raw.append(float(result["patch_scores"].max())); sparse.append(float(torch.linalg.vector_norm(parts["S"],dim=1).max()))
            rows.append({"category":category,"condition":condition,"raw_auroc":calculate_auroc(labels,raw),"shiftsplit_auroc":calculate_auroc(labels,sparse)})
    save_csv(rows,"results/tables/mvtec_category_results.csv",["category","condition","raw_auroc","shiftsplit_auroc"])


if __name__ == "__main__": main()
