import argparse
from collections import defaultdict
import torch
from PIL import Image
from baselines.dino_knn import DINONearestNeighbor
from data.aebad_dataset import AeBADDataset
from evaluation.metrics import calculate_auprc, calculate_auroc
from models.dino_features import DINOFeatureExtractor
from models.shiftsplit import ShiftSplit
from utils.config import load_config
from utils.io import save_csv


def main():
    parser=argparse.ArgumentParser(); parser.add_argument("--config",default="configs/aebad.yaml"); args=parser.parse_args()
    config=load_config(args.config); dataset=AeBADDataset(config["dataset_root"],config["normal_train_dir"],config["test_manifest"])
    memory_path=config["memory_bank_path"]
    if not __import__("pathlib").Path(memory_path).exists():
        raise FileNotFoundError(f"AeBAD normal memory not found: {memory_path}. Build it from dataset.get_train_images() first.")
    extractor=DINOFeatureExtractor(config["model_name"]); detector=DINONearestNeighbor(torch.load(memory_path,map_location="cpu"))
    split=ShiftSplit(config["lambda_low_rank"],config["lambda_sparse"],config["num_iterations"]); grouped=defaultdict(list)
    for sample in dataset.get_test_samples():
        image=Image.open(sample["image_path"]).convert("RGB"); result=detector.score(extractor.extract_patch_features_from_image(image),8192)
        parts=split.decompose(result["residuals"]); grouped[sample["condition"]].append((sample["label"],float(result["patch_scores"].max()),float(torch.linalg.vector_norm(parts["S"],dim=1).max())))
    rows=[]
    for condition,values in grouped.items():
        labels=[x[0] for x in values]
        if len(set(labels))<2:
            print(f"Skipping condition {condition}: it does not contain both labels"); continue
        for method,index in [("raw",1),("shiftsplit",2)]:
            scores=[x[index] for x in values]; rows.append({"condition":condition,"method":method,"auroc":calculate_auroc(labels,scores),"auprc":calculate_auprc(labels,scores),"sample_count":len(values)})
    save_csv(rows,"results/tables/aebad_results.csv",["condition","method","auroc","auprc","sample_count"])


if __name__ == "__main__": main()
