import argparse
from pathlib import Path
from data.datasets import MVTecDataset
from models.dino_features import DINOFeatureExtractor
from models.memory_bank import NormalMemoryBank


def main():
    parser=argparse.ArgumentParser(); parser.add_argument("--category",required=True); parser.add_argument("--root",default="datasets/mvtec")
    parser.add_argument("--model-name",default="facebook/dinov2-small"); parser.add_argument("--force",action="store_true"); args=parser.parse_args()
    output=Path("results/memory_banks")/f"{args.category}_dino.pt"
    if output.exists() and not args.force: raise FileExistsError(f"{output} exists; pass --force to replace it")
    dataset=MVTecDataset(args.root,args.category); bank=NormalMemoryBank(DINOFeatureExtractor(args.model_name)); bank.build(dataset.get_train_images()); bank.save(output)


if __name__ == "__main__": main()
