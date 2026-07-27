import argparse
from PIL import Image
from evaluation.profiling import peak_gpu_memory_mb, reset_peak_memory, timed_call
from utils.experiment import ExperimentContext, add_common_arguments
from utils.io import save_csv


def main():
    parser=argparse.ArgumentParser(); add_common_arguments(parser); parser.add_argument("--warmup",type=int,default=2); args=parser.parse_args()
    context=ExperimentContext(args.config,args.force_recompute); good,_=context.samples(); image=Image.open(good[0]["image_path"]).convert("RGB")
    for _ in range(args.warmup): context.extractor.extract_patch_features_from_image(image)
    reset_peak_memory(); features,feature_time=timed_call(context.extractor.extract_patch_features_from_image,image)
    match,match_time=timed_call(context.detector.score,features,8192); _,split_time=timed_call(context.shiftsplit.decompose,match["residuals"])
    save_csv([{"category":context.config["category"],"feature_extraction_seconds":feature_time,
               "nearest_neighbor_seconds":match_time,"shiftsplit_seconds":split_time,"total_seconds":feature_time+match_time+split_time,
               "peak_gpu_memory_mb":peak_gpu_memory_mb(),"warmup_iterations":args.warmup}],"results/tables/runtime_profile.csv")


if __name__ == "__main__": main()
