import argparse
from functools import partial
from evaluation.metrics import calculate_auroc
from data.shifts import apply_blur, apply_brightness, apply_contrast, apply_noise, compose_shifts
from utils.experiment import ExperimentContext, add_common_arguments
from utils.io import save_csv


def main():
    parser = argparse.ArgumentParser(); add_common_arguments(parser); args = parser.parse_args()
    context = ExperimentContext(args.config, args.force_recompute); good, defects = context.samples()
    rng = __import__("numpy").random.default_rng(context.config["seed"])
    bright, contrast, blur = partial(apply_brightness, factor=1.5), partial(apply_contrast, factor=1.5), partial(apply_blur, radius=2)
    noise = lambda image: apply_noise(image, 20, rng)
    transforms = {"brightness+noise": compose_shifts(bright, noise), "contrast+noise": compose_shifts(contrast, noise),
                  "blur+noise": compose_shifts(blur, noise), "brightness+blur": compose_shifts(bright, blur),
                  "contrast+blur": compose_shifts(contrast, blur)}
    defect_scores = [context.scores(context.residual(s))[:2] for s in defects]; labels = [0]*len(good)+[1]*len(defects); rows=[]
    for name, transform in transforms.items():
        normal = [context.scores(context.residual(s, name, transform=transform))[:2] for s in good]
        raw = calculate_auroc(labels, [x[0] for x in normal + defect_scores]); split = calculate_auroc(labels, [x[1] for x in normal + defect_scores])
        rows.append({"condition": name, "raw_auroc": raw, "shiftsplit_auroc": split, "delta_auroc": split-raw})
    save_csv(rows, "results/tables/composed_shift_results.csv")


if __name__ == "__main__": main()
