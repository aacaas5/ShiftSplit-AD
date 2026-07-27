import argparse
import numpy as np
from evaluation.decomposition_metrics import relative_reconstruction_error
from evaluation.metrics import calculate_auroc
from models.shiftsplit import ShiftSplit
from utils.experiment import ExperimentContext, add_common_arguments
from utils.io import save_csv


def main():
    parser = argparse.ArgumentParser(); add_common_arguments(parser)
    parser.add_argument("--exploratory", action="store_true", required=True); args = parser.parse_args()
    print("EXPLORATORY ONLY: current test labels are used; do not report selection as unbiased.")
    context = ExperimentContext(args.config, args.force_recompute); good, defects = context.samples()
    clean = [context.residual(s) for s in good]; noise = [context.residual(s, "noise", 20) for s in good]
    defect = [context.residual(s) for s in defects]; labels = [0] * len(good) + [1] * len(defects); rows = []
    for low in [5, 7.5, 10, 12.5, 15]:
        for sparse in [4, 6, 8, 10, 12]:
            for iterations in [10, 20, 30]:
                model = ShiftSplit(low, sparse, iterations)
                groups = [] ; errors = []
                for residuals in [clean, noise, defect]:
                    scores = []
                    for residual in residuals:
                        result = model.decompose(residual); scores.append(float(np.linalg.norm(result["S"], axis=1).max()))
                        errors.append(relative_reconstruction_error(result["R"], result["L"], result["S"]))
                    groups.append(scores)
                clean_auc = calculate_auroc(labels, groups[0] + groups[2]); noise_auc = calculate_auroc(labels, groups[1] + groups[2])
                rows.append({"status": "EXPLORATORY ONLY", "lambda_L": low, "lambda_S": sparse,
                             "iterations": iterations, "clean_auroc": clean_auc, "noise_auroc": noise_auc,
                             "average_robustness": (clean_auc + noise_auc) / 2,
                             "mean_reconstruction_error": float(np.mean(errors))})
                save_csv(rows, "results/tables/shiftsplit_hyperparameter_exploratory.csv")


if __name__ == "__main__": main()
