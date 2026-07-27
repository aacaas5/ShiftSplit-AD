import argparse
from evaluation.decomposition_metrics import *
from utils.experiment import ExperimentContext, add_common_arguments, image_score
from utils.io import save_csv


def main():
    parser = argparse.ArgumentParser(); add_common_arguments(parser); args = parser.parse_args()
    context = ExperimentContext(args.config, args.force_recompute)
    good, defects = context.samples(); rows = []
    groups = [("clean_good", good, "clean", None), ("noisy_good", good, "noise", 20),
              ("real_defect", defects, "clean", None)]
    for condition, samples, shift, severity in groups:
        for sample in samples:
            parts = context.components(context.residual(sample, shift, severity)); R, L, S, E = (parts[k] for k in "RLSE")
            rows.append({"image_name": sample["image_path"].name, "condition": condition,
                         "label": sample["label"], "defect_type": sample["defect_type"],
                         "raw_image_score": image_score(row_strengths(R)),
                         "shiftsplit_image_score": image_score(row_strengths(S)),
                         "reconstruction_error": relative_reconstruction_error(R, L, S),
                         "R_energy": matrix_energy(R), "L_energy": matrix_energy(L),
                         "S_energy": matrix_energy(S), "E_energy": matrix_energy(E),
                         "L_fraction": energy_fraction_L(R, L), "S_fraction": energy_fraction_S(R, S),
                         "active_S_rows": active_row_count(S),
                         "S_spatial_k50": spatial_energy_patch_count(S, .5),
                         "S_spatial_k80": spatial_energy_patch_count(S, .8),
                         "S_spatial_k90": spatial_energy_patch_count(S, .9),
                         "R_svd_k90": svd_energy_component_count(R, .9),
                         "L_svd_k90": svd_energy_component_count(L, .9),
                         "S_svd_k90": svd_energy_component_count(S, .9)})
    save_csv(rows, "results/tables/decomposition_dataset_results.csv")


if __name__ == "__main__": main()
