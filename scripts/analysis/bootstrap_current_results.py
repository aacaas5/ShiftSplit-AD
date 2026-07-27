from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score


# ============================================================
# Settings
# ============================================================

NUM_BOOTSTRAP = 2000
CONFIDENCE = 0.95
SEED = 42

INPUT_FILES = [
    Path("results/tables/noise_seed_stability_details.csv"),
    Path("results/tables/image_scoring_comparison.csv"),
    Path("results/tables/multicategory_shiftsplit_results.csv"),
]

OUTPUT_PATH = Path(
    "results/tables/bootstrap_summary.csv"
)


# ============================================================
# Bootstrap AUROC
# ============================================================

def bootstrap_auroc(
    labels,
    scores,
    num_bootstrap=2000,
    confidence=0.95,
    seed=42,
):
    labels = np.asarray(labels)
    scores = np.asarray(scores)

    rng = np.random.default_rng(seed)

    bootstrap_values = []

    n = len(labels)

    for _ in range(num_bootstrap):

        indices = rng.integers(
            0,
            n,
            size=n
        )

        sampled_labels = labels[
            indices
        ]

        sampled_scores = scores[
            indices
        ]

        # AUROC cannot be calculated if
        # the resampled set contains only one class.
        if len(
            np.unique(
                sampled_labels
            )
        ) < 2:
            continue

        value = roc_auc_score(
            sampled_labels,
            sampled_scores
        )

        bootstrap_values.append(
            value
        )


    bootstrap_values = np.asarray(
        bootstrap_values
    )


    alpha = (
        1.0
        -
        confidence
    )


    lower = np.quantile(
        bootstrap_values,
        alpha / 2
    )


    upper = np.quantile(
        bootstrap_values,
        1.0 - alpha / 2
    )


    point_estimate = roc_auc_score(
        labels,
        scores
    )


    return {
        "auroc":
            point_estimate,

        "ci_lower":
            lower,

        "ci_upper":
            upper,

        "valid_bootstrap":
            len(
                bootstrap_values
            ),
    }


# ============================================================
# Helper for prediction CSV
# ============================================================

def evaluate_prediction_file(
    prediction_path,
):
    """
    Expected columns:

        label
        score

    Optional columns:

        method
        condition
        category
        seed
    """

    df = pd.read_csv(
        prediction_path
    )

    if not {
        "label",
        "score",
    }.issubset(
        df.columns
    ):
        return []


    grouping_columns = [
        column
        for column in [
            "method",
            "condition",
            "category",
            "seed",
        ]
        if column in df.columns
    ]


    if grouping_columns:
        groups = df.groupby(
            grouping_columns
        )
    else:
        groups = [
            (
                ("all",),
                df
            )
        ]


    rows = []


    for group_name, group_df in groups:

        if len(
            np.unique(
                group_df["label"]
            )
        ) < 2:
            continue


        result = bootstrap_auroc(
            group_df["label"].values,
            group_df["score"].values,
            num_bootstrap=NUM_BOOTSTRAP,
            confidence=CONFIDENCE,
            seed=SEED,
        )


        row = {
            "source_file":
                prediction_path.name,

            "group":
                str(
                    group_name
                ),

            "num_samples":
                len(
                    group_df
                ),

            "auroc":
                result[
                    "auroc"
                ],

            "ci_lower":
                result[
                    "ci_lower"
                ],

            "ci_upper":
                result[
                    "ci_upper"
                ],

            "valid_bootstrap":
                result[
                    "valid_bootstrap"
                ],
        }


        rows.append(
            row
        )


    return rows


# ============================================================
# Main
# ============================================================

def main():

    print(
        "============================================"
    )

    print(
        "BOOTSTRAP CONFIDENCE INTERVALS"
    )

    print(
        "============================================"
    )


    prediction_files = list(
        Path(
            "results/tables"
        ).glob(
            "*predictions*.csv"
        )
    )


    if len(
        prediction_files
    ) == 0:

        print()
        print(
            "No prediction-level CSV files were found."
        )

        print(
            "Bootstrap AUROC requires individual "
            "labels and scores, not only summary AUROC values."
        )

        print()
        print(
            "Looked in:"
        )

        print(
            "results/tables/"
        )

        return


    all_rows = []


    for prediction_file in prediction_files:

        print()
        print(
            "Reading:",
            prediction_file
        )


        rows = evaluate_prediction_file(
            prediction_file
        )


        all_rows.extend(
            rows
        )


    if len(
        all_rows
    ) == 0:

        print()
        print(
            "Prediction files were found, "
            "but none contained usable label/score columns."
        )

        return


    results = pd.DataFrame(
        all_rows
    )


    OUTPUT_PATH.parent.mkdir(
        parents=True,
        exist_ok=True
    )


    results.to_csv(
        OUTPUT_PATH,
        index=False
    )


    print()
    print(
        "============================================================"
    )

    print(
        "BOOTSTRAP RESULTS"
    )

    print(
        "============================================================"
    )


    print(
        results.to_string(
            index=False
        )
    )


    print()
    print(
        "Saved to:"
    )

    print(
        OUTPUT_PATH
    )


if __name__ == "__main__":
    main()