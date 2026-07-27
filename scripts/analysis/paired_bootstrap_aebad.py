from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, average_precision_score


INPUT_PATH = Path(
    "results/tables/aebad_realshift_predictions.csv"
)

OUTPUT_PATH = Path(
    "results/tables/aebad_paired_bootstrap.csv"
)

NUM_BOOTSTRAP = 5000
SEED = 42

BASELINE = "raw"

COMPARISONS = [
    "S_only",
    "fusion_0.75",
]


def paired_bootstrap_difference(
    labels,
    baseline_scores,
    method_scores,
    metric_function,
    num_bootstrap=5000,
    seed=42,
):

    labels = np.asarray(labels)
    baseline_scores = np.asarray(
        baseline_scores
    )
    method_scores = np.asarray(
        method_scores
    )

    rng = np.random.default_rng(
        seed
    )

    n = len(labels)

    differences = []

    for _ in range(
        num_bootstrap
    ):

        indices = rng.integers(
            0,
            n,
            size=n,
        )

        sampled_labels = labels[
            indices
        ]

        if len(
            np.unique(
                sampled_labels
            )
        ) < 2:
            continue

        baseline_value = (
            metric_function(
                sampled_labels,
                baseline_scores[
                    indices
                ],
            )
        )

        method_value = (
            metric_function(
                sampled_labels,
                method_scores[
                    indices
                ],
            )
        )

        differences.append(
            method_value
            -
            baseline_value
        )

    differences = np.asarray(
        differences
    )

    baseline_point = (
        metric_function(
            labels,
            baseline_scores,
        )
    )

    method_point = (
        metric_function(
            labels,
            method_scores,
        )
    )

    point_difference = (
        method_point
        -
        baseline_point
    )

    lower = np.quantile(
        differences,
        0.025,
    )

    upper = np.quantile(
        differences,
        0.975,
    )

    probability_positive = (
        np.mean(
            differences > 0
        )
    )

    # Two-sided empirical bootstrap p-value.
    p_value = (
        2
        *
        min(
            np.mean(
                differences <= 0
            ),
            np.mean(
                differences >= 0
            ),
        )
    )

    p_value = min(
        float(p_value),
        1.0,
    )

    return {
        "baseline":
            baseline_point,

        "method":
            method_point,

        "difference":
            point_difference,

        "ci_lower":
            lower,

        "ci_upper":
            upper,

        "probability_positive":
            probability_positive,

        "p_value":
            p_value,

        "valid_bootstraps":
            len(
                differences
            ),
    }


def main():

    df = pd.read_csv(
        INPUT_PATH
    )

    required = {
        "image",
        "label",
        "method",
        "score",
    }

    if not required.issubset(
        df.columns
    ):
        raise ValueError(
            "CSV must contain: "
            "image, label, method, score"
        )

    # --------------------------------------------------------
    # Convert long table into one row per image.
    # --------------------------------------------------------

    scores = (
        df.pivot_table(
            index=[
                "image",
                "label",
            ],
            columns="method",
            values="score",
            aggfunc="first",
        )
        .reset_index()
    )

    if BASELINE not in scores.columns:
        raise ValueError(
            f"Missing baseline method: "
            f"{BASELINE}"
        )

    rows = []

    metrics = {
        "AUROC":
            roc_auc_score,

        "AUPRC":
            average_precision_score,
    }

    for comparison in COMPARISONS:

        if comparison not in scores.columns:
            raise ValueError(
                f"Missing method: "
                f"{comparison}"
            )

        for metric_name, metric_function in metrics.items():

            result = (
                paired_bootstrap_difference(
                    labels=
                        scores[
                            "label"
                        ].to_numpy(),

                    baseline_scores=
                        scores[
                            BASELINE
                        ].to_numpy(),

                    method_scores=
                        scores[
                            comparison
                        ].to_numpy(),

                    metric_function=
                        metric_function,

                    num_bootstrap=
                        NUM_BOOTSTRAP,

                    seed=
                        SEED,
                )
            )

            rows.append(
                {
                    "comparison":
                        f"{comparison} - {BASELINE}",

                    "metric":
                        metric_name,

                    "baseline_score":
                        result[
                            "baseline"
                        ],

                    "method_score":
                        result[
                            "method"
                        ],

                    "difference":
                        result[
                            "difference"
                        ],

                    "difference_ci_lower":
                        result[
                            "ci_lower"
                        ],

                    "difference_ci_upper":
                        result[
                            "ci_upper"
                        ],

                    "bootstrap_probability_positive":
                        result[
                            "probability_positive"
                        ],

                    "bootstrap_p_value":
                        result[
                            "p_value"
                        ],

                    "valid_bootstraps":
                        result[
                            "valid_bootstraps"
                        ],
                }
            )

    results = pd.DataFrame(
        rows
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
        "AEBAD-S PAIRED BOOTSTRAP"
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
