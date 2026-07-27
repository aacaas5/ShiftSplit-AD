from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, average_precision_score


INPUT_PATH = Path(
    "results/tables/aebad_realshift_predictions.csv"
)

OUTPUT_PATH = Path(
    "results/tables/aebad_bootstrap_ci.csv"
)

NUM_BOOTSTRAP = 2000
SEED = 42
CONFIDENCE = 0.95


def bootstrap_metric(
    labels,
    scores,
    metric_function,
    num_bootstrap=2000,
    seed=42,
    confidence=0.95,
):

    labels = np.asarray(labels)
    scores = np.asarray(scores)

    rng = np.random.default_rng(seed)

    values = []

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

        if len(np.unique(sampled_labels)) < 2:
            continue

        value = metric_function(
            sampled_labels,
            sampled_scores
        )

        values.append(
            value
        )

    values = np.asarray(
        values
    )

    alpha = (
        1.0
        -
        confidence
    )

    lower = np.quantile(
        values,
        alpha / 2
    )

    upper = np.quantile(
        values,
        1.0 - alpha / 2
    )

    point_estimate = metric_function(
        labels,
        scores
    )

    return (
        point_estimate,
        lower,
        upper,
        len(values),
    )


def main():

    if not INPUT_PATH.exists():
        raise FileNotFoundError(
            f"Missing prediction file: {INPUT_PATH}"
        )

    df = pd.read_csv(
        INPUT_PATH
    )

    required_columns = {
        "label",
        "method",
        "score",
    }

    if not required_columns.issubset(
        df.columns
    ):
        raise ValueError(
            "Prediction CSV must contain: "
            "label, method, score"
        )

    rows = []

    for method in sorted(
        df["method"].unique()
    ):

        method_df = df[
            df["method"] == method
        ]

        labels = method_df[
            "label"
        ].to_numpy()

        scores = method_df[
            "score"
        ].to_numpy()

        (
            auroc,
            auroc_lower,
            auroc_upper,
            auroc_bootstrap,
        ) = bootstrap_metric(
            labels,
            scores,
            roc_auc_score,
            num_bootstrap=NUM_BOOTSTRAP,
            seed=SEED,
            confidence=CONFIDENCE,
        )

        (
            auprc,
            auprc_lower,
            auprc_upper,
            auprc_bootstrap,
        ) = bootstrap_metric(
            labels,
            scores,
            average_precision_score,
            num_bootstrap=NUM_BOOTSTRAP,
            seed=SEED,
            confidence=CONFIDENCE,
        )

        rows.append(
            {
                "method": method,
                "num_samples": len(method_df),

                "auroc": auroc,
                "auroc_ci_lower": auroc_lower,
                "auroc_ci_upper": auroc_upper,

                "auprc": auprc,
                "auprc_ci_lower": auprc_lower,
                "auprc_ci_upper": auprc_upper,

                "valid_auroc_bootstrap": auroc_bootstrap,
                "valid_auprc_bootstrap": auprc_bootstrap,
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
        "AEBAD-S BOOTSTRAP CONFIDENCE INTERVALS"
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
