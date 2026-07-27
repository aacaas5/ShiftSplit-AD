from pathlib import Path

import pandas as pd
from sklearn.metrics import roc_auc_score, average_precision_score


# ============================================================
# Paths
# ============================================================

INPUT_PATH = Path(
    "results/tables/aebad_realshift_predictions.csv"
)

OUTPUT_PATH = Path(
    "results/tables/aebad_defect_breakdown.csv"
)


# ============================================================
# Main
# ============================================================

def main():

    # --------------------------------------------------------
    # Load saved predictions
    # --------------------------------------------------------

    if not INPUT_PATH.exists():
        raise FileNotFoundError(
            f"Prediction file not found: {INPUT_PATH}"
        )

    df = pd.read_csv(
        INPUT_PATH
    )


    required_columns = {
        "image",
        "defect_type",
        "label",
        "method",
        "score",
    }


    if not required_columns.issubset(
        df.columns
    ):
        raise ValueError(
            "Prediction CSV must contain: "
            "image, defect_type, label, method, score"
        )


    # --------------------------------------------------------
    # Find available methods
    # --------------------------------------------------------

    methods = sorted(
        df["method"].unique()
    )


    # --------------------------------------------------------
    # Find real defect types
    # --------------------------------------------------------

    defect_types = sorted(
        [
            defect_type
            for defect_type
            in df["defect_type"].unique()
            if defect_type != "good"
        ]
    )


    print(
        "Methods:",
        methods
    )

    print(
        "Defect types:",
        defect_types
    )


    # --------------------------------------------------------
    # Good samples
    #
    # These same normal samples are used against each
    # individual defect type.
    # --------------------------------------------------------

    good_df = df[
        df["defect_type"] == "good"
    ]


    rows = []


    # ========================================================
    # Evaluate each defect type separately
    # ========================================================

    for defect_type in defect_types:

        print()
        print(
            "============================================"
        )

        print(
            f"DEFECT TYPE: {defect_type.upper()}"
        )

        print(
            "============================================"
        )


        defect_df = df[
            df["defect_type"] == defect_type
        ]


        # ----------------------------------------------------
        # One row exists per:
        #
        # image × method
        #
        # ----------------------------------------------------

        num_good_images = (
            good_df[
                good_df["method"] == methods[0]
            ]["image"]
            .nunique()
        )


        num_defect_images = (
            defect_df[
                defect_df["method"] == methods[0]
            ]["image"]
            .nunique()
        )


        print(
            "Good images:",
            num_good_images
        )

        print(
            "Defect images:",
            num_defect_images
        )


        # ----------------------------------------------------
        # Calculate AUROC/AUPRC for each method
        # ----------------------------------------------------

        for method in methods:

            method_good = good_df[
                good_df["method"] == method
            ]


            method_defect = defect_df[
                defect_df["method"] == method
            ]


            comparison = pd.concat(
                [
                    method_good,
                    method_defect,
                ],
                ignore_index=True,
            )


            labels = (
                comparison["label"]
                .to_numpy()
            )


            scores = (
                comparison["score"]
                .to_numpy()
            )


            auroc = roc_auc_score(
                labels,
                scores,
            )


            auprc = average_precision_score(
                labels,
                scores,
            )


            good_mean = (
                method_good[
                    "score"
                ]
                .mean()
            )


            defect_mean = (
                method_defect[
                    "score"
                ]
                .mean()
            )


            rows.append(
                {
                    "defect_type":
                        defect_type,

                    "method":
                        method,

                    "num_good":
                        len(
                            method_good
                        ),

                    "num_defect":
                        len(
                            method_defect
                        ),

                    "auroc":
                        auroc,

                    "auprc":
                        auprc,

                    "good_mean":
                        good_mean,

                    "defect_mean":
                        defect_mean,
                }
            )


            print(
                f"{method:12s} "
                f"AUROC={auroc:.4f} "
                f"AUPRC={auprc:.4f}"
            )


    # ========================================================
    # Save full results
    # ========================================================

    results = pd.DataFrame(
        rows
    )


    OUTPUT_PATH.parent.mkdir(
        parents=True,
        exist_ok=True,
    )


    results.to_csv(
        OUTPUT_PATH,
        index=False,
    )


    # ========================================================
    # AUROC comparison table
    # ========================================================

    auroc_table = (
        results
        .pivot(
            index="defect_type",
            columns="method",
            values="auroc",
        )
        .reset_index()
    )


    # --------------------------------------------------------
    # Add improvement of S-only over raw
    # --------------------------------------------------------

    if (
        "S_only" in auroc_table.columns
        and
        "raw" in auroc_table.columns
    ):

        auroc_table[
            "S_minus_raw"
        ] = (
            auroc_table[
                "S_only"
            ]
            -
            auroc_table[
                "raw"
            ]
        )


    if (
        "fusion_0.75" in auroc_table.columns
        and
        "raw" in auroc_table.columns
    ):

        auroc_table[
            "fusion_minus_raw"
        ] = (
            auroc_table[
                "fusion_0.75"
            ]
            -
            auroc_table[
                "raw"
            ]
        )


    # ========================================================
    # AUPRC comparison table
    # ========================================================

    auprc_table = (
        results
        .pivot(
            index="defect_type",
            columns="method",
            values="auprc",
        )
        .reset_index()
    )


    if (
        "S_only" in auprc_table.columns
        and
        "raw" in auprc_table.columns
    ):

        auprc_table[
            "S_minus_raw"
        ] = (
            auprc_table[
                "S_only"
            ]
            -
            auprc_table[
                "raw"
            ]
        )


    # ========================================================
    # Print final tables
    # ========================================================

    print()
    print()
    print(
        "============================================================"
    )

    print(
        "AEBAD-S DEFECT-TYPE AUROC BREAKDOWN"
    )

    print(
        "============================================================"
    )


    print(
        auroc_table.to_string(
            index=False
        )
    )


    print()
    print(
        "============================================================"
    )

    print(
        "AEBAD-S DEFECT-TYPE AUPRC BREAKDOWN"
    )

    print(
        "============================================================"
    )


    print(
        auprc_table.to_string(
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
