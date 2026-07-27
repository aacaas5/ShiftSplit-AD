from pathlib import Path

import pandas as pd


TABLE_DIR = Path(
    "results/tables"
)

OUTPUT_PATH = TABLE_DIR / "final_publication_summary.csv"


def load_csv(name):
    path = TABLE_DIR / name

    if not path.exists():
        print(
            f"WARNING: missing file: {path}"
        )
        return None

    return pd.read_csv(path)


def main():

    rows = []

    # ========================================================
    # 1. Multi-category MVTec
    # ========================================================

    multi = load_csv(
        "multicategory_shiftsplit_results.csv"
    )

    if multi is not None:

        for _, row in multi.iterrows():

            rows.append(
                {
                    "experiment":
                        "MVTec multi-category",

                    "subset":
                        (
                            f"{row['category']} "
                            f"{row['condition']}"
                        ),

                    "method":
                        "Raw",

                    "metric":
                        "AUROC",

                    "value":
                        row["raw_auroc"],

                    "ci_lower":
                        None,

                    "ci_upper":
                        None,

                    "delta_vs_raw":
                        0.0,
                }
            )

            rows.append(
                {
                    "experiment":
                        "MVTec multi-category",

                    "subset":
                        (
                            f"{row['category']} "
                            f"{row['condition']}"
                        ),

                    "method":
                        "S-only ShiftSplit",

                    "metric":
                        "AUROC",

                    "value":
                        row["shiftsplit_auroc"],

                    "ci_lower":
                        None,

                    "ci_upper":
                        None,

                    "delta_vs_raw":
                        row["delta_auroc"],
                }
            )


    # ========================================================
    # 2. Held-out fusion experiment
    # ========================================================

    heldout = load_csv(
        "heldout_fusion_results.csv"
    )

    if heldout is not None:

        raw_lookup = {}

        for _, row in heldout.iterrows():

            key = (
                row["category"],
                row["condition"],
            )

            if row["method"] == "raw":
                raw_lookup[
                    key
                ] = row["auroc"]


        for _, row in heldout.iterrows():

            key = (
                row["category"],
                row["condition"],
            )

            raw_value = raw_lookup.get(
                key
            )

            delta = None

            if raw_value is not None:
                delta = (
                    row["auroc"]
                    -
                    raw_value
                )

            rows.append(
                {
                    "experiment":
                        "Held-out fusion",

                    "subset":
                        (
                            f"{row['category']} "
                            f"{row['condition']}"
                        ),

                    "method":
                        row["method"],

                    "metric":
                        "AUROC",

                    "value":
                        row["auroc"],

                    "ci_lower":
                        None,

                    "ci_upper":
                        None,

                    "delta_vs_raw":
                        delta,
                }
            )


    # ========================================================
    # 3. AeBAD overall bootstrap CI
    # ========================================================

    aebad_ci = load_csv(
        "aebad_bootstrap_ci.csv"
    )

    if aebad_ci is not None:

        raw_auroc = None
        raw_auprc = None

        raw_rows = aebad_ci[
            aebad_ci["method"] == "raw"
        ]

        if len(raw_rows) > 0:

            raw_auroc = (
                raw_rows.iloc[0]["auroc"]
            )

            raw_auprc = (
                raw_rows.iloc[0]["auprc"]
            )


        for _, row in aebad_ci.iterrows():

            rows.append(
                {
                    "experiment":
                        "AeBAD-S real shift",

                    "subset":
                        "overall",

                    "method":
                        row["method"],

                    "metric":
                        "AUROC",

                    "value":
                        row["auroc"],

                    "ci_lower":
                        row["auroc_ci_lower"],

                    "ci_upper":
                        row["auroc_ci_upper"],

                    "delta_vs_raw":
                        (
                            row["auroc"]
                            -
                            raw_auroc
                            if raw_auroc is not None
                            else None
                        ),
                }
            )

            rows.append(
                {
                    "experiment":
                        "AeBAD-S real shift",

                    "subset":
                        "overall",

                    "method":
                        row["method"],

                    "metric":
                        "AUPRC",

                    "value":
                        row["auprc"],

                    "ci_lower":
                        row["auprc_ci_lower"],

                    "ci_upper":
                        row["auprc_ci_upper"],

                    "delta_vs_raw":
                        (
                            row["auprc"]
                            -
                            raw_auprc
                            if raw_auprc is not None
                            else None
                        ),
                }
            )


    # ========================================================
    # 4. AeBAD paired bootstrap
    # ========================================================

    paired = load_csv(
        "aebad_paired_bootstrap.csv"
    )

    if paired is not None:

        for _, row in paired.iterrows():

            rows.append(
                {
                    "experiment":
                        "AeBAD-S paired bootstrap",

                    "subset":
                        row["comparison"],

                    "method":
                        row["comparison"],

                    "metric":
                        (
                            f"Delta "
                            f"{row['metric']}"
                        ),

                    "value":
                        row["difference"],

                    "ci_lower":
                        row[
                            "difference_ci_lower"
                        ],

                    "ci_upper":
                        row[
                            "difference_ci_upper"
                        ],

                    "delta_vs_raw":
                        row["difference"],
                }
            )


    # ========================================================
    # 5. AeBAD defect breakdown
    # ========================================================

    breakdown = load_csv(
        "aebad_defect_breakdown.csv"
    )

    if breakdown is not None:

        raw_lookup_auroc = {}
        raw_lookup_auprc = {}

        for _, row in breakdown.iterrows():

            if row["method"] == "raw":

                raw_lookup_auroc[
                    row["defect_type"]
                ] = row["auroc"]

                raw_lookup_auprc[
                    row["defect_type"]
                ] = row["auprc"]


        for _, row in breakdown.iterrows():

            defect_type = (
                row["defect_type"]
            )

            raw_auroc = (
                raw_lookup_auroc.get(
                    defect_type
                )
            )

            raw_auprc = (
                raw_lookup_auprc.get(
                    defect_type
                )
            )

            rows.append(
                {
                    "experiment":
                        "AeBAD-S defect breakdown",

                    "subset":
                        defect_type,

                    "method":
                        row["method"],

                    "metric":
                        "AUROC",

                    "value":
                        row["auroc"],

                    "ci_lower":
                        None,

                    "ci_upper":
                        None,

                    "delta_vs_raw":
                        (
                            row["auroc"]
                            -
                            raw_auroc
                            if raw_auroc is not None
                            else None
                        ),
                }
            )

            rows.append(
                {
                    "experiment":
                        "AeBAD-S defect breakdown",

                    "subset":
                        defect_type,

                    "method":
                        row["method"],

                    "metric":
                        "AUPRC",

                    "value":
                        row["auprc"],

                    "ci_lower":
                        None,

                    "ci_upper":
                        None,

                    "delta_vs_raw":
                        (
                            row["auprc"]
                            -
                            raw_auprc
                            if raw_auprc is not None
                            else None
                        ),
                }
            )


    # ========================================================
    # Save
    # ========================================================

    final_table = pd.DataFrame(
        rows
    )


    final_table.to_csv(
        OUTPUT_PATH,
        index=False
    )


    print()
    print(
        "============================================================"
    )

    print(
        "FINAL PUBLICATION SUMMARY"
    )

    print(
        "============================================================"
    )


    print(
        final_table.to_string(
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
