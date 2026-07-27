from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


TABLE_DIR = Path("results/tables")
FIGURE_DIR = Path("results/figures/publication")

FIGURE_DIR.mkdir(
    parents=True,
    exist_ok=True
)


# ============================================================
# Helper
# ============================================================

def save_figure(
    fig,
    filename,
):
    png_path = FIGURE_DIR / f"{filename}.png"
    pdf_path = FIGURE_DIR / f"{filename}.pdf"

    fig.tight_layout()

    fig.savefig(
        png_path,
        dpi=300,
        bbox_inches="tight"
    )

    fig.savefig(
        pdf_path,
        bbox_inches="tight"
    )

    plt.close(fig)

    print("Saved:", png_path)
    print("Saved:", pdf_path)


# ============================================================
# Figure 1
# AeBAD-S overall AUROC
# ============================================================

def make_aebad_overall():

    path = (
        TABLE_DIR
        / "aebad_bootstrap_ci.csv"
    )

    df = pd.read_csv(
        path
    )

    desired_order = [
        "raw",
        "fusion_0.75",
        "S_only",
    ]

    df["method"] = pd.Categorical(
        df["method"],
        categories=desired_order,
        ordered=True
    )

    df = df.sort_values(
        "method"
    )

    labels = [
        "Raw",
        "Fusion 0.75",
        "S-only ShiftSplit",
    ]

    values = df[
        "auroc"
    ].to_numpy()

    lower = (
        values
        -
        df[
            "auroc_ci_lower"
        ].to_numpy()
    )

    upper = (
        df[
            "auroc_ci_upper"
        ].to_numpy()
        -
        values
    )

    errors = np.vstack(
        [
            lower,
            upper,
        ]
    )

    fig, ax = plt.subplots(
        figsize=(7, 4.5)
    )

    x = np.arange(
        len(labels)
    )

    bars = ax.bar(
        x,
        values,
        yerr=errors,
        capsize=5
    )

    ax.set_xticks(
        x
    )

    ax.set_xticklabels(
        labels
    )

    ax.set_ylabel(
        "Image-level AUROC"
    )

    ax.set_title(
        "AeBAD-S Real Domain Shift"
    )

    ax.set_ylim(
        0.60,
        0.80
    )

    ax.grid(
        axis="y",
        alpha=0.25
    )

    for bar, value in zip(
        bars,
        values
    ):

        ax.text(
            bar.get_x()
            +
            bar.get_width() / 2,
            value + 0.006,
            f"{value:.3f}",
            ha="center",
            va="bottom"
        )

    save_figure(
        fig,
        "fig1_aebad_overall_auroc"
    )


# ============================================================
# Figure 2
# AeBAD-S defect breakdown
# ============================================================

def make_aebad_breakdown():

    path = (
        TABLE_DIR
        / "aebad_defect_breakdown.csv"
    )

    df = pd.read_csv(
        path
    )

    pivot = df.pivot(
        index="defect_type",
        columns="method",
        values="auroc"
    )

    defect_order = [
        "ablation",
        "breakdown",
        "fracture",
        "groove",
    ]

    pivot = pivot.loc[
        defect_order
    ]

    x = np.arange(
        len(defect_order)
    )

    width = 0.25

    fig, ax = plt.subplots(
        figsize=(9, 5)
    )

    ax.bar(
        x - width,
        pivot["raw"],
        width,
        label="Raw"
    )

    ax.bar(
        x,
        pivot["fusion_0.75"],
        width,
        label="Fusion 0.75"
    )

    ax.bar(
        x + width,
        pivot["S_only"],
        width,
        label="S-only ShiftSplit"
    )

    ax.set_xticks(
        x
    )

    ax.set_xticklabels(
        [
            "Ablation",
            "Breakdown",
            "Fracture",
            "Groove",
        ]
    )

    ax.set_ylabel(
        "Image-level AUROC"
    )

    ax.set_title(
        "AeBAD-S Performance by Defect Type"
    )

    ax.set_ylim(
        0.45,
        1.0
    )

    ax.legend()

    ax.grid(
        axis="y",
        alpha=0.25
    )

    save_figure(
        fig,
        "fig2_aebad_defect_breakdown"
    )


# ============================================================
# Figure 3 and 4
# Held-out MVTec categories
# ============================================================

def make_mvtec_heldout(
    condition,
    filename,
    title,
):

    path = (
        TABLE_DIR
        / "heldout_fusion_results.csv"
    )

    df = pd.read_csv(
        path
    )

    df = df[
        df["condition"]
        ==
        condition
    ]

    category_order = [
        "cable",
        "hazelnut",
        "metal_nut",
        "wood",
    ]

    x = np.arange(
        len(category_order)
    )

    width = 0.25

    raw = []

    sparse = []

    fusion = []


    for category in category_order:

        category_df = df[
            df["category"]
            ==
            category
        ]

        raw.append(
            category_df[
                category_df["method"]
                ==
                "raw"
            ]["auroc"]
            .iloc[0]
        )

        sparse.append(
            category_df[
                category_df["method"]
                ==
                "S_only"
            ]["auroc"]
            .iloc[0]
        )

        fusion.append(
            category_df[
                category_df["method"]
                ==
                "fusion_0.75"
            ]["auroc"]
            .iloc[0]
        )


    fig, ax = plt.subplots(
        figsize=(9, 5)
    )


    ax.bar(
        x - width,
        raw,
        width,
        label="Raw"
    )

    ax.bar(
        x,
        fusion,
        width,
        label="Fusion 0.75"
    )

    ax.bar(
        x + width,
        sparse,
        width,
        label="S-only ShiftSplit"
    )


    ax.set_xticks(
        x
    )

    ax.set_xticklabels(
        [
            "Cable",
            "Hazelnut",
            "Metal Nut",
            "Wood",
        ]
    )


    ax.set_ylabel(
        "Image-level AUROC"
    )

    ax.set_title(
        title
    )


    ax.set_ylim(
        0.78,
        1.02
    )


    ax.legend()


    ax.grid(
        axis="y",
        alpha=0.25
    )


    save_figure(
        fig,
        filename
    )


# ============================================================
# Main
# ============================================================

def main():

    print()
    print(
        "============================================"
    )

    print(
        "CREATING PUBLICATION FIGURES"
    )

    print(
        "============================================"
    )

    make_aebad_overall()

    make_aebad_breakdown()

    make_mvtec_heldout(
        condition="clean",
        filename="fig3_mvtec_heldout_clean",
        title=(
            "Held-out MVTec Categories: "
            "Clean Evaluation"
        )
    )

    make_mvtec_heldout(
        condition="noise",
        filename="fig4_mvtec_heldout_noise",
        title=(
            "Held-out MVTec Categories: "
            "Gaussian Noise (std = 20)"
        )
    )

    print()
    print(
        "============================================"
    )

    print(
        "PUBLICATION FIGURES COMPLETE"
    )

    print(
        "============================================"
    )

    print(
        "Output folder:"
    )

    print(
        FIGURE_DIR
    )


if __name__ == "__main__":
    main()
