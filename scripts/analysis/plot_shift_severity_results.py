import argparse
from pathlib import Path
import matplotlib.pyplot as plt
import pandas as pd


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", default="results/tables/shift_severity_results.csv")
    args = parser.parse_args()
    data = pd.read_csv(args.input)
    output = Path("results/figures")
    output.mkdir(parents=True, exist_ok=True)
    for shift_type, group in data.groupby("shift_type"):
        group = group.sort_values("severity")
        fig, axis = plt.subplots(figsize=(6, 4))
        axis.plot(group.severity, group.raw_auroc, "o-", label="Raw DINO-NN")
        axis.plot(group.severity, group.shiftsplit_auroc, "s-", label="ShiftSplit")
        axis.set(xlabel="Severity", ylabel="AUROC", title=f"{shift_type.title()} severity")
        axis.grid(alpha=.25); axis.legend(); fig.tight_layout()
        fig.savefig(output / f"severity_{shift_type}.png", dpi=300)
        plt.close(fig)


if __name__ == "__main__":
    main()
