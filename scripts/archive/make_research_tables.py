from pathlib import Path
import pandas as pd


def main():
    output=Path("results/tables/paper"); output.mkdir(parents=True,exist_ok=True)
    for path in Path("results/tables").glob("*.csv"):
        data=pd.read_csv(path); data.to_csv(output/f"{path.stem}_summary.csv",index=False)
        (output/f"{path.stem}.tex").write_text(data.to_latex(index=False,float_format="%.4f"),encoding="utf-8")


if __name__ == "__main__": main()
