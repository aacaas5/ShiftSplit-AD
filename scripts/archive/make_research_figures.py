from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt


def plot_lines(path,x,columns,title,output):
    if not path.exists(): print(f"Skipping missing {path}"); return
    data=pd.read_csv(path); fig,axis=plt.subplots(figsize=(6.5,4));
    for column,label in columns: axis.plot(data[x],data[column],"o-",label=label)
    axis.set(title=title,xlabel=x.replace("_"," ").title(),ylabel="AUROC"); axis.grid(alpha=.25); axis.legend(); fig.tight_layout(); fig.savefig(output,dpi=300); plt.close(fig)


def main():
    output=Path("results/figures/paper"); output.mkdir(parents=True,exist_ok=True)
    path=Path("results/tables/shift_severity_results.csv")
    if path.exists():
        for shift,group in pd.read_csv(path).groupby("shift_type"):
            temp=output/f"severity_{shift}.csv"; group.to_csv(temp,index=False); plot_lines(temp,"severity",[("raw_auroc","Raw DINO-NN"),("shiftsplit_auroc","ShiftSplit")],f"{shift.title()} severity",output/f"severity_{shift}.png"); temp.unlink()
    else: print(f"Skipping missing {path}")
    for name in ["ablation_results","decomposition_dataset_results","runtime_profile","mvtec_category_results","symmetric_shift_results"]:
        if not Path(f"results/tables/{name}.csv").exists(): print(f"Skipping missing results/tables/{name}.csv")


if __name__ == "__main__": main()
