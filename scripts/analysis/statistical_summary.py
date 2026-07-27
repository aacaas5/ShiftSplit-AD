from pathlib import Path
import pandas as pd
from utils.io import save_csv


def main():
    rows=[]
    for path in Path("results/tables").glob("*.csv"):
        data=pd.read_csv(path)
        for column in data.select_dtypes("number"):
            values=data[column].dropna()
            if len(values): rows.append({"file":path.name,"metric":column,"count":len(values),"mean":values.mean(),"std":values.std(),"median":values.median(),"iqr":values.quantile(.75)-values.quantile(.25)})
    save_csv(rows,"results/tables/statistical_summary.csv",["file","metric","count","mean","std","median","iqr"])


if __name__ == "__main__": main()
