"""Plot a published downstream metric across image inputs."""
import argparse
from pathlib import Path
import os

from .common import ROOT

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("csv",type=Path)
    p.add_argument("metric",choices=("precision","recall","F1","mean_matched_IoU","AP50","AP50_95"))
    p.add_argument("output",type=Path)
    a=p.parse_args()
    os.environ.setdefault("MPLCONFIGDIR",str(ROOT/"runs"/"matplotlib"))
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import pandas as pd

    rows=pd.read_csv(a.csv)
    fig, ax=plt.subplots(figsize=(7,5),layout="constrained")
    ax.barh(rows["method_name"],rows[a.metric],color="#286b8e")
    ax.invert_yaxis()
    ax.set(xlabel=a.metric,xlim=(0,1))
    a.output.parent.mkdir(parents=True,exist_ok=True)
    fig.savefig(a.output,dpi=180)
    plt.close(fig)

if __name__=="__main__":
    main()
