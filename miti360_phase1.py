"""Exploratory analysis and report figures for Miti360 terrestrial metadata."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from miti360_phase2 import load_data, spatial_screen

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data-dir", type=Path, default=Path("."))
    p.add_argument("--figures", type=Path, default=Path("figures"))
    p.add_argument("--predictions", type=Path)
    args = p.parse_args()
    df = load_data(args.data_dir)
    args.figures.mkdir(exist_ok=True, parents=True)
    cols = ["TH", "CD", "BD"]
    print("Records by year:", df.groupby("year").size())
    print("Plot labels by year:", df.groupby("year").plot_id.nunique())
    print("Missing values:", df.isna().sum())
    print("Exact duplicates (original columns):", df.drop(columns=["year","plot_id"]).duplicated().sum())
    print("Nonpositive physical measurements:", (df[cols] <= 0).sum())
    print("Species counts:", df.SPECIES.value_counts())
    print("Measurements:", df[cols].describe())
    print("Correlation:", df[cols].corr())
    print("Mean height by year:", df.groupby("year").TH.mean())
    q1, q3 = df[cols].quantile(.25), df[cols].quantile(.75)
    iqr = q3-q1
    print("IQR flags:", ((df[cols]<q1-1.5*iqr)|(df[cols]>q3+1.5*iqr)).sum())
    print("Zero projected coordinates:", ((df.EASTINGS==0)|(df.NORTHINGS==0)).sum())
    print("Spatial screening flags:", len(df)-len(spatial_screen(df)))
    print("Largest BD:", df.loc[df.BD.idxmax()].to_dict())
    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.labelsize": 9, "xtick.labelsize": 8, "ytick.labelsize": 8})
    fig, ax = plt.subplots(1, 2, figsize=(7.0, 2.65), gridspec_kw={"width_ratios":[1,1.15]})
    ax[0].scatter(df.CD, df.TH, s=8, alpha=.4, color="#365a6c", edgecolors="none")
    ax[0].set(xlabel="Crown diameter (cm)", ylabel="Tree height (cm)", title="A. Height vs. crown diameter")
    top = df.SPECIES.value_counts().head(5).sort_values()
    ax[1].barh(top.index, top.values, color="#526c58")
    ax[1].set(xlabel="Records", title="B. Five most frequent species")
    for y,v in enumerate(top): ax[1].text(v+5,y,str(v),va="center",fontsize=8)
    ax[1].set_xlim(0,350)
    fig.tight_layout(pad=.6,w_pad=2.1)
    fig.savefig(args.figures/"eda.png", dpi=300, bbox_inches="tight")
    plt.close(fig)
    if args.predictions:
        pred=pd.read_csv(args.predictions)
        fig, ax=plt.subplots(figsize=(3.65,2.65))
        ax.scatter(pred.TH,pred.Gaussian_process,s=8,alpha=.45,color="#365a6c",edgecolors="none")
        ax.plot([0,750],[0,750],color="#666666",ls="--",lw=1,label="Perfect agreement")
        ax.set(xlabel="Measured height (cm)",ylabel="Predicted height (cm)",xlim=(0,750),ylim=(0,750))
        ax.legend(loc="upper left",frameon=False,fontsize=8)
        fig.tight_layout(pad=.7)
        fig.savefig(args.figures/"predicted.png",dpi=300,bbox_inches="tight")
        plt.close(fig)

if __name__=="__main__": main()
