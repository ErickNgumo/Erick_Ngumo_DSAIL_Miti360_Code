"""Miti360 Phase 2: plot-grouped height regression (Python 3).
Place the two original metadata CSVs in the directory passed via --data-dir.
Requires numpy and pandas. Results use pooled out-of-fold predictions.
"""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd


def load_data(path):
    frames = []
    for phase, year in [(1, 2024), (2, 2025)]:
        f = pd.read_csv(path / f"tree_attributes_phase_{phase}.csv")
        f["year"] = year
        frames.append(f)
    df = pd.concat(frames, ignore_index=True)
    df["plot_id"] = df["PHONE_IMAGE_FILENAME"].str.split("_").str[2]
    return df


def make_folds(df):
    counts = df["plot_id"].value_counts().to_dict()
    groups, sizes = [[] for _ in range(5)], [0] * 5
    for plot in sorted(counts, key=lambda p: (-counts[p], p)):
        i = min(range(5), key=lambda i: sizes[i])
        groups[i].append(plot)
        sizes[i] += counts[plot]
    return groups


def fit_predict(train, test, model):
    common = sorted(train["SPECIES"].value_counts().loc[lambda x: x >= 10].index)
    reference = "Olea europea"
    cats = [s for s in common if s != reference] + ["__other__"]

    def design(df):
        columns = [np.ones(len(df))]
        if model in ("A", "B", "C"):
            columns.append(df["CD"].to_numpy() / 100)
        if model in ("B", "C"):
            columns.append(df["BD"].to_numpy() / 100)
        if model == "C":
            species = df["SPECIES"].where(df["SPECIES"].isin(common), "__other__")
            columns.extend((species == s).to_numpy(dtype=float) for s in cats)
        return np.column_stack(columns)

    beta = np.linalg.lstsq(design(train), train["TH"].to_numpy(), rcond=None)[0]
    return design(test) @ beta, beta


def metrics(y, pred):
    y, pred = np.asarray(y), np.asarray(pred)
    err = y - pred
    return {"MAE_cm": np.mean(np.abs(err)), "RMSE_cm": np.sqrt(np.mean(err**2)),
            "R2": 1 - np.sum(err**2) / np.sum((y - y.mean())**2)}


def evaluate(df, folds):
    out = []
    errors = {}
    for model in ("Baseline", "A", "B", "C"):
        pieces = []
        for k, plots in enumerate(folds):
            test = df.loc[df["plot_id"].isin(plots)].copy()
            train = df.loc[~df["plot_id"].isin(plots)]
            assert set(train.plot_id).isdisjoint(test.plot_id)
            test["prediction"] = fit_predict(train, test, model)[0]
            test["fold"] = k
            pieces.append(test)
        oof = pd.concat(pieces)
        assert len(oof) == len(df) and oof.index.is_unique
        out.append({"model": model, **metrics(oof.TH, oof.prediction)})
        oof["abs_error"] = (oof.TH - oof.prediction).abs()
        errors[model] = oof.groupby("SPECIES").abs_error.agg(["size", "mean"])
    return pd.DataFrame(out), errors


def spatial_screen(df):
    valid = df.loc[(df.EASTINGS != 0) & (df.NORTHINGS != 0)].copy()
    medians = valid.groupby("plot_id")[["EASTINGS", "NORTHINGS"]].transform("median")
    distance = np.hypot(valid.EASTINGS - medians.EASTINGS,
                        valid.NORTHINGS - medians.NORTHINGS)
    # Exploratory sensitivity screen, not an official quality rule.
    return valid.loc[distance <= 200]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, default=Path("."))
    args = parser.parse_args()
    df = load_data(args.data_dir)
    folds = make_folds(df)
    print(f"Observations: {len(df)}, plots: {df.plot_id.nunique()}")
    print("Held-out plots per fold:", folds)
    results, errors = evaluate(df, folds)
    print("\nMain experiment (all records):\n", results.round(3).to_string(index=False))
    print("\nModel C errors by species:\n", errors["C"].sort_values("size", ascending=False).round(2))
    screened = spatial_screen(df)
    print(f"\nSpatial sensitivity ({len(screened)} records):\n",
          evaluate(screened, folds)[0].round(3).to_string(index=False))
    print("\nBD=270 sensitivity:\n",
          evaluate(df.loc[df.BD != 270], folds)[0].round(3).to_string(index=False))
    for model in ("A", "B", "C"):
        _, beta = fit_predict(df, df, model)
        print(f"\n{model}: full-data coefficients (diameters divided by 100):", beta)


if __name__ == "__main__":
    main()
