"""Miti360 Phase 3: nonlinear height models with identical Phase 2 plot folds.

Run beside miti360_phase2.py and the two source CSVs.
Requires numpy, pandas, scikit-learn.
"""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import ConstantKernel, Matern, WhiteKernel
from sklearn.preprocessing import StandardScaler
from miti360_phase2 import load_data, make_folds, metrics, fit_predict

Z90 = 1.6448536269514722


def design(train, test, log=False, scale=False):
    common = sorted(train.SPECIES.value_counts().loc[lambda x: x >= 10].index)
    categories = common + ["__other__"]

    def encode(df):
        s = df.SPECIES.where(df.SPECIES.isin(common), "__other__")
        cats = np.column_stack([(s == c).to_numpy(dtype=float) for c in categories])
        nums = df[["CD", "BD"]].to_numpy(dtype=float)
        if log:
            nums = np.log(nums)
        return nums, cats

    a, ac = encode(train)
    b, bc = encode(test)
    if scale:
        scaler = StandardScaler().fit(a)
        a, b = scaler.transform(a), scaler.transform(b)
    return np.column_stack([a, ac]), np.column_stack([b, bc])


def evaluate(df, folds):
    pieces = []
    for i, plots in enumerate(folds):
        test = df.loc[df.plot_id.isin(plots)].copy()
        train = df.loc[~df.plot_id.isin(plots)]
        assert set(test.plot_id).isdisjoint(train.plot_id)
        y = train.TH.to_numpy()
        test["Linear_C"] = fit_predict(train, test, "C")[0]

        # Power-law allometry, with additive species effects in log space.
        a, b = design(train, test, log=True)
        reg = LinearRegression().fit(a, np.log(y))
        # Duan smearing: correct retransformation bias using training residuals.
        smear = np.exp(np.log(y) - reg.predict(a)).mean()
        test["Allometry"] = np.exp(reg.predict(b)) * smear

        a, b = design(train, test)
        rf = RandomForestRegressor(n_estimators=300, min_samples_leaf=5,
                                   max_features=1.0, random_state=42, n_jobs=2)
        rf.fit(a, y)
        test["Random_forest"] = rf.predict(b)

        # Smooth functions of log diameters and encoded species.
        a, b = design(train, test, log=True, scale=True)
        kernel = ConstantKernel(1., (0.01, 100.)) * Matern(
            length_scale=1., length_scale_bounds=(0.05, 20.), nu=1.5
        ) + WhiteKernel(0.2, (0.001, 2.0))
        gp = GaussianProcessRegressor(kernel=kernel, normalize_y=True,
                                       alpha=1e-6, random_state=42)
        gp.fit(a, y)
        mu, sigma = gp.predict(b, return_std=True)
        test["Gaussian_process"] = mu
        test["GP_std"] = sigma
        test["GP_lower90"] = mu - Z90 * sigma
        test["GP_upper90"] = mu + Z90 * sigma
        test["fold"] = i + 1
        print(f"Fold {i+1}: n={len(test)}, GP kernel={gp.kernel_}", flush=True)
        pieces.append(test)
    oof = pd.concat(pieces).sort_index()
    assert len(oof) == len(df) and oof.index.is_unique
    return oof


def summarize(oof):
    names = ["Linear_C", "Allometry", "Random_forest", "Gaussian_process"]
    results = pd.DataFrame([{"model": m, **metrics(oof.TH, oof[m])} for m in names])
    print("\nPooled held-out results:\n", results.round(4).to_string(index=False))
    covered = (oof.TH >= oof.GP_lower90) & (oof.TH <= oof.GP_upper90)
    width = oof.GP_upper90 - oof.GP_lower90
    print(f"\nNominal 90% GP interval: coverage={covered.mean():.4f}, "
          f"mean width={width.mean():.2f} cm")
    fold_mae = pd.DataFrame({m: (oof.TH - oof[m]).abs() for m in names}).groupby(oof.fold).mean()
    print("\nMAE by held-out fold:\n", fold_mae.round(2))
    s = oof.assign(covered=covered, width=width,
                   gp_error=(oof.TH - oof.Gaussian_process).abs()).groupby("SPECIES")
    print("\nGP by species:\n", s.agg(n=("TH", "size"), mae=("gp_error", "mean"),
          coverage=("covered", "mean"), mean_width=("width", "mean")).sort_values("n", ascending=False).round(3))
    q = oof.assign(covered=covered, err=(oof.TH-oof.Gaussian_process).abs())
    q["uncertainty_quartile"] = pd.qcut(q.GP_std, 4, labels=["Q1","Q2","Q3","Q4"])
    print("\nUncertainty quartiles:\n", q.groupby("uncertainty_quartile", observed=True)
          .agg(n=("TH","size"), mean_std=("GP_std","mean"), mae=("err","mean"),
               coverage=("covered","mean")).round(3))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, default=Path("."))
    parser.add_argument("--predictions", type=Path, default=None)
    args = parser.parse_args()
    df = load_data(args.data_dir)
    oof = evaluate(df, make_folds(df))
    summarize(oof)
    if args.predictions:
        oof.to_csv(args.predictions, index=False)


if __name__ == "__main__":
    main()
