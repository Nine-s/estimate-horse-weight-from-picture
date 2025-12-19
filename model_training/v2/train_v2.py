#!/usr/bin/env python3
"""
train.py (group-aware)

Trains and evaluates models from training_data.csv while preventing horse-identity leakage.

Key logic:
- Uses a "group" column (e.g., horse_slug) so the same horse never appears in both
  train and validation/test.
- Train/test split: GroupShuffleSplit (hold out entire horses)
- CV: GroupKFold (out-of-fold predictions by horse)

Expected input columns:
- y : target weight
- horse_id column (default: horse_slug) OR specify via --group_col
- row_index optional
- all remaining columns: numeric features

Outputs:
- <model>_predictions.csv : predicted vs true, with split labels, per image
- metrics_summary.csv
- <model>.joblib (fit on all data; note: evaluation is group-safe, but final fit uses all data)

Usage:
  python train.py --csv training_data.csv --outdir model_out --kfolds 5 --test_groups 0.2 --seed 42 --group_col horse_slug
"""

import argparse
import math
import os
from typing import Dict, List

import joblib
import numpy as np
import pandas as pd

from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import ElasticNet, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GroupKFold, GroupShuffleSplit, cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.base import BaseEstimator, TransformerMixin, clone


class NumericConverter(BaseEstimator, TransformerMixin):
    """Convert all columns to numeric (non-numeric -> NaN) while preserving a DataFrame."""
    def fit(self, X, y=None):
        return self

    def transform(self, X):
        X_df = pd.DataFrame(X).copy()
        X_df = X_df.apply(pd.to_numeric, errors="coerce")
        return X_df


class NaNColumnPruner(BaseEstimator, TransformerMixin):
    """Drop columns that are all-NaN or exceed a NaN fraction threshold.

    This is FIT on the training split / CV fold only to avoid preprocessing leakage.
    """
    def __init__(self, drop_nan_frac: float = 0.95):
        self.drop_nan_frac = drop_nan_frac
        self.keep_cols_: list[str] = []

    def fit(self, X, y=None):
        X_df = pd.DataFrame(X)
        nan_frac = X_df.isna().mean()
        keep = ~X_df.isna().all()
        if self.drop_nan_frac is not None and 0.0 < float(self.drop_nan_frac) < 1.0:
            keep = keep & (nan_frac <= float(self.drop_nan_frac))
        self.keep_cols_ = X_df.columns[keep].tolist()
        return self

    def transform(self, X):
        X_df = pd.DataFrame(X)
        missing = [c for c in self.keep_cols_ if c not in X_df.columns]
        if missing:
            # Should not happen in normal usage; fail loud rather than silently misalign.
            raise ValueError(f"Input is missing columns learned during fit: {missing[:10]}")
        return X_df[self.keep_cols_].copy()


class MissingnessIndicatorAdder(BaseEstimator, TransformerMixin):
    """Append binary missingness indicators for each input column."""
    def __init__(self, prefix: str = "isna_"):
        self.prefix = prefix
        self.cols_: list[str] = []

    def fit(self, X, y=None):
        X_df = pd.DataFrame(X)
        self.cols_ = X_df.columns.tolist()
        return self

    def transform(self, X):
        X_df = pd.DataFrame(X).copy()
        # Ensure column order matches fit
        X_df = X_df[self.cols_]
        ind = X_df.isna().astype(float)
        ind.columns = [f"{self.prefix}{c}" for c in self.cols_]
        return pd.concat([X_df, ind], axis=1)



def rmse(y_true, y_pred) -> float:
    return float(math.sqrt(mean_squared_error(y_true, y_pred)))


def compute_metrics(y_true, y_pred) -> Dict[str, float]:
    return {
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "rmse": rmse(y_true, y_pred),
        "r2": float(r2_score(y_true, y_pred)),
    }

def compute_group_metrics(y_true, y_pred, groups) -> Dict[str, float]:
    """Compute metrics after aggregating predictions/targets per group.

    This answers: "How wrong am I per horse on average?" rather than per-row.
    """
    dfm = pd.DataFrame({"y_true": y_true, "y_pred": y_pred, "group": groups})
    agg = dfm.groupby("group", as_index=False).mean(numeric_only=True)
    return compute_metrics(agg["y_true"].values, agg["y_pred"].values)





def groupkfold_oof_with_fold_details(model: Pipeline, X: pd.DataFrame, y: np.ndarray, groups: np.ndarray, cv: GroupKFold):
    """Compute out-of-fold predictions while also returning per-fold prediction details.

    Returns
    -------
    oof_pred : np.ndarray
        Out-of-fold predictions aligned to rows in X.
    fold_pred_df : pd.DataFrame
        Per-row predictions for each fold with fold_id, group_id, y_true, y_pred.
    fold_metrics_df : pd.DataFrame
        Per-fold metrics on held-out rows (per-row) and held-out groups (per-horse).
    """
    n = len(y)
    oof = np.full(n, np.nan, dtype=float)
    rows = []
    fold_metrics_rows = []
    for fold_id, (tr_idx, te_idx) in enumerate(cv.split(X, y, groups)):
        m = clone(model)
        X_tr, y_tr = X.iloc[tr_idx], y[tr_idx]
        X_te, y_te = X.iloc[te_idx], y[te_idx]
        g_te = groups[te_idx]

        m.fit(X_tr, y_tr)
        p = m.predict(X_te).astype(float)

        oof[te_idx] = p

        df_fold = pd.DataFrame({
            "fold_id": fold_id,
            "row_index": X_te.index.to_numpy(),
            "group_id": g_te,
            "y_true": y_te,
            "y_pred": p,
        })
        rows.append(df_fold)

        # Fold metrics
        met_row = compute_metrics(y_te, p)
        met_grp = compute_group_metrics(y_te, p, g_te)
        fold_metrics_rows.append({
            "fold_id": fold_id,
            "n_rows": len(te_idx),
            "n_groups": len(pd.unique(g_te)),
            "groups": ",".join(map(str, pd.unique(g_te))),
            "mae": met_row["mae"],
            "rmse": met_row["rmse"],
            "r2": met_row["r2"],
            "mae_per_horse": met_grp["mae"],
            "rmse_per_horse": met_grp["rmse"],
            "r2_per_horse": met_grp["r2"],
        })

    fold_pred_df = pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()
    fold_metrics_df = pd.DataFrame(fold_metrics_rows)
    return oof, fold_pred_df, fold_metrics_df


def save_repeated_holdout_predictions_csv(out_path: str, records: list[dict]) -> None:
    """Save per-repeat hold-out predictions.

    Each row corresponds to a single sample that was in the test set for a given repeat.
    """
    if not records:
        return
    df = pd.DataFrame.from_records(records)
    df.to_csv(out_path, index=False)


def save_predictions_csv(
    out_path: str,
    y: pd.Series,
    row_index: np.ndarray,
    groups: np.ndarray,
    train_mask: np.ndarray,
    test_mask: np.ndarray,
    pred_train_fit_full: np.ndarray,
    pred_test_full: np.ndarray,
    pred_cv_oof: np.ndarray,
    cv_name: str,
) -> None:
    df_out = pd.DataFrame({
        "row_index": row_index,
        "group_id": groups,
        "y_true": y.to_numpy(dtype=float),
    })

    split = np.array(["train"] * len(y), dtype=object)
    split[test_mask] = "test"
    df_out["group_train_test_split"] = split

    df_out["y_pred_train_fit"] = pred_train_fit_full
    df_out["y_pred_test"] = pred_test_full
    df_out[f"y_pred_{cv_name}_oof"] = pred_cv_oof

    df_out.to_csv(out_path, index=False)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", required=True, type=str, help="training_data.csv produced by feature_engineering.py")
    ap.add_argument("--outdir", type=str, default="model_out", help="Output directory")

    ap.add_argument("--group_col", type=str, default="horse_slug",
                    help="Column used to group images by horse (prevents leakage).")
    ap.add_argument("--test_groups", type=float, default=0.2,
                    help="Fraction of unique horses to hold out as test set (group-aware).")
    ap.add_argument("--kfolds", type=int, default=5, help="Number of GroupKFold folds.")
    ap.add_argument("--seed", type=int, default=42, help="Random seed for group split.")
    ap.add_argument("--repeats", type=int, default=20,
                    help="Number of repeated group hold-out splits to estimate variability (0 to disable).")
    ap.add_argument("--drop_nan_frac", type=float, default=0.95,
                    help="Drop feature columns with NaN fraction greater than this (set 1.0 to disable).")
    args = ap.parse_args()

    os.makedirs(args.outdir, exist_ok=True)

    df = pd.read_csv(args.csv)

    if "y" not in df.columns:
        raise ValueError("Expected a 'y' column in training_data.csv.")

    if args.group_col not in df.columns:
        raise ValueError(
            f"Expected group column '{args.group_col}' in training_data.csv. "
            f"Add it in feature_engineering.py (e.g., pass through horse_slug/horse_name)."
        )

    # Row index passthrough (optional)
    row_index = df["row_index"].to_numpy() if "row_index" in df.columns else np.arange(len(df), dtype=int)

    y = pd.to_numeric(df["y"], errors="coerce")
    if y.isna().any():
        raise ValueError("Found NaNs in target 'y'. Check feature engineering output.")

    groups = df[args.group_col].astype(str).to_numpy()

    # Features: drop target + ids
    drop_cols = {"y", "row_index", args.group_col}
    feature_cols_raw: List[str] = [c for c in df.columns if c not in drop_cols]
    X = df[feature_cols_raw]
    # Feature cleaning/pruning is performed inside each model pipeline (fit on train only)
    if X.shape[1] == 0:
        raise ValueError("No feature columns found after dropping metadata columns.")

    feature_cols: List[str] = list(X.columns)
    print(f"Using {len(feature_cols)} feature columns after cleaning.")

    # Group-aware train/test split: hold out whole horses
    unique_groups = np.unique(groups)
    print(f"Samples: {len(df)}  |  Unique horses (groups): {len(unique_groups)}")

    if len(unique_groups) < 3:
        raise ValueError("Need at least 3 unique horses to do group-aware evaluation.")

    gss = GroupShuffleSplit(n_splits=1, test_size=args.test_groups, random_state=args.seed)
    train_idx, test_idx = next(gss.split(X, y, groups=groups))

    train_mask = np.zeros(len(df), dtype=bool)
    test_mask = np.zeros(len(df), dtype=bool)
    train_mask[train_idx] = True
    test_mask[test_idx] = True

    X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
    y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]

    train_groups = np.unique(groups[train_idx])
    test_groups = np.unique(groups[test_idx])
    print(f"Train horses: {len(train_groups)} | Test horses: {len(test_groups)}")
    print(f"Leak check (should be 0): {len(set(train_groups).intersection(set(test_groups)))}")

    # GroupKFold CV across ALL data
    if args.kfolds < 2:
        raise ValueError("--kfolds must be >= 2.")
    if args.kfolds > len(unique_groups):
        raise ValueError(f"--kfolds ({args.kfolds}) cannot exceed number of unique horses ({len(unique_groups)}).")

    gkf = GroupKFold(n_splits=args.kfolds)
    cv_name = f"groupkfold{args.kfolds}"

    # Models
    models: Dict[str, Pipeline] = {
        "ridge": Pipeline([
            ("to_numeric", NumericConverter()),
            ("prune", NaNColumnPruner(drop_nan_frac=args.drop_nan_frac)),
            ("missing", MissingnessIndicatorAdder()),
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler(with_mean=True, with_std=True)),
            ("model", Ridge(alpha=10.0, random_state=0)),
        ]),
        "elasticnet": Pipeline([
            ("to_numeric", NumericConverter()),
            ("prune", NaNColumnPruner(drop_nan_frac=args.drop_nan_frac)),
            ("missing", MissingnessIndicatorAdder()),
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler(with_mean=True, with_std=True)),
            ("model", ElasticNet(alpha=0.05, l1_ratio=0.2, random_state=0, max_iter=20000)),
        ]),
        "random_forest": Pipeline([
            ("to_numeric", NumericConverter()),
            ("prune", NaNColumnPruner(drop_nan_frac=args.drop_nan_frac)),
            ("missing", MissingnessIndicatorAdder()),
            ("imputer", SimpleImputer(strategy="median")),
            ("model", RandomForestRegressor(
                n_estimators=500,
                max_depth=6,
                min_samples_leaf=2,
                random_state=0,
            )),
        ]),
        "gbr": Pipeline([
            ("to_numeric", NumericConverter()),
            ("prune", NaNColumnPruner(drop_nan_frac=args.drop_nan_frac)),
            ("missing", MissingnessIndicatorAdder()),
            ("imputer", SimpleImputer(strategy="median")),
            ("model", GradientBoostingRegressor(
                n_estimators=500,
                learning_rate=0.03,
                max_depth=2,
                random_state=0,
            )),
        ]),
    }

    metrics_rows = []

    for name, model in models.items():
        print(f"\n=== {name} (group-safe) ===")

        # Fit on TRAIN GROUPS only
        model.fit(X_train, y_train)
        pred_train_fit = model.predict(X_train)
        pred_test = model.predict(X_test)

        train_metrics = compute_metrics(y_train, pred_train_fit)
        test_metrics = compute_metrics(y_test, pred_test)

        train_group_metrics = compute_group_metrics(y_train, pred_train_fit, groups[train_idx])
        test_group_metrics = compute_group_metrics(y_test, pred_test, groups[test_idx])

        # Out-of-fold predictions by horse (group-aware CV) + fold-level reporting
        pred_cv_oof, cv_fold_pred_df, cv_fold_metrics_df = groupkfold_oof_with_fold_details(
            model=model, X=X, y=y, groups=groups, cv=gkf
        )
        cv_metrics = compute_metrics(y, pred_cv_oof)
        cv_group_metrics = compute_group_metrics(y, pred_cv_oof, groups)

        # Persist fold-level predictions and metrics (useful for LOHO analysis)
        cv_fold_pred_path = os.path.join(args.outdir, f"{name}_cv_fold_predictions.csv")
        cv_fold_metrics_path = os.path.join(args.outdir, f"{name}_cv_fold_metrics.csv")
        cv_fold_pred_df.to_csv(cv_fold_pred_path, index=False)
        cv_fold_metrics_df.to_csv(cv_fold_metrics_path, index=False)

        # Print a compact fold summary (one line per held-out horse/fold)
        print(f"{cv_name} fold breakdown saved to: {cv_fold_pred_path}")
        print(f"{cv_name} fold metrics saved to:   {cv_fold_metrics_path}")
        if not cv_fold_metrics_df.empty:
            # Show worst folds first (highest MAE per horse)
            _show = cv_fold_metrics_df.sort_values("mae_per_horse", ascending=False)
            print("Worst CV folds (by MAE per horse):")
            for _, r in _show.head(min(5, len(_show))).iterrows():
                print(f"  fold={int(r['fold_id'])} groups=[{r['groups']}]  mae_per_horse={r['mae_per_horse']:.3f}  rmse_per_horse={r['rmse_per_horse']:.3f}")
        # Repeated group hold-out evaluation to quantify variability
        repeated = []
        repeated_group = []
        repeated_pred_records = []
        if args.repeats and args.repeats > 0:
            for r in range(int(args.repeats)):
                gss_r = GroupShuffleSplit(
                    n_splits=1,
                    test_size=args.test_groups,
                    random_state=int(args.seed) + r,
                )
                tr_idx_r, te_idx_r = next(gss_r.split(X, y, groups=groups))
                mdl_r = clone(model)
                mdl_r.fit(X.iloc[tr_idx_r], y[tr_idx_r])
                pred_te_r = mdl_r.predict(X.iloc[te_idx_r]).astype(float)

                # Store per-sample repeated-holdout predictions for later analysis
                for _j, _idx in enumerate(te_idx_r):
                    repeated_pred_records.append({
                        "model": name,
                        "repeat_id": int(r),
                        "split_seed": int(args.seed) + int(r),
                        "row_index": int(row_index[_idx]),
                        "group_id": str(groups[_idx]),
                        "y_true": float(y[_idx]),
                        "y_pred": float(pred_te_r[_j]),
                    })

                repeated.append(compute_metrics(y[te_idx_r], pred_te_r))
                repeated_group.append(compute_group_metrics(y[te_idx_r], pred_te_r, groups[te_idx_r]))


            # Save repeated hold-out predictions (one row per test-sample per repeat)
            rep_pred_path = os.path.join(args.outdir, f"{name}_repeated_holdout_predictions.csv")
            save_repeated_holdout_predictions_csv(rep_pred_path, repeated_pred_records)
            if repeated_pred_records:
                print(f"Repeated hold-out predictions saved to: {rep_pred_path}")

        def summarize(metric_list, key: str):
            vals = [d[key] for d in metric_list] if metric_list else []
            if not vals:
                return (np.nan, np.nan)
            return (float(np.mean(vals)), float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0)

        rep_mae_mean, rep_mae_std = summarize(repeated, "mae")
        rep_rmse_mean, rep_rmse_std = summarize(repeated, "rmse")
        rep_r2_mean, rep_r2_std = summarize(repeated, "r2")

        repg_mae_mean, repg_mae_std = summarize(repeated_group, "mae")
        repg_rmse_mean, repg_rmse_std = summarize(repeated_group, "rmse")
        repg_r2_mean, repg_r2_std = summarize(repeated_group, "r2")

        print("Train metrics (per-row):", train_metrics)
        print("Train metrics (per-horse):", train_group_metrics)
        print("Test  metrics (per-row, unseen horses):", test_metrics)
        print("Test  metrics (per-horse, unseen horses):", test_group_metrics)
        print(f"{cv_name.upper()} OOF metrics (per-row):", cv_metrics)
        print(f"{cv_name.upper()} OOF metrics (per-horse):", cv_group_metrics)

        if args.repeats and args.repeats > 0:
            print(f"Repeated hold-out over {args.repeats} splits (per-row):",
                  {"mae_mean": rep_mae_mean, "mae_std": rep_mae_std,
                   "rmse_mean": rep_rmse_mean, "rmse_std": rep_rmse_std,
                   "r2_mean": rep_r2_mean, "r2_std": rep_r2_std})
            print(f"Repeated hold-out over {args.repeats} splits (per-horse):",
                  {"mae_mean": repg_mae_mean, "mae_std": repg_mae_std,
                   "rmse_mean": repg_rmse_mean, "rmse_std": repg_rmse_std,
                   "r2_mean": repg_r2_mean, "r2_std": repg_r2_std})

        # Align predictions to full length for CSV
        pred_train_fit_full = np.full(len(df), np.nan, dtype=float)
        pred_train_fit_full[train_idx] = pred_train_fit

        pred_test_full = np.full(len(df), np.nan, dtype=float)
        pred_test_full[test_idx] = pred_test

        pred_path = os.path.join(args.outdir, f"{name}_predictions.csv")
        save_predictions_csv(
            out_path=pred_path,
            y=y,
            row_index=row_index,
            groups=groups,
            train_mask=train_mask,
            test_mask=test_mask,
            pred_train_fit_full=pred_train_fit_full,
            pred_test_full=pred_test_full,
            pred_cv_oof=pred_cv_oof,
            cv_name=cv_name,
        )
        print(f"Saved: {pred_path}")

        # Fit final model on ALL data (for later inference)
        model.fit(X, y)
        joblib.dump(
            {
                "model": model,
                "feature_cols": feature_cols,
                "group_col": args.group_col,
                "kfolds": args.kfolds,
                "seed": args.seed,
                "drop_nan_frac": args.drop_nan_frac,
            },
            os.path.join(args.outdir, f"{name}.joblib"),
        )

        metrics_rows.append({
            "model": name,
            "n_features": len(feature_cols),
            "n_samples": len(df),
            "n_unique_horses": len(unique_groups),

            # Single hold-out split (seeded)
            "train_mae": train_metrics["mae"],
            "train_rmse": train_metrics["rmse"],
            "train_r2": train_metrics["r2"],
            "train_mae_per_horse": train_group_metrics["mae"],
            "train_rmse_per_horse": train_group_metrics["rmse"],
            "train_r2_per_horse": train_group_metrics["r2"],

            "test_mae": test_metrics["mae"],
            "test_rmse": test_metrics["rmse"],
            "test_r2": test_metrics["r2"],
            "test_mae_per_horse": test_group_metrics["mae"],
            "test_rmse_per_horse": test_group_metrics["rmse"],
            "test_r2_per_horse": test_group_metrics["r2"],

            # GroupKFold out-of-fold
            f"{cv_name}_oof_mae": cv_metrics["mae"],
            f"{cv_name}_oof_rmse": cv_metrics["rmse"],
            f"{cv_name}_oof_r2": cv_metrics["r2"],
            f"{cv_name}_oof_mae_per_horse": cv_group_metrics["mae"],
            f"{cv_name}_oof_rmse_per_horse": cv_group_metrics["rmse"],
            f"{cv_name}_oof_r2_per_horse": cv_group_metrics["r2"],

            # Repeated hold-out summary (means/stds across splits)
            "repeated_splits": int(args.repeats) if args.repeats else 0,
            "repeated_test_mae_mean": rep_mae_mean,
            "repeated_test_mae_std": rep_mae_std,
            "repeated_test_rmse_mean": rep_rmse_mean,
            "repeated_test_rmse_std": rep_rmse_std,
            "repeated_test_r2_mean": rep_r2_mean,
            "repeated_test_r2_std": rep_r2_std,

            "repeated_test_mae_per_horse_mean": repg_mae_mean,
            "repeated_test_mae_per_horse_std": repg_mae_std,
            "repeated_test_rmse_per_horse_mean": repg_rmse_mean,
            "repeated_test_rmse_per_horse_std": repg_rmse_std,
            "repeated_test_r2_per_horse_mean": repg_r2_mean,
            "repeated_test_r2_per_horse_std": repg_r2_std,
        })

    metrics_df = pd.DataFrame(metrics_rows).sort_values(by=f"{cv_name}_oof_mae", ascending=True)
    metrics_path = os.path.join(args.outdir, "metrics_summary.csv")
    metrics_df.to_csv(metrics_path, index=False)
    print(f"\nSaved metrics summary: {metrics_path}")
    print("\nDone.")


if __name__ == "__main__":
    main()