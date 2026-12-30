"""Compare models with cross-validation, test the best one once, then save it.

Run: python train.py
"""
import json

import joblib
import numpy as np
import sklearn
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import GroupKFold, GroupShuffleSplit, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler

from car_model import (CATEGORICAL, FEATURES, METRICS_PATH, MODEL_PATH, NUMERIC, TARGET,
                       listing_groups, load_data)

SEED = 42


def log_price(model):
    """Learn log(price), so errors count in percent instead of only on costly cars."""
    return TransformedTargetRegressor(model, func=np.log, inverse_func=np.exp)


def ordinal():
    return ColumnTransformer([
        ("cat", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=np.nan,
                               encoded_missing_value=np.nan, min_frequency=10), CATEGORICAL),
        ("num", "passthrough", NUMERIC),
    ])


def boosted(**kw):
    n = len(CATEGORICAL)
    # Newer cars never predict lower and higher odometer readings never predict higher.
    rules = [0] * n + [1, -1] + [0] * (len(NUMERIC) - 2)
    return log_price(make_pipeline(ordinal(), HistGradientBoostingRegressor(
        categorical_features=list(range(n)), monotonic_cst=rules, random_state=SEED, **kw)))


def candidates():
    one_hot = ColumnTransformer([
        ("cat", OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=10), CATEGORICAL),
        ("num", make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), NUMERIC),
    ])
    basic = ColumnTransformer([
        ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL[2:]),
        ("num", make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), NUMERIC),
    ])
    return {
        "Median price (baseline)": DummyRegressor(strategy="median"),
        "Linear regression, no brand": make_pipeline(basic, LinearRegression()),
        "Ridge on log price": log_price(make_pipeline(one_hot, Ridge())),
        "Random forest": log_price(make_pipeline(
            ordinal(), SimpleImputer(strategy="median"),
            RandomForestRegressor(200, min_samples_leaf=2, max_features=0.5, n_jobs=4, random_state=SEED))),
        "Gradient boosting": boosted(max_iter=300, learning_rate=0.08),
        "Gradient boosting, tuned": boosted(max_iter=800, learning_rate=0.04, max_leaf_nodes=23,
                                            min_samples_leaf=15, l2_regularization=1.0),
    }


def score(y, pred):
    y = np.asarray(y)
    return {
        "mae_lakh": round(float(mean_absolute_error(y, pred)), 3),
        "median_error_pct": round(float(np.median(np.abs(pred - y) / y) * 100), 1),
        "r2": round(float(r2_score(y, pred)), 3),
    }


def split(df):
    parts = GroupShuffleSplit(1, test_size=0.2, random_state=SEED).split(df, groups=listing_groups(df))
    return next(parts)


def main():
    df = load_data()
    train_idx, test_idx = split(df)
    train, test = df.iloc[train_idx], df.iloc[test_idx]
    groups = listing_groups(train)
    print(f"{len(df):,} listings: {len(train):,} to train, {len(test):,} to test")

    cv, oof = {}, {}
    for name, model in candidates().items():
        oof[name] = cross_val_predict(model, train[FEATURES], train[TARGET], groups=groups, cv=GroupKFold(5))
        cv[name] = score(train[TARGET], oof[name])
        print(f"{name:30} {cv[name]}")

    best = min(cv, key=lambda n: cv[n]["mae_lakh"])
    # How far real prices fall from estimates, measured on cars each fold had not seen.
    ratio = train[TARGET].to_numpy() / oof[best]
    low, high = np.quantile(ratio, [0.1, 0.9])

    model = candidates()[best].fit(train[FEATURES], train[TARGET])
    pred = model.predict(test[FEATURES])
    y = test[TARGET].to_numpy()
    baseline = np.full(len(y), train[TARGET].median())
    metrics = {
        "best_model": best,
        "rows": {"total": len(df), "train": len(train), "test": len(test)},
        "cross_validation": cv,
        "test": score(y, pred),
        "test_baseline": score(y, baseline),
        "range_low": round(float(low), 4),
        "range_high": round(float(high), 4),
        "test_range_coverage_pct": round(float(np.mean((y >= pred * low) & (y <= pred * high)) * 100), 1),
        "scikit_learn": sklearn.__version__,
    }
    MODEL_PATH.parent.mkdir(exist_ok=True)
    joblib.dump(model, MODEL_PATH, compress=3)
    METRICS_PATH.write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    print("\nBest:", best, "\nTest:", metrics["test"], "\nBaseline:", metrics["test_baseline"],
          "\n80% range covers", metrics["test_range_coverage_pct"], "% of test cars")


if __name__ == "__main__":
    main()
