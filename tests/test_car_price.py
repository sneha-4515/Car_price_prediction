import json
import sys
from pathlib import Path

import joblib
import pandas as pd
import pytest

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))

from streamlit.testing.v1 import AppTest  # noqa: E402

from car_model import (FEATURES, METRICS_PATH, MODEL_PATH, format_price, listing_groups, load_data,  # noqa: E402
                       split_name, typical_specs)
from train import split  # noqa: E402


@pytest.fixture(scope="module")
def df():
    return load_data()


@pytest.fixture(scope="module")
def model():
    return joblib.load(MODEL_PATH)


def price(regressor, **changes):
    car = dict(brand="Maruti", model="Swift", seller_type="Dealer", fuel_type="Petrol",
               transmission_type="Manual", year=2016, km_driven=50_000, mileage=20.4,
               engine=1197, max_power=81.8, seats=5)
    return float(regressor.predict(pd.DataFrame([{**car, **changes}])[FEATURES])[0])


@pytest.mark.parametrize("name, expected", [
    ("Maruti Swift Dzire VDI", ("Maruti", "Swift")),
    ("Land Rover Discovery Sport", ("Land Rover", "Discovery")),
    ("ISUZU D-Max", ("Isuzu", "D-Max")),
    ("BMW 3 Series", ("BMW", "3")),
])
def test_split_name(name, expected):
    assert split_name(name) == expected


def test_cleaning_removes_placeholder_values(df):
    assert not (df["mileage"] == 0).any() and not (df["max_power"] == 5).any()
    assert (df["engine"].dropna() % 1 == 0).all()
    assert df["km_driven"].max() <= 500_000
    assert df["brand"].value_counts().min() >= 20


def test_same_car_is_never_in_both_train_and_test(df):
    groups = listing_groups(df)
    train, test = split(df)
    assert not set(groups[train]) & set(groups[test])


def test_newer_car_costs_more_and_higher_km_costs_less(model):
    assert price(model, year=2010) < price(model, year=2015) < price(model, year=2020)
    assert price(model, km_driven=10_000) >= price(model, km_driven=100_000) >= price(model, km_driven=250_000)


def test_brand_matters(model):
    assert price(model, brand="BMW", model="3") > price(model)


def test_prices_are_always_positive(model, df):
    assert (model.predict(df[FEATURES]) > 0).all()


def test_saved_scores_beat_the_baseline():
    m = json.loads(METRICS_PATH.read_text(encoding="utf-8"))
    assert m["test"]["mae_lakh"] < m["test_baseline"]["mae_lakh"] / 2


def test_format_price():
    assert format_price(6.2) == "₹6.20 lakh"
    assert format_price(125) == "₹1.25 crore"


def test_typical_specs_never_missing(df):
    for (b, m, f), _ in df.groupby(["brand", "model", "fuel_type"]):
        assert all(pd.notna(v) for v in typical_specs(df, b, m, f).values())


def test_app_gives_a_price():
    app = AppTest.from_file(str(ROOT / "car_price_prediction.py"), default_timeout=60).run()
    app.button[0].click().run()
    assert not app.exception
    assert app.metric[0].value.startswith("₹")


def test_app_works_for_every_brand():
    app = AppTest.from_file(str(ROOT / "car_price_prediction.py"), default_timeout=60).run()
    for brand in app.selectbox[0].options:
        app.selectbox[0].set_value(brand).run()
        app.button[0].click().run()
        assert not app.exception, brand
