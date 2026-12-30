"""Data cleaning and features shared by training, the app and the tests."""
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).parent
DATA_PATH = ROOT / "data" / "cars24-car-price.csv"
MODEL_PATH = ROOT / "model" / "car_price_model.joblib"
METRICS_PATH = ROOT / "model" / "metrics.json"

CATEGORICAL = ["brand", "model", "seller_type", "fuel_type", "transmission_type"]
NUMERIC = ["year", "km_driven", "mileage", "engine", "max_power", "seats"]
FEATURES = CATEGORICAL + NUMERIC
TARGET = "selling_price"  # lakh rupees

MAX_KM = 500_000
MIN_LISTINGS = 20  # brands with fewer cars (one Ferrari, say) can't be priced fairly
TWO_WORD_BRANDS = {"Land": "Land Rover"}


def split_name(full_name):
    """'Maruti Swift Dzire VDI' -> ('Maruti', 'Swift')."""
    words = full_name.split()
    brand, rest = words[0], words[1:]
    if brand in TWO_WORD_BRANDS:
        brand, rest = TWO_WORD_BRANDS[brand], words[2:]
    if brand.isupper() and brand not in {"BMW", "MG", "DC"}:
        brand = brand.title()
    return brand, rest[0] if rest else "Unknown"


def load_data(path=DATA_PATH):
    """Read the listings and remove rows and values that can't be right."""
    df = pd.read_csv(path).drop_duplicates()
    # Too few electric cars (14) to learn from, and a few impossible odometer readings.
    df = df[(df["fuel_type"] != "Electric") & (df["km_driven"] <= MAX_KM)].copy()
    # Unknown values were stored as 0, as 5.0 bhp or as the column average.
    df["mileage"] = df["mileage"].where(df["mileage"] > 0)
    df["max_power"] = df["max_power"].where(df["max_power"] > 5)
    whole = np.isclose(df["engine"], df["engine"].round())
    df["engine"] = df["engine"].where((df["engine"] > 0) & whole)
    df[["brand", "model"]] = [split_name(n) for n in df["full_name"]]
    df = df[df.groupby("brand")["brand"].transform("size") >= MIN_LISTINGS]
    return df.reset_index(drop=True)


def listing_groups(df):
    """Same number for listings of the same car, so they never straddle a split."""
    return df.groupby(["full_name", "year", "km_driven"], sort=False).ngroup().to_numpy()


def typical_specs(df, brand, model, fuel):
    """Median specs of similar listings, used to pre-fill the app."""
    same = df[(df["brand"] == brand) & (df["model"] == model) & (df["fuel_type"] == fuel)]
    specs = same[["mileage", "engine", "max_power", "seats"]].median()
    fallback = df[["mileage", "engine", "max_power", "seats"]].median()
    return specs.fillna(fallback).to_dict()


def format_price(lakh):
    """6.2 -> '₹6.20 lakh', 125 -> '₹1.25 crore'."""
    return f"₹{lakh / 100:.2f} crore" if lakh >= 100 else f"₹{lakh:.2f} lakh"
