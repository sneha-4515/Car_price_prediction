"""Streamlit app: estimate a used car's price. Run: streamlit run car_price_prediction.py"""
import json

import joblib
import pandas as pd
import streamlit as st

from car_model import (FEATURES, MAX_KM, METRICS_PATH, MODEL_PATH, format_price, load_data,
                       typical_specs)

st.set_page_config(page_title="Used Car Price Prediction", page_icon="🚗")


@st.cache_data
def get_data():
    return load_data()


@st.cache_resource
def get_model():
    return joblib.load(MODEL_PATH), json.loads(METRICS_PATH.read_text(encoding="utf-8"))


df = get_data()
model, metrics = get_model()
last_year = int(df["year"].max())

st.title("🚗 Used Car Price Prediction")
st.write(f"Estimates a used car's price in India from {len(df):,} Cars24 listings.")

left, right = st.columns(2)
brands = df["brand"].value_counts().index.tolist()
brand = left.selectbox("Brand", brands)
models = df.loc[df["brand"] == brand, "model"].value_counts().index.tolist()
car_model = right.selectbox("Model", models)
same_car = df[(df["brand"] == brand) & (df["model"] == car_model)]

fuel = left.selectbox("Fuel", same_car["fuel_type"].value_counts().index.tolist())
transmission = right.selectbox("Transmission", same_car["transmission_type"].value_counts().index.tolist())
year = left.slider("Year", int(df["year"].min()), last_year, int(same_car["year"].median()))
km = right.number_input("Kilometres driven", 0, MAX_KM, 50_000, step=5_000)
seller = left.selectbox("Seller", df["seller_type"].value_counts().index.tolist())

specs = typical_specs(df, brand, car_model, fuel)
key = f"{brand}-{car_model}-{fuel}"  # new car, new defaults
with st.expander("Specifications (filled in with typical values for this car)"):
    a, b = st.columns(2)
    mileage = a.number_input("Mileage (km per litre or kg)", 5.0, 40.0, min(max(specs["mileage"], 5.0), 40.0), key=f"m-{key}")
    engine = b.number_input("Engine (cc)", 500, 7000, int(max(specs["engine"], 500)), step=50, key=f"e-{key}")
    power = a.number_input("Maximum power (bhp)", 20.0, 650.0, max(specs["max_power"], 20.0), key=f"p-{key}")
    seats = b.number_input("Seats", 2, 14, int(specs["seats"]), key=f"s-{key}")

if st.button("Estimate price", type="primary"):
    car = pd.DataFrame([{
        "brand": brand, "model": car_model, "seller_type": seller, "fuel_type": fuel,
        "transmission_type": transmission, "year": year, "km_driven": km, "mileage": mileage,
        "engine": engine, "max_power": power, "seats": seats,
    }])[FEATURES]
    price = float(model.predict(car)[0])
    st.metric("Estimated price", format_price(price))
    st.write(f"Likely range: **{format_price(price * metrics['range_low'])}** to "
             f"**{format_price(price * metrics['range_high'])}**. In testing, about 8 in 10 real prices fell inside ranges like this.")
    if len(same_car) < 20:
        st.warning(f"Only {len(same_car)} listings of this model, so treat the estimate with care.")

st.caption(f"Listings go up to {last_year}, so today's prices may be higher. "
           f"Typical error on unseen cars: {metrics['test']['median_error_pct']:.0f}%.")
