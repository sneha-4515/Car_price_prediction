import pandas as pd
import streamlit as st
import pickle

cars_df = pd.read_csv("./cars24-car-price.csv")

st.write(
    """
     # Cars24 Used Car Price Prediction
    """
)
st.dataframe(cars_df.head())

kms = st.number_input("Enter the number of Kms driven")
engine = st.slider("Set the Engine Power", 500, 5000)
transmission_type = st.selectbox("Select the transmission type",
                                   ["Manual", "Automatic"])

fuel_type = st.selectbox("Select the fuel type",
                           ["Diesel", "Petrol", "CNG", "LPG", "Electric"])

#encode the categorical columns before sending to the model

encode_dict={
    "fuel_type": {'Diesel': 1, 'Petrol': 2, 'CNG': 3, 'LPG': 4, 'Electric': 5},
    "transmission_type": {'Manual': 1, 'Automatic': 2}
}

fuel_type_encoded = encode_dict['fuel_type'][fuel_type]
transmission_type_encoded = encode_dict['transmission_type'][transmission_type]

def model_predict (kms,fuel_type_encoded,transmission_type_encoded, engine):
    with open ("car_pred", 'rb') as file:
        reg_model= pickle.load(file)
        input_features=[[2018.0, 1, kms, fuel_type_encoded, transmission_type_encoded, 19.70, engine, 86.30, 4]]
        return reg_model.predict(input_features)

if st.button("Predict"):
    price= model_predict(kms,fuel_type_encoded,transmission_type_encoded, engine)
    st.text("Predicted Price of the car is:" + str(price))