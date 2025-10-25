import yfinance as yf
import streamlit as st
st.header("Stock Market Analysis Website", divider="gray")
ticker_symbol="MPHASIS.NS"

dat = yf.Ticker(ticker_symbol)
ticker_df= dat.history(period='1mo')

st.dataframe(ticker_df)

title = st.selectbox(
    "Select your category to show",
    ("Open", "Close", "Volume"),
)
st.write("Showing Data for:",title)
st.line_chart(ticker_df)




