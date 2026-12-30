# Used Car Price Prediction

A Streamlit app that estimates what a used car sells for in India. It is trained on about 19,800 Cars24 listings and shows a likely price range along with each estimate.

![The app estimating a car's price](docs/screenshot.jpg)

## Results

Measured on 3,934 listings the model never saw during training:

| | Average error | Typical (median) error | R² |
|---|---|---|---|
| Always guessing the median price | ₹3.80 lakh | 41.1% | -0.07 |
| **Gradient boosting (used in the app)** | **₹0.91 lakh** | **10.3%** | **0.93** |

The price range shown in the app contained the real price for 80% of these listings.

Six models were compared with five-fold cross-validation, from a simple linear regression to a random forest. The full comparison and charts are in the [notebook](notebooks/car_price_analysis.ipynb).

## What makes the evaluation fair

- **Hidden missing values:** some unknown values were stored as `0`, `5` or a column average. They are treated as missing.
- **No repeated cars across the split:** the same car is sometimes listed twice at different prices. All its listings stay on one side of the train/test split.
- **One final test:** models were chosen with cross-validation on the training listings, not on the test listings.
- **Sensible rules:** if everything else is equal, a newer car is never cheaper and higher kilometres never raise the price.

## Run it

```bash
pip install -r requirements.txt
streamlit run car_price_prediction.py
```

To retrain the model or run the tests:

```bash
pip install -r requirements-dev.txt
python train.py
python -m pytest
```

## Files

| File | Purpose |
|---|---|
| `car_price_prediction.py` | The Streamlit app |
| `car_model.py` | Data cleaning and features, shared by everything else |
| `train.py` | Compares the models, tests the best one and saves it |
| `notebooks/car_price_analysis.ipynb` | Data problems, model comparison and charts |
| `model/` | The saved model and its scores |
| `tests/` | Checks for the data, the model and the app |

## Limits

- Listings stop at 2021, so today's prices may be higher.
- The data has listing prices, not confirmed sale prices.
- Condition, service history, city and number of owners are not in the data.
- Electric cars, and brands with fewer than 20 listings such as Ferrari, are left out because there are too few to learn from.
- Errors are larger for expensive cars: about ₹5.3 lakh on average for cars above ₹20 lakh.

## Author

**Sneha** · [GitHub](https://github.com/sneha-4515) · [LinkedIn](https://www.linkedin.com/in/snehagoyaljain/)
