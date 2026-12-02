# 🚕 NYC Taxi Trip Duration Predictor

A machine learning-powered web application that predicts NYC yellow taxi trip durations based on pickup and drop-off locations, departure date, and time.

**Live App:** https://nyctaxidurationpredictor.streamlit.app/

## Project Overview

This project uses historical New York City yellow taxi trip data to estimate travel durations and help travelers plan their trips. Users can select their pickup and drop-off zones, date, and time to receive an estimated travel duration, arrival time, and prediction range.

## Dataset

- **Source:** NYC Taxi and Limousine Commission (TLC) Yellow Taxi Trip Records
- **Location data:** NYC TLC Taxi Zone Lookup
- **Data preparation:** Cleaning, feature engineering, and categorical encoding

## Machine Learning Model

The application uses an XGBoost regression model trained to predict trip duration in minutes.

The model uses seven input features:

1. Pickup location ID
2. Drop-off location ID
3. Pickup hour
4. Day of the week
5. Weekend indicator
6. Rush-hour indicator
7. Time-of-day category

## Application Features

- Interactive pickup and drop-off location selection
- Customizable departure date and time
- Predicted travel duration and arrival time
- Estimated 80% prediction range based on historical model errors
- Optional technical details showing model inputs

## Technologies Used

- Python
- Pandas
- XGBoost
- Scikit-learn
- Streamlit

## Running Locally

Clone the repository and install the dependencies:

```bash
git clone https://github.com/rutvipatel1/nyc-taxi-predictor.git
cd nyc-taxi-predictor
pip install -r requirements.txt
```

Launch the application:

```bash
streamlit run app.py
```

## Limitations

Predictions are based on historical NYC taxi trip data rather than real-time traffic conditions. Actual trip durations may vary due to traffic, weather, road closures, and other unexpected factors.