import streamlit as st
import pandas as pd
import xgboost as xgb

# Temporarily display the XGBoost version for debugging
st.sidebar.write("XGBoost version:", xgb.__version__)

from datetime import datetime, timedelta

# --------------------------------------------------
# PAGE CONFIGURATION
# --------------------------------------------------

# Set the browser tab title, icon, and page layout
# The wide layout gives more space for the input fields and results
st.set_page_config(
    page_title="NYC Taxi Trip Duration Predictor",
    page_icon="🚕",
    layout="wide"
)

# --------------------------------------------------
# CUSTOM APP STYLING
# --------------------------------------------------

# Use custom CSS to create a cream background and yellow buttons
# This gives the app a consistent NYC taxi-inspired appearance
st.markdown("""
<style>
.stApp {
    background-color: #FFFDF5;
}
h1, h2, h3 {
    color: #171717;
}
.stButton > button[kind="primary"] {
    background-color: #FFC72C;
    color: #000000;
    border: none;
    border-radius: 12px;
    padding: 0.7rem 1.5rem;
    font-weight: 600;
}
.stButton > button[kind="primary"]:hover {
    background-color: #F2B900;
    color: #000000;
}
div[data-testid="stMetricValue"] {
    font-size: 2.4rem;
}
</style>
""", unsafe_allow_html=True)

# --------------------------------------------------
# LOAD THE TRAINED MACHINE LEARNING MODEL
# --------------------------------------------------

# Load the XGBoost model that was trained in Google Colab
# The JSON file contains the trained model's learned parameters
# Caching prevents Streamlit from reloading the model on every interaction
@st.cache_resource
def load_model():
    model = xgb.XGBRegressor(enable_categorical=True)
    model.load_model("xgb_model.json")
    return model

# Store the loaded model so it can generate predictions
model = load_model()

# --------------------------------------------------
# LOAD THE PREDICTION RANGE TABLE
# --------------------------------------------------

# Load the CSV containing historical prediction error percentiles
# The table is used to estimate an 80% prediction range
# Setting bucket as the index makes it easier to find the correct row
@st.cache_data
def load_range_table():
    return pd.read_csv("range_table.csv").set_index("bucket")

range_table = load_range_table()

# --------------------------------------------------
# LOAD NYC TAXI ZONE INFORMATION
# --------------------------------------------------

# Load the official NYC Taxi and Limousine Commission zone lookup
# The file connects readable neighborhood names to numeric location IDs
@st.cache_data
def load_locations():
    zones = pd.read_csv("taxi_zone_lookup.csv")

    # Remove unknown locations because they are not useful to travelers
    zones = zones[zones["Borough"] != "Unknown"].copy()

    # Remove rows with missing borough or zone information
    zones = zones.dropna(subset=["Borough", "Zone"])

    # Combine borough and neighborhood into a readable location name
    # Example: "Queens - JFK Airport"
    zones["display_name"] = (
        zones["Borough"].astype(str) + " - " +
        zones["Zone"].astype(str)
    )

    # Create a dictionary that maps location names to numeric IDs
    # Example: "Queens - JFK Airport" maps to 132
    location_map = dict(zip(zones["display_name"], zones["LocationID"]))

    # Sort the names alphabetically for the dropdown menus
    return sorted(location_map.keys()), location_map

# Store the location names and their corresponding IDs
locations, location_map = load_locations()

# --------------------------------------------------
# APP HEADER
# --------------------------------------------------

# Display the title and a short description of the app
st.title("🚕 NYC Taxi Trip Duration Predictor", anchor=False)

st.write(
    "Planning a taxi ride in New York City? "
    "Select your trip details to estimate how long your ride will take."
)

# Add a divider between the introduction and trip inputs
st.divider()

# --------------------------------------------------
# USER INPUTS
# --------------------------------------------------

st.subheader("📍 Plan Your Trip", anchor=False)

# Organize the input fields into two columns
# The left column contains pickup location and date
# The right column contains drop-off location and time
col1, col2 = st.columns(2)

with col1:
    # Let the user select a pickup neighborhood
    pickup = st.selectbox("Pickup Location", locations)

    # Let the user choose the date of their trip
    # The default date is today's date
    pickup_date = st.date_input("Pickup Date", datetime.today())

with col2:
    # Let the user select a destination
    # Use a different default index from the pickup dropdown
    dropoff = st.selectbox("Drop-off Location", locations, index=2)

    # Let the user select their expected pickup time
    # The default is the current time without seconds
    pickup_time = st.time_input(
        "Pickup Time",
        datetime.now().time().replace(second=0, microsecond=0)
    )

# --------------------------------------------------
# CONVERT LOCATION NAMES TO MODEL INPUTS
# --------------------------------------------------

# The model uses numeric TLC location IDs rather than neighborhood names
# Convert the selected pickup and drop-off locations into their IDs
pickup_id = int(location_map[pickup])
dropoff_id = int(location_map[dropoff])

# --------------------------------------------------
# FEATURE ENGINEERING
# --------------------------------------------------

# Extract the hour from the selected pickup time
# Example: 8:30 AM becomes 8
hour = pickup_time.hour

# Convert the pickup date into a day-of-week number
# Monday = 0, Tuesday = 1, ..., Sunday = 6
pickup_day_of_week = pickup_date.weekday()

# Identify whether the trip takes place on a weekend
# Saturday and Sunday are coded as 1, otherwise 0
is_weekend = int(pickup_day_of_week >= 5)

# Identify weekday rush-hour trips
# Morning rush hour: 7 AM through 9:59 AM
# Evening rush hour: 4 PM through 6:59 PM
# Weekend trips are not classified as rush hour
is_rush_hour = int(
    pickup_day_of_week < 5 and
    (7 <= hour <= 9 or 16 <= hour <= 18)
)

# Categorize the pickup hour into a general time-of-day period
# These categories match the model's expected input values
if hour <= 5:
    time_of_day = "overnight"
elif hour <= 11:
    time_of_day = "morning"
elif hour <= 16:
    time_of_day = "afternoon"
elif hour <= 20:
    time_of_day = "evening"
else:
    time_of_day = "late_night"

# --------------------------------------------------
# PREPARE THE MODEL INPUT DATAFRAME
# --------------------------------------------------

# Create a one-row DataFrame containing the seven model features
# The column names and order must match the trained XGBoost model
input_data = pd.DataFrame({
    "PULocationID": [pickup_id],
    "DOLocationID": [dropoff_id],
    "hour": [hour],
    "pickup_day_of_week": [pickup_day_of_week],
    "is_weekend": [is_weekend],
    "is_rush_hour": [is_rush_hour],
    "time_of_day": [time_of_day]
})

# Convert location IDs into categorical features
# XGBoost was trained to treat these IDs as categories, not continuous numbers
for col in ["PULocationID", "DOLocationID"]:
    input_data[col] = pd.Categorical(
        input_data[col],
        categories=range(1, 264)
    )

# Convert time_of_day into a categorical feature
# Explicitly defining categories keeps the encoding consistent
input_data["time_of_day"] = pd.Categorical(
    input_data["time_of_day"],
    categories=[
        "overnight", "morning", "afternoon",
        "evening", "late_night"
    ]
)

# Add a little spacing before the prediction button
st.write("")

# --------------------------------------------------
# GENERATE THE TRIP PREDICTION
# --------------------------------------------------

# Only run the prediction when the user clicks the button
if st.button("Predict Trip Duration", type="primary"):

    # Prevent the user from choosing the same pickup and drop-off location
    if pickup == dropoff:
        st.error("Please select different pickup and drop-off locations.")

    else:
        # Pass the seven input features into the trained XGBoost model
        # The model returns an estimated trip duration in minutes
        predicted_minutes = float(model.predict(input_data)[0])

        # Prevent negative predictions from appearing in the interface
        predicted_minutes = max(0, predicted_minutes)

        # --------------------------------------------------
        # DETERMINE THE PREDICTION RANGE
        # --------------------------------------------------

        # Assign the prediction to a duration bucket
        # Each bucket has different historical error percentiles
        if predicted_minutes < 5:
            bucket = "<5"
        elif predicted_minutes < 10:
            bucket = "5-10"
        elif predicted_minutes < 15:
            bucket = "10-15"
        elif predicted_minutes < 20:
            bucket = "15-20"
        elif predicted_minutes < 30:
            bucket = "20-30"
        elif predicted_minutes < 45:
            bucket = "30-45"
        else:
            bucket = "45+"

        # Retrieve the 10th and 90th percentile errors for this bucket
        range_row = range_table.loc[bucket]

        # Convert the error percentiles into a possible duration range
        # Residuals are defined as actual duration minus predicted duration
        # Subtracting the stored residual values follows the Colab range method
        lower_minutes = max(
            1, predicted_minutes - float(range_row["p90"])
        )

        upper_minutes = max(
            lower_minutes, predicted_minutes - float(range_row["p10"])
        )

        # --------------------------------------------------
        # CALCULATE THE ESTIMATED ARRIVAL TIME
        # --------------------------------------------------

        # Combine the selected pickup date and time into one datetime
        pickup_datetime = datetime.combine(pickup_date, pickup_time)

        # Add the predicted travel duration to calculate drop-off time
        dropoff_datetime = pickup_datetime + timedelta(
            minutes=predicted_minutes
        )

        # --------------------------------------------------
        # DISPLAY THE PREDICTION RESULTS
        # --------------------------------------------------

        st.divider()
        st.subheader("🚕 Your Trip Estimate", anchor=False)

        # Display travel duration and arrival time side by side
        result_col1, result_col2 = st.columns(2)

        with result_col1:
            # Show the estimated duration rounded to the nearest minute
            st.metric(
                "Estimated Travel Time",
                f"{predicted_minutes:.0f} min"
            )

        with result_col2:
            # Show the estimated arrival time in 12-hour format
            st.metric(
                "Estimated Arrival",
                dropoff_datetime.strftime("%I:%M %p")
            )

        # Display the possible travel-time range below the main results
        st.write(
            f"🕒 **Possible Travel Time:** "
            f"{lower_minutes:.0f}–{upper_minutes:.0f} minutes"
        )

        # Briefly explain what the prediction range represents
        st.caption(
            "80% estimated prediction range based on historical model errors."
        )

        # --------------------------------------------------
        # DISPLAY A COMPACT TRIP SUMMARY
        # --------------------------------------------------

        st.divider()
        st.subheader("Trip Summary", anchor=False)

        # Show the user's selected pickup and drop-off locations
        st.write(f"📍 **From:** {pickup}")
        st.write(f"🏁 **To:** {dropoff}")

        # Show the selected pickup date and time together
        st.write(
            f"📅 **Departure:** "
            f"{pickup_datetime.strftime('%B %d, %Y at %I:%M %p')}"
        )

        # Explain that predictions do not use real-time traffic information
        st.caption(
            "Predictions use historical NYC taxi data, not live traffic. "
            "Actual travel times may vary."
        )

        # --------------------------------------------------
        # OPTIONAL TECHNICAL DETAILS
        # --------------------------------------------------

        # Keep technical information hidden unless the user expands it
        # This makes the app simpler for everyday travelers
        # while still allowing instructors to inspect the model inputs
        with st.expander("🔍 Technical Details"):

            # Identify the machine learning model used
            st.write("Model: XGBoost Regression")

            # Display the exact seven features passed into the model
            st.write("Features used for this prediction:")
            st.dataframe(input_data, use_container_width=True)