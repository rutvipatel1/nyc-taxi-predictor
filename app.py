
import streamlit as st
import pandas as pd
import xgboost as xgb
from datetime import datetime, timedelta

# --------------------------------------------------
# PAGE CONFIGURATION
# --------------------------------------------------

# Set the browser tab title, icon, and layout
# A wide layout gives the input fields and results more space
st.set_page_config(
    page_title="NYC Taxi Trip Duration Predictor",
    page_icon="🚕",
    layout="wide"
)

# --------------------------------------------------
# CUSTOM APP STYLING
# --------------------------------------------------

# Apply a cream background and yellow buttons
# The colors are inspired by traditional NYC yellow taxis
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

# Load the trained XGBoost model saved as a JSON file
# Use Booster instead of XGBRegressor to avoid the
# scikit-learn estimator compatibility error
#
# Booster contains the trained decision trees and can
# generate predictions without the scikit-learn wrapper
#
# Cache the model so it does not reload after every interaction
@st.cache_resource
def load_model():
    model = xgb.Booster()
    model.load_model("xgb_model.json")
    return model

# Store the model for use when the user requests a prediction
model = load_model()

# --------------------------------------------------
# LOAD THE PREDICTION RANGE TABLE
# --------------------------------------------------

# Load historical prediction error percentiles
# These values are used to estimate a possible travel-time range
#
# Each duration bucket has a 10th and 90th percentile error
# Setting "bucket" as the index makes it easier to select a row
@st.cache_data
def load_range_table():
    return pd.read_csv("range_table.csv").set_index("bucket")

# Store the table so it is available when calculating results
range_table = load_range_table()

# --------------------------------------------------
# LOAD NYC TAXI ZONE INFORMATION
# --------------------------------------------------

# Load the official NYC Taxi and Limousine Commission zone lookup
# Each taxi zone has a numeric LocationID and a readable name
@st.cache_data
def load_locations():
    zones = pd.read_csv("taxi_zone_lookup.csv")

    # Remove unknown locations from the dropdown menus
    zones = zones[zones["Borough"] != "Unknown"].copy()

    # Remove any rows with missing borough or zone information
    zones = zones.dropna(subset=["Borough", "Zone"])

    # Combine borough and zone names into readable labels
    # Example: "Queens - JFK Airport"
    zones["display_name"] = (
        zones["Borough"].astype(str) + " - " +
        zones["Zone"].astype(str)
    )

    # Map readable location names to numeric TLC location IDs
    # Example: "Queens - JFK Airport" maps to 132
    location_map = dict(zip(
        zones["display_name"],
        zones["LocationID"]
    ))

    # Sort location names alphabetically for easier selection
    locations = sorted(location_map.keys())

    return locations, location_map

# Store the location names and their corresponding IDs
locations, location_map = load_locations()

# --------------------------------------------------
# APP HEADER
# --------------------------------------------------

# Display the app title without Streamlit's anchor link icon
st.title(
    "🚕 NYC Taxi Trip Duration Predictor",
    anchor=False
)

# Briefly explain the purpose of the app
st.write(
    "Planning a taxi ride in New York City? "
    "Select your trip details to estimate how long your ride will take."
)

# Separate the introduction from the input section
st.divider()

# --------------------------------------------------
# USER INPUTS
# --------------------------------------------------

# Display the input section heading without an anchor icon
st.subheader("📍 Plan Your Trip", anchor=False)

# Organize inputs into two columns
# Left: pickup location and pickup date
# Right: drop-off location and pickup time
col1, col2 = st.columns(2)

with col1:
    # Allow users to select their starting taxi zone
    pickup = st.selectbox(
        "Pickup Location",
        locations
    )

    # Allow users to select their departure date
    # Default to today's date
    pickup_date = st.date_input(
        "Pickup Date",
        datetime.today()
    )

with col2:
    # Allow users to select their destination taxi zone
    # Use a different default option from the pickup dropdown
    dropoff = st.selectbox(
        "Drop-off Location",
        locations,
        index=2
    )

    # Allow users to select their expected departure time
    # Default to the current time without seconds
    pickup_time = st.time_input(
        "Pickup Time",
        datetime.now().time().replace(
            second=0,
            microsecond=0
        )
    )

# --------------------------------------------------
# CONVERT LOCATION NAMES TO NUMERIC IDS
# --------------------------------------------------

# The trained model uses TLC location IDs instead of zone names
# Look up the ID associated with each selected location
pickup_id = int(location_map[pickup])
dropoff_id = int(location_map[dropoff])

# --------------------------------------------------
# FEATURE ENGINEERING
# --------------------------------------------------

# Extract the hour of the selected pickup time
# Example: 8:30 AM becomes 8
hour = pickup_time.hour

# Convert the pickup date to a weekday number
# Monday = 0, Tuesday = 1, ..., Sunday = 6
pickup_day_of_week = pickup_date.weekday()

# Identify weekend trips
# 1 = Saturday or Sunday
# 0 = Monday through Friday
is_weekend = int(pickup_day_of_week >= 5)

# Identify weekday rush-hour trips
# Morning rush hour: 7 AM to 9:59 AM
# Evening rush hour: 4 PM to 6:59 PM
# Weekend trips are not classified as rush hour
is_rush_hour = int(
    pickup_day_of_week < 5 and
    (7 <= hour <= 9 or 16 <= hour <= 18)
)

# Categorize the hour into a general time-of-day period
# These categories must match those used during model training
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
# PREPARE MODEL INPUT DATA
# --------------------------------------------------

# Create a one-row DataFrame containing the seven model features
# Feature names and ordering must match the trained model
input_data = pd.DataFrame({
    "PULocationID": [pickup_id],
    "DOLocationID": [dropoff_id],
    "hour": [hour],
    "pickup_day_of_week": [pickup_day_of_week],
    "is_weekend": [is_weekend],
    "is_rush_hour": [is_rush_hour],
    "time_of_day": [time_of_day]
})

# Convert pickup and drop-off IDs to categorical features
# Location IDs represent zones, not continuous numeric quantities
for col in ["PULocationID", "DOLocationID"]:
    input_data[col] = pd.Categorical(
        input_data[col],
        categories=range(1, 264)
    )

# Convert time_of_day into a categorical feature
# Explicit categories help maintain consistent encoding
input_data["time_of_day"] = pd.Categorical(
    input_data["time_of_day"],
    categories=[
        "overnight",
        "morning",
        "afternoon",
        "evening",
        "late_night"
    ]
)

# Add a small amount of spacing above the prediction button
st.write("")

# --------------------------------------------------
# GENERATE TRIP PREDICTION
# --------------------------------------------------

# Only generate a prediction when the user clicks the button
if st.button("Predict Trip Duration", type="primary"):

    # Prevent predictions when the starting and ending zones match
    if pickup == dropoff:
        st.error(
            "Please select different pickup and drop-off locations."
        )

    else:
        # --------------------------------------------------
        # RUN THE XGBOOST MODEL
        # --------------------------------------------------

        # Convert the input DataFrame to XGBoost's DMatrix format
        # Booster models use DMatrix rather than a regular DataFrame
        #
        # Enable categorical handling because location IDs and
        # time_of_day were treated as categorical during training
        prediction_data = xgb.DMatrix(
            input_data,
            enable_categorical=True
        )

        # Use the trained Booster directly to generate a prediction
        # get_booster() extracts the underlying Booster if the loaded
        # model is an XGBRegressor
        booster = model.get_booster() if isinstance(model, xgb.XGBRegressor) else model

        # Generate the estimated trip duration in minutes
        predicted_minutes = float(
            model.predict(prediction_data)[0]
        )

        # Prevent negative duration estimates
        predicted_minutes = max(0, predicted_minutes)

        # --------------------------------------------------
        # SELECT THE PREDICTION RANGE BUCKET
        # --------------------------------------------------

        # Group the prediction into a duration category
        # Each bucket has its own historical prediction errors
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

        # Retrieve the 10th and 90th percentile error values
        # associated with the selected duration bucket
        range_row = range_table.loc[bucket]

        # Calculate a possible travel-time range
        #
        # This calculation assumes the saved error values
        # represent predicted duration minus actual duration
        # The residual definition must match the training notebook
        lower_minutes = max(
            1,
            predicted_minutes - float(range_row["p90"])
        )

        upper_minutes = max(
            lower_minutes,
            predicted_minutes - float(range_row["p10"])
        )

        # --------------------------------------------------
        # CALCULATE ESTIMATED ARRIVAL TIME
        # --------------------------------------------------

        # Combine the selected date and time into one datetime value
        pickup_datetime = datetime.combine(
            pickup_date,
            pickup_time
        )

        # Add the estimated duration to determine arrival time
        dropoff_datetime = pickup_datetime + timedelta(
            minutes=predicted_minutes
        )

        # --------------------------------------------------
        # DISPLAY THE MAIN PREDICTION RESULTS
        # --------------------------------------------------

        st.divider()

        # Show the results heading without an anchor icon
        st.subheader(
            "🚕 Your Trip Estimate",
            anchor=False
        )

        # Display estimated duration and arrival time side by side
        result_col1, result_col2 = st.columns(2)

        with result_col1:
            # Show estimated travel time rounded to the nearest minute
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

        # Display the possible travel-time range
        st.write(
            f"🕒 **Possible Travel Time:** "
            f"{lower_minutes:.0f}–{upper_minutes:.0f} minutes"
        )

        # Briefly explain the uncertainty range
        st.caption(
            "80% estimated prediction range based on "
            "historical model errors."
        )

        # --------------------------------------------------
        # DISPLAY THE TRIP SUMMARY
        # --------------------------------------------------

        st.divider()

        # Display a heading without an anchor link icon
        st.subheader(
            "Trip Summary",
            anchor=False
        )

        # Show the selected pickup and drop-off locations
        st.write(f"📍 **From:** {pickup}")
        st.write(f"🏁 **To:** {dropoff}")

        # Display the selected departure date and time
        st.write(
            f"📅 **Departure:** "
            f"{pickup_datetime.strftime('%B %d, %Y at %I:%M %p')}"
        )

        # Explain the limitations of historical predictions
        st.caption(
            "Predictions use historical NYC taxi data, "
            "not live traffic. Actual travel times may vary."
        )

        # --------------------------------------------------
        # OPTIONAL TECHNICAL DETAILS
        # --------------------------------------------------

        # Keep model details hidden unless the user expands them
        # This maintains a simple interface for everyday travelers
        # while allowing instructors to inspect the model inputs
        with st.expander("🔍 Technical Details"):

            # Identify the machine learning algorithm
            st.write("Model: XGBoost Regression")

            # Display the exact features used for the prediction
            st.write("Features used for this prediction:")

            st.dataframe(
                input_data,
                use_container_width=True
            )