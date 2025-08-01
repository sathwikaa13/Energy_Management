import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import joblib
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error

# Title
st.title("🏠 Household Energy Forecasting App")

# Upload CSV
uploaded_file = st.file_uploader("Upload your household_energy.csv", type=["csv"])

if uploaded_file:
    df = pd.read_csv(uploaded_file, parse_dates=['timestamp'])

    # Feature engineering
    df['hour'] = df['timestamp'].dt.hour
    df['day'] = df['timestamp'].dt.day
    df['weekday'] = df['timestamp'].dt.dayofweek
    df['date'] = df['timestamp'].dt.date

    st.subheader("📊 Data Overview")
    st.write(df.head())

    # Summary
    with st.expander("📈 Summary Statistics"):
        st.write(df.describe())

    # Daily Consumption Visualization
    daily_consumption = df.groupby('date')['energy_consumption'].sum()

    fig, ax = plt.subplots(figsize=(12, 4))
    ax.plot(daily_consumption.index, daily_consumption.values, marker='o')
    ax.set_title("Daily Household Energy Consumption")
    ax.set_xlabel("Date")
    ax.set_ylabel("Energy (kWh)")
    ax.grid(True)
    plt.xticks(rotation=45)
    st.pyplot(fig)

    # Model training
    st.subheader("🤖 Train Linear Regression Model")

    try:
        features = ['temperature', 'outside_temperature', 'device_usage', 'hour', 'weekday']
        X = df[features]
        y = df['energy_consumption']

        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

        model = LinearRegression()
        model.fit(X_train, y_train)
        joblib.dump(model, 'forecast_model.pkl')

        y_pred = model.predict(X_test)
        mse = mean_squared_error(y_test, y_pred)

        st.success("✅ Model trained and saved as forecast_model.pkl")
        st.write(f"Mean Squared Error on test set: {mse:.2f}")

    except KeyError as e:
        st.error(f"Missing columns in your data: {e}")

    # Make predictions
    st.subheader("📈 Predict Energy Consumption")

    col1, col2 = st.columns(2)
    with col1:
        temperature = st.number_input("Temperature", value=25.0)
        outside_temperature = st.number_input("Outside Temperature", value=30.0)
        device_usage = st.number_input("Device Usage", value=2.0)
    with col2:
        hour = st.slider("Hour of Day", 0, 23, 12)
        weekday = st.selectbox("Day of Week (0=Mon, 6=Sun)", list(range(7)))

    if st.button("Predict"):
        input_data = np.array([[temperature, outside_temperature, device_usage, hour, weekday]])
        loaded_model = joblib.load('forecast_model.pkl')
        prediction = loaded_model.predict(input_data)[0]
        st.success(f"🔋 Predicted Energy Consumption: {prediction:.2f} kWh")

