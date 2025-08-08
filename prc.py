import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
import numpy as np

st.set_page_config(layout="centered")
st.title("📊 Residential Energy Usage Analysis")

# Session state init
if "step" not in st.session_state:
    st.session_state.step = 0
if "df" not in st.session_state:
    st.session_state.df = None
if "model" not in st.session_state:
    st.session_state.model = None

# Step 0: Load Dataset Button
if st.session_state.step == 0:
    st.subheader("📂 Load Dataset")
    if st.button("Load Dataset"):
        df = pd.read_csv("residential_energy_usage.csv", parse_dates=["Date"])
        df = df.sort_values("Date")
        df["DayOfYear"] = df["Date"].dt.dayofyear
        st.session_state.df = df
        st.success("✅ Dataset Loaded Successfully!")
        st.session_state.step = 1
    st.stop()

# Step 1: Show Dataset
if st.session_state.step >= 1:
    df = st.session_state.df
    st.subheader("1️⃣ Loaded Dataset")
    st.dataframe(df.tail(10), use_container_width=True)
    if st.session_state.step == 1:
        if st.button("Next ➡️"):
            st.session_state.step += 1
        st.stop()

# Step 2: 7-Day Rolling Average Plot
if st.session_state.step >= 2:
    st.subheader("2️⃣ 7-Day Average Energy Usage")
    df["7_day_avg"] = df["Appliance_Usage_kWh"].rolling(window=7).mean()
    fig1, ax1 = plt.subplots()
    ax1.plot(df["Date"], df["Appliance_Usage_kWh"], label="Daily Usage", marker='o')
    ax1.plot(df["Date"], df["7_day_avg"], label="7-Day Avg", linestyle='--', color='orange')
    ax1.set_xlabel("Date")
    ax1.set_ylabel("Energy Usage (kWh)")
    ax1.legend()
    st.pyplot(fig1)
    if st.session_state.step == 2:
        if st.button("Next ➡️"):
            st.session_state.step += 1
        st.stop()

# Step 3: Train Model
if st.session_state.step >= 3:
    st.subheader("3️⃣ Model Training")
    X = df[["DayOfYear"]]
    y = df["Appliance_Usage_kWh"]
    model = LinearRegression()
    model.fit(X, y)
    st.session_state.model = model
    st.success("✅ Linear Regression Model Trained")
    st.write("**Intercept:**", model.intercept_)
    st.write("**Coefficient:**", model.coef_[0])
    if st.session_state.step == 3:
        if st.button("Next ➡️"):
            st.session_state.step += 1
        st.stop()

# Step 4: Predict Next 7 Days
if st.session_state.step >= 4:
    st.subheader("4️⃣ Predict Next 7 Days")
    model = st.session_state.model
    last_day = df["DayOfYear"].max()
    future_days = np.array(range(last_day + 1, last_day + 8)).reshape(-1, 1)
    future_dates = pd.date_range(start=df["Date"].max() + pd.Timedelta(days=1), periods=7)
    future_usage = model.predict(future_days)

    pred_df = pd.DataFrame({
        "Date": future_dates,
        "Predicted_Usage (kWh)": future_usage
    })
    st.dataframe(pred_df, use_container_width=True)

    fig2, ax2 = plt.subplots()
    ax2.plot(df["Date"], df["Appliance_Usage_kWh"], label="Historical Usage")
    ax2.plot(future_dates, future_usage, label="Predicted Usage", linestyle='--', marker='x', color='green')
    ax2.set_xlabel("Date")
    ax2.set_ylabel("Energy Usage (kWh)")
    ax2.legend()
    st.pyplot(fig2)

    if st.session_state.step == 4:
        if st.button("Next ➡️"):
            st.session_state.step += 1
        st.stop()

# Step 5: Boxplot
if st.session_state.step >= 5:
    st.subheader("5️⃣ Energy Usage Distribution (Boxplot)")
    fig3, ax3 = plt.subplots()
    ax3.boxplot(df["Appliance_Usage_kWh"].dropna(), vert=False, patch_artist=True,
                boxprops=dict(facecolor='skyblue', color='blue'),
                medianprops=dict(color='red'))
    ax3.set_xlabel("Appliance Usage (kWh)")
    st.pyplot(fig3)
    st.success("🎉 Analysis Complete!")

    df.to_csv("residential_energy_usage.csv", index=False)
