# import streamlit as st
# import pandas as pd
# import numpy as np
# import matplotlib.pyplot as plt
# from sklearn.linear_model import LinearRegression

# def load_data():
#     df=pd.read_csv("residential_energy_usage.csv",parse_dates=["Date"])
#     df=df.sort_values("Date").drop_duplicates("Date")
#     df["Days"]=df["Date"].dt.day_name()
#     return df

# def train_model(df):
#     df["Datess"]=df["Date"].dt.dayofyear
#     x=df[["Datess"]]
#     y=df["Appliance_Usage_kWh"]
#     ml=LinearRegression()
#     ml.fit(x,y)
#     return ml

# def future_prediction(ml,sd):
#     fut_days=pd.DataFrame({"Datess":list(range(sd,sd+8))})
#     fur_prd=ml.predict(fut_days)
#     fut_df=pd.DataFrame(
#         {"Fut_Datess":fut_days["Datess"],"Predicted Energy Usage":fur_prd})
#     return fut_df
    
# def plot_usage(df):
#     plt.figure(figsize=(9, 5))

#     plt.plot(df["Date"],df["Appliance_Usage_kWh"],label="Daily usage")
#     plt.plot(df["Date"],df["Appliance_Usage_kWh"].rolling(window=7).mean(),label="Weekly")
#     plt.legend()
#     st.pyplot(plt)


    
# st.set_page_config(page_title="🏢Residentiall Energy Consumption⚡",
#                    layout="centered")
# st.title("🏢Residentiall Energy Consumption & Forecasting Dashboard⚡")
# df=load_data()
# st.header("Add Todays Usage")
# with st.form("Entery form"):
#     new_date=st.date_input("Date")
#     new_usage=st.number_input("Energy usage",min_value=0.0,step=0.1)
#     submit=st.form_submit_button("Add the entry")
#     if submit:
#         new_row=pd.DataFrame({"Date":[pd.to_datetime(new_date)],"Appliance_Usage_kWh":[new_usage],
#                               "Days":[pd.to_datetime(new_date).day_name()]})
    
#         df_up = pd.concat([df, new_row], ignore_index=True)

#         df_up.to_csv("residential_energy_usage.csv",index=False)

# st.header("Energy usage trend")
# plot_usage(df)

# st.header("Next 7 Days PPrediction")
# ml=train_model(df)
# #everytime u r training your model with the updated values
# sd=df["Date"].dt.dayofyear.max()
# st.dataframe(future_prediction(ml,sd=1))


import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression

# Function to load the data
def load_data():
    df = pd.read_csv("residential_energy_usage.csv", parse_dates=["Date"])
    df = df.sort_values("Date").drop_duplicates("Date")
    df["Days"] = df["Date"].dt.day_name()
    return df

# Function to train the model
def train_model(df):
    df["Datess"] = df["Date"].dt.dayofyear
    x = df[["Datess"]]  # Reshape for sklearn
    y = df["Appliance_Usage_kWh"]
    ml = LinearRegression()
    ml.fit(x, y)
    return ml

# Function to predict future usage
def future_prediction(ml, sd):
    fut_days = pd.DataFrame({"Datess": list(range(sd, sd + 8))})
    fut_prd = ml.predict(fut_days)
    fut_df = pd.DataFrame({
        "Fut_Datess": fut_days["Datess"],
        "Predicted Energy Usage": fut_prd
    })
    return fut_df

# Function to plot daily usage
def plot_usage(df):
    plt.figure(figsize=(9, 5))
    plt.plot(df["Date"], df["Appliance_Usage_kWh"], label="Daily usage")
    plt.plot(df["Date"], df["Appliance_Usage_kWh"].rolling(window=7).mean(), label="7-Day Avg")
    plt.xlabel("Date")
    plt.ylabel("Energy Usage (kWh)")
    plt.title("Daily and Weekly Energy Usage")
    plt.legend()
    plt.xticks(rotation=45)
    st.pyplot(plt)

# Function to plot weekly bar chart
def plot_weekly_bar(df):
    df["Week"] = df["Date"].dt.strftime('%Y-W%U')
    weekly_data = df.groupby("Week")["Appliance_Usage_kWh"].sum().reset_index()
    plt.figure(figsize=(10, 5))
    plt.bar(weekly_data["Week"], weekly_data["Appliance_Usage_kWh"], color='skyblue')
    plt.xlabel("Week")
    plt.ylabel("Total Energy Usage (kWh)")
    plt.title("Weekly Energy Consumption")
    plt.xticks(rotation=45)
    st.pyplot(plt)

# Page setup
st.set_page_config(page_title="🏢 Residential Energy Consumption ⚡", layout="centered")
st.title("🏢 Residential Energy Consumption & Forecasting Dashboard ⚡")

# Load initial data
df = load_data()

# Entry form
st.header("📥 Add Today's Usage")
with st.form("entry_form"):
    new_date = st.date_input("Date")
    new_usage = st.number_input("Energy usage (kWh)", min_value=0.0, step=0.1)
    submit = st.form_submit_button("Add the entry")
    if submit:
        new_row = pd.DataFrame({
            "Date": [pd.to_datetime(new_date)],
            "Appliance_Usage_kWh": [new_usage],
            "Days": [pd.to_datetime(new_date).day_name()]
        })
        df_up = pd.concat([df, new_row], ignore_index=True)
        df_up.to_csv("residential_energy_usage.csv", index=False)
        st.experimental_rerun()
        df = load_data()
        st.success("✅ New entry added successfully!")

# Plot daily and weekly charts
st.subheader("📈 Daily Usage Trend")
plot_usage(df)

st.subheader("📊 Weekly Energy Usage (Bar Chart)")
plot_weekly_bar(df)

# Future prediction (optional)
st.subheader("🔮 7-Day Future Energy Usage Forecast")
model = train_model(df)
last_day = df["Date"].dt.dayofyear.max()
fut_df = future_prediction(model, last_day + 1)
st.dataframe(fut_df)



st.header("🗑️ Delete an Entry")

# Show list of dates for selection
delete_date = st.selectbox("Select a date to delete", df["Date"].dt.date.unique())

# Filter rows for preview
row_to_delete = df[df["Date"].dt.date == delete_date]

# Show the matching rows
st.write("Matching record(s):")
st.dataframe(row_to_delete)

if st.button("Delete Selected Entry"):
    # Remove selected rows
    df = df[df["Date"].dt.date != delete_date]

    # Save the updated data
    df.to_csv("residential_energy_usage.csv", index=False)

    st.success(f"✅ Entry on {delete_date} deleted successfully.")

    # Reload updated data
    df = load_data()
















