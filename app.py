import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import pickle
from statsmodels.tsa.arima.model import ARIMA, ARIMAResults

# -------------------- Page Config --------------------
st.set_page_config(
    page_title="📈 ARIMA Forecasting App",
    page_icon="📊",
    layout="wide"
)

# -------------------- Sidebar Navigation --------------------
menu = st.sidebar.radio("📌 Navigate", ["Home", "About"])

# -------------------- Load Trained ARIMA Model --------------------
arima_model = None
try:
    with open("arima_model.pkl", "rb") as f:
        arima_model = pickle.load(f)
    st.sidebar.success("✅ ARIMA model loaded successfully")
except:
    st.sidebar.warning("⚠️ arima_model.pkl not found. A new model will be trained from uploaded data.")

# -------------------- Home Page --------------------
if menu == "Home":
    st.title("📈 ARIMA Time Series Forecasting")
    st.markdown("""
    Upload your historical time series CSV and get predictions using a **Machine Learning model**.
    """)

    # Sidebar settings
    st.sidebar.header("⚙️ Forecast Settings")
    forecast_steps = st.sidebar.slider("Forecast horizon (steps ahead)", 1, 100, 10)
    date_column = st.sidebar.text_input("Provide Your Date Column Name", value="Date")
    value_column = st.sidebar.text_input("Provide Your Value Column Name", value="Value")

    # File upload
    uploaded_file = st.file_uploader("📂 Upload CSV file with historical data", type=["csv"])
    if uploaded_file is not None:
        df = pd.read_csv(uploaded_file, parse_dates=[date_column])
        df.sort_values(date_column, inplace=True)

        st.subheader("📊 Historical Time Series")
        st.line_chart(df.set_index(date_column)[value_column])

        # Forecast
        if st.button("🔮 Forecast"):
            with st.spinner("⏳ Generating forecast..."):
                # If no pre-trained model, fit a new one
                if arima_model is None:
                    st.info("Training ARIMA model on your data...")
                    model = ARIMA(df[value_column], order=(1,1,1))  # You can adjust order
                    arima_model = model.fit()
                    # Save for next time
                    with open("arima_model.pkl", "wb") as f:
                        pickle.dump(arima_model, f)
                    st.success("✅ Model trained and saved!")

                # Generate forecast
                forecast_result = arima_model.forecast(steps=forecast_steps)

                # Prepare forecast dataframe
                last_date = df[date_column].iloc[-1]
                forecast_index = pd.date_range(start=last_date, periods=forecast_steps + 1, freq='D')[1:]
                forecast_df = pd.DataFrame({date_column: forecast_index, "Forecast": forecast_result})

                # Display forecast table
                st.subheader("📋 Forecast Table")
                st.dataframe(forecast_df)

                # Plot forecast chart
                st.subheader("📈 Forecast Chart")
                plt.figure(figsize=(10,5))
                plt.plot(df[date_column], df[value_column], label="Historical")
                plt.plot(forecast_df[date_column], forecast_df["Forecast"], color="red", label="Forecast")
                plt.xlabel("Date")
                plt.ylabel("Value")
                plt.legend()
                st.pyplot(plt.gcf())
    else:
        st.info("👆 Please upload your CSV file to start forecasting.")

# -------------------- About Page --------------------
elif menu == "About":
    st.title("ℹ️ About This Project")
    st.markdown("""
    ### 📊 ARIMA Time Series Forecasting App
    This project uses a **Machine Learning model** trained on historical time series data
    to predict future values (forecasting).

    #### 👨‍💻 Developed by:
    **Muhammad Bin Ali**  
    *Data Scientist | AI/ML Engineer | Generative AI | Agentic AI*

    ---
    ✅ **Tech Stack:**
    - Python 🐍  
    - Streamlit 🌐  
    - Machine Learning 🤖  
    - Time Series Analysis 📈
    """)
    st.success("Thank you for visiting this app 🚀")
