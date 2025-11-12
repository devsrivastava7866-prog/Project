# ui.py — Enhanced Car Price Prediction Web App 🚗

import streamlit as st
import pandas as pd
import joblib
from streamlit_lottie import st_lottie
import requests

# ----------------------------
# Load Model and Columns
# ----------------------------
model_info = joblib.load("car_price_model.pkl")
model = model_info["model"]
columns = model_info["columns"]

# ----------------------------
# Page Configuration
# ----------------------------
st.set_page_config(
    page_title="Car Price Prediction",
    page_icon="🚗",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ----------------------------
# Custom Styling
# ----------------------------
st.markdown("""
    <style>
        /* Global background */
        body {
            background-color: #f8fafc;
        }
        .stApp {
            background: linear-gradient(135deg, #f8fafc 0%, #e0f2fe 100%);
        }
        /* Title styling */
        .main-title {
            font-size: 45px !important;
            font-weight: 800;
            color: #1e3a8a;
            text-align: center;
            margin-bottom: 10px;
        }
        /* Subheader */
        .subheader {
            text-align: center;
            color: #334155;
            font-size: 20px;
            margin-bottom: 30px;
        }
        /* Input card */
        .stNumberInput, .stSelectbox {
            background-color: white !important;
            border-radius: 12px !important;
            border: 1px solid #d1d5db !important;
        }
        /* Button style */
        div.stButton > button {
            background-color: #1e3a8a;
            color: white;
            border: none;
            padding: 0.7em 1.5em;
            border-radius: 10px;
            font-size: 18px;
            font-weight: 600;
            width: 100%;
            transition: 0.3s;
        }
        div.stButton > button:hover {
            background-color: #2563eb;
            color: white;
            transform: scale(1.03);
        }
    </style>
""", unsafe_allow_html=True)

# ----------------------------
# Lottie Animation
# ----------------------------
def load_lottieurl(url: str):
    r = requests.get(url)
    if r.status_code != 200:
        return None
    return r.json()

# ----------------------------
# Title Section
# ----------------------------
st.markdown("<h1 class='main-title'>🚗 Car Price Prediction App</h1>", unsafe_allow_html=True)
st.markdown("<p class='subheader'>Estimate your car's resale value instantly using Machine Learning.</p>", unsafe_allow_html=True)

# ----------------------------
# Layout - Split into 2 Columns
# ----------------------------
col1, col2 = st.columns(2)

with col1:
    present_price = st.number_input("💵 Showroom Price (in lakhs):", 1.0, 50.0)
    kms_driven = st.number_input("📍 Kilometers Driven:", 0, 200000)
    owner = st.selectbox("👤 Number of Previous Owners:", [0, 1, 2, 3])

with col2:
    fuel = st.selectbox("⛽ Fuel Type:", ["Petrol", "Diesel"])
    seller = st.selectbox("🏪 Seller Type:", ["Dealer", "Individual"])
    trans = st.selectbox("⚙️ Transmission Type:", ["Manual", "Automatic"])
    car_age = st.number_input("📅 Car Age (in years):", 0, 20)

st.markdown("---")

# ----------------------------
# Prediction Button
# ----------------------------
if st.button("🔮 Predict Price"):
    # Encode categorical data
    fuel_petrol = 1 if fuel == "Petrol" else 0
    seller_individual = 1 if seller == "Individual" else 0
    trans_manual = 1 if trans == "Manual" else 0

    # Create DataFrame aligned to model
    input_dict = {
        'present_price': present_price,
        'kms_driven': kms_driven,
        'owner': owner,
        'fuel_type_Petrol': fuel_petrol,
        'seller_type_Individual': seller_individual,
        'transmission_Manual': trans_manual,
        'car_age': car_age
    }

    input_data = pd.DataFrame([input_dict])
    input_data = input_data.reindex(columns=columns, fill_value=0)

    prediction = model.predict(input_data)[0]

    # Display output
    st.success(f"💰 Estimated Selling Price: ₹{prediction:.2f} lakh")

    st.balloons()
    st.markdown(f"<h3 style='color:#1e3a8a;text-align:center;'>Predicted Price: ₹{prediction:.2f} lakh</h3>", unsafe_allow_html=True)

# ----------------------------
# Sidebar Info
# ----------------------------
st.sidebar.title("📊 Model Details")
st.sidebar.info("""
**Algorithm Used:** Random Forest Regressor  
**Trained Features:**  
- Present Price  
- Kms Driven  
- Owner  
- Fuel Type  
- Seller Type  
- Transmission  
- Car Age  

**Developed by:** You 💻
""")

st.sidebar.markdown("---")
st.sidebar.caption("Project by: Your Name | Final Year ML Project 2025")
