import streamlit as st
import pickle
import pandas as pd
import gdown
import os

# =========================
# DOWNLOAD MODEL DARI GDRIVE
# =========================

file_id = "1b28MLZXWIH0oBwK4LKjMzftXRW1Ir3-Y"
url = f"https://drive.google.com/uc?id={file_id}"

# download jika belum ada
if not os.path.exists("model_xgb.pkl"):
    gdown.download(url, "model_xgb.pkl", quiet=False)

# =========================
# LOAD MODEL
# =========================
with open('model_xgb.pkl', 'rb') as file:
    model = pickle.load(file)

st.title("🚦 Prediksi Kemacetan Lalu Lintas (XGBoost)")

st.write("Model yang digunakan: XGBoost (Model terbaik)")

st.markdown("Keterangan: ")
st.write("""
- Hijau = Lalu lintas lancar  
- Kuning = Mulai padat  
- Merah = Macet  
""")

# INPUT
latitude = st.number_input("Latitude", value=40.1)
longitude = st.number_input("Longitude", value=-7.3)
vehicle_count = st.number_input("Jumlah Kendaraan", value=200)
traffic_speed = st.number_input("Kecepatan (km/h)", value=5.0)
road_occupancy = st.number_input("Kepadatan Jalan (%)", value=10.0)

# Mapping Lampu
lampu_dict = {
    "Hijau": 0,
    "Merah": 1,
    "Kuning": 2
}

lampu_input = st.selectbox("Lampu Lalu Lintas", list(lampu_dict.keys()))
traffic_light = lampu_dict[lampu_input]

# Mapping Cuaca
cuaca_dict = {
    "Cerah": 0,
    "Kabut": 1,
    "Hujan": 2,
    "Salju": 3
}

cuaca_input = st.selectbox("Cuaca", list(cuaca_dict.keys()))
weather = cuaca_dict[cuaca_input]

accident_dict = {
    "Tidak": 0,
    "Ya": 1
}

accident_input = st.selectbox("Ada Kecelakaan?", list(accident_dict.keys()))
accident = accident_dict[accident_input]

sentiment = st.number_input("Sentiment Score", value=0.0)

ride_demand = st.number_input("Ride Sharing Demand", value=2)
parking = st.number_input("Parking Availability", value=50)

emission = st.number_input("Emisi", value=5.0)
energy = st.number_input("Energy Consumption", value=2.0)

hour = st.slider("Jam", 0, 23, 12)
day = st.slider("Hari", 0, 6, 1)

# PREDIKSI
if st.button("Prediksi"):
    data = pd.DataFrame([{
        'Latitude': latitude,
        'Longitude': longitude,
        'Vehicle_Count': vehicle_count,
        'Traffic_Speed_kmh': traffic_speed,
        'Road_Occupancy_%': road_occupancy,
        'Traffic_Light_State': traffic_light,
        'Weather_Condition': weather,
        'Accident_Report': accident,
        'Sentiment_Score': sentiment,
        'Ride_Sharing_Demand': ride_demand,
        'Parking_Availability': parking,
        'Emission_Levels_g_km': emission,
        'Energy_Consumption_L_h': energy,
        'Hour': hour,
        'Day': day
    }])

    hasil = model.predict(data)

    label_map = {
        0: "High",
        1: "Low",
        2: "Medium"
    }

    st.success(f"Hasil Prediksi: {label_map[int(hasil[0])]}")

# DOWNLOAD MODEL
with open("model_xgb.pkl", "rb") as f:
    st.download_button(
        label="📥 Download Model XGBoost",
        data=f,
        file_name="model_xgb.pkl",
        mime="application/octet-stream"
    )