import streamlit as st
import pandas as pd
import joblib
from sklearn.preprocessing import MinMaxScaler

st.title("Binary Heartbeat Classification")
st.write("""
Aplikasi ini melakukan klasifikasi sinyal detak jantung menjadi **Normal** atau **Abnormal**.  
Upload file CSV berisi data sinyal time series (sama format dataset BinaryHeartbeat).
""")

model = joblib.load("model.pkl")
scaler = joblib.load("scaler.pkl")

uploaded_file = st.file_uploader("Upload file CSV sinyal detak jantung", type=["csv"])

if uploaded_file:
    data = pd.read_csv(uploaded_file)
    
    st.write(f"Data berhasil diupload! Jumlah fitur: {data.shape[1]}")
    
    data_scaled = scaler.transform(data)
    
    y_pred = model.predict(data_scaled)
    
    st.write("### Hasil Prediksi")
    st.write(pd.DataFrame({"Prediksi": y_pred}))
    
    st.write("### Contoh Sinyal Pertama")
    st.bar_chart(data.iloc[0, :])
