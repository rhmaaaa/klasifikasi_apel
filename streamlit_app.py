import streamlit as st
import pandas as pd
import joblib

st.set_page_config(
	page_title = "Klasifikasi Apel",
	page_icon = "🍏"
)
model = joblib.load("model_klasifikasi_apel.joblib")

st.title("🍏 Klasifikasi Apel")
st.markdown("Aplikasi machine learning classification untuk memprediksi kualitas apel")

diameter = st.slider("Diameter", 5.94, 7.23, 6.67)
berat = st.slider("Berat", 143.2, 246.59, 236.43)
tebal_kulit = st.slider("Tebal Kulit", 0.67, 0.8, 0.8)
kadar_gula = st.slider("Kadar Gula", 10.6, 12.18, 12.27)
asal_daerah = st.pills("Asal Daerah", ["Malang", "Boyolali", "Garut"], default="Malang" )
warna = st.pills("Warna", ["hijau","kuning kemerahan","merah"], default="hijau")
musim_panen = st.pills("Musim Panen", ["hujan","kemarau"], default="hujan")

if st.button("Prediksi", type="primary"):
	data_baru = pd.DataFrame([[diameter,berat,tebal_kulit,kadar_gula,asal_daerah,warna,musim_panen]], columns=["diameter","berat","tebal_kulit","kadar_gula","asal_daerah","warna","musim_panen"])
	prediksi = model.predict(data_baru)[0]
	presentase = max(model.predict_proba(data_baru)[0])
	st.success(f"Model memprediksi **{prediksi}** dengan tingkat keyakinan **{presentase*100:.2f}%**")
	st.balloons()

st.divider()
st.caption("Dibuat dengan 🍏 oleh **raawrl**")