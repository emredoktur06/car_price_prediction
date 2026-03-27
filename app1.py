import streamlit as st
import pandas as pd
import numpy as np
import joblib


st.set_page_config(
    page_title="🚗 2.El Araba Fiyat Tahmini",
    page_icon="🚗",
    layout="wide" 
)

st.markdown("""
    <style>
    .main { background-color: #f8f9fa; }
    .stButton>button {
        width: 100%;
        border-radius: 12px;
        height: 3.5em;
        background: linear-gradient(135deg, #007BFF 0%, #0056b3 100%);
        color: white;
        font-weight: bold;
        border: none;
        font-size: 16px;
        margin-top: 20px;
    }
    .prediction-card {
        padding: 30px;
        background-color: white;
        border-radius: 20px;
        box-shadow: 0 10px 25px rgba(0,0,0,0.05);
        text-align: center;
        border: 1px solid #eef0f2;
        margin-top: 30px;
    }
    .price-text {
        color: #28a745;
        font-size: 48px;
        font-weight: 800;
        margin: 10px 0;
    }
    h3 { color: #444; margin-bottom: 15px !important; }
    </style>
    """, unsafe_allow_html=True)



@st.cache_resource
def load_assets():
    model = joblib.load("araba_fiyat_model.pkl")
    columns = joblib.load("model_columns.pkl")
    return model, columns

@st.cache_data
def load_data():
    df = pd.read_csv("arabam_temizlenmis.csv")
    mapping = {}
    df_clean = df.dropna(subset=["Marka", "Seri"])
    for marka in sorted(df_clean["Marka"].unique()):
        mapping[marka] = sorted(df_clean[df_clean["Marka"] == marka]["Seri"].unique())
    return df, mapping

model, model_columns = load_assets()
df_all, marka_seri_mapping = load_data()


st.title("🚗 2.El Araba Fiyat Tahmini")

st.divider()



col1, col2, col3 = st.columns(3)

with col1:
    st.write("### 🏷️ Temel Bilgiler")
    marka = st.selectbox("Marka", list(marka_seri_mapping.keys()))
    seri = st.selectbox("Seri", marka_seri_mapping[marka])
    yil = st.number_input("Model Yılı", 1950, 2025, 2018)
    km = st.number_input("Kilometre", 0, 1000000, 150000, step=1000)

with col2:
    st.write("### ⚙️ Teknik Detaylar")
    motor = st.number_input("Motor Gücü (HP)", 50, 1000, 110)
    
    
    vites_secenekleri = sorted(df_all["Vites Tipi"].unique())
    vites_display = ["Manuel" if v == "Düz" else v for v in vites_secenekleri]
    vites_secimi = st.selectbox("Vites Tipi", vites_display)
    vites = "Düz" if vites_secimi == "Manuel" else vites_secimi
    
    yakit = st.selectbox("Yakıt Tipi", sorted(df_all["Yakıt Tipi"].unique()))

with col3:
    st.write("### 🎨 Diğer Özellikler")
    kasa = st.selectbox("Kasa Tipi", sorted(df_all["Kasa Tipi"].unique()))
    boya = st.selectbox("Boya / Değişen Durumu", [0,1,2,3,4,5,6,7,8], 
                        format_func=lambda x: "Hatasız / Orijinal" if x == 0 else f"{x} Parça" if x < 8 else "Tamamı Boyalı")
   

st.markdown("<br>", unsafe_allow_html=True)
if st.button("💰 Piyasa Değerini Hesapla"):
    
    yas = 2025 - yil
    km_yas = km / (yas + 1)
    guc_yas = motor / (yas + 1)
    
    input_data = pd.DataFrame({
        "Kilometre": [km], "Motor Gücü": [motor], "Araç Yaşı": [yas],
        "Boya_Değişen": [boya], "Km_Yas": [km_yas], "Guc_Yas": [guc_yas],
        "Vites Tipi": [vites], "Yakıt Tipi": [yakit], "Kasa Tipi": [kasa],
        "Marka": [marka], "Seri": [seri]
    })
    
 
    input_data = pd.get_dummies(input_data).reindex(columns=model_columns, fill_value=0)
    
    
    log_pred = model.predict(input_data)[0]
    final_price = np.expm1(log_pred)

    
    st.markdown(f"""
        <div class="prediction-card">
            <h2 style="color: #444; margin-bottom:0;">Tahmini Piyasa Değeri</h2>
            <div class="price-text">{final_price:,.0f} TL</div>
            <p style="color: #888;">Bu fiyat aralığı benzer kondisyondaki araçlar üzerinden hesaplanmıştır.</p>
        </div>
    """, unsafe_allow_html=True)


st.markdown("<br><hr>", unsafe_allow_html=True)
with st.expander("🔎 Veritabanındaki Benzer İlanları Karşılaştır"):
    df_sim = df_all[
        (df_all["Marka"] == marka) & 
        (df_all["Seri"] == seri) & 
        (df_all["Kilometre"].between(km * 0.7, km * 1.3)) &
        (df_all["Yıl"].between(yil - 1, yil + 1))
    ].sort_values("Fiyat")
    
    if not df_sim.empty:
        st.dataframe(df_sim[["Yıl", "Kilometre", "Vites Tipi", "Fiyat"]].head(10), use_container_width=True)
    else:
        st.write("Kriterlere uygun benzer araç bulunamadı.")