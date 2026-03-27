import pandas as pd
import numpy as np

df = pd.read_csv("arabam_model_verisi_yeni.csv")
print("Başlangıç satır:", df.shape[0])

df["Fiyat"] = (
    df["Fiyat"]
    .astype(str)
    .str.replace("TL","",regex=False)
    .str.replace(".","",regex=False)
    .str.strip()
)

df["Fiyat"] = pd.to_numeric(df["Fiyat"], errors="coerce")
df = df[df["Fiyat"].between(50_000, 20_000_000)]

df["Fiyat_log"] = np.log1p(df["Fiyat"])

df["Kilometre"] = (
    df["Kilometre"]
    .astype(str)
    .str.replace("km","",regex=False)
    .str.replace(".","",regex=False)
    .str.strip()
)

df["Kilometre"] = pd.to_numeric(df["Kilometre"], errors="coerce")
df = df[df["Kilometre"].between(0, 1_200_000)]



df["Yıl"] = pd.to_numeric(df["Yıl"], errors="coerce")
df = df[df["Yıl"].between(1980, 2025)]

CURRENT_YEAR = 2025
df["Araç Yaşı"] = CURRENT_YEAR - df["Yıl"]


def parse_motor(x):
    if pd.isna(x):
        return np.nan
    x = str(x).lower().replace("hp","").strip()

    if "-" in x:
        try:
            a, b = x.split("-")
            return (float(a) + float(b)) / 2
        except:
            return np.nan
    try:
        return float(x)
    except:
        return np.nan

df["Motor Gücü"] = df["Motor Gücü"].apply(parse_motor)
df = df[df["Motor Gücü"].between(45, 700)]


def parse_boya(x):
    if pd.isna(x):
        return 0
    x = str(x).lower()

    
    if "orjinal" in x or "hatasız" in x:
        return 0

    
    if "tamamı" in x:
        return 8 

    toplam = 0
    for parca in x.split(","):
        sayi = "".join(c for c in parca if c.isdigit())
        if sayi:
            toplam += int(sayi)
            
    return min(toplam, 8)

df["Boya_Değişen"] = df["Boya-değişen"].apply(parse_boya)

cat_cols = ["Vites Tipi","Yakıt Tipi","Kasa Tipi","Marka","Seri"]

for col in cat_cols:
    df[col] = (
        df[col]
        .astype(str)
        .str.strip()
        .replace("nan","Bilinmiyor")
        .fillna("Bilinmiyor")
    )




def iqr_cap(series):
    Q1 = series.quantile(0.25)
    Q3 = series.quantile(0.75)
    IQR = Q3 - Q1
    low = Q1 - 1.5 * IQR
    high = Q3 + 1.5 * IQR
    return series.clip(low, high)

for col in ["Kilometre","Araç Yaşı","Motor Gücü"]:
    df[col] = iqr_cap(df[col])



df = df.dropna(subset=[
    "Fiyat","Kilometre","Motor Gücü","Araç Yaşı"
])


df.to_csv("arabam_temizlenmis.csv", index=False)

print("TEMİZLEME TAMAMLANDI")
print("Son satır:", df.shape[0])
print("Kolonlar:", list(df.columns))
