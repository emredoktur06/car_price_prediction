import pandas as pd
import numpy as np
import joblib

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error

df = pd.read_csv("arabam_temizlenmis.csv")
df["Km_Yas"] = df["Kilometre"] / (df["Araç Yaşı"] + 1)
df["Guc_Yas"] = df["Motor Gücü"] / (df["Araç Yaşı"] + 1)

num_features = [
    "Kilometre",
    "Motor Gücü",
    "Araç Yaşı",
    "Boya_Değişen",
    "Km_Yas",
    "Guc_Yas"
]

cat_features = [
    "Vites Tipi",
    "Yakıt Tipi",
    "Kasa Tipi",
    "Marka",
    "Seri"
]

features = num_features + cat_features
df_model = df[features + ["Fiyat_log"]].copy()

df_model = pd.get_dummies(
    df_model,
    columns=cat_features,
    drop_first=True
)

X = df_model.drop("Fiyat_log", axis=1)
y = df_model["Fiyat_log"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42
)

model = RandomForestRegressor(
    n_estimators=700,
    max_depth=26,
    min_samples_split=4,
    min_samples_leaf=1,
    max_features="sqrt",
    random_state=42,
    n_jobs=-1
)

model.fit(X_train, y_train)

y_pred_log = model.predict(X_test)
y_pred = np.expm1(y_pred_log)
y_test_real = np.expm1(y_test)

print("\n📊 RANDOM FOREST PERFORMANS")

print("R2  :", r2_score(y_test_real, y_pred))
print("MAE :", mean_absolute_error(y_test_real, y_pred))
print("RMSE:", np.sqrt(mean_squared_error(y_test_real, y_pred)))

joblib.dump(model, "araba_fiyat_model.pkl")
joblib.dump(X.columns, "model_columns.pkl")

print(" Model ve kolonlar kaydedildi.")
print("Feature sayısı:", X.shape[1])
