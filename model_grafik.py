import pandas as pd
import numpy as np
import joblib
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, learning_curve
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error


sns.set(style="whitegrid")


df = pd.read_csv("arabam_temizlenmis.csv")
model = joblib.load("araba_fiyat_model.pkl")
model_columns = joblib.load("model_columns.pkl")


df["Km_Yas"] = df["Kilometre"] / (df["Araç Yaşı"] + 1)
df["Guc_Yas"] = df["Motor Gücü"] / (df["Araç Yaşı"] + 1)

num_features = ["Kilometre", "Motor Gücü", "Araç Yaşı", "Boya_Değişen", "Km_Yas", "Guc_Yas"]
cat_features = ["Vites Tipi", "Yakıt Tipi", "Kasa Tipi", "Marka", "Seri"]

df_model = df[num_features + cat_features + ["Fiyat_log"]]
df_model = pd.get_dummies(df_model, columns=cat_features, drop_first=True)

X = df_model.drop("Fiyat_log", axis=1).reindex(columns=model_columns, fill_value=0)
y = df_model["Fiyat_log"]



X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

y_train_pred = np.expm1(model.predict(X_train))
y_test_pred  = np.expm1(model.predict(X_test))
y_train_real = np.expm1(y_train)
y_test_real  = np.expm1(y_test)
residuals = y_test_real - y_test_pred


train_r2 = r2_score(y_train_real, y_train_pred)
test_r2  = r2_score(y_test_real, y_test_pred)
train_mae = mean_absolute_error(y_train_real, y_train_pred)
test_mae  = mean_absolute_error(y_test_real, y_test_pred)
train_rmse = np.sqrt(mean_squared_error(y_train_real, y_train_pred))
test_rmse  = np.sqrt(mean_squared_error(y_test_real, y_test_pred))


print("📈 Grafikler oluşturuluyor...")

plt.figure(figsize=(8, 6))
sns.barplot(x=["Train", "Test"], y=[train_r2, test_r2], hue=["Train", "Test"], palette="viridis", legend=False)
plt.title("Train vs Test R² Skoru")
plt.ylim(0, 1)
plt.savefig("1_train_test_r2.png")
plt.close()

#  Korelasyon 
corr_features = ["Kilometre", "Motor Gücü", "Araç Yaşı", "Boya_Değişen", "Km_Yas", "Guc_Yas", "Fiyat_log"]
plt.figure(figsize=(10, 8))
sns.heatmap(df[corr_features].corr(), annot=True, fmt=".2f", cmap="coolwarm", linewidths=0.5)
plt.title("Korelasyon Matrisi")
plt.savefig("2_korelasyon_matrisi.png")
plt.close()

#  Train vs Test MAE
plt.figure(figsize=(8, 6))
sns.barplot(x=["Train", "Test"], y=[train_mae, test_mae], hue=["Train", "Test"], palette="magma", legend=False)
plt.title("Train vs Test MAE (Ortalama Mutlak Hata)")
plt.savefig("3_train_test_mae.png")
plt.close()

#  Train vs Test RMSE
plt.figure(figsize=(8, 6))
sns.barplot(x=["Train", "Test"], y=[train_rmse, test_rmse], hue=["Train", "Test"], palette="plasma", legend=False)
plt.title("Train vs Test RMSE")
plt.savefig("4_train_test_rmse.png")
plt.close()

#  Gerçek vs Tahmin (Test)
plt.figure(figsize=(8, 8))
plt.scatter(y_test_real, y_test_pred, alpha=0.3, color='teal')
plt.plot([y_test_real.min(), y_test_real.max()], [y_test_real.min(), y_test_real.max()], "r--", lw=2)
plt.xlabel("Gerçek Fiyat")
plt.ylabel("Tahmin")
plt.title("Gerçek vs Tahmin (Test Seti)")
plt.savefig("5_gercek_vs_tahmin.png")
plt.close()

#  Residual Histogram
plt.figure(figsize=(10, 6))
sns.histplot(residuals, bins=50, kde=True, color="purple")
plt.title("Hata (Residual) Dağılımı")
plt.xlabel("Hata Payı")
plt.savefig("6_residual_histogram.png")
plt.close()

#  Residual vs Tahmin
plt.figure(figsize=(10, 6))
plt.scatter(y_test_pred, residuals, alpha=0.3, color='blue')
plt.axhline(0, color='red', linestyle='--')
plt.xlabel("Tahmin")
plt.ylabel("Hata")
plt.title("Residual vs Tahmin")
plt.savefig("7_residual_vs_tahmin.png")
plt.close()

#  Mutlak Hata Dağılımı
plt.figure(figsize=(10, 6))
plt.hist(np.abs(residuals), bins=40, color='orange', edgecolor='black')
plt.title("Mutlak Hata Dağılımı (MAE)")
plt.xlabel("Hata Miktarı (TL)")
plt.savefig("8_mutlak_hata_dagilimi.png")
plt.close()

#  Feature Importance (Top 20)
importances = pd.Series(model.feature_importances_, index=X.columns).sort_values(ascending=False).head(20)
plt.figure(figsize=(10, 8))
sns.barplot(x=importances.values, y=importances.index, hue=importances.index, palette="viridis", legend=False)
plt.title("En Önemli 20 Değişken")
plt.savefig("9_feature_importance.png")
plt.close()

#  Learning Curve
sizes, train_scores, test_scores = learning_curve(model, X, y, cv=5, scoring="r2", n_jobs=-1)
plt.figure(figsize=(10, 6))
plt.plot(sizes, train_scores.mean(axis=1), label="Train Score", marker='o')
plt.plot(sizes, test_scores.mean(axis=1), label="Test Score", marker='s')
plt.xlabel("Veri Sayısı")
plt.ylabel("R²")
plt.title("Öğrenme Eğrisi")
plt.legend()
plt.savefig("10_learning_curve.png")
plt.close()

#  Log Fiyat Karşılaştırma
plt.figure(figsize=(8, 8))
plt.scatter(y_test, model.predict(X_test), alpha=0.3, color='green')
plt.xlabel("Gerçek Log(Fiyat)")
plt.ylabel("Tahmin Log(Fiyat)")
plt.title("Log Fiyat: Gerçek vs Tahmin")
plt.savefig("11_log_fiyat_karsilastirma.png")
plt.close()

#  Fiyat Aralığına Göre Hata
bins = pd.qcut(y_test_real, 5)
err_df = pd.DataFrame({"price_bin": bins, "abs_error": np.abs(residuals)})
plt.figure(figsize=(12, 6))
err_df.groupby("price_bin", observed=True)["abs_error"].mean().plot(kind="bar", color='skyblue', edgecolor='black')
plt.title("Fiyat Segmentine Göre Ortalama Mutlak Hata")
plt.ylabel("TL")
plt.xticks(rotation=20)
plt.savefig("12_segment_bazli_hata.png")
plt.close()

#  Km vs Hata
plt.figure(figsize=(10, 6))
plt.scatter(df.loc[X_test.index, "Kilometre"], residuals, alpha=0.3, color='brown')
plt.axhline(0, color='black')
plt.xlabel("Kilometre")
plt.ylabel("Hata")
plt.title("Kilometre vs Tahmin Hatası")
plt.savefig("13_km_vs_hata.png")
plt.close()

print("  grafik başarıyla kaydedildi.")