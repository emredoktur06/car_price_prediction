import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns


df = pd.read_csv('arabam_temizlenmis.csv')


sns.set(style="whitegrid")


top_brands = df['Marka'].value_counts().head(15).index
df_top_brands = df[df['Marka'].isin(top_brands)]
brand_avg_price = df_top_brands.groupby('Marka')['Fiyat'].mean().sort_values(ascending=False).reset_index()

plt.figure(figsize=(12, 6))
sns.barplot(x='Fiyat', y='Marka', data=brand_avg_price, hue='Marka', palette='viridis', legend=False)
plt.title('En Çok Bulunan 15 Markanın Ortalama Fiyatları')
plt.xlabel('Ortalama Fiyat (TL)')
plt.ylabel('Marka')
plt.tight_layout()
plt.savefig('avg_price_by_brand.png')

#  Yakıt Tipi Dağılımı (Pasta)
plt.figure(figsize=(8, 6))
fuel_counts = df['Yakıt Tipi'].value_counts()
plt.pie(fuel_counts, labels=fuel_counts.index, autopct='%1.1f%%', startangle=140, colors=sns.color_palette('pastel'))
plt.title('Yakıt Tipi Dağılımı')
plt.tight_layout()
plt.savefig('fuel_type_distribution.png')

#  Vites Tipine Göre Fiyat Dağılımı (Boxplot)
plt.figure(figsize=(10, 6))
sns.boxplot(x='Vites Tipi', y='Fiyat', data=df)
plt.title('Vites Tipine Göre Fiyat Dağılımı')
plt.yscale('log') 
plt.ylabel('Fiyat (Logaritmik Ölçek)')
plt.tight_layout()
plt.savefig('price_by_transmission.png')

#  Yıllara Göre Medyan Fiyat Trendi (Çizgi)
plt.figure(figsize=(12, 6))
avg_price_year = df.groupby('Yıl')['Fiyat'].median().reset_index()
sns.lineplot(x='Yıl', y='Fiyat', data=avg_price_year, marker='o')
plt.title('Yıllara Göre Medyan Araç Fiyatları')
plt.xlabel('Yıl')
plt.ylabel('Medyan Fiyat (TL)')
plt.grid(True)
plt.tight_layout()
plt.savefig('price_trend_by_year.png')


# En çok ilanı olan ilk 15 marka
top_brands_count = df['Marka'].value_counts().head(15).reset_index()
top_brands_count.columns = ['Marka', 'Ilan Sayisi']

# Görsel
plt.figure(figsize=(12, 7))
sns.barplot(x='Ilan Sayisi', y='Marka', data=top_brands_count, hue='Marka', palette='viridis', legend=False)
plt.title('En Çok İlanda Bulunan 15 Marka')
plt.xlabel('İlan Sayısı')
plt.ylabel('Marka')
plt.tight_layout()
plt.savefig('most_frequent_brands.png')