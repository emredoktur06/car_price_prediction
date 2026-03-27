import requests
import csv
import os
from bs4 import BeautifulSoup

BASE_URL = "https://www.arabam.com"
MAIN_URL = "https://www.arabam.com/ikinci-el/otomobil"

HEADERS = {
    "User-Agent": "Mozilla/5.0"
}

# Yeni CSV ve seen dosyaları
CSV_FILE = "arabam_model_verisi_yeni.csv"
SEEN_FILE = "seen_links_yeni.txt"

FIELDS = [
    "Kimden",
    "Vites Tipi",
    "Renk",
    "Motor Hacmi",
    "Yakıt Deposu",
    "Yıl",
    "Takasa Uygun",
    "Araç Durumu",
    "Çekiş",
    "Kasa Tipi",
    "Motor Gücü",
    "Model",
    "Boya-değişen",
    "Kilometre",
    "Marka",
    "Ort. Yakıt Tüketimi",
    "Ağır Hasarlı",
    "Yakıt Tipi",
    "Seri",
    "Fiyat"  
]

# ÇEKİLEN LİNKLER

def load_seen_links():
    if os.path.exists(SEEN_FILE):
        with open(SEEN_FILE, encoding="utf-8") as f:
            return set(f.read().splitlines())
    return set()

def save_seen_link(link):
    with open(SEEN_FILE, "a", encoding="utf-8") as f:
        f.write(link + "\n")


# SESSION

session = requests.Session()
session.headers.update(HEADERS)


# MARKALAR

def get_brand_urls():
    r = session.get(MAIN_URL, timeout=10)
    soup = BeautifulSoup(r.content, "html.parser")

    brands = []
    for a in soup.select(".scrollable-category a[href]"):
        href = a["href"]
        if href.startswith("/ikinci-el/otomobil/"):
            brands.append(BASE_URL + href)

    return list(set(brands))


# İLAN LİNKLERİ

def get_listing_links(brand_url, page):
    url = f"{brand_url}?take=50&page={page}"
    r = session.get(url, timeout=10)

    if r.status_code != 200:
        return []

    soup = BeautifulSoup(r.content, "html.parser")
    tbody = soup.find("tbody")
    if not tbody:
        return []

    links = []
    for tr in tbody.find_all("tr")[:-1]:
        a = tr.find("a", href=True)
        if a:
            links.append(BASE_URL + a["href"])

    return links


# İLAN DETAY

def get_listing_details(url):
    r = session.get(url, timeout=10)
    if r.status_code != 200:
        return None

    soup = BeautifulSoup(r.content, "html.parser")
    container = soup.find("div", class_="product-properties-details")
    if not container:
        return None

    data = {field: "" for field in FIELDS}

    # Mevcut alanları çek
    for item in container.find_all("div", class_="property-item"):
        k = item.find("div", class_="property-key")
        v = item.find("div", class_="property-value")
        if k and v:
            key = k.get_text(strip=True)
            if key in data:
                data[key] = v.get_text(strip=True)

    # Fiyatı çek
    price_div = soup.find("div", class_="desktop-information-price", attrs={"data-testid": "desktop-information-price"})
    if price_div:
        data["Fiyat"] = price_div.get_text(strip=True)

    return data


# CSV HAZIRLIK

file_exists = os.path.exists(CSV_FILE)

csv_file = open(CSV_FILE, "a", newline="", encoding="utf-8")
writer = csv.DictWriter(csv_file, fieldnames=FIELDS)

if not file_exists:
    writer.writeheader()


# ANA AKIŞ

seen_links = load_seen_links()
brands = get_brand_urls()

print("🔍 Marka sayısı:", len(brands))

for brand_url in brands:
    print(f"\n🚗 {brand_url}")

    for page in range(1, 60):
        print(f"  📄 Sayfa {page}")

        links = get_listing_links(brand_url, page)
        if not links:
            break

        for link in links:
            if link in seen_links:
                continue

            details = get_listing_details(link)
            if not details:
                continue

            writer.writerow(details)
            save_seen_link(link)
            seen_links.add(link)

csv_file.close()

print(" SADECE İSTENEN ALANLARLA TAMAMLANDI")
