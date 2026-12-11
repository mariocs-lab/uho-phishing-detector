import re # Mengimpor modul regex, yaitu pola karakter khusus yang dipakai untuk mencari, mencocokkan, memvalidasi, memisahkan, atau mengganti teks dalam sebuah string menggunakan modul bawaan 're'
from urllib.parse import urlparse # Mengimpor fungsi urlparse untuk memecah URL menjadi komponen terpisah (domain, path, dll.)
import pandas as pd # Mengimpor Library Pandas yang digunakan untuk manipulasi, pembersihan, dan analisis data terstruktur

# Daftar nama fitur numerik yang digunakan sebagai input pelatihan dan prediksi model Machine Learning
FEATURE_COLUMNS = [
    "url_length",
    "is_https",
    "has_ip",
    "dot_count",
    "hyphen_count",
    "at_count",
    "subdomain_count",
    "has_suspicious_keyword",
]

# Kumpulan kata kunci sensitif yang sering dipakai pada tautan phishing atau rekayasa sosial kampus
SUSPICIOUS_KEYWORDS = [
    "login", "signin", "verifikasi", "verify", "ukt", "update",
    "secure", "account", "akun", "bantuan", "kuota", "reset",
    "auth", "accesscheck",
]


def normalize_url(url: str) -> str:
    """Memastikan URL memiliki skema protokol agar urlparse berjalan konsisten."""
    # Menghapus spasi berlebih dan menambahkan 'http://' jika URL belum memiliki awalan protokol
    cleaned = str(url).strip()
    if not re.match(r"^[a-zA-Z][a-zA-Z0-9+.-]*://", cleaned):
        return "http://" + cleaned
    return cleaned


def extract_url_features(url: str) -> dict:
    """Mengekstrak fitur leksikal dan struktural dari sebuah string URL."""
    # Membersihkan string URL, menormalisasi protokol, dan memecah struktur URL menggunakan urlparse
    raw_url = str(url).strip()
    norm_url = normalize_url(raw_url)
    parsed = urlparse(norm_url)
    netloc = parsed.netloc.lower()

    # Mengambil nama host tujuan yang sebenarnya (mengabaikan teks sebelum '@' dan nomor port setelah ':')
    hostname = netloc.split("@")[-1].split(":")[0]

    # Menghitung berbagai fitur leksikal dasar dari struktur teks URL
    url_length = len(raw_url)  # Panjang total karakter URL
    is_https = 1 if raw_url.lower().startswith("https://") else 0 # Status penggunaan protokol HTTPS (1 = ya, 0 = tidak)
    has_ip = 1 if re.match(r"^\d{1,3}(\.\d{1,3}){3}$", hostname) else 0 # Deteksi penggunaan alamat IPv4 sebagai host
    dot_count = raw_url.count(".") # Jumlah tanda titik (.) dalam URL
    hyphen_count = raw_url.count("-") # Jumlah tanda titik (.) dalam URL
    at_count = raw_url.count("@") # Jumlah simbol '@' dalam URL

    # Menghitung jumlah tingkat subdomain dengan menyesuaikan struktur domain akademik (.ac.id) vs umum
    if hostname.endswith(".ac.id"):
        base_domain = hostname[:-6]
        parts = [p for p in base_domain.split(".") if p]
        subdomain_count = max(0, len(parts) - 1)
    else:
        parts = [p for p in hostname.split(".") if p]
        subdomain_count = max(0, len(parts) - 2)

    # Mengecek keberadaan kata kunci mencurigakan serta memvalidasi apakah host termasuk domain resmi UHO
    lower_url = raw_url.lower()
    has_suspicious_keyword = (
        1 if any(kw in lower_url for kw in SUSPICIOUS_KEYWORDS) else 0
    )
    is_official_uho = (
        1 if (hostname == "uho.ac.id" or hostname.endswith(".uho.ac.id")) else 0
    )

    # Mengembalikan seluruh hasil ekstraksi fitur URL dalam bentuk dictionary
    return {
        "url": raw_url,
        "hostname": hostname,
        "url_length": url_length,
        "is_https": is_https,
        "has_ip": has_ip,
        "dot_count": dot_count,
        "hyphen_count": hyphen_count,
        "at_count": at_count,
        "subdomain_count": subdomain_count,
        "has_suspicious_keyword": has_suspicious_keyword,
        "is_official_uho": is_official_uho,
    }


def extract_features_dataframe(urls: list[str]) -> pd.DataFrame:
    """Mengonversi daftar URL menjadi DataFrame fitur siap prediksi ML."""
    # Mengekstrak fitur untuk setiap URL dalam list dan menggabungkannya menjadi tabel DataFrame
    records = [extract_url_features(u) for u in urls]
    return pd.DataFrame(records)