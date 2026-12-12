import os # Mengimpor modul sistem operasi untuk mengelola jalur (path) direktori dan file model
import re # Mengimpor modul regular expression untuk pencocokan pola teks pada URL (seperti deteksi alamat IP)
import inspect # Mengimpor modul inspect untuk memeriksa dan memanggil fungsi di dalam modul lokal secara dinamis
from urllib.parse import urlparse # Mengimpor fungsi urlparse untuk memecah URL menjadi komponen struktural (hostname, path, query)

import joblib # Mengimpor pustaka joblib untuk memuat kembali model ML dan objek scaler yang telah dilatih (.joblib)
import numpy as np # Mengimpor pustaka NumPy untuk operasi numerik dan tipe data array
import pandas as pd # Mengimpor pustaka Pandas untuk menyusun fitur URL ke dalam bentuk DataFrame
import streamlit as st # Mengimpor framework Streamlit untuk membangun antarmuka web interaktif aplikasi deteksi phishing

# Mencoba mengimpor modul lokal feature_extractor; jika tidak ditemukan di direktori, atur menjadi None agar memakai fungsi cadangan
try:
    import feature_extractor
except ImportError:
    feature_extractor = None

# ==============================================================================
# KONFIGURASI HALAMAN & GAYA ANTARMUKA
# ==============================================================================

# Mengatur judul tab browser, ikon, tata letak layar penuh (wide), serta menyembunyikan sidebar secara default
st.set_page_config(
    page_title="Deteksi URL Phishing Portal UHO",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# Menyuntikkan kode CSS kustom ke dalam halaman Streamlit untuk mempercantik tampilan kartu hasil dan diagram arsitektur
st.markdown(
    """
    <style>
    .explain-card-phish {
        background-color: #fef2f2;
        border-left: 5px solid #b91c1c;
        padding: 16px 20px;
        border-radius: 8px;
        margin: 12px 0 18px 0;
        color: #0f172a;
        line-height: 1.65;
    }
    .explain-card-safe {
        background-color: #f0fdf4;
        border-left: 5px solid #15803d;
        padding: 16px 20px;
        border-radius: 8px;
        margin: 12px 0 18px 0;
        color: #0f172a;
        line-height: 1.65;
    }
    .arch-box {
        background-color: #ffffff;
        border: 1px solid #cbd5e1;
        border-radius: 10px;
        padding: 16px;
        margin-bottom: 12px;
        box-shadow: 0 1px 3px rgba(0,0,0,0.05);
        color: #0f172a;
    }
    .arch-title {
        font-weight: 700;
        font-size: 1.05rem;
        color: #1e3a8a;
        margin-bottom: 8px;
    }
    .pipeline-step {
        background: linear-gradient(135deg, #eff6ff 0%, #dbeafe 100%);
        border: 1px solid #93c5fd;
        border-radius: 8px;
        padding: 12px;
        text-align: center;
        color: #1e3a8a;
        font-weight: 600;
        font-size: 0.9rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# ==============================================================================
# PEMUATAN MODEL MACHINE LEARNING & SCALER
# ==============================================================================

# Menggunakan dekorator @st.cache_resource agar model dan scaler hanya dimuat sekali ke memori (tidak berulang saat tombol diklik)
@st.cache_resource
def load_ml_artifacts():
    # Menentukan lokasi path file model Gradient Boosting, SVM, dan StandardScaler di dalam folder 'models'
    gb_path = os.path.join("models", "gb_model.joblib")
    svm_path = os.path.join("models", "svm_model.joblib")
    scaler_path = os.path.join("models", "scaler.joblib")

    # Memuat ketiga artefak model dari disk menggunakan joblib
    gb = joblib.load(gb_path)
    svm = joblib.load(svm_path)
    scaler = joblib.load(scaler_path)
    return gb, svm, scaler

# Memanggil fungsi pemuatan model agar siap digunakan untuk inferensi di seluruh halaman
gb_model, svm_model, scaler = load_ml_artifacts()


# ==============================================================================
# HELPER EKSTRAKSI FITUR & PENYELARASAN KOLOM MODEL
# ==============================================================================
def fallback_extract_features(url: str) -> dict:
    """Fungsi ekstraksi fitur URL cadangan apabila modul feature_extractor.py tidak tersedia."""
    # Membersihkan spasi pada URL, mengubah ke huruf kecil, dan memecah struktur domain menggunakan urlparse
    u = str(url).strip()
    u_lower = u.lower()
    parsed = urlparse(u_lower if "://" in u_lower else "http://" + u_lower)
    hostname = parsed.netloc.split(":")[0]

    # Mendefinisikan daftar kata kunci sensitif yang umum dipakai dalam serangan phishing kampus
    suspicious_kws = ("login", "signin", "siakad", "sso", "verifikasi", "akun", "password", "update", "auth")

    # Memeriksa apakah domain merupakan domain resmi Universitas Halu Oleo dan menghitung jumlah tingkat subdomain
    is_official = 1 if (hostname == "uho.ac.id" or hostname.endswith(".uho.ac.id")) else 0
    parts = [p for p in hostname.split(".") if p]
    sub_count = max(0, len(parts) - 3) if hostname.endswith(".ac.id") else max(0, len(parts) - 2)

    # Mengembalikan dictionary berisi seluruh fitur leksikal dan struktural URL
    return {
        "hostname": hostname,
        "url_length": len(u),
        "is_https": 1 if u_lower.startswith("https://") else 0,
        "has_ip": 1 if re.match(r"^\d{1,3}(\.\d{1,3}){3}$", hostname) else 0,
        "dot_count": hostname.count("."),
        "hyphen_count": hostname.count("-"),
        "at_count": u.count("@"),
        "subdomain_count": sub_count,
        "has_suspicious_keyword": 1 if any(k in u_lower for k in suspicious_kws) else 0,
        "is_official_uho": is_official,
    }


def get_url_features_dict(url: str) -> dict:
    """Memanggil fungsi ekstraksi fitur dari feature_extractor.py secara fleksibel."""
    if feature_extractor is not None:
        # Mencari nama fungsi ekstraksi standar yang umum digunakan di dalam modul feature_extractor
        for fn_name in ("extract_features", "extract_url_features", "extract_lexical_features"):
            if hasattr(feature_extractor, fn_name):
                res = getattr(feature_extractor, fn_name)(url)
                if isinstance(res, pd.DataFrame):
                    return res.iloc[0].to_dict()
                if isinstance(res, dict):
                    return res

        # Jika nama standar tidak cocok, cari fungsi apa pun di dalam modul yang mengandung kata 'extract'
        for name, obj in inspect.getmembers(feature_extractor, inspect.isfunction):
            if "extract" in name.lower():
                res = obj(url)
                if isinstance(res, pd.DataFrame):
                    return res.iloc[0].to_dict()
                if isinstance(res, dict):
                    return res

    # Gunakan fungsi ekstraksi cadangan jika modul eksternal tidak tersedia atau tidak memiliki fungsi yang sesuai
    return fallback_extract_features(url)


def prepare_feature_vector(feat_dict: dict) -> pd.DataFrame:
    """Menyusun DataFrame fitur numerik sesuai urutan fitur saat pelatihan model."""
    # Mengambil daftar dan urutan nama kolom fitur asli yang tersimpan di dalam model GB atau Scaler
    if hasattr(gb_model, "feature_names_in_"):
        expected_cols = list(gb_model.feature_names_in_)
    elif hasattr(scaler, "feature_names_in_"):
        expected_cols = list(scaler.feature_names_in_)
    else:
        # Jika atribut tidak tersedia, ambil semua fitur bertipe numerik dari dictionary hasil ekstraksi
        expected_cols = [
            k for k, v in feat_dict.items()
            if isinstance(v, (int, float, np.number, bool))
        ]

    # Menyusun baris data fitur dalam format float dan mengembalikannya sebagai DataFrame satu baris
    row = {col: float(feat_dict.get(col, 0)) for col in expected_cols}
    return pd.DataFrame([row], columns=expected_cols)


# ==============================================================================
# BASIS PENGETAHUAN & MESIN INFERENSI FORWARD CHAINING + CERTAINTY FACTOR
# ==============================================================================

# Daftar aturan pakar (Knowledge Base) yang berisi ID aturan, kondisi IF, konklusi THEN, bobot CF pakar, dan rasional
KNOWLEDGE_BASE_RULES = [
    {
        "rule_id": "R1",
        "nama_aturan": "Penggunaan Alamat IP Langsung sebagai Hostname",
        "kondisi_if": "has_ip == 1 (hostname berupa alamat IPv4 mentah, mis. http://192.168.x.x/...)",
        "konklusi_then": "Indikasi kuat serangan phishing penyamaran server",
        "cf_pakar": 0.90,
        "rasional": "Portal akademik resmi selalu menggunakan nama domain terdaftar (.ac.id), bukan alamat IP numerik.",
    },
    {
        "rule_id": "R2",
        "nama_aturan": "Typosquatting / Peniruan Domain Kampus UHO",
        "kondisi_if": "'uho' terdapat pada hostname DAN is_official_uho == 0 (bukan uho.ac.id / *.uho.ac.id)",
        "konklusi_then": "Terdeteksi pemalsuan identitas domain Universitas Halu Oleo",
        "cf_pakar": 0.92,
        "rasional": "Penyerang sering mendaftarkan domain mirip kampus seperti uhoo.ac.id atau e-green-uho.site untuk mencuri kredensial.",
    },
    {
        "rule_id": "R3",
        "nama_aturan": "Penggunaan Top-Level Domain (TLD) Berisiko Tinggi",
        "kondisi_if": "Hostname berakhiran TLD berisiko (.xyz, .top, .tk, .ml, .ga, .cf, .gq, .buzz, .click, .site)",
        "konklusi_then": "Domain berasal dari ekstensi berbiaya murah yang sering disalahgunakan",
        "cf_pakar": 0.70,
        "rasional": "TLD non-institusional berbiaya rendah secara statistik mendominasi kampanye phishing massal.",
    },
    {
        "rule_id": "R4",
        "nama_aturan": "Teknik URL Spoofing Menggunakan Simbol '@'",
        "kondisi_if": "at_count > 0 (terdapat karakter '@' pada struktur URL)",
        "konklusi_then": "Terdeteksi manipulasi pengalihan host peramban",
        "cf_pakar": 0.85,
        "rasional": "Peramban mengabaikan teks sebelum simbol '@' dan mengarahkan pengguna ke domain asli di sebelah kanannya.",
    },
    {
        "rule_id": "R5",
        "nama_aturan": "Protokol HTTP Tanpa Enkripsi + Kata Kunci Sensitif",
        "kondisi_if": "is_https == 0 DAN has_suspicious_keyword == 1 pada domain non-resmi UHO",
        "konklusi_then": "Halaman autentikasi/verifikasi tidak terenkripsi di luar domain resmi",
        "cf_pakar": 0.80,
        "rasional": "Formulir login/SIAKAD palsu di server pihak ketiga tanpa SSL/TLS berisiko tinggi mencuri kata sandi.",
    },
    {
        "rule_id": "R6",
        "nama_aturan": "Anomali Panjang URL & Kedalaman Subdomain Berlebihan",
        "kondisi_if": "(url_length > 75 ATAU subdomain_count > 3) pada domain non-resmi UHO",
        "konklusi_then": "Struktur URL dikaburkan (obfuscation) untuk menyembunyikan domain utama",
        "cf_pakar": 0.60,
        "rasional": "URL phishing sering menyisipkan banyak subdomain/parameter panjang agar domain asli tidak terlihat di layar ponsel.",
    },
    {
        "rule_id": "R7",
        "nama_aturan": "Validasi Whitelist Subdomain Resmi UHO (*.uho.ac.id)",
        "kondisi_if": "is_official_uho == 1 (hostname == 'uho.ac.id' atau berakhiran '.uho.ac.id')",
        "konklusi_then": "Terverifikasi sebagai aset domain resmi Universitas Halu Oleo",
        "cf_pakar": 0.00,
        "rasional": "Mencegah False Positive pada subdomain resmi kampus yang masih memakai protokol HTTP (mis. lecture.uho.ac.id).",
    },
]


def run_forward_chaining_cf(url: str, feat: dict) -> dict:
    """Menjalankan penelusuran Forward Chaining dan perhitungan kombinasi Certainty Factor."""
    # Membersihkan URL dan mengekstrak seluruh variabel fakta leksikal dari dictionary fitur (dengan nilai default cadangan)
    u = str(url).strip().lower()
    parsed = urlparse(u if "://" in u else "http://" + u)
    hostname = str(feat.get("hostname", parsed.netloc.split(":")[0])).lower()

    is_official_uho = int(feat.get("is_official_uho", 1 if (hostname == "uho.ac.id" or hostname.endswith(".uho.ac.id")) else 0))
    is_https = int(feat.get("is_https", 1 if u.startswith("https://") else 0))
    has_ip = int(feat.get("has_ip", 1 if re.match(r"^\d{1,3}(\.\d{1,3}){3}$", hostname) else 0))
    at_count = int(feat.get("at_count", u.count("@")))
    url_length = int(feat.get("url_length", len(u)))
    subdomain_count = int(feat.get("subdomain_count", max(0, hostname.count(".") - 1)))
    has_kw = int(feat.get("has_suspicious_keyword", 0))

    triggered_rules = []

    # Aturan R7: Jika URL merupakan domain resmi UHO (*.uho.ac.id), langsung verifikasi aman (Whitelist) dan hentikan penelusuran
    if is_official_uho == 1:
        triggered_rules.append({
            "rule_id": "R7",
            "nama_aturan": "Validasi Whitelist Subdomain Resmi UHO (*.uho.ac.id)",
            "fakta_terpenuhi": f"is_official_uho = 1 (hostname = '{hostname}')",
            "cf_aturan": 0.00,
        })
        return {
            "status_pakar": "WHITELIST_UHO",
            "cf_gabungan": 0.0,
            "triggered_rules": triggered_rules,
            "jejak_cf": "Aturan R7 (Whitelist Resmi UHO) terpenuhi -> Domain resmi kampus terverifikasi.",
        }

    # --- Penelusuran Aturan Indikasi Phishing (R1 - R6) ---

    # R1: Mengecek apakah hostname menggunakan alamat IPv4 mentah alih-alih nama domain
    if has_ip == 1:
        triggered_rules.append({
            "rule_id": "R1",
            "nama_aturan": "Penggunaan Alamat IP Langsung sebagai Hostname",
            "fakta_terpenuhi": f"has_ip = 1 (hostname = '{hostname}')",
            "cf_aturan": 0.90,
        })

    # R2: Mengecek peniruan nama UHO (typosquatting) pada hostname yang bukan domain resmi UHO
    if ("uho" in hostname) and is_official_uho == 0:
        triggered_rules.append({
            "rule_id": "R2",
            "nama_aturan": "Typosquatting / Peniruan Domain Kampus UHO",
            "fakta_terpenuhi": f"hostname = '{hostname}' mengandung 'uho' tetapi is_official_uho = 0",
            "cf_aturan": 0.92,
        })

    # R3: Mengecek apakah domain menggunakan ekstensi TLD murah yang sering dipakai untuk serangan phishing
    risky_tlds = (".xyz", ".top", ".tk", ".ml", ".ga", ".cf", ".gq", ".buzz", ".click", ".site")
    matched_tld = next((t for t in risky_tlds if hostname.endswith(t)), None)
    if matched_tld is not None:
        triggered_rules.append({
            "rule_id": "R3",
            "nama_aturan": "Penggunaan Top-Level Domain (TLD) Berisiko Tinggi",
            "fakta_terpenuhi": f"hostname = '{hostname}' menggunakan TLD berisiko '{matched_tld}'",
            "cf_aturan": 0.70,
        })

    # R4: Mengecek keberadaan simbol '@' yang digunakan untuk mengaburkan alamat host sebenarnya
    if at_count > 0:
        triggered_rules.append({
            "rule_id": "R4",
            "nama_aturan": "Teknik URL Spoofing Menggunakan Simbol '@'",
            "fakta_terpenuhi": f"at_count = {at_count} (terdapat karakter '@' pada URL)",
            "cf_aturan": 0.85,
        })

    # R5: Mengecek keberadaan kata kunci sensitif (misal: login/siakad) dengan bobot CF lebih tinggi jika tanpa HTTPS
    if is_https == 0 and has_kw == 1:
        triggered_rules.append({
            "rule_id": "R5",
            "nama_aturan": "Protokol HTTP Tanpa Enkripsi + Kata Kunci Sensitif",
            "fakta_terpenuhi": f"is_https = 0 dan has_suspicious_keyword = 1 pada '{hostname}'",
            "cf_aturan": 0.80,
        })
    elif has_kw == 1:
        triggered_rules.append({
            "rule_id": "R5",
            "nama_aturan": "Kata Kunci Sensitif Akademik/Login pada Domain Non-Resmi",
            "fakta_terpenuhi": f"has_suspicious_keyword = 1 dan is_official_uho = 0 pada '{hostname}'",
            "cf_aturan": 0.65,
        })

    # R6: Mengecek anomali struktur URL yang terlalu panjang (>75 karakter) atau memiliki subdomain terlalu dalam (>3 tingkat)
    if url_length > 75 or subdomain_count > 3:
        triggered_rules.append({
            "rule_id": "R6",
            "nama_aturan": "Anomali Panjang URL & Kedalaman Subdomain Berlebihan",
            "fakta_terpenuhi": f"url_length = {url_length}, subdomain_count = {subdomain_count}",
            "cf_aturan": 0.60,
        })

    # Jika tidak ada satu pun aturan R1-R7 yang terpicu, kembalikan status pakar NETRAL
    if not triggered_rules:
        return {
            "status_pakar": "NETRAL",
            "cf_gabungan": 0.0,
            "triggered_rules": [],
            "jejak_cf": "Tidak ada aturan R1–R7 yang terpicu (CF = 0,00%).",
        }

    # Menghitung kombinasi sekuensial Certainty Factor: CF_comb = CF1 + CF2 * (1 - CF1) dan mencatat jejak perhitungannya
    cf_vals = [r["cf_aturan"] for r in triggered_rules]
    cf_comb = cf_vals[0]
    steps = [f"{cf_vals[0]:.2f}"]
    for nxt in cf_vals[1:]:
        prev = cf_comb
        cf_comb = prev + nxt * (1.0 - prev)
        steps.append(f"{prev:.2f} + {nxt:.2f}×(1 - {prev:.2f}) = {cf_comb:.4f}")

    # Menentukan tingkat keparahan aturan pakar (KRITIS jika CF >= 0.80, MODERAT jika < 0.80)
    status = "ATURAN_KRITIS" if cf_comb >= 0.80 else "ATURAN_MODERAT"
    jejak = (
        f"CF Tunggal ({triggered_rules[0]['rule_id']}) = {cf_comb*100:.2f}%"
        if len(cf_vals) == 1
        else f"Kombinasi Sekuensial CF: {' -> '.join(steps)} ({cf_comb*100:.2f}%)"
    )

    return {
        "status_pakar": status,
        "cf_gabungan": cf_comb,
        "triggered_rules": triggered_rules,
        "jejak_cf": jejak,
    }


# ==============================================================================
# ROUTER PEMILIHAN ARSITEKTUR OTOMATIS (ADAPTIVE ARCHITECTURE SELECTION)
# ==============================================================================
def analyze_url_auto_architecture(url: str) -> dict:
    """
    Mengevaluasi URL pada seluruh lapisan model, lalu secara otomatis memilih
    arsitektur terbaik (Hibrida vs Independen) berdasarkan konteks domain & bukti fitur.
    """
    # Mengekstrak fitur URL, menyelaraskan kolom vektor, serta melakukan standarisasi fitur untuk SVM
    feat_dict = get_url_features_dict(url)
    X_df = prepare_feature_vector(feat_dict)
    X_scaled = scaler.transform(X_df)

    # 1. Menghitung probabilitas prediksi dari Gradient Boosting, SVM, rata-rata ensemble ML, serta skor CF sistem pakar
    prob_gb = float(gb_model.predict_proba(X_df)[0][1])
    prob_svm = float(svm_model.predict_proba(X_scaled)[0][1])
    prob_ml_ensemble = 0.5 * prob_gb + 0.5 * prob_svm

    pakar_res = run_forward_chaining_cf(url, feat_dict)
    cf_pakar = pakar_res["cf_gabungan"]
    status_pakar = pakar_res["status_pakar"]
    aturan_list = ", ".join(r["rule_id"] for r in pakar_res["triggered_rules"])

    # 2. Memilih jalur arsitektur pengambilan keputusan secara adaptif sesuai kondisi hasil evaluasi
    if status_pakar == "WHITELIST_UHO":
        # # Jalur 1: Hibrida (Whitelist R7 + Ensemble ML) -> Meredam risiko ML hingga 90% untuk domain resmi kampus
        skor_akhir = prob_ml_ensemble * 0.10
        kategori_arsitektur = "Arsitektur Hibrida (Sistem Pakar + Ensemble ML)"
        arsitektur_terpilih = "Hibrida — Koreksi Whitelist Resmi UHO (Aturan R7 + GB & SVM)"
        alasan_ringkas = "Domain resmi kampus (*.uho.ac.id) terdeteksi; Aturan R7 otomatis meredam risiko ML sebesar 90%."
        penjelasan_mengapa = (
            f"Sistem secara otomatis mengaktifkan <strong>Arsitektur Hibrida (Sistem Pakar R7 + Ensemble ML)</strong> karena "
            f"<em>hostname</em> teridentifikasi sebagai domain resmi Universitas Halu Oleo (<code>is_official_uho = 1</code>). "
            f"Jika hanya mengandalkan model Machine Learning independen, URL ini memperoleh probabilitas risiko awal sebesar "
            f"<strong>{prob_ml_ensemble*100:.2f}%</strong> (Gradient Boosting: {prob_gb*100:.2f}%, SVM: {prob_svm*100:.2f}%) "
            f"yang berisiko memicu kesalahan deteksi (<em>False Positive</em>) pada portal kampus. Melalui jalur hibrida, "
            f"<strong>Aturan R7 (Whitelist UHO)</strong> otomatis meredam skor risiko awal sebesar 90% (<code>0,10 × {prob_ml_ensemble*100:.2f}%</code>) "
            f"sehingga menghasilkan skor akhir aman sebesar <strong>{skor_akhir*100:.2f}%</strong>."
        )

    elif status_pakar == "ATURAN_KRITIS" and prob_ml_ensemble < 0.50:
        # Jalur 2: Independen Sistem Pakar -> Menangani serangan spesifik kampus yang tidak terdeteksi oleh ML (<50%)
        skor_akhir = cf_pakar
        kategori_arsitektur = "Arsitektur Independen (Sistem Pakar: Forward Chaining & CF)"
        arsitektur_terpilih = f"Independen — Sistem Pakar Dominan ({aturan_list})"
        alasan_ringkas = f"Serangan spesifik kampus ({aturan_list}) lolos dari ML (<50%), sehingga Sistem Pakar mengambil alih keputusan."
        penjelasan_mengapa = (
            f"Sistem secara otomatis mengaktifkan <strong>Arsitektur Independen Sistem Pakar (Forward Chaining & Certainty Factor)</strong> "
            f"sebagai mekanisme pengaman utama. Model Machine Learning memberikan skor rendah (<strong>{prob_ml_ensemble*100:.2f}%</strong>) "
            f"karena pola URL belum pernah dijumpai pada data latih global, namun mesin <strong>Forward Chaining</strong> menangkap "
            f"pelanggaran aturan kritis (<strong>{aturan_list}</strong>) dengan keyakinan <strong>CF = {cf_pakar*100:.2f}%</strong>. "
            f"Untuk mencegah <em>False Negative</em>, keputusan akhir langsung ditetapkan berdasarkan bobot pakar sebesar <strong>{skor_akhir*100:.2f}%</strong>."
        )

    elif status_pakar in ("ATURAN_KRITIS", "ATURAN_MODERAT"):
        # Jalur 3: Hibrida Penuh (Kedua paradigma ML & Sistem Pakar aktif dan difusikan)
        if status_pakar == "ATURAN_KRITIS":
            skor_akhir = max(prob_ml_ensemble, cf_pakar)
            rumus_fusi = f"fusi kritis <code>max(P_ML, CF) = max({prob_ml_ensemble*100:.2f}%, {cf_pakar*100:.2f}%)</code>"
        else:
            skor_akhir = 0.60 * prob_ml_ensemble + 0.40 * cf_pakar
            rumus_fusi = f"fusi berbobot <code>0,60×{prob_ml_ensemble*100:.2f}% + 0,40×{cf_pakar*100:.2f}%</code>"

        kategori_arsitektur = "Arsitektur Hibrida (Ensemble ML + Forward Chaining & CF)"
        arsitektur_terpilih = f"Hibrida — Fusi Penuh ML & Sistem Pakar ({aturan_list})"
        alasan_ringkas = f"Pola statistik ML dan aturan pakar ({aturan_list}) sama-sama aktif dan digabungkan."
        penjelasan_mengapa = (
            f"Sistem secara otomatis mengaktifkan <strong>Arsitektur Hibrida Penuh (Ensemble ML + Forward Chaining & Certainty Factor)</strong> "
            f"karena kedua paradigma deteksi menemukan bukti ancaman secara bersamaan. Lapisan Machine Learning mendeteksi anomali "
            f"leksikal dengan probabilitas <strong>{prob_ml_ensemble*100:.2f}%</strong> (GB: {prob_gb*100:.2f}%, SVM: {prob_svm*100:.2f}%), "
            f"sementara lapisan Sistem Pakar memicu aturan <strong>{aturan_list}</strong> dengan <strong>CF = {cf_pakar*100:.2f}%</strong>. "
            f"Melalui {rumus_fusi}, diperoleh skor keputusan akhir sebesar <strong>{skor_akhir*100:.2f}%</strong>."
        )

    else:
        # Jalur 4: Independen Machine Learning -> Dipilih saat domain bersifat eksternal umum tanpa aturan pakar yang terpicu (CF = 0%) (URL umum/eksternal tanpa pemicu aturan pakar R1-R7)
        if abs(prob_gb - prob_svm) > 0.35:
            # Jika selisih prediksi antara GB dan SVM terlalu jauh (>35%), pilih model tunggal yang keyakinannya paling jauh dari batas ragu (0.5)
            if abs(prob_gb - 0.5) >= abs(prob_svm - 0.5):
                skor_akhir = prob_gb
                kategori_arsitektur = "Arsitektur Independen (Model Tunggal: Gradient Boosting)"
                arsitektur_terpilih = "Independen — Gradient Boosting Classifier (Aturan Pakar Netral)"
                detail_ml = (
                    f"Antara kedua model ML, <strong>Gradient Boosting</strong> menunjukkan tingkat keyakinan paling tegas "
                    f"(<strong>{prob_gb*100:.2f}%</strong> dibanding SVM {prob_svm*100:.2f}%) dalam memisahkan pola fitur non-linear URL ini."
                )
            else:
                skor_akhir = prob_svm
                kategori_arsitektur = "Arsitektur Independen (Model Tunggal: SVM - RBF)"
                arsitektur_terpilih = "Independen — Support Vector Machine RBF (Aturan Pakar Netral)"
                detail_ml = (
                    f"Antara kedua model ML, <strong>SVM (Kernel RBF)</strong> menunjukkan margin keputusan paling tegas "
                    f"(<strong>{prob_svm*100:.2f}%</strong> dibanding GB {prob_gb*100:.2f}%) pada ruang fitur terstandardisasi."
                )
        else:
            # Jika kedua model ML sepakat (selisih <= 35%), gunakan nilai rata-rata dari Ensemble ML (GB + SVM)
            skor_akhir = prob_ml_ensemble
            kategori_arsitektur = "Arsitektur Independen (Ensemble ML: Gradient Boosting + SVM)"
            arsitektur_terpilih = "Independen — Ensemble Machine Learning (GB + SVM)"
            detail_ml = (
                f"Kedua model Machine Learning mencapai konsensus kuat: <strong>Gradient Boosting ({prob_gb*100:.2f}%)</strong> "
                f"dan <strong>SVM RBF ({prob_svm*100:.2f}%)</strong>."
            )

        # Menyusun ringkasan dan narasi alasan pemilihan arsitektur untuk ditampilkan di antarmuka web
        alasan_ringkas = "Domain eksternal umum tanpa aturan pakar UHO/heuristik (CF = 0%); keputusan diserahkan ke ML."
        penjelasan_mengapa = (
            f"Sistem secara otomatis memilih <strong>{kategori_arsitektur}</strong>. Mesin Forward Chaining telah memeriksa seluruh "
            f"aturan basis pengetahuan (R1–R7), namun URL ini merupakan domain eksternal umum yang tidak meniru entitas kampus UHO "
            f"maupun melanggar aturan heuristik statis (<strong>CF Pakar = 0,00%</strong>). Karena aturan pakar berada pada kondisi netral, "
            f"router adaptif menyerahkan keputusan 100% kepada lapisan <em>Machine Learning</em> yang memiliki generalisasi statistik tinggi "
            f"pada pola phishing global. {detail_ml} Skor akhir ditetapkan sebesar <strong>{skor_akhir*100:.2f}%</strong>."
        )

    # Menentukan label akhir (PHISHING jika skor >= 0.50) dan mengembalikan seluruh rincian hasil analisis dalam bentuk dictionary
    is_phishing = skor_akhir >= 0.50
    return {
        "url": url,
        "kategori_arsitektur": kategori_arsitektur,
        "arsitektur_terpilih": arsitektur_terpilih,
        "alasan_ringkas": alasan_ringkas,
        "is_phishing": is_phishing,
        "skor_akhir": skor_akhir,
        "prob_gb": prob_gb,
        "prob_svm": prob_svm,
        "prob_ml_ensemble": prob_ml_ensemble,
        "cf_pakar": cf_pakar,
        "status_pakar": status_pakar,
        "triggered_rules": pakar_res["triggered_rules"],
        "jejak_cf": pakar_res["jejak_cf"],
        "penjelasan_mengapa": penjelasan_mengapa,
        "feat_dict": feat_dict,
    }


# ==============================================================================
# HEADER UTAMA APLIKASI
# ==============================================================================
# Menampilkan judul utama aplikasi dan subjudul deskripsi arsitektur di bagian atas halaman
st.title("🛡️ Sistem Deteksi URL Phishing Portal Kampus UHO")
st.markdown(
    "**Arsitektur Adaptif Otomatis:** *Gradient Boosting, Support Vector Machine (SVM), Forward Chaining, dan Certainty Factor*"
)

# Membuat tiga tab navigasi utama: Analisis Tunggal, Pengujian Massal CSV, dan Dokumentasi Arsitektur
tab_single, tab_batch, tab_arch = st.tabs([
    "🔍 Analisis URL Tunggal",
    "📂 Pengujian Massal (CSV)",
    "🧠 Basis Pengetahuan & Arsitektur",
])


# ==============================================================================
# TAB 1: ANALISIS URL TUNGGAL
# ==============================================================================
with tab_single:
    # Menampilkan subjudul dan instruksi singkat cara kerja pemilihan arsitektur adaptif
    st.subheader("Uji Keamanan Tautan Portal Akademik")
    st.caption(
        "Sistem secara otomatis mengevaluasi konteks domain dan karakteristik leksikal URL untuk menentukan "
        "apakah keputusan terbaik menggunakan **Arsitektur Hibrida** atau **Arsitektur Independen**."
    )

    # Menginisialisasi nilai default kolom input URL di dalam session_state Streamlit jika belum ada
    if "url_input" not in st.session_state:
        st.session_state["url_input"] = "https://siakad.uho.ac.id/"

    # Membuat 4 kolom tombol contoh URL cepat (Sah HTTPS, Sah HTTP UHO, Phishing UHO, dan Phishing Eksternal)
    col_ex1, col_ex2, col_ex3, col_ex4 = st.columns(4)
    with col_ex1:
        if st.button("✅ Contoh Sah (SIAKAD UHO)", use_container_width=True):
            st.session_state["url_input"] = "https://siakad.uho.ac.id/"
    with col_ex2:
        if st.button("🌐 Contoh Sah (HTTP UHO)", use_container_width=True):
            st.session_state["url_input"] = "http://lecture.uho.ac.id/"
    with col_ex3:
        if st.button("⚠️ Contoh Phishing (Typosquatting)", use_container_width=True):
            st.session_state["url_input"] = "http://e-green-uho.site/login?session=6"
    with col_ex4:
        if st.button("🚨 Contoh Phishing (Eksternal)", use_container_width=True):
            st.session_state["url_input"] = "http://guacamayo.net/portal/linkedln/linklde/index.html"

    # Menampilkan kotak input teks untuk mengetikkan atau menempelkan URL yang akan diuji
    url_input = st.text_input(
        "Masukkan alamat URL yang ingin diperiksa:",
        key="url_input",
        placeholder="Contoh: https://siakad.uho.ac.id/ atau http://uhoo.ac.id/login",
    )

    # Menjalankan proses analisis ketika tombol utama 'Analisis URL' ditekan oleh pengguna
    if st.button("🔎 Analisis URL", type="primary"):
        if not url_input.strip():
            # Menampilkan peringatan jika kolom input URL masih kosong
            st.warning("Silakan masukkan alamat URL terlebih dahulu.")
        else:
            # Memanggil fungsi router arsitektur adaptif untuk menganalisis URL yang dimasukkan
            res = analyze_url_auto_architecture(url_input.strip())

            # 1. Menampilkan spanduk peringatan merah (jika PHISHING) atau spanduk hijau (jika AMAN)
            if res["is_phishing"]:
                st.error(
                    f"🚨 **PERINGATAN: TERDETEKSI PHISHING** — Skor Risiko Akhir: **{res['skor_akhir']*100:.2f}%** "
                    f"| **Arsitektur Aktif:** `{res['arsitektur_terpilih']}`"
                )
            else:
                st.success(
                    f"✅ **AMAN: URL SAH / TERVERIFIKASI** — Skor Risiko Akhir: **{res['skor_akhir']*100:.2f}%** "
                    f"| **Arsitektur Aktif:** `{res['arsitektur_terpilih']}`"
                )

            # 2. Merender kartu HTML penjelasan alasan pemilihan arsitektur dan dasar pengambilan keputusan
            card_cls = "explain-card-phish" if res["is_phishing"] else "explain-card-safe"
            st.markdown(
                f"""
                <div class="{card_cls}">
                    <strong>🧭 Mengapa Arsitektur Ini Dipilih Otomatis & Mengapa Hasilnya Demikian?</strong><br/>
                    <span style="font-size:0.9rem; color:#334155;"><strong>Paradigma Keputusan:</strong> {res['kategori_arsitektur']}</span><br/><br/>
                    {res['penjelasan_mengapa']}
                </div>
                """,
                unsafe_allow_html=True,
            )

            # 3. Menampilkan 4 kartu metrik skor probabilitas (GB, SVM, CF Pakar, dan Skor Akhir) secara berdampingan
            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Probabilitas Gradient Boosting", f"{res['prob_gb']*100:.2f}%")
            m2.metric("Probabilitas SVM (RBF)", f"{res['prob_svm']*100:.2f}%")
            m3.metric("Certainty Factor (CF Pakar)", f"{res['cf_pakar']*100:.2f}%")
            m4.metric(
                "Skor Keputusan Akhir",
                f"{res['skor_akhir']*100:.2f}%",
                delta="Hibrida" if "Hibrida" in res["kategori_arsitektur"] else "Independen",
                delta_color="off",
            )

            # 4. Menampilkan log jejak inferensi Forward Chaining dan tabel aturan pakar yang terpicu
            st.markdown("#### 🧩 Jejak Inferensi Forward Chaining & Certainty Factor")
            st.caption(f"**Log Perhitungan CF:** {res['jejak_cf']}")
            if res["triggered_rules"]:
                rules_df = pd.DataFrame(res["triggered_rules"])
                rules_df["cf_aturan"] = rules_df["cf_aturan"].apply(lambda x: f"{x*100:.2f}%")
                rules_df.columns = ["ID Aturan", "Nama Aturan Pakar", "Fakta URL yang Terpenuhi", "Bobot CF"]
                st.dataframe(rules_df, use_container_width=True, hide_index=True)
            else:
                st.info(
                    "Tidak ada aturan heuristik/pakar spesifik (R1–R7) yang terpicu pada struktur URL ini "
                    "(**CF Pakar = 0,00%**), sehingga router otomatis mendelegasikan keputusan ke **Arsitektur Independen ML**."
                )

            # 5. Menampilkan rincian seluruh nilai atribut fitur leksikal URL di dalam panel lipat (expander)
            with st.expander("🔬 Lihat Detail Hasil Ekstraksi Fitur Leksikal URL", expanded=True):
                feat_rows = [{"Atribut Fitur": k, "Nilai": str(v)} for k, v in res["feat_dict"].items()]
                st.dataframe(pd.DataFrame(feat_rows), use_container_width=True, hide_index=True)


# ==============================================================================
# TAB 2: PENGUJIAN MASSAL (CSV)
# ==============================================================================
with tab_batch:
    # Menampilkan subjudul dan panduan format file CSV yang dibutuhkan untuk analisis massal    
    st.subheader("Pengujian Massal Daftar URL (Pemilihan Arsitektur Otomatis)")
    st.write(
        "Unggah berkas `.csv` yang memiliki kolom bernama **`url`** untuk menguji ratusan tautan sekaligus. "
        "Setiap baris URL akan dirutekan secara otomatis ke **Arsitektur Hibrida** atau **Arsitektur Independen** yang paling sesuai."
    )

    # Membuat komponen unggah file (file uploader) khusus ekstensi .csv
    uploaded_csv = st.file_uploader("Unggah berkas CSV berisi daftar URL", type=["csv"])
    if uploaded_csv is not None:
        # Membaca isi berkas CSV ke DataFrame dan mendeteksi nama kolom URL secara otomatis (case-insensitive)
        df_in = pd.read_csv(uploaded_csv)
        url_col = next((c for c in df_in.columns if c.lower() in ["url", "urls", "link"]), None)
        if url_col is None:
            # Menampilkan pesan error jika kolom 'url' tidak ditemukan di dalam CSV 
            st.error("Berkas CSV harus memiliki kolom bernama 'url'.")
        else:
            # Melakukan iterasi untuk menganalisis setiap baris URL dan menyimpan seluruh metrik ke dalam list
            results_batch = []
            for raw_u in df_in[url_col].astype(str):
                r = analyze_url_auto_architecture(raw_u)
                results_batch.append({
                    "URL": raw_u,
                    "Prediksi": "PHISHING" if r["is_phishing"] else "AMAN",
                    "Skor_Akhir (%)": round(r["skor_akhir"] * 100, 2),
                    "Kategori_Metode": "Hibrida" if "Hibrida" in r["kategori_arsitektur"] else "Independen",
                    "Arsitektur_Terpilih_Otomatis": r["arsitektur_terpilih"],
                    "Prob_GB (%)": round(r["prob_gb"] * 100, 2),
                    "Prob_SVM (%)": round(r["prob_svm"] * 100, 2),
                    "CF_Pakar (%)": round(r["cf_pakar"] * 100, 2),
                    "Alasan_Pemilihan_Arsitektur": r["alasan_ringkas"],
                })
            
            # Mengonversi hasil analisis massal menjadi DataFrame, menampilkannya dalam tabel, dan menyediakan tombol unduh CSV
            res_batch_df = pd.DataFrame(results_batch)
            st.success(f"Selesai menganalisis {len(res_batch_df)} URL dengan pemilihan arsitektur adaptif otomatis.")
            st.dataframe(res_batch_df, use_container_width=True, hide_index=True)

            csv_bytes = res_batch_df.to_csv(index=False).encode("utf-8")
            st.download_button(
                "⬇️ Unduh Hasil Analisis CSV",
                data=csv_bytes,
                file_name="hasil_deteksi_phishing_uho.csv",
                mime="text/csv",
            )


# ==============================================================================
# TAB 3: BASIS PENGETAHUAN & ARSITEKTUR (GAMBARAN PENUH)
# ==============================================================================
with tab_arch:
    # Menampilkan subjudul dan ringkasan konsep Adaptive Hybrid Intelligence yang diterapkan sistem
    st.subheader("Gambaran Penuh Arsitektur Sistem & Mekanisme Pemilihan Otomatis")
    st.write(
        "Sistem ini menerapkan arsitektur **Adaptive Hybrid Intelligence** yang menggabungkan dua model "
        "*Machine Learning* (**Gradient Boosting** dan **Support Vector Machine**) dengan **Sistem Pakar** "
        "(**Forward Chaining** dan **Certainty Factor**). Alih-alih memaksa pengguna memilih model secara manual, "
        "sistem memiliki **Router Keputusan Adaptif** yang otomatis memilih arsitektur paling optimal untuk setiap URL."
    )

    # 1. Membuat diagram alur pipa pemrosesan (End-to-End Pipeline) menjadi 5 kolom langkah berurutan
    st.markdown("### 1. Alur Pipa Pemrosesan (*End-to-End Adaptive Pipeline*)")
    p1, p2, p3, p4, p5 = st.columns(5)
    with p1:
        st.markdown(
            '<div class="pipeline-step">1. Input URL<br/><small>Tautan Tunggal / CSV</small></div>',
            unsafe_allow_html=True,
        )
    with p2:
        st.markdown(
            '<div class="pipeline-step">2. Ekstraksi Leksikal<br/><small>Fitur Struktural URL</small></div>',
            unsafe_allow_html=True,
        )
    with p3:
        st.markdown(
            '<div class="pipeline-step">3. Evaluasi Paralel<br/><small>GB + SVM + FC & CF</small></div>',
            unsafe_allow_html=True,
        )
    with p4:
        st.markdown(
            '<div class="pipeline-step">4. Router Adaptif<br/><small>Pilih Hibrida / Independen</small></div>',
            unsafe_allow_html=True,
        )
    with p5:
        st.markdown(
            '<div class="pipeline-step">5. Keputusan & XAI<br/><small>Skor Risiko + Penjelasan</small></div>',
            unsafe_allow_html=True,
        )

    st.markdown("---")

    # 2. Merender 3 kartu spesifikasi arsitektur untuk masing-masing model (Gradient Boosting, SVM, dan Sistem Pakar)
    st.markdown("### 2. Spesifikasi & Arsitektur Mendalam Tiap Model")
    col_m1, col_m2, col_m3 = st.columns(3)

    with col_m1:
        # Kartu penjelasan arsitektur, cara kerja, kelebihan, dan kelemahan Gradient Boosting
        st.markdown(
            """
            <div class="arch-box">
                <div class="arch-title">🌲 Model 1: Gradient Boosting Classifier</div>
                <p><strong>Paradigma:</strong> <em>Sequential Ensemble Learning</em> (Berbasis Pohon Keputusan CART).</p>
                <p><strong>Cara Kerja Arsitektur:</strong> Membangun rangkaian pohon keputusan secara bertahap (<em>stage-wise additive modeling</em>). Setiap pohon baru memprediksi gradien negatif dari fungsi kerugian <em>Log-Loss</em> untuk memperbaiki kesalahan residual pohon sebelumnya.</p>
                <p><strong>Kekuatan Utama:</strong> Sangat akurat menangkap pola interaksi non-linear antarfitur leksikal URL (akurasi uji global <strong>92,26%</strong>, portal UHO <strong>93,42%</strong>).</p>
                <p><strong>Kelemahan Jika Berdiri Sendiri:</strong> Dapat menghasilkan <em>False Positive</em> pada subdomain resmi UHO yang jarang muncul di dataset pelatihan.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with col_m2:
        # Kartu penjelasan arsitektur, cara kerja, kelebihan, dan kelemahan Support Vector Machine (SVM)
        st.markdown(
            """
            <div class="arch-box">
                <div class="arch-title">📐 Model 2: Support Vector Machine (SVM - RBF)</div>
                <p><strong>Paradigma:</strong> <em>Kernel-Based Margin Classifier</em> + <code>StandardScaler</code>.</p>
                <p><strong>Cara Kerja Arsitektur:</strong> Menormalisasi fitur ke distribusi standar (μ=0, σ=1), lalu memproyeksikannya ke ruang berdimensi tinggi memakai kernel <em>Radial Basis Function</em> <code>K(x, x') = exp(-γ ||x - x'||²)</code> untuk mencari <em>hyperplane</em> pemisah bermargin maksimal.</p>
                <p><strong>Kekuatan Utama:</strong> Memiliki <strong>Precision tertinggi (97,12%)</strong> pada data uji global (akurasi global <strong>92,50%</strong>).</p>
                <p><strong>Kelemahan Jika Berdiri Sendiri:</strong> Sangat sensitif terhadap fitur protokol <code>is_https = 0</code>, sehingga portal resmi UHO berbasis HTTP salah diklasifikasikan sebagai phishing (akurasi subset UHO turun ke <strong>90,79%</strong>).</p>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with col_m3:
        # Kartu penjelasan arsitektur, cara kerja, kelebihan, dan kelemahan Sistem Pakar (Forward Chaining & CF)
        st.markdown(
            """
            <div class="arch-box">
                <div class="arch-title">🧠 Model 3: Sistem Pakar (FC & Certainty Factor)</div>
                <p><strong>Paradigma:</strong> <em>Rule-Based Symbolic Reasoning</em> (<em>Data-Driven Inference</em>).</p>
                <p><strong>Cara Kerja Arsitektur:</strong></p>
                <ul>
                    <li><strong>Forward Chaining:</strong> Mencocokkan fakta URL di <em>working memory</em> secara maju terhadap basis aturan produksi <code>R1</code>–<code>R7</code>.</li>
                    <li><strong>Certainty Factor (CF):</strong> Mengukur kepastian aturan dan menggabungkan aturan aktif menggunakan persamaan <code>CF_comb = CF₁ + CF₂ × (1 - CF₁)</code>.</li>
                </ul>
                <p><strong>Kekuatan Utama:</strong> Deterministik, transparan, serta melindungi domain kampus UHO (<code>R2</code> & <code>R7</code>) tanpa perlu melatih ulang model.</p>
                <p><strong>Kelemahan Jika Berdiri Sendiri:</strong> Tidak mengenali phishing umum di luar aturan statis (<code>CF = 0%</code>).</p>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.markdown("---")

    # 3. Menampilkan subjudul dan tabel matriks kondisi logika router otomatis (Hibrida vs. Independen)
    st.markdown("### 3. Logika Pemilihan Otomatis: Kapan Hibrida vs. Kapan Independen?")
    st.write(
        "Router adaptif mengevaluasi hasil dari ketiga komponen di atas dan **secara otomatis menentukan arsitektur terbaik** "
        "berdasarkan 4 kondisi berikut:"
    )

    # Menyusun tabel aturan pengambilan keputusan (4 skenario routing adaptif) dan merendernya tanpa kolom indeks
    routing_df = pd.DataFrame([
        {
            "Kondisi URL yang Terdeteksi": "1. Domain Resmi Portal UHO (is_official_uho = 1)",
            "Arsitektur yang Dipilih Otomatis": "Hibrida (Sistem Pakar R7 + Ensemble ML)",
            "Kategori": "Hibrida",
            "Mekanisme & Alasan Teknis": "Aturan Whitelist R7 otomatis meredam probabilitas risiko ML sebesar 90% (0,10 × P_ML) untuk mencegah False Positive pada portal UHO (termasuk portal HTTP).",
        },
        {
            "Kondisi URL yang Terdeteksi": "2. Domain Non-Resmi & Aturan Pakar R1–R6 Terpicu (CF > 0) + ML Aktif",
            "Arsitektur yang Dipilih Otomatis": "Hibrida (Fusi Penuh: GB + SVM + FC & CF)",
            "Kategori": "Hibrida",
            "Mekanisme & Alasan Teknis": "Menggabungkan bukti statistik ML dan aturan pakar menggunakan max(P_ML, CF) untuk aturan kritis (CF ≥ 80%) atau fusi berbobot 60% ML + 40% CF.",
        },
        {
            "Kondisi URL yang Terdeteksi": "3. Serangan Spesifik Kampus (CF ≥ 80%) namun Skor ML Rendah (< 50%)",
            "Arsitektur yang Dipilih Otomatis": "Independen: Sistem Pakar (Forward Chaining & CF)",
            "Kategori": "Independen",
            "Mekanisme & Alasan Teknis": "Melindungi sistem dari serangan typosquatting baru (zero-day) yang belum dikenal data latih ML dengan menyerahkan keputusan langsung pada CF pakar.",
        },
        {
            "Kondisi URL yang Terdeteksi": "4. Domain Eksternal Umum & Aturan Pakar Netral (CF = 0%)",
            "Arsitektur yang Dipilih Otomatis": "Independen: Ensemble ML (GB + SVM) atau Model ML Paling Tegas",
            "Kategori": "Independen",
            "Mekanisme & Alasan Teknis": "Ketika aturan pakar tidak relevan (CF = 0%), router menyerahkan 100% keputusan kepada generalisasi statistik Machine Learning (akurasi global 92,88%, ROC-AUC 97,33%).",
        },
    ])
    st.dataframe(routing_df, use_container_width=True, hide_index=True)

    # Menampilkan persamaan matematis rata-rata Ensemble ML dan fungsi sepotong (piecewise) skor akhir menggunakan LaTeX
    st.markdown("#### Formulasi Matematis Router Keputusan Adaptif")
    st.latex(r"P_{\text{ML}}(x) = 0{,}5 \cdot P_{\text{GB}}(x) + 0{,}5 \cdot P_{\text{SVM}}(x)")
    st.latex(
        r"S_{\text{Akhir}}(x) = \begin{cases}"
        r"0{,}10 \cdot P_{\text{ML}}(x), & \text{jika } R_7 \text{ aktif (Hibrida: Whitelist UHO + ML)} \\"
        r"CF_{\text{pakar}}(x), & \text{jika } CF_{\text{pakar}}(x) \ge 0{,}80 \text{ dan } P_{\text{ML}}(x) < 0{,}50 \text{ (Independen: Sistem Pakar)} \\"
        r"\max\big(P_{\text{ML}}(x),\, CF_{\text{pakar}}(x)\big), & \text{jika } CF_{\text{pakar}}(x) \ge 0{,}80 \text{ dan } P_{\text{ML}}(x) \ge 0{,}50 \text{ (Hibrida: Fusi Kritis)} \\"
        r"0{,}60 \cdot P_{\text{ML}}(x) + 0{,}40 \cdot CF_{\text{pakar}}(x), & \text{jika } 0 < CF_{\text{pakar}}(x) < 0{,}80 \text{ (Hibrida: Fusi Berbobot)} \\"
        r"P_{\text{ML}}(x)\ \text{atau}\ P_{\text{ML\_dominan}}(x), & \text{jika } CF_{\text{pakar}}(x) = 0 \text{ (Independen: Machine Learning)}"
        r"\end{cases}"
    )

    st.markdown("---")

    # 4. Menampilkan perbandingan metrik evaluasi empiris (Holdout 80:20) dalam dua kolom berdampingan (Global vs. Portal UHO)
    st.markdown("### 4. Perbandingan Performa Empiris (Holdout 80:20)")
    col_perf1, col_perf2 = st.columns(2)
    with col_perf1:
        # Tabel metrik performa model pada data uji keseluruhan (2.080 baris)
        st.markdown("**A. Data Uji Keseluruhan (2.080 Baris)**")
        perf_global = pd.DataFrame([
            {"Arsitektur": "Independen: Gradient Boosting", "Accuracy": "92,26%", "Precision": "95,17%", "Recall": "89,04%", "ROC-AUC": "97,19%"},
            {"Arsitektur": "Independen: SVM (RBF)", "Accuracy": "92,50%", "Precision": "97,12%", "Recall": "87,60%", "ROC-AUC": "97,02%"},
            {"Arsitektur": "Hibrida Adaptif (GB + SVM + FC & CF)", "Accuracy": "92,88%", "Precision": "95,88%", "Recall": "89,62%", "ROC-AUC": "97,33%"},
        ])
        st.dataframe(perf_global, use_container_width=True, hide_index=True)

    with col_perf2:
        # Tabel metrik performa model pada subset uji khusus portal kampus UHO (76 baris)
        st.markdown("**B. Subset Khusus Portal Kampus UHO (76 Baris)**")
        perf_uho = pd.DataFrame([
            {"Arsitektur": "Independen: Gradient Boosting", "Accuracy": "93,42%", "Precision": "89,74%", "Recall": "97,22%", "ROC-AUC": "99,72%"},
            {"Arsitektur": "Independen: SVM (RBF)", "Accuracy": "90,79%", "Precision": "83,72%", "Recall": "100,00%", "ROC-AUC": "100,00%"},
            {"Arsitektur": "Hibrida Adaptif (GB + SVM + FC & CF)", "Accuracy": "100,00%", "Precision": "100,00%", "Recall": "100,00%", "ROC-AUC": "100,00%"},
        ])
        st.dataframe(perf_uho, use_container_width=True, hide_index=True)

    st.markdown("---")

    # 5. Mengonversi list konstanta KNOWLEDGE_BASE_RULES menjadi tabel katalog aturan R1-R7 lengkap beserta bobot CF dan rasionalnya
    st.markdown("### 5. Katalog Lengkap Basis Pengetahuan Sistem Pakar (Aturan R1 – R7)")
    kb_df = pd.DataFrame(KNOWLEDGE_BASE_RULES)
    kb_df["cf_pakar"] = kb_df["cf_pakar"].apply(lambda x: f"{x:.2f} ({x*100:.0f}%)" if x > 0 else "Whitelist Override")
    kb_df.columns = ["ID", "Nama Aturan", "Kondisi Premis (IF)", "Konklusi (THEN)", "Bobot CF Pakar", "Rasional Akademik"]
    st.dataframe(kb_df, use_container_width=True, hide_index=True)