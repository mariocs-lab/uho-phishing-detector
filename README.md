# 🛡️ UHO Phishing URL Detector (Hybrid ML & Expert System)

[![Streamlit App](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://uho-phishing-detector.streamlit.app)

Aplikasi web interaktif berbasis **Streamlit** untuk mendeteksi potensi tautan (*URL*) *phishing* yang menargetkan civitas akademika **Universitas Halu Oleo (UHO)**. Sistem ini mengintegrasikan pendekatan pembelajaran mesin (*Machine Learning*) dengan penalaran berbasis aturan (*Rule-Based Expert System*) untuk meminimalkan kesalahan deteksi (*false positive* maupun *false negative*) pada domain portal kampus.

🌐 **Akses Aplikasi Web Secara Langsung (Live Demo):** [https://uho-phishing-detector.streamlit.app](https://uho-phishing-detector.streamlit.app)

---

## 🧠 Arsitektur Sistem Hibrida

Sistem memproses setiap URL melalui tiga lapisan analisis secara berurutan:

1. **Ekstraksi Fitur Leksikal URL (`feature_extractor.py`)**
   Mengekstrak karakteristik struktural dan leksikal dari string URL tanpa perlu mengunduh konten halaman web (ringan dan *real-time*), seperti panjang URL, jumlah subdomain, penggunaan protokol HTTPS, keberadaan alamat IP, simbol khusus (`@`, `-`, `?`, `=`), serta kemiripan dengan domain kampus.
2. **Klasifikasi Machine Learning (`models/`)**
   - **Gradient Boosting Classifier (`gb_model.joblib`):** Menangkap pola non-linear antarfitur leksikal URL.
   - **Support Vector Machine – RBF Kernel (`svm_model.joblib` & `scaler.joblib`):** Memisahkan batas keputusan (*hyperplane*) berdimensi tinggi secara presisi.
3. **Mesin Inferensi Sistem Pakar (`expert_system.py`)**
   Menggunakan metode **Forward Chaining** untuk menelusuri basis pengetahuan aturan ($R_1$–$R_7$) dan **Certainty Factor (CF)** untuk menghitung tingkat keyakinan gabungan:
   - **$R_1$:** Deteksi penggunaan alamat IP langsung sebagai *hostname* ($CF = 0{,}90$).
   - **$R_2$:** Deteksi *typosquatting* atau peniruan nama domain UHO di luar domain resmi ($CF = 0{,}92$).
   - **$R_3$:** Deteksi *Top-Level Domain* (TLD) berisiko tinggi (`.xyz`, `.top`, `.tk`, `.ml`, `.ga`, `.cf`, `.gq`, `.buzz`, `.click`) ($CF = 0{,}70$).
   - **$R_4$:** Deteksi teknik *URL spoofing* menggunakan simbol `@` ($CF = 0{,}85$).
   - **$R_5$:** Deteksi kata kunci sensitif akademik/autentikasi (`siakad`, `login`, `sso`, `verifikasi`, `akun`) pada domain non-resmi ($CF = 0{,}65$).
   - **$R_6$:** Deteksi struktur URL anomali (panjang $> 75$ karakter atau subdomain $> 3$ tingkat) ($CF = 0{,}60$).
   - **$R_7$:** *Whitelist* domain resmi portal Universitas Halu Oleo (`uho.ac.id` dan `*.uho.ac.id`) untuk mencegah *false positive* pada portal kampus yang masih menggunakan protokol HTTP.

---

## 📊 Ringkasan Hasil Evaluasi

Model dilatih dan diuji menggunakan dataset terkurasi sebanyak **10.400 baris** (`8.320` data latih dan `2.080` data uji dengan pembagian terstratifikasi **80:20**).

### 1. Evaluasi Holdout Keseluruhan (2.080 Baris)
| Model | Accuracy (%) | Precision (%) | Recall (%) | F1-Score (%) | ROC-AUC (%) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Gradient Boosting | 92,26 | 95,17 | 89,04 | 92,00 | 97,19 |
| SVM (RBF) | 92,50 | **97,12** | 87,60 | 92,11 | 97,02 |
| **Hibrida (GB + SVM + FC & CF)** | **92,88** | 95,88 | **89,62** | **92,64** | **97,33** |

### 2. Evaluasi Khusus Subset Portal Kampus UHO (76 Baris)
| Model | Accuracy (%) | Precision (%) | Recall (%) | F1-Score (%) | ROC-AUC (%) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Gradient Boosting | 93,42 | 89,74 | 97,22 | 93,33 | 99,72 |
| SVM (RBF) | 90,79 | 83,72 | 100,00 | 91,14 | 100,00 |
| **Hibrida (GB + SVM + FC & CF)** | **100,00** | **100,00** | **100,00** | **100,00** | **100,00** |

---

## 📁 Struktur Direktori Proyek

```text
uho-phishing-detector/
├── app.py                              # Antarmuka utama aplikasi web Streamlit
├── train_models.py                     # Skrip pelatihan, validasi silang 10-fold, & pengujian holdout
├── feature_extractor.py                # Modul ekstraksi fitur leksikal URL
├── expert_system.py                    # Mesin inferensi Forward Chaining & Certainty Factor
├── EDA_dan_Evaluasi_Model_UHO.ipynb    # Notebook Exploratory Data Analysis & visualisasi evaluasi
├── requirements.txt                    # Daftar dependensi pustaka Python
├── models/                             # Artifak model terlatih (.joblib)
│   ├── gb_model.joblib
│   ├── svm_model.joblib
│   └── scaler.joblib
├── figures/                            # Grafik EDA, Feature Importance, Confusion Matrix, & ROC-AUC (300 DPI)
└── dataset_phishing_uho/               # Dataset URL portal UHO & dataset terproses
