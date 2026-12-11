# Dataset Deteksi URL Phishing Portal Kampus UHO

Repositori dataset penelitian **"Deteksi URL Phishing Portal Kampus UHO Menggunakan Gradient Boosting, Support Vector Machine, Forward Chaining, dan Certainty Factor"**.

## Struktur Direktori

| Folder / Berkas | Jumlah Data | Keterangan |
| :--- | :--- | :--- |
| `01_raw_public_dataset/phiusiil_raw.csv` | 235.795 baris | Dataset publik mentah UCI PhiUSIIL Phishing URL Dataset (ID 967). |
| `02_uho_local_urls/uho_urls_verified.csv` | 200 baris | Daftar URL resmi domain `*.uho.ac.id` yang terverifikasi aktif dan bebas duplikat protokol. |
| `02_uho_local_urls/uho_urls_dataset.csv` | 400 baris | Dataset lokal portal UHO berfitur lengkap (200 Sah + 200 Simulasi Phishing). |
| `03_processed_dataset/dataset_final_phishing_uho.csv` | 10.400 baris | Dataset gabungan bersih siap latih (5.200 Sah + 5.200 Phishing). |
| `03_processed_dataset/train_dataset_80.csv` | 8.320 baris | Data latih hasil pembagian terstratifikasi 80% (4.160 Sah + 4.160 Phishing). |
| `03_processed_dataset/test_dataset_20.csv` | 2.080 baris | Data uji *holdout* hasil pembagian terstratifikasi 20% (1.040 Sah + 1.040 Phishing). |

## Konvensi Label Kelas
* `0` = **Sah (Legitimate)**
* `1` = **Phishing**