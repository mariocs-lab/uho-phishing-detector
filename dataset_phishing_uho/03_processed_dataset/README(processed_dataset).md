# 03_processed_dataset

Folder ini menyimpan dataset akhir yang telah dibersihkan, diekstrak fiturnya, dan dibagi secara terstratifikasi dengan rasio **80:20** menjadi data latih dan data uji untuk pelatihan model **Gradient Boosting** serta **Support Vector Machine**, sekaligus pengujian sistem pakar **Forward Chaining** dan **Certainty Factor**.

## Ringkasan Berkas

| Nama Berkas | Proporsi | Jumlah Baris | Komposisi Kelas & Sumber |
| :--- | :--- | :--- | :--- |
| `dataset_final_phishing_uho.csv` | 100% | 10.400 baris | 5.200 Sah (`label = 0`) & 5.200 Phishing (`label = 1`) — 10.000 data publik PhiUSIIL + 400 data lokal UHO. |
| `train_dataset_80.csv` | 80% | 8.320 baris | 4.160 Sah & 4.160 Phishing — 7.996 data publik + 324 data lokal UHO (160 Sah, 164 Phishing). |
| `test_dataset_20.csv` | 20% | 2.080 baris | 1.040 Sah & 1.040 Phishing — 2.004 data publik + 76 data lokal UHO (40 Sah, 36 Phishing). |

## Rincian Pembagian Data (80:20)

| Pembagian Data | Persentase | Total Baris | Kelas Sah (`label = 0`) | Kelas Phishing (`label = 1`) | Rincian Sumber Data |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Data Latih (*Training*)** | **80%** | **8.320 baris** | 4.160 baris | 4.160 baris | 7.996 sampel publik PhiUSIIL (4.000 Sah, 3.996 Phishing) + 324 sampel lokal UHO (160 Sah, 164 Phishing). |
| **Data Uji (*Testing*)** | **20%** | **2.080 baris** | 1.040 baris | 1.040 baris | 2.004 sampel publik PhiUSIIL (1.000 Sah, 1.004 Phishing) + 76 sampel lokal UHO (40 Sah, 36 Phishing). |
| **Total Keseluruhan** | **100%** | **10.400 baris** | **5.200 baris** | **5.200 baris** | Proporsi seimbang tepat 50% : 50% pada seluruh subset. |

## Detail Pembagian Data (80:20 Stratified Split)

* **Data Latih (`train_dataset_80.csv` — 8.320 baris):** Digunakan untuk melatih model **Gradient Boosting** dan **Support Vector Machine**, termasuk evaluasi validasi silang internal **10-Fold Cross Validation**.
* **Data Uji (`test_dataset_20.csv` — 2.080 baris):** Digunakan sebagai data pengujian terpisah yang tidak dilibatkan saat pelatihan untuk mengukur performa *holdout* 80:20 serta membandingkan model ML murni dengan sistem hibrida **Forward Chaining** dan **Certainty Factor**.
* **Stratifikasi:** Pembagian dilakukan berdasarkan kombinasi indikator domain resmi kampus (`is_official_uho`) dan label target (`label`) agar proporsi kelas maupun porsi domain resmi UHO di kedua subset tetap konsisten.

## Kamus Atribut (`dataset_final_phishing_uho.csv`, `train_dataset_80.csv`, & `test_dataset_20.csv`)

Seluruh berkas CSV di folder ini memiliki 11 kolom dengan struktur identik berikut:

| No | Nama Atribut | Tipe Data | Rentang Nilai / Aturan Ekstraksi | Peran dalam Sistem |
| :--- | :--- | :--- | :--- | :--- |
| 1 | `url` | String | Alamat URL lengkap hasil normalisasi spasi. | Masukan utama untuk ekstraksi fakta *Forward Chaining* dan referensi pelacakan data. |
| 2 | `url_length` | Integer | Bilangan bulat positif (jumlah total karakter pada string URL). | Fitur latih **Gradient Boosting** & **SVM**, serta fakta aturan $R_6$ (*Certainty Factor*). |
| 3 | `is_https` | Integer (Biner) | `1` jika protokol diawali `https://`, `0` jika `http://`. | Fitur latih **Gradient Boosting** & **SVM**, serta fakta aturan $R_5$ (*Certainty Factor*). |
| 4 | `has_ip` | Integer (Biner) | `1` jika *hostname* berupa alamat IPv4 numerik langsung, `0` jika nama domain. | Fitur latih **Gradient Boosting** & **SVM**, serta fakta aturan $R_3$ (*Certainty Factor*). |
| 5 | `dot_count` | Integer | Bilangan bulat $\ge 0$ (jumlah kemunculan karakter titik `.` pada URL). | Fitur latih **Gradient Boosting** & **SVM**. |
| 6 | `hyphen_count` | Integer | Bilangan bulat $\ge 0$ (jumlah kemunculan tanda hubung `-` pada URL). | Fitur latih **Gradient Boosting** & **SVM**, serta fakta aturan $R_6$ (*Certainty Factor*). |
| 7 | `at_count` | Integer | Bilangan bulat $\ge 0$ (jumlah kemunculan simbol `@` pada URL). | Fitur latih **Gradient Boosting** & **SVM**, serta fakta aturan $R_1$ dan $R_4$. |
| 8 | `subdomain_count` | Integer | Bilangan bulat $\ge 0$ (jumlah tingkat subdomain di atas domain utama atau `.ac.id`). | Fitur latih **Gradient Boosting** & **SVM**. |
| 9 | `has_suspicious_keyword` | Integer (Biner) | `1` jika URL mengandung kata kunci sensitif (`login`, `signin`, `verifikasi`, `verify`, `ukt`, `update`, `secure`, `account`, `akun`, `bantuan`, `kuota`, `reset`, `auth`, `accesscheck`), `0` jika tidak. | Fitur latih **Gradient Boosting** & **SVM**, serta fakta aturan $R_5$ (*Certainty Factor*). |
| 10 | `is_official_uho` | Integer (Biner) | `1` jika *hostname* persis `uho.ac.id` atau berakhiran `.uho.ac.id`, `0` jika domain luar. | Atribut validasi khusus basis pengetahuan **Forward Chaining** & **Certainty Factor** (dipisahkan dari fitur latih ML murni). |
| 11 | `label` | Integer (Biner) | `0` = **Sah (Legitimate)**, `1` = **Phishing**. | Variabel target klasifikasi (*ground truth*) untuk pelatihan dan evaluasi performa model. |