# 01 - Raw Public Dataset

Folder ini menyimpan data mentah berskala besar dari repositori publik sebagai sumber pelatihan pola leksikal umum URL bagi model **Gradient Boosting** dan **Support Vector Machine**.

## Rincian Berkas

* **Nama Berkas:** `phiusiil_raw.csv`
* **Sumber Asli:** [UCI Machine Learning Repository - PhiUSIIL Phishing URL Dataset (ID: 967)](https://archive.ics.uci.edu/dataset/967/phiusiil+phishing+url+dataset)
* **Ukuran Berkas:** ~57,7 MB
* **Dimensi Data:** 235.795 baris × 56 kolom (134.850 URL sah dan 100.945 URL phishing).

## Catatan Penggunaan

1. Pada berkas mentah asli UCI PhiUSIIL, kolom `label` menggunakan konvensi `1` untuk *Legitimate* dan `0` untuk *Phishing*.
2. Pada tahap prapemrosesan menuju folder `03_processed_dataset`, konvensi label tersebut telah dibalik dan diseragamkan menjadi `0` (Sah) dan `1` (Phishing), serta diambil sampel seimbang sebanyak 10.000 URL (5.000 Sah dan 5.000 Phishing) setelah penghapusan nilai kosong dan duplikat.