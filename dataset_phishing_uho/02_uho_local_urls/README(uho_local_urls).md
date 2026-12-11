# 02 - UHO Local URLs Dataset

Berisi dataset khusus domain **Universitas Halu Oleo (UHO)** yang digunakan untuk menguji performa deteksi pada kasus nyata portal akademik sekaligus memvalidasi aturan **Forward Chaining** dan **Certainty Factor**.

## Rincian Berkas

### 1. `uho_urls_verified.csv`
* **Jumlah Data:** 200 baris URL sah (`label = 0`).
* **Metode Pengumpulan:** Validasi DNS subdomain resmi kampus dan ekstraksi tautan internal aktif (*crawling*) dari laman utama `uho.ac.id`, `fmipa.uho.ac.id`, dan `pasca.uho.ac.id`.
* **Karakteristik:** Berisi 200 alamat URL resmi domain `uho.ac.id` dan subdomain aktifnya (termasuk portal SSO OAuth2 `sso.uho.ac.id`, `siakad.uho.ac.id`, `siakadbeta.uho.ac.id`, dan `e-green.uho.ac.id`) setelah normalisasi protokol.

### 2. `uho_urls_dataset.csv`
* **Jumlah Data:** 400 baris data berfitur ekstraksi leksikal yang terdiri atas 200 URL resmi UHO (`label = 0`) dan 200 variasi simulasi URL phishing yang meniru portal kampus (`label = 1`).
* **Pola Simulasi Phishing (`label = 1`):** Dirancang merepresentasikan teknik serangan yang menyasar civitas akademika UHO, meliputi:
  * *Typosquatting* domain (contoh: `uh0.ac.id`, `uho-ac.id`, `uhoo.ac.id`).
  * Peniruan nama portal dengan TLD komersial (contoh: `siakad-uho.com`, `verifikasi-ukt-uho.xyz`).
  * Pengaburan URL menggunakan simbol `@` atau subdomain bertingkat (contoh: `siakad.uho.ac.id@auth-server-login.com`).
  * Penggunaan alamat IP langsung tanpa nama domain.
