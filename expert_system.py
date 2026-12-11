import re # Mengimpor modul regex, yaitu pola karakter khusus yang dipakai untuk mencari, mencocokkan, memvalidasi, memisahkan, atau mengganti teks dalam sebuah string menggunakan modul bawaan 're'
import pandas as pd # Mengimpor Library Pandas yang digunakan untuk manipulasi, pembersihan, dan analisis data terstruktur
from feature_extractor import FEATURE_COLUMNS, extract_url_features # Mengimpor daftar nama kolom fitur dari modul lokal feature_extractor


def levenshtein_distance(s1: str, s2: str) -> int:
    """Menghitung jarak edit karakter untuk mendeteksi typosquatting domain."""
    # Memastikan string pertama selalu yang lebih panjang untuk efisiensi perulangan
    if len(s1) < len(s2):
        return levenshtein_distance(s2, s1)
    if len(s2) == 0:
        return len(s1)

    # Menghitung jumlah operasi penyisipan, penghapusan, dan penggantian karakter menggunakan pemrograman dinamis
    previous_row = list(range(len(s2) + 1))
    for i, c1 in enumerate(s1):
        current_row = [i + 1]
        for j, c2 in enumerate(s2):
            insertions = previous_row[j + 1] + 1
            deletions = current_row[j] + 1
            substitutions = previous_row[j] + (c1 != c2)
            current_row.append(min(insertions, deletions, substitutions))
        previous_row = current_row
    return previous_row[-1]


def detect_uho_impersonation(hostname: str, is_official_uho: int) -> bool:
    """Mendeteksi peniruan identitas atau typosquatting portal kampus UHO."""
    # Langsung kembalikan False jika domain adalah subdomain resmi UHO atau hostname kosong
    if is_official_uho == 1 or not hostname:
        return False

    # Daftar pola regex untuk mendeteksi variasi penulisan palsu yang meniru domain/layanan UHO
    impersonation_patterns = [
        r"(^|[.-])uho([.-]|$)",
        r"uh0",
        r"uhoo",
        r"uho-ac",
        r"uhoac",
        r"siakad.*uho",
        r"uho.*siakad",
        r"elearning.*uho",
        r"sso.*uho",
        r"ukt.*uho",
    ]
    for pattern in impersonation_patterns:
        if re.search(pattern, hostname):
            return True

    # Tandai sebagai peniruan jika perbedaan karakter dengan 'uho.ac.id' maksimal 2 huruf
    if levenshtein_distance(hostname, "uho.ac.id") <= 2:
        return True

    return False


def combine_certainty_factors(cf_values: list[float]) -> float:
    """Menggabungkan beberapa nilai CF aturan menggunakan rumus MYCIN."""
    if not cf_values:
        return 0.0
    # Mengombinasikan nilai keyakinan (CF) secara berurutan jika ada lebih dari satu aturan yang terpicu
    cf_total = cf_values[0]
    for cf_next in cf_values[1:]:
        cf_total = cf_total + cf_next * (1.0 - cf_total)
    return round(cf_total, 4)


def run_forward_chaining_cf(features: dict) -> dict:
    """
    Mesin inferensi Forward Chaining + perhitungan Certainty Factor:
    - R1: Pengaburan URL dengan simbol '@' pada domain luar (CF = 0.90)
    - R2: Typosquatting / peniruan domain kampus UHO (CF = 0.92)
    - R3: Penggunaan alamat IPv4 langsung tanpa nama domain (CF = 0.85)
    - R4: Penyisipan simbol '@' yang mengklaim uho.ac.id (CF = 0.95)
    - R5: Protokol HTTP tidak terenkripsi + kata kunci sensitif (CF = 0.80)
    - R6: Anomali panjang URL (>75) atau tanda hubung berlebih (>=3) (CF = 0.65)
    - R7: Validasi Whitelist subdomain resmi *.uho.ac.id (CF = -0.95)
    """
    # Mengekstrak nilai fitur URL dari dictionary input untuk dievaluasi oleh aturan pakar
    url_lower = features["url"].lower()
    hostname = features["hostname"]
    is_official = features["is_official_uho"]
    at_count = features["at_count"]
    has_ip = features["has_ip"]
    is_https = features["is_https"]
    has_kw = features["has_suspicious_keyword"]
    url_len = features["url_length"]
    hyphen_cnt = features["hyphen_count"]

    triggered_rules = []
    phishing_cfs = []
    is_verified_safe_uho = False

    # R4 & R1: Mengecek penggunaan simbol '@' untuk menyamarkan domain tujuan asli
    if at_count > 0 and "uho.ac.id" in url_lower.split("@")[0]:
        cf_val = 0.95
        triggered_rules.append({
            "rule_id": "R4",
            "nama_aturan": "Pengaburan URL (@) Mengatasnamakan Portal UHO",
            "fakta_terpenuhi": f"at_count={at_count}, teks sebelum '@' memuat 'uho.ac.id'",
            "cf_pakar": cf_val,
        })
        phishing_cfs.append(cf_val)
    elif at_count > 0 and is_official == 0:
        cf_val = 0.90
        triggered_rules.append({
            "rule_id": "R1",
            "nama_aturan": "Pengaburan Identitas Domain dengan Simbol @",
            "fakta_terpenuhi": f"at_count={at_count}, host tujuan aktual='{hostname}'",
            "cf_pakar": cf_val,
        })
        phishing_cfs.append(cf_val)

    # R2: Mengecek kemiripan/typosquatting nama domain terhadap portal kampus UHO
    if detect_uho_impersonation(hostname, is_official):
        cf_val = 0.92
        triggered_rules.append({
            "rule_id": "R2",
            "nama_aturan": "Typosquatting / Peniruan Domain Kampus UHO",
            "fakta_terpenuhi": f"hostname='{hostname}' meniru UHO di luar domain resmi *.uho.ac.id",
            "cf_pakar": cf_val,
        })
        phishing_cfs.append(cf_val)

    # R3: Mengecek apakah URL menggunakan alamat IP mentah alih-alih nama domain
    if has_ip == 1:
        cf_val = 0.85
        triggered_rules.append({
            "rule_id": "R3",
            "nama_aturan": "Penggunaan Alamat IPv4 Langsung Tanpa Domain",
            "fakta_terpenuhi": f"has_ip=1 (hostname='{hostname}')",
            "cf_pakar": cf_val,
        })
        phishing_cfs.append(cf_val)

    # R5: Mengecek kombinasi koneksi tidak terenkripsi (HTTP) dengan kata kunci sensitif (misal: login/ukt)
    if is_https == 0 and has_kw == 1 and is_official == 0:
        cf_val = 0.80
        triggered_rules.append({
            "rule_id": "R5",
            "nama_aturan": "Protokol HTTP Tanpa Enkripsi + Kata Kunci Sensitif",
            "fakta_terpenuhi": "is_https=0 dan has_suspicious_keyword=1 pada domain luar",
            "cf_pakar": cf_val,
        })
        phishing_cfs.append(cf_val)

    # R6: Mengecek anomali struktur URL yang terlalu panjang (>75 karakter) atau banyak tanda hubung (>=3)
    if is_official == 0 and (url_len > 75 or hyphen_cnt >= 3):
        cf_val = 0.65
        triggered_rules.append({
            "rule_id": "R6",
            "nama_aturan": "Anomali Panjang URL / Tanda Hubung Berlebih",
            "fakta_terpenuhi": f"url_length={url_len}, hyphen_count={hyphen_cnt}",
            "cf_pakar": cf_val,
        })
        phishing_cfs.append(cf_val)

    # R7: Memvalidasi domain resmi UHO yang bersih dari manipulasi '@' maupun IP
    if is_official == 1 and at_count == 0 and has_ip == 0:
        is_verified_safe_uho = True
        triggered_rules.append({
            "rule_id": "R7",
            "nama_aturan": "Validasi Whitelist Subdomain Resmi UHO (*.uho.ac.id)",
            "fakta_terpenuhi": f"is_official_uho=1 (hostname='{hostname}')",
            "cf_pakar": -0.95,
        })

    # Menggabungkan semua nilai CF indikasi phishing yang terpicu menjadi satu nilai CF akhir
    cf_phishing = combine_certainty_factors(phishing_cfs)

    return {
        "triggered_rules": triggered_rules,
        "cf_phishing": cf_phishing,
        "is_verified_safe_uho": is_verified_safe_uho,
    }


def predict_url_hybrid(url: str, gb_model, svm_model, scaler) -> dict:
    """Menggabungkan prediksi Gradient Boosting, SVM, serta Forward Chaining + CF."""
    # Mengekstrak fitur URL dan menyiapkannya dalam format DataFrame serta versi terstandarisasi untuk SVM
    features = extract_url_features(url)
    X_df = pd.DataFrame([{col: features[col] for col in FEATURE_COLUMNS}])
    X_scaled = scaler.transform(X_df)

    # Menghitung probabilitas phishing dari masing-masing model ML lalu mengambil rata-ratanya
    prob_gb = float(gb_model.predict_proba(X_df)[0][1])
    prob_svm = float(svm_model.predict_proba(X_scaled)[0][1])
    prob_ml_mean = (prob_gb + prob_svm) / 2.0

    # Menjalankan mesin inferensi sistem pakar (Forward Chaining + CF) pada fitur URL
    expert_result = run_forward_chaining_cf(features)
    cf_expert = expert_result["cf_phishing"]

    # Logika pengambilan keputusan hibrida (menggabungkan skor ML dan aturan sistem pakar)
    if expert_result["is_verified_safe_uho"]:
        # Jika terverifikasi domain resmi UHO (R7), tekan skor risiko dan tetapkan sebagai AMAN (0)
        final_score = round(max(0.0, prob_ml_mean * 0.10), 4)
        final_label = 0
        decision_mechanism = "Sistem Pakar (Whitelist Resmi UHO - R7)"
    elif cf_expert >= 0.80:
        # Jika aturan kritis phishing terpicu (CF >= 0.80), langsung tetapkan sebagai PHISHING (1)
        final_score = round(max(prob_ml_mean, cf_expert), 4)
        final_label = 1
        decision_mechanism = "Sistem Pakar (Aturan Kritis Phishing Terpicu)"
    elif cf_expert > 0:
        # Jika ada indikasi mencurigakan sedang, gabungkan bobot 65% ML dan 35% CF pakar
        final_score = round(0.65 * prob_ml_mean + 0.35 * cf_expert, 4)
        final_label = 1 if final_score >= 0.50 else 0
        decision_mechanism = "Hibrida (Ensemble ML + Certainty Factor)"
    else:
        # Jika tidak ada aturan pakar yang terpicu, gunakan murni rata-rata probabilitas ML
        final_score = round(prob_ml_mean, 4)
        final_label = 1 if final_score >= 0.50 else 0
        decision_mechanism = "Ensemble Machine Learning (Gradient Boosting + SVM)"

    # Mengembalikan seluruh rincian hasil analisis, skor tiap model, aturan terpicu, dan keputusan akhir
    return {
        "url": features["url"],
        "hostname": features["hostname"],
        "features": features,
        "prob_gb": round(prob_gb, 4),
        "prob_svm": round(prob_svm, 4),
        "prob_ml_mean": round(prob_ml_mean, 4),
        "cf_expert": cf_expert,
        "triggered_rules": expert_result["triggered_rules"],
        "final_score": final_score,
        "final_label": final_label,
        "status_text": "PHISHING" if final_label == 1 else "AMAN (SAH)",
        "decision_mechanism": decision_mechanism,
    }