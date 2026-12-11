import os # Mengimpor modul sistem operasi untuk membuat direktori (os.makedirs) dan mengelola path file
import joblib # Mengimpor library Joblib yang berfungsi untuk komputasi paralel, caching berbasis disk, dan menyimpan/memuat objek Python
import pandas as pd # Mengimpor Library Pandas yang digunakan untuk manipulasi, pembersihan, dan analisis data terstruktur
from sklearn.ensemble import GradientBoostingClassifier # Mengimpor algoritma Gradient Boosting untuk tugas klasifikasi berbasis kumpulan pohon keputusan
from sklearn.svm import SVC # Mengimpor algoritma Support Vector Machine (SVM) untuk klasifikasi berbasis garis/bidang pemisah
from sklearn.preprocessing import StandardScaler # Mengimpor alat untuk menyamakan skala fitur numerik (rata-rata = 0, standar deviasi = 1)
from sklearn.pipeline import Pipeline # Mengimpor fitur untuk menggabungkan tahap pra-pemrosesan dan model menjadi satu alur kerja berurutan
from sklearn.model_selection import StratifiedKFold, cross_validate # Mengimpor metode validasi silang (K-Fold) yang menjaga proporsi kelas tetap seimbang, serta fungsi untuk menjalankan evaluasinya
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
) # Mengimpor kumpulan metrik evaluasi (akurasi, presisi, recall, F1, ROC-AUC, dan confusion matrix) untuk mengukur performa model klasifikasi

from feature_extractor import FEATURE_COLUMNS # Mengimpor daftar nama kolom fitur dari modul lokal feature_extractor
from expert_system import predict_url_hybrid # Mengimpor fungsi prediksi URL berbasis metode hybrid (gabungan ML & sistem pakar) dari modul lokal expert_system


from pathlib import Path # Mengimpor kelas Path untuk mengelola dan memanipulasi jalur (path) file atau folder secara praktis

def resolve_dataset_path(filename: str) -> str:
    """Mencari berkas dataset secara otomatis di folder dataset_phishing_uho."""
    base_script_dir = Path(__file__).resolve().parents[2]
    dataset_root = base_script_dir / "dataset_phishing_uho"

    candidates = [
        Path(filename),
        dataset_root / "03_processed_dataset" / filename,
        dataset_root / "02_uho_local_urls" / filename,
        dataset_root / "01_raw_public_dataset" / filename,
    ]
    for path in candidates:
        if path.exists():
            return str(path)
    raise FileNotFoundError(
        f"Berkas '{filename}' tidak ditemukan. Jalur pencarian: {dataset_root}"
    ) # Mencari lokasi berkas dataset secara dinamis di beberapa direktori 


def compute_metrics(y_true, y_pred, y_prob) -> dict:
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
    return {
        "Accuracy (%)": round(accuracy_score(y_true, y_pred) * 100, 2),
        "Precision (%)": round(precision_score(y_true, y_pred) * 100, 2),
        "Recall (%)": round(recall_score(y_true, y_pred) * 100, 2),
        "F1-Score (%)": round(f1_score(y_true, y_pred) * 100, 2),
        "ROC-AUC (%)": round(roc_auc_score(y_true, y_prob) * 100, 2),
        "TP": int(tp),
        "TN": int(tn),
        "FP": int(fp),
        "FN": int(fn),
    } # Menghitung metrik evaluasi klasifikasi dan komponen confusion matrix ( TP(True Positive) , TN(True Negative), FP(False Positive), FN(False Negative) )


def main():
    train_path = resolve_dataset_path("train_dataset_80.csv")
    test_path = resolve_dataset_path("test_dataset_20.csv")
    uho_path = resolve_dataset_path("uho_urls_dataset.csv")

    train_df = pd.read_csv(train_path)
    test_df = pd.read_csv(test_path)
    uho_df = pd.read_csv(uho_path)

    X_train = train_df[FEATURE_COLUMNS]
    y_train = train_df["label"]
    X_test = test_df[FEATURE_COLUMNS]
    y_test = test_df["label"]
    # Memuat dataset latih (80%), data uji (20%), dan daftar URL UHO serta memisahkan fitur & label

    # 1. Evaluasi 10-Fold Stratified Cross Validation pada Data Latih (8.320 baris)
    print("=" * 65)
    print("1. EVALUASI 10-FOLD CROSS VALIDATION (DATA LATIH: 8.320 BARIS)")
    print("=" * 65)

    skf = StratifiedKFold(n_splits=10, shuffle=True, random_state=42) # Membagi data menjadi 10 lipatan (fold) acak secara terstratifikasi (proporsi kelas tetap seimbang)
    scoring = ["accuracy", "precision", "recall", "f1", "roc_auc"] # Daftar metrik evaluasi yang akan dihitung selama proses cross-validation

    gb_cv_estimator = GradientBoostingClassifier(
        n_estimators=200, learning_rate=0.1, max_depth=5, random_state=42
    ) # Inisialisasi model Gradient Boosting dengan 200 pohon keputusan, learning rate 0.1, dan kedalaman maksimal 5

    svm_cv_pipeline = Pipeline([
        ("scaler", StandardScaler()),
        ("svm", SVC(kernel="rbf", C=10.0, gamma="scale", probability=True, random_state=42)),
    ])# Membuat pipeline untuk SVM yang menggabungkan tahap standarisasi fitur (StandardScaler) dan model SVC kernel RBF

    for model_name, estimator in [
        ("Gradient Boosting", gb_cv_estimator),
        ("Support Vector Machine (RBF)", svm_cv_pipeline),
    ]:
        cv_results = cross_validate(
            estimator, X_train, y_train, cv=skf, scoring=scoring, n_jobs=-1
        )
        print(f"\nModel: {model_name}")
        for m in scoring:
            mean_val = cv_results[f"test_{m}"].mean() * 100
            std_val = cv_results[f"test_{m}"].std() * 100
            print(f"  - {m.upper():10s}: {mean_val:.2f}% (+/- {std_val:.2f}%)")


    # 2. Pelatihan Model Final & Penyimpanan Artifak ke Folder models/
    scaler = StandardScaler() # Inisialisasi StandardScaler 
    X_train_scaled = scaler.fit_transform(X_train) # lalu, menghitung skala & terapkan pada data latih (fit_transform)
    X_test_scaled = scaler.transform(X_test) # serta menerapkan skala yang sama pada data uji (transform)

    # Inisialisasi dan latih model Gradient Boosting menggunakan data latih asli (tidak butuh scaling)
    gb_model = GradientBoostingClassifier(
        n_estimators=200, learning_rate=0.1, max_depth=5, random_state=42
    ) 
    gb_model.fit(X_train, y_train)

    # Inisialisasi dan latih model SVM (kernel RBF) menggunakan data latih yang sudah distandarisasi
    svm_model = SVC(
        kernel="rbf", C=10.0, gamma="scale", probability=True, random_state=42
    )
    svm_model.fit(X_train_scaled, y_train)

    # Buat folder 'models' jika belum ada 
    os.makedirs("models", exist_ok=True)
    joblib.dump(gb_model, os.path.join("models", "gb_model.joblib"))
    joblib.dump(svm_model, os.path.join("models", "svm_model.joblib"))
    joblib.dump(scaler, os.path.join("models", "scaler.joblib")) # lalu simpan kedua model terlatih dan objek scaler ke dalam file .joblib
    print("\n[INFO] Model & scaler berhasil disimpan ke direktori 'models/'.")

    # 3. Evaluasi 80:20 Holdout (Data Uji: 2.080 Baris)
    print("\n" + "=" * 65)
    print("2. EVALUASI HOLDOUT 80:20 (DATA UJI KESELURUHAN: 2.080 BARIS)")
    print("=" * 65)

    # Melakukan prediksi label kelas dan probabilitas kelas positif (kolom 1) menggunakan model Gradient Boosting
    gb_pred = gb_model.predict(X_test)
    gb_prob = gb_model.predict_proba(X_test)[:, 1]

    # Melakukan prediksi label kelas dan probabilitas kelas positif menggunakan model SVM pada data uji yang telah di-scaling
    svm_pred = svm_model.predict(X_test_scaled)
    svm_prob = svm_model.predict_proba(X_test_scaled)[:, 1]

    # Menjalankan prediksi metode hibrida (GB + SVM + sistem pakar) untuk setiap URL pada data uji, lalu mengekstrak label & skor akhirnya
    hybrid_results = [
        predict_url_hybrid(u, gb_model, svm_model, scaler) for u in test_df["url"]
    ]
    hybrid_pred = [r["final_label"] for r in hybrid_results]
    hybrid_prob = [r["final_score"] for r in hybrid_results]

    # Menghitung metrik evaluasi untuk ketiga model, menyusunnya dalam tabel DataFrame, dan menampilkannya tanpa nomor indeks
    summary_all = pd.DataFrame([
        {"Model": "Gradient Boosting", **compute_metrics(y_test, gb_pred, gb_prob)},
        {"Model": "SVM (RBF)", **compute_metrics(y_test, svm_pred, svm_prob)},
        {"Model": "Hibrida (GB + SVM + FC & CF)", **compute_metrics(y_test, hybrid_pred, hybrid_prob)},
    ])
    print("\n" + summary_all.to_string(index=False))

    # 4. Evaluasi Khusus Subset Portal Kampus UHO pada Data Uji (76 Baris)
    print("\n" + "=" * 65)
    print("3. EVALUASI KHUSUS PORTAL KAMPUS UHO (SUBSET UJI: 76 BARIS)")
    print("=" * 65)

    # Membuat filter boolean (mask) untuk menyaring baris data uji yang berasal dari dataset UHO, lalu mengambil label aslinya
    uho_mask = test_df["url"].isin(uho_df["url"])
    y_uho = y_test[uho_mask]

    # Menghitung metrik evaluasi khusus pada subset UHO untuk ketiga model, lalu menyusun dan menampilkannya dalam tabel DataFrame
    summary_uho = pd.DataFrame([
        {"Model": "Gradient Boosting", **compute_metrics(y_uho, gb_pred[uho_mask], gb_prob[uho_mask])},
        {"Model": "SVM (RBF)", **compute_metrics(y_uho, svm_pred[uho_mask], svm_prob[uho_mask])},
        {
            "Model": "Hibrida (GB + SVM + FC & CF)",
            **compute_metrics(
                y_uho,
                [hybrid_pred[i] for i, m in enumerate(uho_mask) if m],
                [hybrid_prob[i] for i, m in enumerate(uho_mask) if m],
            ),
        },
    ])
    print("\n" + summary_uho.to_string(index=False))


if __name__ == "__main__":
    main()