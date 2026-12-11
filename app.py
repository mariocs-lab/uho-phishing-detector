import os
import joblib
import pandas as pd
import streamlit as st
from expert_system import predict_url_hybrid

st.set_page_config(
    page_title="Deteksi URL Phishing Portal UHO",
    page_icon="🛡️",
    layout="wide",
)


@st.cache_resource
def load_artifacts():
    gb_path = os.path.join("models", "gb_model.joblib")
    svm_path = os.path.join("models", "svm_model.joblib")
    scaler_path = os.path.join("models", "scaler.joblib")

    if not (os.path.exists(gb_path) and os.path.exists(svm_path) and os.path.exists(scaler_path)):
        return None, None, None

    gb_model = joblib.load(gb_path)
    svm_model = joblib.load(svm_path)
    scaler = joblib.load(scaler_path)
    return gb_model, svm_model, scaler


def main():
    st.title("🛡️ Sistem Deteksi URL Phishing Portal Kampus UHO")
    st.caption(
        "Pendekatan Hibrida: Gradient Boosting, Support Vector Machine (SVM), "
        "Forward Chaining, dan Certainty Factor"
    )

    gb_model, svm_model, scaler = load_artifacts()
    if gb_model is None:
        st.error(
            "File model pada folder `models/` belum ditemukan. "
            "Jalankan perintah `python train_models.py` terlebih dahulu."
        )
        st.stop()

    tab_single, tab_batch, tab_rules = st.tabs([
        "🔍 Analisis URL Tunggal",
        "📂 Pengujian Massal (CSV)",
        "📘 Basis Pengetahuan & Arsitektur",
    ])

    with tab_single:
        st.subheader("Uji Keamanan Tautan Portal Akademik")

        preset_col1, preset_col2, preset_col3, preset_col4 = st.columns(4)
        sample_url = ""
        if preset_col1.button("Contoh Sah (SIAKAD UHO)"):
            sample_url = "https://siakad.uho.ac.id/login"
        if preset_col2.button("Contoh Sah (HTTP UHO)"):
            sample_url = "http://lecture.uho.ac.id/"
        if preset_col3.button("Contoh Phishing (Typosquatting)"):
            sample_url = "https://uhoo.ac.id/verifikasi-akun"
        if preset_col4.button("Contoh Phishing (Simbol @)"):
            sample_url = "http://siakad.uho.ac.id@auth-server-login.com"

        url_input = st.text_input(
            "Masukkan alamat URL yang ingin diperiksa:",
            value=sample_url,
            placeholder="Contoh: https://siakad.uho.ac.id/ atau http://verifikasi-ukt-uho.com",
        )

        if st.button("Analisis URL", type="primary") and url_input.strip():
            result = predict_url_hybrid(url_input, gb_model, svm_model, scaler)

            st.divider()
            if result["final_label"] == 1:
                st.error(
                    f"⚠️ **PERINGATAN: TERDETEKSI PHISHING** — "
                    f"Skor Risiko Akhir: **{result['final_score']*100:.2f}%** "
                    f"({result['decision_mechanism']})"
                )
            else:
                st.success(
                    f"✅ **AMAN: URL SAH / TERVERIFIKASI** — "
                    f"Skor Risiko Akhir: **{result['final_score']*100:.2f}%** "
                    f"({result['decision_mechanism']})"
                )

            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Probabilitas Gradient Boosting", f"{result['prob_gb']*100:.2f}%")
            m2.metric("Probabilitas SVM (RBF)", f"{result['prob_svm']*100:.2f}%")
            m3.metric("Certainty Factor (CF Pakar)", f"{result['cf_expert']*100:.2f}%")
            m4.metric("Skor Keputusan Hibrida", f"{result['final_score']*100:.2f}%")

            col_left, col_right = st.columns(2)
            with col_left:
                st.markdown("#### 🧠 Jejak Inferensi Forward Chaining & CF")
                if result["triggered_rules"]:
                    rules_df = pd.DataFrame(result["triggered_rules"])
                    st.dataframe(rules_df, use_container_width=True, hide_index=True)
                else:
                    st.info("Tidak ada aturan heuristik/pakar spesifik yang terpicu; keputusan mengandalkan model ML.")

            with col_right:
                st.markdown("#### 📊 Hasil Ekstraksi Fitur Leksikal URL")
                feat_items = [
                    {"Atribut Fitur": k, "Nilai": str(v)}
                    for k, v in result["features"].items()
                    if k != "url"
                ]
                st.dataframe(pd.DataFrame(feat_items), use_container_width=True, hide_index=True)

    with tab_batch:
        st.subheader("Pengujian Dataset CSV Secara Massal")
        uploaded_file = st.file_uploader("Unggah berkas CSV yang memiliki kolom `url`", type=["csv"])
        if uploaded_file is not None:
            df_in = pd.read_csv(uploaded_file)
            if "url" not in df_in.columns:
                st.error("Berkas CSV harus memiliki kolom bernama `url`.")
            else:
                predictions = [
                    predict_url_hybrid(u, gb_model, svm_model, scaler)
                    for u in df_in["url"]
                ]
                df_out = pd.DataFrame([
                    {
                        "url": p["url"],
                        "prediksi_akhir": p["status_text"],
                        "skor_hibrida": p["final_score"],
                        "prob_gb": p["prob_gb"],
                        "prob_svm": p["prob_svm"],
                        "cf_expert": p["cf_expert"],
                        "mekanisme_keputusan": p["decision_mechanism"],
                    }
                    for p in predictions
                ])
                st.dataframe(df_out, use_container_width=True, hide_index=True)
                csv_bytes = df_out.to_csv(index=False).encode("utf-8")
                st.download_button(
                    "Unduh Hasil Analisis (CSV)",
                    data=csv_bytes,
                    file_name="hasil_deteksi_phishing_uho.csv",
                    mime="text/csv",
                )

    with tab_rules:
        st.subheader("Daftar Aturan Basis Pengetahuan (Forward Chaining & Certainty Factor)")
        kb_data = [
            {"Kode": "R1", "Premis / Fakta": "at_count > 0 dan domain luar", "Hipotesis": "Phishing (Pengaburan @)", "CF Pakar": 0.90},
            {"Kode": "R2", "Premis / Fakta": "Hostname mirip UHO (uh0/uhoo/siakad-uho) di luar *.uho.ac.id", "Hipotesis": "Phishing (Typosquatting UHO)", "CF Pakar": 0.92},
            {"Kode": "R3", "Premis / Fakta": "has_ip == 1", "Hipotesis": "Phishing (Alamat IP Langsung)", "CF Pakar": 0.85},
            {"Kode": "R4", "Premis / Fakta": "at_count > 0 dan teks sebelum '@' memuat uho.ac.id", "Hipotesis": "Phishing (Spoofing Otoritas UHO)", "CF Pakar": 0.95},
            {"Kode": "R5", "Premis / Fakta": "is_https == 0 dan has_suspicious_keyword == 1", "Hipotesis": "Phishing (HTTP + Kata Kunci Sensitif)", "CF Pakar": 0.80},
            {"Kode": "R6", "Premis / Fakta": "url_length > 75 atau hyphen_count >= 3", "Hipotesis": "Phishing (Anomali Struktur URL)", "CF Pakar": 0.65},
            {"Kode": "R7", "Premis / Fakta": "is_official_uho == 1, at_count == 0, has_ip == 0", "Hipotesis": "Sah (Whitelist Portal UHO)", "CF Pakar": -0.95},
        ]
        st.table(pd.DataFrame(kb_data))


if __name__ == "__main__":
    main()