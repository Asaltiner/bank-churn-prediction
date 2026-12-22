"""Banka Müşteri Kaybı (Churn) Tahmin Uygulaması.

Eğitilmiş Random Forest modelini yükler, kullanıcıdan müşteri bilgilerini alır
ve müşterinin bankayı bırakma riskini tahmin eder.

Çalıştırma (proje kökünden):
    cd app
    streamlit run app.py
"""
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

# --- Dosya yolları (app/ klasörünün bir üstü proje kökü) ---
KOK = Path(__file__).resolve().parent.parent
MODEL_KLASORU = KOK / "models"
SUTUN_YOLU = MODEL_KLASORU / "feature_columns.joblib"
RAPOR_KLASORU = KOK / "reports"

# Uygulamada seçilebilen modeller (ad -> dosya). Random Forest nihai/varsayılan modeldir.
MODEL_DOSYALARI = {
    "Random Forest": "churn_model.joblib",
    "XGBoost": "xgboost.joblib",
    "Decision Tree": "decision_tree.joblib",
    "Logistic Regression": "logistic_regression.joblib",
}
VARSAYILAN_MODEL = "Random Forest"

st.set_page_config(page_title="Müşteri Kaybı Tahmini", page_icon="🏦", layout="centered")

# --- Sade, açık renkli görünüm için küçük CSS ---
st.markdown(
    """
    <style>
    .sonuc-kutu {border-radius: 14px; padding: 1.1rem 1.3rem; margin: .6rem 0 .8rem 0;}
    .sonuc-kutu h3 {margin: 0 0 .3rem 0; font-size: 1.35rem;}
    .sonuc-kutu p {margin: 0; font-size: 1rem;}
    .dusuk  {background: #e8f5e9; border: 1px solid #a5d6a7; color: #1b5e20;}
    .orta   {background: #fff8e1; border: 1px solid #ffe082; color: #7a5200;}
    .yuksek {background: #fdecea; border: 1px solid #f5b5ae; color: #8a1c12;}
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource
def modelleri_yukle():
    """Kayıtlı modelleri ve eğitimdeki özellik sırasını bir kez yükler."""
    modeller = {}
    for ad, dosya in MODEL_DOSYALARI.items():
        yol = MODEL_KLASORU / dosya
        if yol.exists():
            modeller[ad] = joblib.load(yol)
    sutunlar = joblib.load(SUTUN_YOLU)
    return modeller, sutunlar


def ozellikleri_hazirla(girdi: dict, sutunlar: list) -> pd.DataFrame:
    """Form girdisini, modelin eğitimde gördüğü sütun yapısına çevirir.

    Eğitimde country ve gender sütunları one-hot kodlanmıştı (drop_first=True):
    France ve Female referans kategori olduğu için ayrı sütunları yoktur.
    """
    satir = {
        "credit_score": girdi["credit_score"],
        "age": girdi["age"],
        "tenure": girdi["tenure"],
        "balance": girdi["balance"],
        "products_number": girdi["products_number"],
        "credit_card": girdi["credit_card"],
        "active_member": girdi["active_member"],
        "estimated_salary": girdi["estimated_salary"],
        "country_Germany": int(girdi["country"] == "Germany"),
        "country_Spain": int(girdi["country"] == "Spain"),
        "gender_Male": int(girdi["gender"] == "Male"),
    }
    return pd.DataFrame([satir])[sutunlar]


def risk_seviyesi(olasilik: float):
    """Olasılığı okunabilir bir risk etiketine çevirir."""
    if olasilik < 0.30:
        return "dusuk", "Düşük risk", "Müşterinin bankada kalma ihtimali yüksek görünüyor."
    if olasilik < 0.50:
        return "orta", "Orta risk", "Müşteri yakından takip edilebilir."
    return (
        "yuksek",
        "Yüksek risk",
        "Model bu müşterinin ayrılacağını öngörüyor. Elde tutma kampanyası önerilir.",
    )


# --- Başlık ---
st.title("🏦 Banka Müşteri Kaybı Tahmini")
st.caption(
    "Bir müşterinin bankayı bırakma (churn) riskini makine öğrenmesi modelleriyle tahmin eder."
)

# Model dosyaları yoksa anlaşılır bir hata göster
if not (MODEL_KLASORU / MODEL_DOSYALARI[VARSAYILAN_MODEL]).exists() or not SUTUN_YOLU.exists():
    st.error("Model dosyaları bulunamadı. Önce notebook'taki model kaydetme hücrelerini çalıştırın (models/ klasörü).")
    st.stop()

modeller, sutunlar = modelleri_yukle()

sekme_tahmin, sekme_performans = st.tabs(["Tahmin", "Model Performansı"])

# ======================= TAHMİN SEKMESİ =======================
with sekme_tahmin:
    st.write("Müşteri bilgilerini girin ve **Tahmin Et** düğmesine basın.")

    with st.form("musteri_formu"):
        secilen_model = st.selectbox(
            "Tahmin modeli",
            list(modeller.keys()),
            index=list(modeller.keys()).index(VARSAYILAN_MODEL),
            help="Varsayılan model Random Forest'tır (en yüksek F1 ve ROC-AUC). Diğer modellerle karşılaştırmak için değiştirebilirsiniz.",
        )
        sol, sag = st.columns(2)

        with sol:
            credit_score = st.slider("Kredi skoru", 350, 850, 650)
            age = st.slider("Yaş", 18, 92, 40)
            tenure = st.slider("Bankadaki süre (yıl)", 0, 10, 5)
            country = st.selectbox(
                "Ülke",
                ["France", "Germany", "Spain"],
                format_func={"France": "Fransa", "Germany": "Almanya", "Spain": "İspanya"}.get,
            )
            gender = st.radio(
                "Cinsiyet",
                ["Female", "Male"],
                format_func={"Female": "Kadın", "Male": "Erkek"}.get,
                horizontal=True,
            )

        with sag:
            balance = st.number_input("Hesap bakiyesi", min_value=0.0, max_value=300000.0, value=80000.0, step=1000.0)
            estimated_salary = st.number_input(
                "Tahmini yıllık maaş", min_value=0.0, max_value=250000.0, value=100000.0, step=1000.0
            )
            products_number = st.radio("Ürün sayısı", [1, 2, 3, 4], horizontal=True)
            credit_card = st.radio("Kredi kartı var mı?", [1, 0], format_func={1: "Evet", 0: "Hayır"}.get, horizontal=True)
            active_member = st.radio("Aktif üye mi?", [1, 0], format_func={1: "Evet", 0: "Hayır"}.get, horizontal=True)

        gonderildi = st.form_submit_button("Tahmin Et", type="primary", width="stretch")

    if gonderildi:
        girdi = {
            "credit_score": credit_score,
            "age": age,
            "tenure": tenure,
            "balance": balance,
            "products_number": products_number,
            "credit_card": credit_card,
            "active_member": active_member,
            "estimated_salary": estimated_salary,
            "country": country,
            "gender": gender,
        }
        X = ozellikleri_hazirla(girdi, sutunlar)

        # Tüm modellerin skorunu hesapla; seçilen model ana sonuç olarak gösterilir
        skorlar = {ad: float(m.predict_proba(X)[0, 1]) for ad, m in modeller.items()}
        olasilik = skorlar[secilen_model]
        sinif, baslik, aciklama = risk_seviyesi(olasilik)

        st.subheader(f"Sonuç · {secilen_model}")
        st.markdown(
            f"""
            <div class="sonuc-kutu {sinif}">
                <h3>{baslik} · %{olasilik * 100:.1f}</h3>
                <p>{aciklama}</p>
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.progress(olasilik, text=f"Ayrılma skoru: %{olasilik * 100:.1f}")

        st.markdown("**Aynı müşteri için tüm modeller**")
        karsilastirma = pd.DataFrame(
            {
                "Model": list(skorlar.keys()),
                "Ayrılma skoru": list(skorlar.values()),
                "Karar": ["Ayrılır" if p >= 0.5 else "Kalır" for p in skorlar.values()],
            }
        ).set_index("Model")
        st.dataframe(karsilastirma.style.format({"Ayrılma skoru": "{:.1%}"}), width="stretch")
        st.caption("Modeller aynı müşteri için farklı skorlar üretebilir; hangisinin daha güvenilir olduğu 'Model Performansı' sekmesinde görülebilir.")

        with st.expander("Bu skor nasıl yorumlanır?"):
            st.write(
                "- Skor, modelin 'bu müşteri ayrılır' sınıfı için ürettiği olasılık çıktısıdır "
                "(Random Forest'ta ağaçların oy oranı).\n"
                "- Modeller, veri setindeki sınıf dengesizliği (müşterilerin yalnızca ~%20'si ayrılıyor) "
                "nedeniyle ağırlıklandırılarak eğitildi; bu yüzden skor kalibre edilmiş gerçek bir "
                "olasılık değil, bir risk skorudur.\n"
                "- Karar eşiği 0,50'dir: skor 0,50 ve üzeriyse model müşteriyi 'ayrılacak' olarak sınıflandırır.\n"
                "- Düşük / orta / yüksek risk bandları (%30 ve %50) yalnızca okumayı kolaylaştırmak içindir."
            )

# ======================= PERFORMANS SEKMESİ =======================
with sekme_performans:
    st.write(
        "Dört algoritma hiperparametre optimizasyonundan sonra test setinde karşılaştırıldı. "
        "Uygulamada varsayılan model **Random Forest**'tır (en yüksek F1 ve ROC-AUC)."
    )

    tablo_yolu = RAPOR_KLASORU / "sonuc_ayarli.csv"
    if tablo_yolu.exists():
        tablo = pd.read_csv(tablo_yolu).set_index("Model")
        st.dataframe(
            tablo.style.format("{:.3f}").highlight_max(axis=0, color="#dbeafe"),
            width="stretch",
        )
        st.caption("Açık mavi hücreler her metrikteki en yüksek değeri gösterir.")
    else:
        st.info("Sonuç tablosu bulunamadı (reports/sonuc_ayarli.csv).")

    gorseller = [
        ("confusion_matrix.png", "Confusion matrix (test seti)"),
        ("roc_egrileri.png", "ROC eğrileri"),
        ("ozellik_onemi.png", "Random Forest özellik önemi"),
    ]
    for dosya, baslik in gorseller:
        yol = RAPOR_KLASORU / dosya
        if yol.exists():
            with st.expander(baslik):
                st.image(str(yol))

st.divider()
st.caption("Ders projesi · Veri seti: Kaggle – Bank Customer Churn Prediction · Eğitim amaçlıdır.")
