# Banka Müşteri Terk (Churn) Tahmini

Giriş Seviyesinde Makine Öğrenmesi dersi dönem projesi. Bir bankanın müşterilerinden hangilerinin bankayı terk edeceğini tahmin eden, dört farklı algoritmanın karşılaştırıldığı ve en iyi modelin bir web uygulamasına bağlandığı uçtan uca bir sınıflandırma çalışmasıdır.

- **Proje üyesi:** Ahmet Sadık Altıner – 1306210044
- **Tema:** Finans
- **Veri seti:** [Bank Customer Churn Dataset – Kaggle](https://www.kaggle.com/datasets/gauravtopre/bank-customer-churn-dataset)
- **Problem türü:** Denetimli öğrenme, ikili sınıflandırma (müşteri kaldı / ayrıldı)
- **Proje raporu:** [Proje_Raporu.pdf](Proje_Raporu.pdf) (Markdown sürümü: [reports/proje_raporu.md](reports/proje_raporu.md))

## 1. Problem Tanımı

Bir müşteriyi kazanmak, mevcut müşteriyi elde tutmaktan çok daha pahalıdır. Bu projede müşterinin demografik ve hesap bilgilerinden (yaş, ülke, bakiye, ürün sayısı vb.) bankayı terk edip etmeyeceği tahmin edilir. Amaç, terk riski yüksek müşterileri önceden belirleyip bankanın onlara yönelik elde tutma kampanyası yapabilmesini sağlamaktır.

## 2. Veri Seti

| Özellik | Değer |
|---|---|
| Satır sayısı | 10.000 müşteri |
| Sütun sayısı | 12 |
| Eksik değer | Yok |
| Tekrarlayan satır | Yok |
| Hedef değişken | `churn` (1 = ayrıldı) |
| Sınıf dağılımı | %79,6 kaldı, %20,4 ayrıldı (dengesiz) |

Sütunlar: `customer_id, credit_score, country, gender, age, tenure, balance, products_number, credit_card, active_member, estimated_salary, churn`

**Keşifsel analiz bulguları**

- Almanya'daki müşterilerin terk oranı %32,4; Fransa %16,2 ve İspanya %16,7.
- Kadınların terk oranı (%25,1), erkeklerinkinden (%16,5) yüksek.
- Ürün sayısı ile terk arasında "U" biçimli bir ilişki var: 1 ürün %27,7, 2 ürün %7,6, 3 ürün %82,7, 4 ürün %100. Doğrusal korelasyon bu ilişkiyi yakalayamaz.
- Yaş ile terk oranı "ters U" biçiminde: 51-60 yaş grubunda %56,2 ile zirve yapar, 71 yaş üstünde %8,3'e düşer.

## 3. Ön İşleme

1. `customer_id` kimlik bilgisi olduğu için çıkarıldı.
2. `country` ve `gender` kategorik değişkenleri one-hot encoding ile sayısallaştırıldı (`drop_first=True`; referans kategoriler Fransa ve Kadın).
3. Veri, hedef oranını koruyacak şekilde (stratified) %80 eğitim / %20 test olarak bölündü (`random_state=42`): eğitim 8000, test 2000 satır.
4. Lojistik Regresyon için ölçekleme (StandardScaler) bir Pipeline içinde uygulandı; böylece test verisinden eğitime bilgi sızması (data leakage) önlendi. Ağaç tabanlı modeller ölçekleme gerektirmez.
5. Sınıf dengesizliği `class_weight="balanced"` (XGBoost için `scale_pos_weight`) ile ele alındı.

## 4. Modeller ve Hiperparametre Optimizasyonu

Dört algoritma kullanıldı. Hiperparametre arama yalnızca eğitim verisi üzerinde, 5 katlı katmanlı çapraz doğrulama (StratifiedKFold) ve F1 skoru ile yapıldı. Test seti sadece son değerlendirme için ayrıldı.

| Model | Arama yöntemi | En iyi hiperparametreler |
|---|---|---|
| Lojistik Regresyon | GridSearchCV | `C=1` |
| Karar Ağacı | GridSearchCV | `max_depth=7`, `min_samples_leaf=20`, `criterion=gini` |
| Random Forest | RandomizedSearchCV (20 deneme) | `n_estimators=300`, `max_depth=12`, `min_samples_leaf=2`, `max_features=sqrt` |
| XGBoost | RandomizedSearchCV (20 deneme) | `n_estimators=400`, `max_depth=6`, `learning_rate=0.05`, `subsample=0.85`, `colsample_bytree=0.7` |

## 5. Sonuçlar

Test seti (2000 müşteri) üzerinde, optimize edilmiş modeller:

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|---|
| Lojistik Regresyon | 0,714 | 0,387 | 0,700 | 0,499 | 0,777 |
| Karar Ağacı | 0,783 | 0,479 | 0,744 | 0,583 | 0,845 |
| **Random Forest** | **0,829** | **0,565** | 0,690 | **0,622** | **0,862** |
| XGBoost | 0,822 | 0,553 | 0,654 | 0,599 | 0,846 |

**Yorum**

- Veri dengesiz olduğu için başarı ölçütü olarak accuracy yeterli değildir: her müşteriye "kaldı" diyen bir model bile %79,6 accuracy alır. Bu yüzden Precision, Recall, F1 ve ROC-AUC birlikte değerlendirildi.
- **Random Forest** F1 ve ROC-AUC bakımından en iyi modeldir ve uygulamada varsayılan modeldir. Test setinde karışıklık matrisi: 1377 doğru "kaldı", 216 yanlış alarm, 126 kaçırılan ayrılan ve 281 doğru yakalanan ayrılan müşteri.
- Hiperparametre optimizasyonu özellikle Karar Ağacı'nda büyük fark yarattı: sınırsız derinlikteki ağaç aşırı öğrenirken (ROC-AUC 0,660), derinliği sınırlanan ağaç 0,845'e çıktı.
- Lojistik Regresyon doğrusal bir model olduğu için ürün sayısı ve yaş gibi doğrusal olmayan ilişkileri yakalayamaz ve en düşük performansı verir.
- En önemli özellikler: yaş, ürün sayısı ve bakiye.
- Uygulamadaki yüzdeler, sınıf ağırlıklandırması nedeniyle kalibre edilmiş olasılık değil, **göreli risk skorudur**; müşterileri risk sırasına dizmek için uygundur.

Grafikler `reports/` klasöründedir: karışıklık matrisleri, ROC eğrileri, özellik önemi ve sonuç tabloları.

## 6. Web Uygulaması

Streamlit ile hazırlanmış, açık temalı sade bir arayüzdür. İki sekmesi vardır:

- **Tahmin:** Müşteri bilgileri girilir, model seçilir (Random Forest, XGBoost, Karar Ağacı, Lojistik Regresyon); terk risk skoru, risk seviyesi (düşük / orta / yüksek) ve aynı müşteri için dört modelin karşılaştırması gösterilir.
- **Model Performansı:** Test seti sonuç tablosu ve grafikler.

### Ekran Görüntüleri

**Tahmin sekmesi:** Müşteri bilgileri girilir, model seçilir ve risk skoru gösterilir.

![Tahmin sekmesi](docs/tahmin.png)

**Aynı müşteri için tüm modellerin karşılaştırması:** Dört modelin skorları ve kararları yan yana görülür.

![Model karşılaştırma tablosu](docs/model_karsilastirma.png)

**Model Performansı sekmesi:** Test seti sonuçları; her metrikteki en yüksek değer açık mavi ile işaretlenir.

![Model performansı sekmesi](docs/performans.png)

## 7. Kurulum ve Çalıştırma

Python 3.12 ile test edilmiştir.

```powershell
git clone https://github.com/Asaltiner/bank-churn-prediction.git
cd bank-churn-prediction

python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt

cd app
streamlit run app.py
```

Uygulama tarayıcıda `http://localhost:8501` adresinde açılır. Tema ayarları `app/.streamlit/config.toml` dosyasında olduğu için komut `app` klasöründen çalıştırılmalıdır.

Not: Eğitilmiş modeller `models/` klasöründe hazır olarak bulunur. Modelleri yeniden üretmek için `notebooks/01_churn_analysis.ipynb` defterini baştan sona çalıştırmak yeterlidir.

## 8. Proje Yapısı

```
bank-churn-prediction/
├── app/
│   ├── app.py                      # Streamlit web uygulaması
│   └── .streamlit/config.toml      # Açık tema ayarları
├── data/
│   └── Bank_Customer_Churn_Prediction.csv
├── docs/                           # README ekran görüntüleri
├── models/                         # Eğitilmiş modeller (joblib)
│   ├── churn_model.joblib          # Random Forest (varsayılan)
│   ├── xgboost.joblib
│   ├── decision_tree.joblib
│   ├── logistic_regression.joblib
│   └── feature_columns.joblib      # Eğitimdeki sütun sırası
├── notebooks/
│   └── 01_churn_analysis.ipynb     # Veri analizi, ön işleme, eğitim, optimizasyon, değerlendirme
├── reports/                        # Grafikler, sonuç tabloları, rapor (Markdown)
├── Proje_Raporu.pdf                # Proje raporu
├── requirements.txt
└── README.md
```

## 9. Sınırlılıklar

- Veri seti 10.000 satırlık, tek bir bankaya ait ve ağırlıklı olarak üç ülkeyi kapsar; sonuçlar başka bir bankaya doğrudan genellenemez.
- Veride müşterinin ayrılma nedenini açıklayan değişkenler (şikayet, faiz, kampanya vb.) yoktur.
- Model eğitim amaçlıdır; gerçek bir karar sürecinde kullanılmamalıdır.
