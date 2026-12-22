# Banka Müşteri Terk (Churn) Tahmini – Proje Raporu

**Ders:** Giriş Seviyesinde Makine Öğrenmesi\
**Öğrenci:** Ahmet Sadık Altıner – 1306210044\
**Tarih:** Aralık 2026\
**Kod ve veri:** https://github.com/Asaltiner/bank-churn-prediction\
**Veri seti:** https://www.kaggle.com/datasets/gauravtopre/bank-customer-churn-dataset

---

## 1. Özet

Bu çalışmada bir bankanın müşterilerinden hangilerinin bankayı terk edeceği makine öğrenmesi ile tahmin edilmiştir. Problem, ikili sınıflandırma olarak ele alınmış; Lojistik Regresyon, Karar Ağacı, Random Forest ve XGBoost algoritmaları hiperparametre optimizasyonundan sonra karşılaştırılmıştır. En iyi sonucu Random Forest vermiştir (test setinde F1 = 0,622, ROC-AUC = 0,862). Bu model, Streamlit ile hazırlanan bir web uygulamasına bağlanmıştır; kullanıcı müşteri bilgilerini girerek terk riskini görebilmekte ve dört modelin tahminlerini karşılaştırabilmektedir.

## 2. Problem Tanımı

Bir müşteriyi kazanmak, mevcut müşteriyi elde tutmaktan genellikle daha maliyetlidir. Banka, ayrılma ihtimali yüksek müşterileri önceden belirleyebilirse onlara yönelik elde tutma kampanyaları yapabilir.

- **Girdi:** müşterinin demografik ve hesap bilgileri
- **Çıktı:** müşterinin ayrılıp ayrılmayacağı (1 = ayrıldı, 0 = kaldı)
- **Problem türü:** denetimli öğrenme, ikili sınıflandırma
- **Tema:** finans

## 3. Veri Seti

Kaggle'daki "Bank Customer Churn" veri seti kullanılmıştır.

| Özellik | Değer |
|---|---|
| Satır sayısı | 10.000 müşteri |
| Sütun sayısı | 12 |
| Eksik değer | Yok |
| Tekrarlayan satır | Yok |
| Hedef değişken | `churn` |
| Sınıf dağılımı | %79,6 kaldı (7963), %20,4 ayrıldı (2037) |

**Değişkenler:** `customer_id`, `credit_score` (kredi skoru), `country` (ülke), `gender` (cinsiyet), `age` (yaş), `tenure` (bankada kalınan yıl), `balance` (bakiye), `products_number` (ürün sayısı), `credit_card` (kredi kartı var mı), `active_member` (aktif üye mi), `estimated_salary` (tahmini maaş), `churn` (hedef).

### 3.1 Keşifsel veri analizi bulguları

- **Ülke:** Almanya'da terk oranı %32,4; Fransa'da %16,2; İspanya'da %16,7.
- **Cinsiyet:** Kadınlarda %25,1; erkeklerde %16,5.
- **Ürün sayısı:** İlişki doğrusal değildir ("U" biçimli): 1 ürün %27,7, 2 ürün %7,6, 3 ürün %82,7, 4 ürün %100. Bu yüzden `products_number` ile terk arasındaki doğrusal korelasyon yaklaşık -0,05 gibi çok düşük görünür, oysa değişken çok bilgilendiricidir.
- **Yaş:** İlişki "ters U" biçimindedir: 18-30 yaş %7,5; 41-50 yaş %34,0; 51-60 yaş %56,2 (zirve); 61-70 yaş %31,4; 71 yaş ve üzeri %8,3.
- **Korelasyonlar (churn ile):** yaş +0,29, aktif üyelik -0,16, bakiye +0,12.
- **Sınıf dengesizliği:** Müşterilerin yalnızca beşte biri ayrılmıştır. Bu durum değerlendirme ölçütü seçimini ve model eğitimini doğrudan etkiler.

## 4. Ön İşleme

1. **Gereksiz değişkenin çıkarılması:** `customer_id` bir kimlik numarasıdır, tahmine bilgi katmaz.
2. **Kategorik değişkenlerin dönüştürülmesi:** `country` ve `gender` one-hot encoding ile 0/1 sütunlarına çevrilmiştir. `drop_first=True` kullanılarak gereksiz (tamamen ilişkili) sütun oluşması önlenmiştir; referans kategoriler Fransa ve Kadın'dır. Sonuçta 11 özellik elde edilmiştir.
3. **Eğitim / test ayrımı:** Veri %80 eğitim (8000), %20 test (2000) olarak, sınıf oranı korunacak şekilde (`stratify`) ve `random_state=42` ile bölünmüştür. Her iki parçada da terk oranı 0,204'tür.
4. **Ölçekleme:** Lojistik Regresyon ölçeğe duyarlı olduğundan `StandardScaler` kullanılmıştır. Ölçekleyici bir `Pipeline` içine alınmış, böylece ölçekleme istatistikleri yalnızca eğitim verisinden öğrenilmiş ve test verisinden bilgi sızması (data leakage) engellenmiştir. Ağaç tabanlı modeller ölçekleme gerektirmez.
5. **Sınıf dengesizliği:** Veri çoğaltma yerine modelin hata maliyetini ayarlayan yöntem seçilmiştir: `class_weight="balanced"` (Lojistik Regresyon, Karar Ağacı, Random Forest) ve `scale_pos_weight` (XGBoost).

## 5. Modeller

| Model | Türü | Seçilme gerekçesi |
|---|---|---|
| Lojistik Regresyon | Doğrusal sınıflandırıcı | Basit, yorumlanabilir temel model (baseline) |
| Karar Ağacı | Tek ağaç | Kural tabanlı, yorumlanabilir; doğrusal olmayan ilişkileri yakalar |
| Random Forest | Bagging topluluğu | Çok sayıda ağacın oyu; aşırı öğrenmeye karşı dayanıklı |
| XGBoost | Boosting topluluğu | Ağaçları art arda, hataları düzelterek eğitir; tablo verisinde güçlü |

## 6. Hiperparametre Optimizasyonu

Hiperparametreler yalnızca eğitim verisi üzerinde, 5 katlı katmanlı çapraz doğrulama (`StratifiedKFold`) ile ve **F1 skoru** hedeflenerek aranmıştır. Test seti bu aşamada hiç kullanılmamış, yalnızca son değerlendirme için saklanmıştır. F1 skoru seçilmesinin nedeni veri dengesiz olduğunda accuracy'nin yanıltıcı olmasıdır (her müşteriye "kaldı" diyen model %79,6 accuracy alır).

- Lojistik Regresyon ve Karar Ağacı için küçük arama uzayı olduğundan `GridSearchCV`,
- Random Forest ve XGBoost için geniş arama uzayı olduğundan 20 denemelik `RandomizedSearchCV` kullanılmıştır.

| Model | En iyi hiperparametreler | Çapraz doğrulama F1 |
|---|---|---|
| Lojistik Regresyon | `C=1` | 0,488 |
| Karar Ağacı | `max_depth=7`, `min_samples_leaf=20`, `criterion=gini` | 0,569 |
| Random Forest | `n_estimators=300`, `max_depth=12`, `min_samples_leaf=2`, `max_features=sqrt` | 0,617 |
| XGBoost | `n_estimators=400`, `max_depth=6`, `learning_rate=0.05`, `subsample=0.85`, `colsample_bytree=0.7` | 0,610 |

**Optimizasyonun etkisi (test seti F1):**

| Model | Varsayılan ayarlar | Optimize edilmiş |
|---|---|---|
| Lojistik Regresyon | 0,499 | 0,499 |
| Karar Ağacı | 0,457 | 0,583 |
| Random Forest | 0,619 | 0,622 |
| XGBoost | 0,567 | 0,599 |

Optimizasyon en çok Karar Ağacı'na yaramıştır. Derinliği sınırlanmayan ağaç eğitim verisini ezberlemiş (aşırı öğrenme), ROC-AUC değeri 0,660'tan, derinlik ve yaprak boyutu sınırlandıktan sonra 0,845'e yükselmiştir. Lojistik Regresyon'da arama sonunda bulunan en iyi `C` değeri (1) varsayılan değerle aynı çıkmış, bu yüzden sonuç değişmemiştir; bu, modelin başarısının hiperparametreden değil doğrusal yapısından sınırlandığını gösterir.

## 7. Değerlendirme ve Karşılaştırma

Test seti (2000 müşteri) sonuçları, optimize edilmiş modeller:

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|---|
| Lojistik Regresyon | 0,714 | 0,387 | 0,700 | 0,499 | 0,777 |
| Karar Ağacı | 0,783 | 0,479 | 0,744 | 0,583 | 0,845 |
| **Random Forest** | **0,829** | **0,565** | 0,690 | **0,622** | **0,862** |
| XGBoost | 0,822 | 0,553 | 0,654 | 0,599 | 0,846 |

**Ölçütlerin anlamı:** Precision, "ayrılacak" denen müşterilerin gerçekten ayrılma oranıdır (gereksiz kampanya maliyeti). Recall, gerçekte ayrılanların ne kadarının yakalandığıdır (kaçırılan müşteri). F1 bu ikisinin dengesini, ROC-AUC ise karar eşiğinden bağımsız ayırt etme gücünü ölçer.

### 7.1 Random Forest ayrıntıları

Karışıklık matrisi (test seti): 1377 doğru "kaldı" (TN), 216 yanlış alarm (FP), 126 kaçırılan ayrılan (FN), 281 doğru yakalanan ayrılan (TP).

| Sınıf | Precision | Recall | F1 | Destek |
|---|---|---|---|---|
| Kaldı | 0,92 | 0,86 | 0,89 | 1593 |
| Ayrıldı | 0,57 | 0,69 | 0,62 | 407 |

Model ayrılan müşterilerin yaklaşık %69'unu yakalamakta, "ayrılacak" dediklerinin yaklaşık %57'si gerçekten ayrılmaktadır.

![Confusion matrix](confusion_matrix.png)

![ROC eğrileri](roc_egrileri.png)

### 7.2 Özellik önemi

Random Forest'a göre en önemli değişkenler sırasıyla yaş (~0,29), ürün sayısı (~0,19) ve bakiyedir (~0,13). Bunu tahmini maaş, kredi skoru, bankada kalınan süre, aktif üyelik, Almanya ve cinsiyet izler. Bu sıralama keşifsel analizle uyumludur. Not: Random Forest'ın safsızlık tabanlı önem ölçüsü, çok sayıda farklı değer alan sürekli değişkenlerin (örneğin tahmini maaş) önemini olduğundan yüksek gösterebilir; bu yüzden değerler kesin etki olarak değil, genel bir eğilim olarak yorumlanmalıdır.

![Özellik önemi](ozellik_onemi.png)

### 7.3 Yorum

1. **En iyi model Random Forest'tır.** F1 ve ROC-AUC'de birinci, accuracy ve precision'da da en yüksektir. XGBoost çok yakın ikincidir; aradaki fark küçük olduğundan farklı bir veri bölümünde sıralama değişebilir.
2. **Doğrusal olmayan ilişkiler belirleyicidir.** Üç ağaç tabanlı modelin Lojistik Regresyon'dan belirgin biçimde iyi olmasının nedeni, ürün sayısı ve yaş ile terk arasındaki ilişkinin doğrusal olmamasıdır. Örneğin 70 yaşında, Fransa'da yaşayan, 1 ürünü olan aktif bir erkek müşteri için ağaç modelleri düşük risk (Random Forest %17, XGBoost %7) verirken, Lojistik Regresyon "yaş arttıkça risk artar" varsayımıyla %78 vermektedir. Veride benzer profildeki 25 müşterinin hiçbiri ayrılmamıştır; yani ağaç modelleri doğrudur.
3. **Karar Ağacı yorumlanabilir ama kararsızdır.** Tek bir ağaç tek örnekte uç değerler (%0 gibi) üretebilir; Random Forest çok sayıda ağacın ortalaması olduğundan daha dengelidir.
4. **Recall–precision dengesi:** Lojistik Regresyon ve Karar Ağacı recall'da (0,70 ve 0,74) Random Forest'tan yüksektir, ancak precision'ları düşüktür; yani çok sayıda gereksiz alarm üretirler. Bankanın önceliği ayrılanları kaçırmamaksa karar eşiği düşürülerek recall artırılabilir, buna karşılık kampanya maliyeti yükselir.

## 8. Web Uygulaması

Eğitilen modeller `joblib` ile kaydedilmiş ve Streamlit ile hazırlanan bir web uygulamasına bağlanmıştır (`app/app.py`). Arayüz açık temalıdır ve iki sekmeden oluşur.

- **Tahmin:** Kullanıcı müşteri bilgilerini girer, modeli seçer (Random Forest, XGBoost, Karar Ağacı, Lojistik Regresyon). Uygulama müşteriyi eğitimdeki sütun sırasıyla (`feature_columns.joblib`) aynı biçime getirir, terk skorunu ve risk seviyesini (düşük < %30, orta < %50, yüksek ≥ %50) gösterir ve aynı müşteri için dört modelin skorlarını karşılaştırır.
- **Model Performansı:** Test seti sonuç tablosu ve grafikler.

![Tahmin sekmesi](../docs/tahmin.png)

![Model karşılaştırma](../docs/model_karsilastirma.png)

![Model performansı](../docs/performans.png)

**Skorun yorumu:** Modeller sınıf ağırlıklandırmasıyla eğitildiği için çıkan yüzde kalibre edilmiş bir olasılık değil, göreli bir risk skorudur. Müşterileri risk sırasına dizmek için uygundur; "%17 ihtimalle ayrılır" biçiminde kesin olasılık olarak okunmamalıdır.

## 9. Sonuç

Dört algoritma aynı veri bölümünde, aynı ölçütlerle ve optimize edilmiş hiperparametrelerle karşılaştırılmış, en iyi sonucu veren Random Forest çalışan bir web uygulamasına entegre edilmiştir. Çalışmanın temel çıkarımları:

- Dengesiz veride accuracy yerine F1, Precision, Recall ve ROC-AUC kullanılmalıdır.
- Hiperparametre optimizasyonu özellikle aşırı öğrenmeye açık modellerde (Karar Ağacı) büyük fark yaratır.
- Doğrusal olmayan ilişkilerin bulunduğu tablo verisinde ağaç tabanlı topluluk modelleri doğrusal modelden üstündür.

### Sınırlılıklar ve gelecek çalışma

- Veri tek bir bankaya ait, 10.000 satırlık ve ağırlıklı olarak üç ülkeyi kapsar; sonuçlar başka bir bankaya doğrudan genellenemez.
- Ayrılma nedenini açıklayan değişkenler (şikayetler, faiz oranları, kampanyalar) veride yoktur.
- Tek bir eğitim/test bölümü kullanılmıştır; sonuçların kararlılığı için tekrarlı çapraz doğrulama ile test edilebilir.
- Karar eşiği 0,5 olarak bırakılmıştır; bankanın maliyet yapısına göre eşik optimize edilebilir.
- Olasılık kalibrasyonu (örneğin `CalibratedClassifierCV`) uygulanırsa skorlar gerçek olasılık olarak yorumlanabilir.
- SHAP gibi yöntemlerle tek tek müşteri tahminlerinin açıklaması eklenebilir.

## 10. Kaynaklar

- Veri seti: Kaggle – Bank Customer Churn Dataset (gauravtopre)
- Kullanılan kütüphaneler: pandas 3.1.2, numpy 2.5.5, scikit-learn 1.10.0, xgboost 3.4.1, matplotlib 3.11.2, seaborn 0.13.2, streamlit 1.68.0, joblib 1.6.0
