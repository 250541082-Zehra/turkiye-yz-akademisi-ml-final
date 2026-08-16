# Uçtan Uca Makine Öğrenmesi Projesi: Banka Müşteri Ayrılma (Churn) Tahmini

*Bu yazı, Türkiye Yapay Zeka Akademisi Makine Öğrenmesi Bootcamp final ödevi kapsamında hazırlanmıştır.*

---

## 📌 1. Giriş ve Problem Tanımı

Günümüz bankacılık sektöründe yeni bir müşteri kazanmanın maliyeti, mevcut bir müşteriyi elde tutma maliyetinden 5 ila 25 kat daha fazladır. Bu nedenle bankalar için müşteri kaybını (**Customer Churn**) önceden tahmin etmek ve proaktif adımlar atmak hayati önem taşır.

Bu projede amacımız, bir bankanın müşterilerine ait demografik, finansal ve davranışsal verileri kullanarak müşterinin bankadan ayrılıp ayrılmayacağını (**Exited: 0 veya 1**) tahmin eden uçtan uca bir Makine Öğrenmesi (ML) hattı oluşturmaktır.

* **Problem Türü:** İkili Sınıflandırma (Binary Classification)
* **Hedef Değişken:** `Exited` (0: Bankada Kalan, 1: Bankadan Ayrılan)

---

## 📊 2. Veri Seti ve Keşifçi Veri Analizi (EDA)

Veri setimizde 100 müşteri örneği ve 12 öznitelik yer almaktadır. Temel değişkenlerimiz:
* **Kredi Skoru (`CreditScore`)**: Müşterinin finansal güvenilirlik skoru.
* **Ülke (`Geography`)** & **Cinsiyet (`Gender`)**: Demografik bilgiler.
* **Yaş (`Age`)** & **Kıdem (`Tenure`)**: Müşterinin yaşı ve bankadaki süresi.
* **Bakiye (`Balance`)** & **Tahmini Maaş (`EstimatedSalary`)**: Müşterinin varlık durumu.
* **Ürün Sayısı (`NumOfProducts`)**: Bankada kullanılan aktif ürün adedi.

Yapılan ilk incelemelerde veri setinde herhangi bir eksik değer (missing value) bulunmadığı görülmüştür. Sadece analizde bilgi taşımayan `CustomerId` sütunu çıkarılmıştır.

---

## 🛠️ 3. Veri Ön İşleme ve Öznitelik Mühendisliği (Feature Engineering)

Bir ML modelinin başarısı, verinin kalitesine doğrudan bağlıdır. Bu aşamada şu adımlar uygulanmıştır:

1. **Aykırı Değer (Outlier) Yönetimi:** IQR (Interquartile Range) yöntemi kullanılarak `Age` ve `CreditScore` gibi sayısal sütunlardaki aşırı değerler veri kaybını önlemek adına sınırlar içerisine baskılandı (Capping).
2. **Yeni Değişken Üretimi (Feature Engineering):** Modelin öğrenme kapasitesini artırmak için 3 yeni anlamlı öznitelik türetildi:
   * `BalanceToSalaryRatio`: Müşterinin hesabındaki bakiyenin tahmini maaşına oranı.
   * `TenureToAgeRatio`: Bankada geçirilen sürenin müşterinin yaşına oranı.
   * `IsActive_x_Products`: Aktif üyelik durumu ile ürün sayısının etkileşimi.
3. **Encoding & Scaling:** `Geography` ve `Gender` kategorik sütunları One-Hot Encoding ile sayısal forma dönüştürüldü. Tüm sayısal değişkenler `StandardScaler` ile ortalaması 0, standart sapması 1 olacak şekilde ölçeklendi.
4. **Veri Ayrımı:** Veri seti %60 Eğitim (Train), %20 Doğrulama (Validation) ve %20 Test kümesi olarak `stratify` mantığıyla ayrıldı.

---

## 🤖 4. Model Eğitimi ve Validation Karşılaştırması

Projede 3 farklı sınıflandırma algoritması eğitilmiş ve doğrulama (validation) kümesinde performansları F1-Skoru ve Accuracy metriklerine göre karşılaştırılmıştır:

1. **Logistic Regression:** Doğrusal temel model.
2. **K-Nearest Neighbors (KNN):** Mesafe tabanlı komşuluk modeli.
3. **Random Forest Classifier:** Ağaç tabanlı topluluk (Ensemble) modeli.

**Validation Sonuçları:**
* **Logistic Regression:** Accuracy: %90.0 | F1-Score: 0.50
* **Random Forest Classifier:** Accuracy: %85.0 | F1-Score: 0.40
* **KNN:** Accuracy: %85.0 | F1-Score: 0.00

Çapraz doğrulama ve veri yapısına uyumu nedeniyle **Random Forest Classifier** modeli nihai model olarak seçilmiştir.

---

## 🎯 5. Hiperparametre Optimizasyonu ve Test Performansı

Seçilen **Random Forest** modeli üzerinde `GridSearchCV` yöntemi kullanılarak en iyi parametreler araştırılmıştır:
* En iyi parametreler: `max_depth: 3`, `n_estimators: 50`, `min_samples_split: 2`

**Görülmemiş Test Kümesi Performansı:**
* **Accuracy (Doğruluk):** %85.0
* **ROC-AUC Skoru:** 0.8431

---

## 💡 6. Model Açıklanabilirliği ve İş Yorumu

Random Forest modelinin **Feature Importance** (Öznitelik Önem Düzeyi) analizi yapıldığında müşteri ayrılma kararında en etkili 4 değişken şunlar olmuştur:
1. **CreditScore (Kredi Skoru)**
2. **Age (Yaş)**
3. **NumOfProducts (Ürün Sayısı)**
4. **TenureToAgeRatio (Yeni türetilen kıdem/yaş oranı)**

**İş Önerisi:** Yaşı yüksek ve kredi skoru düşük olan müşterilerin ayrılma riski daha yüksektir. Banka, bu grup müşterilere özel sadakat kampanyaları ve avantajlı ürün teklifleri sunarak Churn oranını düşürebilir.

---

## 👨‍💻 7. Sonuç ve GitHub Bağlantısı

Bu projede uçtan uca veri analizi, ön işleme, öznitelik mühendisliği ve hiperparametre optimizasyonu adımlarıyla başarılı bir Churn tahmin modeli geliştirilmiştir.

* **GitHub Repository:** [Proje Kodları ve Detaylar](https://github.com/250541082-Zehra/turkiye-yz-akademisi-ml-final)

*Okuduğunuz için teşekkür ederim! Sorularınızı veya geri bildirimlerinizi yorumlarda belirtebilirsiniz.*
