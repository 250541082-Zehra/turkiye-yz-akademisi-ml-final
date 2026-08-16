# Türkiye Yapay Zeka Akademisi - Makine Öğrenmesi Final Ödevi

## 🚀 Uçtan Uca Makine Öğrenmesi Projesi: Banka Müşteri Ayrılma Tahmini (Bank Customer Churn Prediction)

Bu proje, **Türkiye Yapay Zeka Akademisi** Makine Öğrenmesi eğitimi kapsamında hazırlanan final ödevidir. Banka müşterilerinin demografik, finansal ve davranışsal özelliklerine dayanarak bankadan ayrılıp ayrılmayacağını (**Churn: Exited=1/0**) tahmin eden uçtan uca bir Makine Öğrenmesi hattı (ML Pipeline) kurulmuştur.

---

## 📊 1. Proje Amacı ve Problem Tanımı
* **Problem Türü:** İkili Sınıflandırma (Binary Classification)
* **Hedef Değişken:** `Exited` (1: Ayrılan Müşteri, 0: Bankada Kalan Müşteri)
* **Amaç:** Bankanın müşteri kayıplarını minimize etmek adına yüksek riskli müşterileri önceden tespit etmek ve proaktif pazarlama/elde tutma stratejileri geliştirmektir.

---

## 📁 2. Veri Seti Açıklaması
Projede kullanılan `data/bank_churn.csv` veri seti şu öznitelikleri barındırmaktadır:
* `CustomerId`: Müşteri Kimlik Numarası (Gereksiz değişken olarak elendi)
* `CreditScore`: Kredi Skoru
* `Geography`: Ülke (France, Germany, Spain)
* `Gender`: Cinsiyet (Female, Male)
* `Age`: Yaş
* `Tenure`: Müşterinin bankada geçirdiği yıl sayısı
* `Balance`: Hesap Bakiyesi
* `NumOfProducts`: Kullanılan Banka Ürün Sayısı
* `HasCrCard`: Kredi Kartı Sahipliği (1/0)
* `IsActiveMember`: Aktif Üyelik Durumu (1/0)
* `EstimatedSalary`: Tahmini Yıllık Maaş

---

## 🛠️ 3. Uygulanan Makine Öğrenmesi Adımları (17 Soru Kapsamı)

1. **Docstring & Yapı:** Kod başında detaylı açıklama satırları ve kütüphane bilgileri sunuldu.
2. **Veri Yükleme & Tanıma:** Pandas ile veri okundu, `head()`, `info()`, `describe()` ile EDA yapıldı.
3. **Eksik ve Aykırı Değerler:** Eksik değer kontrolü yapıldı. Aykırı değerler IQR (Interquartile Range) yöntemiyle tespit edilip baskılandı (Capping).
4. **Öznitelik Mühendisliği (Feature Engineering):**
   - `BalanceToSalaryRatio`: Bakiyenin maaşa oranı
   - `TenureToAgeRatio`: Kıdemin yaşa oranı
   - `IsActive_x_Products`: Aktiflik durumu ve ürün sayısı etkileşimi
5. **Kategorik Encoding & Ölçekleme:** `Geography` ve `Gender` One-Hot Encoding ile kodlandı. Sayısal değişkenler `StandardScaler` ile ölçeklendi.
6. **Train / Validation / Test Ayrımı:** Veri seti %60 Train, %20 Validation, %20 Test olarak `stratify=y` ile ayrıldı.
7. **Model Eğitimi & Karşılaştırma:**
   - Logistic Regression
   - K-Nearest Neighbors (KNN)
   - Random Forest Classifier
8. **Hiperparametre Ayarlama (GridSearchCV):** En başarılı model üzerinde parametre optimizasyonu yapıldı.
9. **Test Değerlendirmesi:** Karmaşıklık Matrisi (Confusion Matrix), Accuracy, Precision, Recall ve F1-Score değerleri raporlandı.
10. **Bonus (Açıklanabilirlik):** Feature Importances grafiği çıkarılarak en etkili değişkenler belirlendi.

---

## ⚙️ 4. Nasıl Çalıştırılır?

### Gereksinimlerin Yüklenmesi
```bash
pip install -r requirements.txt
```

### Python Betiği ile Çalıştırma
```bash
python main.py
```

### Jupyter Notebook ile Çalıştırma
```bash
jupyter notebook final_project.ipynb
```

---

## 🏆 5. Sonuçlar ve Model Yorumu
* **En Başarılı Model:** Random Forest Classifier
* **En Önemli Değişkenler:** Yaş (`Age`), Kredi Skoru (`CreditScore`), Ürün Sayısı (`NumOfProducts`) ve yeni üretilen `TenureToAgeRatio` değişkenidir.

---

## 📩 Teslim Bilgileri
* **Gönderilen Adres:** info@turkiyeyapayzekaakademisi.com
* **E-posta Konusu:** Makine Öğrenmesi Final Ödev – Ad Soyad
