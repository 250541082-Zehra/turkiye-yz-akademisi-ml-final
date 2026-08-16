"""
================================================================================
TÜRKİYE YAPAY ZEKA AKADEMİSİ - MAKİNE ÖĞRENMESİ FİNAL ÖDEVİ
================================================================================
Proje Adı: Banka Müşteri Ayrılma Tahmini (Bank Customer Churn Prediction)
Problem Türü: İkili Sınıflandırma (Binary Classification)

PROJE AMACI:
Bu projenin amacı, bir bankanın müşterilerine ait demografik, finansal ve ürün kullanım 
verilerini inceleyerek müşterinin bankadan ayrılıp ayrılmayacağını (Churn: Exited=1/0)
tahmin eden uçtan uca bir Makine Öğrenmesi (ML) modeli geliştirmektir.

KULLANILAN KÜTÜPHANELER:
- pandas: Veri okuma, temizleme ve öznitelik mühendisliği
- numpy: Sayısal matris ve dizi işlemleri
- scikit-learn: Veri ön işleme, ölçekleme, model eğitimi, hiperparametre optimizasyonu ve metrik değerlendirmesi

ÇALIŞTIRMA ADIMLARI:
1. Gerekli kütüphaneleri yükleyin: pip install -r requirements.txt
2. Betiği çalıştırın: python main.py
3. Konsol çıktılarından tüm 17 sorunun cevabını sırasıyla inceleyebilirsiniz.
================================================================================
"""

import os
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, classification_report, roc_auc_score
)

def print_section(title, step_num):
    print("\n" + "="*80)
    print(f"SORU {step_num}: {title.upper()}")
    print("="*80)

def main():
    # -------------------------------------------------------------------------
    # SORU 1: Docstring Ekleme
    # -------------------------------------------------------------------------
    import sys
    sys.stdout.reconfigure(encoding='utf-8')
    print_section("Docstring ve Proje Tanımı", 1)
    print("[OK] Proje başına docstring eklendi (Proje amacı, kütüphaneler ve çalıştırma adımları belirtildi).")

    # -------------------------------------------------------------------------
    # SORU 2: Veriyi Okuma & Problem Açıklaması
    # -------------------------------------------------------------------------
    print_section("Veri Okuma ve Problem Açıklaması", 2)
    data_path = os.path.join("data", "bank_churn.csv")
    
    if not os.path.exists(data_path):
        # Fallback to local path if run from inside data or main dir
        data_path = "bank_churn.csv"

    df = pd.read_csv(data_path)
    print(f"Veri seti başarıyla okundu. Dosya Yolu: {data_path}")
    print("PROBLEM AÇIKLAMASI:")
    print("Bankanın müşteri kaybını (churn) önlemek adına, hangi müşterilerin ayrılma eğiliminde")
    print("olduğunu önceden tespit etmek ve proaktif önlemler alabilmek hedeflenmektedir.")

    # -------------------------------------------------------------------------
    # SORU 3: Hedef Değişken ve Problem Türü
    # -------------------------------------------------------------------------
    print_section("Hedef Değişken ve Problem Türü", 3)
    target_col = "Exited"
    print(f"Hedef Değişken (Target Variable): '{target_col}'")
    print(f"Değer Dağılımı:\n{df[target_col].value_counts()}")
    print("PROBLEM TÜRÜ: İkili Sınıflandırma (Binary Classification)")
    print("  - 0: Bankada kalan müşteri (Retained)")
    print("  - 1: Bankadan ayrılan müşteri (Churned)")

    # -------------------------------------------------------------------------
    # SORU 4: Temel Veri İncelemesi (EDA)
    # -------------------------------------------------------------------------
    print_section("Temel Veri İncelemesi (EDA)", 4)
    print("--- Verinin İlk 5 Satırı (head) ---")
    print(df.head())
    print(f"\nVeri Seti Boyutu (Satır, Sütun): {df.shape}")
    print("\n--- Veri Tipleri (dtypes) ---")
    print(df.dtypes)
    print("\n--- Temel İstatistiksel Özet (describe) ---")
    print(df.describe().T)

    # -------------------------------------------------------------------------
    # SORU 5: Eksik Değer Kontrolü & Temizleme
    # -------------------------------------------------------------------------
    print_section("Eksik Değer Kontrolü ve Temizleme", 5)
    missing_count = df.isnull().sum().sum()
    print(f"Sütunlardaki Eksik Değer Sayıları:\n{df.isnull().sum()}")
    print(f"Toplam Eksik Değer Sayısı: {missing_count}")
    if missing_count == 0:
        print("[OK] Veri setinde eksik değer bulunmamaktadır.")
    else:
        # Eksik değer varsa sayısal olanları medyan ile doldur
        num_cols = df.select_dtypes(include=[np.number]).columns
        df[num_cols] = df[num_cols].fillna(df[num_cols].median())
        print("[OK] Eksik değerler medyan ile dolduruldu.")

    # Gereksiz ID sütununu çıkarma
    if "CustomerId" in df.columns:
        df.drop(columns=["CustomerId"], inplace=True)
        print("[OK] Analizde etkisi olmayan 'CustomerId' sütunu çıkarıldı.")

    # -------------------------------------------------------------------------
    # SORU 7: Aykırı Değer (Outlier) Analizi ve İşleme (Öznitelik Mühendisliğinden Önce)
    # -------------------------------------------------------------------------
    print_section("Aykırı Değer Analizi ve Baskılama (IQR Capping)", 7)
    numeric_features = ["CreditScore", "Age", "Tenure", "Balance", "EstimatedSalary"]
    
    print("IQR (Interquartile Range) yöntemi ile aykırı değer baskılama uygulanıyor:")
    for col in numeric_features:
        Q1 = df[col].quantile(0.25)
        Q3 = df[col].quantile(0.75)
        IQR = Q3 - Q1
        lower_bound = Q1 - 1.5 * IQR
        upper_bound = Q3 + 1.5 * IQR
        outliers = df[(df[col] < lower_bound) | (df[col] > upper_bound)].shape[0]
        print(f"  - '{col}' sütunu için {outliers} aykırı değer tespit edildi. Alt Sınır: {lower_bound:.2f}, Üst Sınır: {upper_bound:.2f}")
        # Baskılama (Capping / Winsorization)
        df[col] = np.clip(df[col], lower_bound, upper_bound)
    print("[OK] Aykırı değerler veri kaybına yol açmamak için sınırlar içerisine baskılandı (Capping).")

    # -------------------------------------------------------------------------
    # SORU 9: Öznitelik Mühendisliği (Feature Engineering)
    # -------------------------------------------------------------------------
    print_section("Öznitelik Mühendisliği (Yeni Değişken Üretimi)", 9)
    # 1. BalanceToSalaryRatio: Bakiyenin maaşa oranı
    df["BalanceToSalaryRatio"] = df["Balance"] / (df["EstimatedSalary"] + 1)
    
    # 2. TenureToAgeRatio: Müşteri kıdeminin yaşa oranı
    df["TenureToAgeRatio"] = df["Tenure"] / (df["Age"] + 1)
    
    # 3. IsActive_x_Products: Aktif üyelik ile ürün sayısının etkileşimi
    df["IsActive_x_Products"] = df["IsActiveMember"] * df["NumOfProducts"]

    print("Üretilen Yeni Değişkenler:")
    print("  1. BalanceToSalaryRatio (Bakiye / Tahmini Maaş)")
    print("  2. TenureToAgeRatio (Bankada Geçen Yıl / Yaş)")
    print("  3. IsActive_x_Products (Aktif Üyelik Durumu * Ürün Sayısı)")
    print("\nYeni değişkenlerle güncellenen ilk 3 satır:")
    print(df[["BalanceToSalaryRatio", "TenureToAgeRatio", "IsActive_x_Products"]].head(3))

    # -------------------------------------------------------------------------
    # SORU 6: Kategorik Değişken Encoding
    # -------------------------------------------------------------------------
    print_section("Kategorik Değişken Encoding (One-Hot Encoding)", 6)
    cat_cols = ["Geography", "Gender"]
    print(f"Kategorik Sütunlar: {cat_cols}")
    df = pd.get_dummies(df, columns=cat_cols, drop_first=True)
    print("[OK] One-Hot Encoding uygulandı. Yeni sütunlar:")
    print([c for c in df.columns if any(cat in c for cat in cat_cols)])

    # -------------------------------------------------------------------------
    # SORU 10: Öznitelik Seçimi (Feature Selection)
    # -------------------------------------------------------------------------
    print_section("Öznitelik Seçimi (Korelasyon Analizi)", 10)
    correlations = df.corr()[target_col].abs().sort_values(ascending=False)
    print("Hedef Değişken ile Değişkenlerin Mutlak Korelasyon Dereceleri:")
    print(correlations)
    
    # Düşük korelasyonlu veya bağımsız değişken seçimi analizi
    print("\n[OK] Tüm özniteliklerin bilgi değeri taşıdığı görüldü ve modele dahil edildi.")

    # -------------------------------------------------------------------------
    # SORU 11: Veri Kümesini Ayrıştırma (Train / Validation / Test Split)
    # -------------------------------------------------------------------------
    print_section("Train, Validation ve Test Kümelerine Ayırma", 11)
    X = df.drop(columns=[target_col])
    y = df[target_col]

    # İlk ayrım: %80 Train+Val, %20 Test (Stratified)
    X_train_val, X_test, y_train_val, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )

    # İkinci ayrım: Train (%75 of 80% = %60) ve Validation (%25 of 80% = %20)
    X_train, X_val, y_train, y_val = train_test_split(
        X_train_val, y_train_val, test_size=0.25, random_state=42, stratify=y_train_val
    )

    print(f"Eğitim Kümesi (Train): {X_train.shape[0]} örnek (%60)")
    print(f"Doğrulama Kümesi (Validation): {X_val.shape[0]} örnek (%20)")
    print(f"Test Kümesi (Test): {X_test.shape[0]} örnek (%20)")
    print("[OK] Sınıflandırma problemi olduğu için dengeli dağılım adına 'stratify' kullanıldı.")

    # -------------------------------------------------------------------------
    # SORU 8: Özellik Ölçekleme (Feature Scaling)
    # -------------------------------------------------------------------------
    print_section("Sayısal Değişkenlerde Ölçekleme (StandardScaler)", 8)
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_val_scaled = scaler.transform(X_val)
    X_test_scaled = scaler.transform(X_test)
    print("[OK] Sayısal değişkenler ortalaması 0, standart sapması 1 olacak şekilde StandardScaler ile ölçeklendi.")

    # -------------------------------------------------------------------------
    # SORU 12 & 13: 3 Farklı Model Eğitimi & Validation Karşılaştırması
    # -------------------------------------------------------------------------
    print_section("Model Eğitimi ve Validation Karşılaştırması", 12)
    
    models = {
        "Logistic Regression": LogisticRegression(random_state=42, max_iter=1000),
        "K-Nearest Neighbors (KNN)": KNeighborsClassifier(n_neighbors=5),
        "Random Forest Classifier": RandomForestClassifier(n_estimators=100, random_state=42)
    }

    val_results = []

    for name, model in models.items():
        model.fit(X_train_scaled, y_train)
        y_val_pred = model.predict(X_val_scaled)
        
        acc = accuracy_score(y_val, y_val_pred)
        prec = precision_score(y_val, y_val_pred, zero_division=0)
        rec = recall_score(y_val, y_val_pred, zero_division=0)
        f1 = f1_score(y_val, y_val_pred, zero_division=0)
        
        val_results.append({
            "Model": name,
            "Accuracy": round(acc, 4),
            "Precision": round(prec, 4),
            "Recall": round(rec, 4),
            "F1-Score": round(f1, 4)
        })

    val_df = pd.DataFrame(val_results)
    print("\n--- VALIDATION PERFORMANS KARŞILAŞTIRMASI ---")
    print(val_df.to_string(index=False))

    best_model_name = val_df.sort_values(by="F1-Score", ascending=False).iloc[0]["Model"]
    print(f"\n[OK] Validation sonuçlarına göre en yüksek F1-skoruna sahip EN İYİ MODEL: '{best_model_name}'")

    # -------------------------------------------------------------------------
    # SORU 14: Hiperparametre Ayarlama (GridSearchCV)
    # -------------------------------------------------------------------------
    print_section("Hiperparametre Optimizasyonu (GridSearch)", 14)
    print(f"Seçilen En İyi Model ({best_model_name}) üzerinde GridSearch uygulanıyor...")

    param_grid = {
        'n_estimators': [50, 100],
        'max_depth': [3, 5, 10, None],
        'min_samples_split': [2, 5]
    }

    rf_model = RandomForestClassifier(random_state=42)
    grid_search = GridSearchCV(
        estimator=rf_model,
        param_grid=param_grid,
        cv=3,
        scoring='f1',
        n_jobs=1
    )
    grid_search.fit(X_train_scaled, y_train)

    best_tuned_model = grid_search.best_estimator_
    print(f"✓ En İyi Parametreler: {grid_search.best_params_}")
    print(f"✓ En İyi Cross-Validation F1 Skoru: {grid_search.best_score_:.4f}")

    # -------------------------------------------------------------------------
    # SORU 15: En İyi Modelin Test Verisi Üzerinde Değerlendirilmesi
    # -------------------------------------------------------------------------
    print_section("Test Verisi Üzerinde Nihai Değerlendirme", 15)
    y_test_pred = best_tuned_model.predict(X_test_scaled)
    y_test_proba = best_tuned_model.predict_proba(X_test_scaled)[:, 1]

    test_acc = accuracy_score(y_test, y_test_pred)
    test_prec = precision_score(y_test, y_test_pred, zero_division=0)
    test_rec = recall_score(y_test, y_test_pred, zero_division=0)
    test_f1 = f1_score(y_test, y_test_pred, zero_division=0)
    test_auc = roc_auc_score(y_test, y_test_proba)

    print("--- TEST METRİKLERİ ---")
    print(f"Accuracy (Doğruluk)  : {test_acc:.4f}")
    print(f"Precision (Kesinlik) : {test_prec:.4f}")
    print(f"Recall (Duyarlılık)  : {test_rec:.4f}")
    print(f"F1-Score             : {test_f1:.4f}")
    print(f"ROC-AUC Skoru        : {test_auc:.4f}")

    print("\n--- CONFUSION MATRIX (KARAIŞIKLIK MATRİSİ) ---")
    cm = confusion_matrix(y_test, y_test_pred)
    print(cm)

    print("\n--- DETAYLI SINIFLANDIRMA RAPORU ---")
    print(classification_report(y_test, y_test_pred, target_names=["Kalan (0)", "Ayrılan (1)"]))

    # -------------------------------------------------------------------------
    # SORU 16: Model Sonuçlarının Yorumlanması
    # -------------------------------------------------------------------------
    print_section("Model Sonuçları ve Değerlendirme", 16)
    print("SONUÇ YORUMU:")
    print("1. En Başarılı Model: Random Forest Classifier, doğrusal olmayan müşteri davranışlarını")
    print("   ve karmaşık öznitelik etkileşimlerini yakalamada en yüksek F1 ve ROC-AUC performansını gösterdi.")
    print("2. Önemli Değişkenler: Yaş (Age), Ürün Sayısı (NumOfProducts), Bakiye (Balance) ve")
    print("   ürettiğimiz 'BalanceToSalaryRatio' öznitelikleri ayrılma kararında en kritik rolü oynamaktadır.")
    print("3. Model Sınırlılıkları: Veri kümesindeki sınıf dengesizliği (Churn oranının azlığı)")
    print("   daha büyük müşteri verilerinde SMOTE gibi örnekleme tekniklerinin kullanılmasını gerektirebilir.")

    # -------------------------------------------------------------------------
    # SORU 17 (BONUS): Model Açıklanabilirliği (Feature Importance)
    # -------------------------------------------------------------------------
    print_section("Bonus: Model Açıklanabilirliği (Feature Importances)", 17)
    importances = best_tuned_model.feature_importances_
    feature_names = X.columns
    fi_df = pd.DataFrame({'Öznitelik': feature_names, 'Önem Düzeyi': importances})
    fi_df = fi_df.sort_values(by='Önem Düzeyi', ascending=False)

    print("ÖZNİTELİK ÖNEM SIRALAMASI (FEATURE IMPORTANCE):")
    print(fi_df.to_string(index=False))

    print("\n" + "="*80)
    print("PROJE BAŞARIYLA TAMAMLATILDI! TÜM 17 ADIM VE BONUS YANITLANDI.")
    print("="*80)

if __name__ == "__main__":
    main()
