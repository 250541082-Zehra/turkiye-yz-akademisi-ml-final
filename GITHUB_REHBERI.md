# GitHub'a Yükleme ve Ödev Teslim Rehberi

Bu rehber, hazırladığımız projeyi GitHub hesabına yükleyip e-posta ile teslim etmen için adım adım anlatılmıştır.

---

## 📌 ADIM 1: Proje Klasörüne Erişme

Projen senin bilgisayarında şu klasörde hazırlandı:
`C:\Users\CASPER\.gemini\antigravity\scratch\turkiye-yz-akademisi-ml-final`

İçindeki Dosyalar:
- 📁 `data/bank_churn.csv` (Veri setimiz)
- 📄 `final_project.ipynb` (Jupyter Notebook ödev dosyan)
- 📄 `main.py` (Çalıştırılabilir Python betiğin)
- 📄 `requirements.txt` (Kütüphane listesi)
- 📄 `README.md` (GitHub sayfasında gözükecek kapak ve anlatım belgesi)

---

## 📌 ADIM 2: GitHub'da Yeni Repository (Depo) Oluşturma

1. İnternet tarayıcından [https://github.com](https://github.com) adresine git ve hesabına giriş yap.
2. Sağ üst köşedeki **`+`** simgesine tıkla ve **"New repository"** (Yeni depo) seçeneğini seç.
3. **Repository name** kısmına şu ismi yaz: `turkiye-yz-akademisi-ml-final`
4. **Public** seçeneğinin seçili olduğundan emin ol (hocaların görebilmesi için).
5. En alttaki **"Create repository"** butonuna bas.
6. Oluşan sayfanın adresini (URL) kopyala. Örneğin:
   `https://github.com/KULLANICI_ADIN/turkiye-yz-akademisi-ml-final.git`

---

## 📌 ADIM 3: Kodları GitHub'a Yükleme (2 Kolay Yöntem)

### YÖNTEM A: Git Komutları ile (Önerilen)
Komut satırını (Terminal / PowerShell) aç ve sırasıyla şu komutları yaz:

```bash
cd C:\Users\CASPER\.gemini\antigravity\scratch\turkiye-yz-akademisi-ml-final

git init
git add .
git commit -m "Makine Öğrenmesi Final Ödevi Tamamlandı"
git branch -M main
git remote add origin https://github.com/KULLANICI_ADIN/turkiye-yz-akademisi-ml-final.git
git push -u origin main
```
*(Not: `KULLANICI_ADIN` yazan yeri kendi GitHub kullanıcı adınla değiştir.)*

---

### YÖNTEM B: Sürükle - Bırak Yöntemi (Git Yoksa veya Karmaşık Gelirse)
1. GitHub'da oluşturduğun repository sayfasına git.
2. Ortada yer alan **"uploading an existing file"** (var olan bir dosyayı yükle) linkine tıkla.
3. Bilgisayarındaki `turkiye-yz-akademisi-ml-final` klasöründeki **tüm dosya ve klasörleri** seçip tarayıcıya sürükleyip bırak.
4. Alt taraftaki **"Commit changes"** butonuna bas.

---

## 📌 ADIM 4: E-Posta ile Ödev Teslimi

E-posta programını (Gmail, Outlook vb.) aç ve bilgileri aşağıdaki gibi doldur:

* **Alıcı (To):** `info@turkiyeyapayzekaakademisi.com`
* **E-posta Konusu (Subject):** `Makine Öğrenmesi Final Ödev – Ad Soyad` *(Kendi adını soyadını yaz)*
* **İçerik:**

> Merhaba,
> 
> Türkiye Yapay Zeka Akademisi Makine Öğrenmesi eğitimi kapsamındaki Final Ödevimi tamamladım.
> 
> GitHub Repository Linki: https://github.com/KULLANICI_ADIN/turkiye-yz-akademisi-ml-final
> 
> İyi çalışmalar dilerim.
> [Adın Soyadın]

---
🎉 **Tebrikler! Ödevin başarıyla tamamlandı ve teslim edilmeye hazır!**
