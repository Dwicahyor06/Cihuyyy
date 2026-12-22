# Prediksi Harga Sewa Properti atau Penginapan (Airbnb) Menggunakan Perbandingan Tiga Algoritma Regresi

Proyek end-to-end berbasis Google Colab dan GitHub: EDA, pemodelan 3 algoritma regresi + tuning, evaluasi, dan deployment (Streamlit).

## Struktur repo
```
├── notebook/airbnb_price_regression.ipynb   # pipeline lengkap (jalankan di Google Colab)
├── data/                                    # listings.csv (Inside Airbnb / Kaggle)
├── model/                                   # model_airbnb.joblib + meta.json (hasil notebook)
├── app.py                                   # aplikasi Streamlit
├── requirements.txt
└── README.md
```

## Ringkasan
- **Masalah**: memperkirakan harga sewa per malam dari lokasi, tipe kamar/properti, kapasitas, ketersediaan, dan ulasan.
- **Data**: listing Airbnb (Inside Airbnb atau Kaggle). Harga dibersihkan dari simbol mata uang, nilai <= 0 dan outlier di atas persentil 99 dibuang.
- **Model**: Ridge Regression, Random Forest Regressor, HistGradientBoosting Regressor. Target ditransformasi log1p; tuning dengan CV 5-fold (metrik MAE).
- **Hasil** (isi dari notebook):

| Model | CV MAE | Test MAE | Test RMSE | Test R² |
|---|---|---|---|---|
| Ridge | | | | |
| Random Forest | | | | |
| Gradient Boosting | | | | |

## Cara menjalankan
**Google Colab**: buka notebook, jalankan semua sel, upload `listings.csv` saat diminta.

**Lokal**
```bash
pip install -r requirements.txt
streamlit run app.py
```

**Deploy**: push ke GitHub, lalu https://share.streamlit.io, pilih repo dan `app.py`.

Demo: (tempel tautan aplikasi di sini)
