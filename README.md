&lt;p align=&quot;left&quot;&gt;
  &lt;img src=&quot;Logo%20DELIVO.png&quot; alt=&quot;Logo Delivo&quot; width=&quot;260&quot; /&gt;
&lt;/p&gt;

# Analisis Deret Waktu Dashboard

Dashboard Streamlit untuk analisis deskriptif, pengujian stasioneritas, pemodelan `SARIMA(0,0,0)(0,1,1)7`, evaluasi data uji 20%, dan peramalan volume resi harian 5 mitra ekspedisi Delivo Solo (Lion, WAHANA, JNE, JNT, TIKI).

## Fitur Utama

- **Deskripsi Data**: Ringkasan KPI (total resi, rata-rata harian, simpangan baku, CV, rentang harian), tren harian volume resi dengan filter ekspedisi dan rentang waktu, kontribusi volume per ekspedisi, serta pola mingguan.
- **Uji Stasioner & Model**: Uji ADF (data level dan differencing musiman `D=1, s=7`), plot ACF dan PACF, perbandingan 6 kandidat SARIMA (AIC/BIC dan signifikansi parameter), serta uji asumsi residual (Shapiro-Wilk, Ljung-Box, ARCH-LM).
- **Hasil & Uji Peramalan**: Proyeksi volume resi 7 sampai 30 hari ke depan dengan interval kepercayaan 95%, evaluasi out-of-sample pada 20% data uji (MAE, RMSE, WAPE), serta unduh tabel prediksi CSV.
- **Rekomendasi**: Ringkasan tindak lanjut operasional berbasis hasil pemodelan (penjadwalan shift, jalur sortir WAHANA dan Lion, stok kemasan, dan latih ulang model bulanan).

## Struktur Berkas

- `adw_app.py`: Aplikasi utama Streamlit.
- `dataset_harian_delivo.csv`: Dataset volume resi harian 92 hari (1 Juli sampai 30 September 2026).
- `Logo DELIVO.png`: Logo resmi Delivo untuk tampilan sidebar dan dokumentasi.
- `requirements.txt`: Daftar pustaka Python yang diperlukan.

## Cara Menjalankan Lokal

```bash
pip install -r requirements.txt
streamlit run adw_app.py
```

**Penyusun:** Kelompok 3, Program Studi Sains Data (SDT 5), UIN Raden Mas Said Surakarta (2026).
