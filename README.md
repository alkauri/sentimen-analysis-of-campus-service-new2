# Analisis Sentimen Layanan Kampus (Indonesia)

Skrip `sentiment_analysis.py` menganalisis sentimen tweet/ulasan berbahasa Indonesia terkait layanan kampus (pelayanan akademik, administrasi, fasilitas, sistem informasi, dll). Hasil berupa klasifikasi `negative`, `neutral`, atau `positive`, evaluasi metrik, contoh prediksi, penyimpanan hasil ke CSV, dan grafik distribusi.

## Fitur
- Pembersihan teks: hapus URL, mention, hashtag, emoji, angka, tanda baca; lowercasing
- Tokenisasi, stopword removal (Sastrawi), dan stemming (Sastrawi)
- Dua mode:
  - Pelatihan terawasi (Logistic Regression/Naive Bayes) jika kolom label tersedia
  - Inferensi pra-latih IndoBERT/Roberta jika tidak ada label
- Evaluasi: akurasi, precision, recall, F1-score, dan confusion matrix
- Simpan hasil ke CSV dan tampilkan grafik distribusi (bar chart)

## Instalasi
```bash
python -m venv .venv
.venv\Scripts\activate  # Windows
pip install -r requirements.txt
```

## Persiapan Data
- Siapkan file CSV (misal `unib.csv`) dengan kolom teks: `content` atau `text`.
- Opsional: kolom label (misal `label`) berisi salah satu dari: `negative/negatif`, `neutral/netral`, `positive/positif`.

## Pemakaian
- Tanpa label (menggunakan model pra-latih IndoBERT/Roberta):
```bash
python sentiment_analysis.py --csv unib.csv --text-col content --model bert --output hasil_sentimen.csv
```

- Dengan label (melatih Logistic Regression default):
```bash
python sentiment_analysis.py --csv unib.csv --text-col content --label-col label --model lr --test-size 0.2 --output hasil_sentimen.csv
```

- Menggunakan Naive Bayes:
```bash
python sentiment_analysis.py --csv unib.csv --text-col content --label-col label --model nb --output hasil_sentimen.csv
```

Setelah berjalan, skrip akan:
- Menampilkan metrik evaluasi dan confusion matrix (jika pelatihan)
- Menampilkan 5 contoh prediksi
- Menyimpan `hasil_sentimen.csv` (dengan kolom tambahan `sentimen`)
- Menyimpan dan/atau menampilkan `distribusi_sentimen.png`

## Catatan
- Unduhan model IndoBERT/Roberta memerlukan koneksi internet saat pertama kali.
- Jika GPU tersedia, `transformers`/`torch` dapat memanfaatkan GPU secara otomatis tergantung konfigurasi.
- Ubah `--text-col` sesuai nama kolom pada CSV Anda.

