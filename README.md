# Detektor Sekuens Promoter *E. coli* (Random Forest vs KNN)

Mini project Data Mining untuk Bioinformatika (MAI61016), Kelompok VI, Universitas Brawijaya.

Aplikasi Streamlit yang menerima potongan DNA 57 nt (posisi -50 s.d. +7), memprediksi promoter / bukan promoter
beserta probabilitasnya, dan menampilkan posisi yang berkontribusi (dibandingkan dengan kotak -35 dan -10).

## Struktur repositori
```
app.py                 # antarmuka Streamlit
promoter_utils.py      # encoding, validasi, parsing FASTA/CSV, kontribusi per posisi
requirements.txt       # salin dari model/requirements.txt (versi sama dengan Colab)
model/                 # keluaran notebook: rf.joblib, knn.joblib, meta.json, results.json, examples.json
promoter_ecoli_knn_vs_rf.ipynb
```

## Langkah membuat model
1. Buka `promoter_ecoli_knn_vs_rf.ipynb` di Google Colab, *Runtime > Run all*.
2. Sel terakhir mengunduh `model_promoter.zip`. Ekstrak isinya ke folder `model/` di repositori.
3. Ganti `requirements.txt` di root dengan `model/requirements.txt` (agar versi scikit-learn sama dengan saat pelatihan).

## Menjalankan lokal
```
pip install -r requirements.txt
streamlit run app.py
```

## Deploy (Streamlit Community Cloud)
1. Push seluruh isi repositori (termasuk folder `model/`) ke GitHub.
2. Di share.streamlit.io pilih repositori, branch, dan file utama `app.py`, lalu *Deploy*.

## Format input
- Kolom teks: satu sekuens, 57 nt, hanya A/C/G/T (spasi dan angka diabaikan).
- Batch: FASTA, satu sekuens per baris, atau CSV dengan kolom `seq` (opsional `id`).

## Batasan
Hanya untuk sekuens 57 nt promoter *E. coli* (σ70); dilatih pada 106 sekuens; probabilitas RF tidak terkalibrasi;
alat penapisan awal dan pembelajaran, bukan pengganti validasi eksperimen.

Data: UCI Machine Learning Repository, Molecular Biology (Promoter Gene Sequences), DOI 10.24432/C5S01D, CC BY 4.0.
