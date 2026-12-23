# Dokumentasi Teknis

## Alur
1. Unduh data dari repositori IBM (otomatis oleh kode).
2. Periksa duplikasi, missing value, outlier (IQR), distribusi target.
3. Split stratified 60/20/20 (seed 42). Preprocessing di-fit hanya pada train.
4. Neuron manual NumPy, lalu 4 model: Logistic Regression, MLP, Deep MLP + Dropout, Tabular Transformer.
5. 10 eksperimen pada data validasi.
6. Evaluasi test, threshold berbasis biaya, keputusan bisnis.

## Konfigurasi deep learning
Binary cross-entropy, Adam (lr 0,001), batch 64, maksimal 30 epoch, early stopping patience 5.
Masukan: 46 fitur.

## Artefak
- `models/model_mlp.keras`, `models/model_deep_mlp.keras`: bobot model.
- Logistic Regression, Transformer, dan objek preprocessing tidak disimpan; dibuat ulang dengan menjalankan kode.
- Model yang tersimpan hanya bisa dipakai pada data yang diproses dengan preprocessing yang sama.

## Keterbatasan
Data fiktif, tanpa dimensi waktu, satu seed, biaya kesalahan berupa asumsi, keadilan antarkelompok belum diuji.
