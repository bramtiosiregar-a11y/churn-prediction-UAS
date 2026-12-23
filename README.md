# Prediksi Churn Pelanggan Telekomunikasi

Machine learning dan deep learning untuk keputusan retensi bisnis.
UAS 21S4104 Sains Data dan Pembelajaran Mesin, S-1 Manajemen Rekayasa, TA 2026/2027.

**Nama:** [Bram Saut T.P. Siregar] | **NIM:** [21S23032] | **Kelas:** [MR2] | **Jalur:** [Manufaktur]

## Data
[IBM Telco Customer Churn](https://github.com/IBM/telco-customer-churn-on-icp4d): 7.043 pelanggan, 21 kolom.
Data contoh yang fiktif, bukan observasi nyata. Diunduh otomatis saat kode dijalankan.

## Struktur folder
```
churn-prediction-uas/
├── README.md
├── requirements.txt
├── src/uas_churn_sdpm.py        kode inti
├── notebooks/UAS_Churn.ipynb    notebook Colab
├── docs/                        laporan, dokumentasi, referensi
├── results/                     metrik, eksperimen, grafik
├── models/                      model tersimpan
└── dashboard/Dashboard_Churn.xlsx
```

## Cara menjalankan
**Google Colab:** buka `notebooks/UAS_Churn.ipynb`, pilih Runtime > Run all.

**Komputer sendiri** (perlu internet):
```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python src/uas_churn_sdpm.py
```
Keluaran ditulis ke folder tempat perintah dijalankan.

## Hasil (data test, threshold 0,5)
| Model | Precision | Recall | F1 | ROC-AUC | PR-AUC |
|---|---|---|---|---|---|
| Logistic Regression | 0.619 | 0.527 | 0.569 | 0.832 | 0.622 |
| MLP (ANN) | 0.598 | 0.529 | 0.562 | 0.830 | 0.610 |
| Deep MLP + Dropout | 0.608 | 0.540 | 0.572 | 0.828 | 0.611 |
| Tabular Transformer | 0.642 | 0.484 | 0.552 | 0.837 | 0.632 |

Dengan threshold 0,15 (dipilih dari biaya simulasi pada validasi), Tabular Transformer mencapai recall 0,890 dan precision 0,452.

![Learning curve](results/learning_curve.png)

Angka dapat sedikit berbeda pada perangkat atau versi library lain.

## Dokumentasi
- [Dokumentasi teknis](docs/DOKUMENTASI.md)
- [Referensi](docs/REFERENSI.md)
