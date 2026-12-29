# Tugas Besar Jaringan Syaraf Tiruan (IFB-351)

Proyek kelompok beranggotakan 2 orang. Arsitektur yang diimplementasikan
dan diuji pada kedua dataset kelompok adalah **Multilayer Perceptron
(MLP) dan Wide & Deep**:

```text
Input -> Dense 64 -> BatchNorm -> ReLU -> Dropout 0,30
      -> Dense 32 -> BatchNorm -> ReLU -> Dropout 0,20
      -> Output (sigmoid untuk biner, softmax untuk multikelas)
```

Optimizer utama: **AdamW**. Loss: binary cross-entropy untuk dataset
Fitness dan categorical cross-entropy untuk dataset Body Performance.
Forward propagation, backpropagation, BatchNormalization, Dropout, dan
optimizer diimplementasikan langsung dengan NumPy di `src/mlp.py`,
sehingga setiap tahapan JST dapat diperiksa. GUI dibuat dengan
Streamlit.

## Dataset

| Dataset | Sumber | Data | Target |
| --- | --- | ---: | --- |
| Fitness Classification Dataset (Synthetic) | https://www.kaggle.com/datasets/muhammedderric/fitness-classification-dataset-synthetic | 2.000 | `is_fit` (0/1) |
| Body Performance Data | https://www.kaggle.com/datasets/kukuroo3/body-performance-data | 13.393 | `class` (A/B/C/D) |

Berkas dataset yang dipakai ada di folder `data/`. Keduanya berlisensi
CC0 (public domain).

## Struktur proyek

```text
.
├── app.py                  # GUI Streamlit
├── train.py                # eksperimen cross-validation + training final
├── requirements.txt
├── data/
│   ├── fitness_dataset.csv
│   └── bodyPerformance.csv
├── src/
│   ├── data.py             # pemuatan data dan preprocessing
│   └── mlp.py              # implementasi MLP (NumPy)
├── models/                 # model final (.npz) dan preprocessor (.json)
├── results/                # tabel eksperimen, grafik, ringkasan metrik
└── report/                 # laporan Tugas Besar (Word)
```

## Cara menjalankan

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt

# 1) Jalankan eksperimen dan latih model final (mengisi models/ dan results/)
python train.py

# 2) Jalankan GUI
streamlit run app.py
```

Model final dan hasil eksperimen sudah disertakan di paket ini, jadi
GUI dapat langsung dijalankan tanpa training ulang.

## Metodologi singkat

1. Data dibagi stratified 80% training / 20% test. Data test dikunci
   dan hanya dipakai sekali untuk evaluasi model final.
2. Pada data training dilakukan eksperimen bertahap dengan stratified
   5-fold cross-validation: ukuran hidden layer (perceptron linear,
   16, 32-16, 64-32, 128-64), fungsi aktivasi (ReLU, tanh, sigmoid),
   optimizer (AdamW, Adam, SGD momentum), regularisasi (Dropout dan
   BatchNorm), serta label smoothing pada loss.
3. Preprocessing: penyeragaman tipe `smokes`, imputasi median nilai
   kosong, clipping outlier persentil 1-99, feature engineering BMI,
   encoding gender, dan standardisasi fitur numerik. Semua statistik
   preprocessing hanya dihitung dari data training.
4. Konfigurasi dengan F1-score cross-validation tertinggi dilatih
   sebagai model final dengan early stopping, lalu dievaluasi pada
   data test (akurasi, precision, recall, F1-score, ROC-AUC, log loss,
   confusion matrix, jumlah parameter, dan waktu eksekusi).

Hasil lengkapnya ada di `results/summary.json`,
`results/experiments_fitness.csv`, dan `results/experiments_body.csv`,
serta dibahas di laporan pada folder `report/`. Konfigurasi final hasil
cross-validation adalah MLP 32-16 dengan BatchNorm dan Dropout untuk
dataset Fitness (akurasi test 77,25%, F1 0,7347, ROC-AUC 0,8473) dan
MLP 64-32 dengan Dropout tanpa BatchNorm untuk dataset Body
Performance (akurasi test 74,65%, F1 makro 0,7465, ROC-AUC 0,9236).

`train.py` menyimpan checkpoint hasil cross-validation per konfigurasi
di `results/checkpoint_*.csv`; hapus berkas tersebut bila ingin
menjalankan ulang seluruh eksperimen dari awal.
