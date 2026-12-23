# =====================================================================
# PREDIKSI CHURN PELANGGAN TELEKOMUNIKASI MENGGUNAKAN MACHINE LEARNING
# DAN DEEP LEARNING UNTUK KEPUTUSAN RETENSI BISNIS
# UAS Sains Data dan Pembelajaran Mesin - Jalur Digital/Jasa
#
# Data    : IBM Telco Customer Churn (data CONTOH/fiktif buatan IBM,
#           bukan observasi pelanggan nyata)
# Sumber  : https://github.com/IBM/telco-customer-churn-on-icp4d
# Lisensi : Apache-2.0 (lisensi repositori)
# =====================================================================

# %% 0. LIBRARY
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler, MinMaxScaler
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (precision_score, recall_score, f1_score,
                             roc_auc_score, average_precision_score,
                             confusion_matrix)

SEED = 42
keras.utils.set_random_seed(SEED)

# %% 1. MEMUAT DAN MEMERIKSA DATA
URL = ("https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/"
       "master/data/Telco-Customer-Churn.csv")
df = pd.read_csv(URL)
df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")

print("Ukuran data       :", df.shape)
print("Duplikasi ID      :", df["customerID"].duplicated().sum())
print("Missing values    :\n", df.isna().sum()[df.isna().sum() > 0])
print("Distribusi target :\n", df["Churn"].value_counts(normalize=True))

NUM = ["tenure", "MonthlyCharges", "TotalCharges"]
for c in NUM:
    q1, q3 = df[c].quantile([0.25, 0.75])
    iqr = q3 - q1
    n_out = ((df[c] < q1 - 1.5 * iqr) | (df[c] > q3 + 1.5 * iqr)).sum()
    print(f"Outlier {c:15s}: {n_out}")

y = (df["Churn"] == "Yes").astype(int).values
X = df.drop(columns=["customerID", "Churn"])   # ID dibuang: tidak prediktif
CAT = [c for c in X.columns if c not in NUM]

# %% 2. SPLIT 60/20/20 (stratified) - preprocessing di-fit HANYA pada train
X_train, X_tmp, y_train, y_tmp = train_test_split(
    X, y, test_size=0.4, stratify=y, random_state=SEED)
X_val, X_test, y_val, y_test = train_test_split(
    X_tmp, y_tmp, test_size=0.5, stratify=y_tmp, random_state=SEED)


def siapkan(scaler=StandardScaler(), drop_cols=()):
    """Preprocessing tanpa data leakage."""
    num = [c for c in NUM if c not in drop_cols]
    cat = [c for c in CAT if c not in drop_cols]
    num_pipe = Pipeline([("imp", SimpleImputer(strategy="median")),
                         ("sc", scaler)])
    prep = ColumnTransformer([
        ("num", num_pipe, num),
        ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat)])
    A = prep.fit_transform(X_train).astype("float32")
    B = prep.transform(X_val).astype("float32")
    C = prep.transform(X_test).astype("float32")
    return A, B, C


Xtr, Xva, Xte = siapkan()


def evaluasi(y_true, p, thr=0.5):
    pred = (p >= thr).astype(int)
    return {"precision": precision_score(y_true, pred, zero_division=0),
            "recall": recall_score(y_true, pred),
            "f1": f1_score(y_true, pred),
            "roc_auc": roc_auc_score(y_true, p),
            "pr_auc": average_precision_score(y_true, p)}


# %% 3. KOMPONEN NEURAL NETWORK MANUAL (NumPy)
def sigmoid(z):
    return 1 / (1 + np.exp(-z))


def bce(y_true, a):
    a = np.clip(a, 1e-7, 1 - 1e-7)
    return float(-(y_true * np.log(a) + (1 - y_true) * np.log(1 - a)))


x_i = Xtr[0, :3]                       # 3 fitur numerik pelanggan pertama
y_i = y_train[0]
w = np.array([0.2, -0.1, 0.05])
b = 0.0
eta = 0.1

z = np.dot(w, x_i) + b                 # weighted sum
a = sigmoid(z)                         # aktivasi
loss_lama = bce(y_i, a)                # binary cross-entropy
grad_w = (a - y_i) * x_i               # dL/dw
grad_b = (a - y_i)                     # dL/db
w_baru = w - eta * grad_w              # gradient descent
b_baru = b - eta * grad_b
loss_baru = bce(y_i, sigmoid(np.dot(w_baru, x_i) + b_baru))

print(f"\nz={z:.4f}  a={a:.4f}  loss lama={loss_lama:.4f}")
print(f"w baru={np.round(w_baru, 4)}  loss baru={loss_baru:.4f}")


# %% 4. ARSITEKTUR DEEP LEARNING
def buat_mlp(n_in, units=(32,), act="relu", dropout=0.0):
    model = keras.Sequential([keras.Input(shape=(n_in,))])
    for u in units:
        model.add(layers.Dense(u, activation=act))
        if dropout > 0:
            model.add(layers.Dropout(dropout))
    model.add(layers.Dense(1, activation="sigmoid"))
    return model


class FeatureTokenizer(layers.Layer):
    """Setiap fitur diubah menjadi satu token berdimensi d."""
    def __init__(self, d, **kwargs):
        super().__init__(**kwargs)
        self.d = d

    def build(self, shape):
        self.W = self.add_weight(shape=(shape[-1], self.d),
                                 initializer="glorot_uniform", name="W")
        self.B = self.add_weight(shape=(shape[-1], self.d),
                                 initializer="zeros", name="B")

    def call(self, x):
        return x[..., None] * self.W + self.B


def buat_transformer(n_in, d=16, heads=2):
    inp = keras.Input(shape=(n_in,))
    t = FeatureTokenizer(d)(inp)
    att = layers.MultiHeadAttention(num_heads=heads, key_dim=d // heads)(t, t)
    t = layers.LayerNormalization()(t + att)
    ff = layers.Dense(d, activation="relu")(t)
    t = layers.LayerNormalization()(t + ff)
    h = layers.GlobalAveragePooling1D()(t)
    out = layers.Dense(1, activation="sigmoid")(h)
    return keras.Model(inp, out)


def latih(model, A=None, B=None, lr=0.001, opt="adam", batch=64,
          epochs=30, class_weight=None, early=True):
    A = Xtr if A is None else A
    B = Xva if B is None else B
    optimizer = (keras.optimizers.Adam(lr) if opt == "adam"
                 else keras.optimizers.SGD(lr))
    model.compile(optimizer=optimizer, loss="binary_crossentropy")
    cb = ([keras.callbacks.EarlyStopping(patience=5, restore_best_weights=True)]
          if early else [])
    hist = model.fit(A, y_train, validation_data=(B, y_val), epochs=epochs,
                     batch_size=batch, verbose=0, callbacks=cb,
                     class_weight=class_weight)
    return hist


def prob(model, A):
    return model.predict(A, verbose=0).ravel()


# %% 5. EMPAT MODEL UTAMA
n = Xtr.shape[1]
logreg = LogisticRegression(max_iter=2000).fit(Xtr, y_train)

keras.utils.set_random_seed(SEED)
mlp = buat_mlp(n, units=(32,))
latih(mlp)

keras.utils.set_random_seed(SEED)
deep = buat_mlp(n, units=(64, 32, 16), dropout=0.3)
hist_deep = latih(deep)

keras.utils.set_random_seed(SEED)
trans = buat_transformer(n)
latih(trans)

prob_val = {"Logistic Regression": logreg.predict_proba(Xva)[:, 1],
            "MLP (ANN)": prob(mlp, Xva),
            "Deep MLP + Dropout": prob(deep, Xva),
            "Tabular Transformer": prob(trans, Xva)}
hasil_val = pd.DataFrame({k: evaluasi(y_val, p) for k, p in prob_val.items()}).T
print("\n=== PERBANDINGAN MODEL (VALIDASI) ===")
print(hasil_val.round(4))


# %% 6. SEPULUH EKSPERIMEN (semua dinilai pada data VALIDASI)
catatan = []


def catat(no, tanya, ubah, sebelum, sesudah):
    print(f"\n--- Eksperimen {no}: {tanya}\nPerubahan: {ubah}")
    t = pd.DataFrame([sebelum, sesudah], index=["sebelum", "sesudah"])
    print(t.round(4))
    d_f1 = sesudah["f1"] - sebelum["f1"]
    d_auc = sesudah["roc_auc"] - sebelum["roc_auc"]
    print(f"Selisih F1={d_f1:+.4f} | Selisih ROC-AUC={d_auc:+.4f}")
    catatan.append({"no": no, "pertanyaan": tanya, "perubahan": ubah,
                    "f1_awal": sebelum["f1"], "f1_baru": sesudah["f1"],
                    "auc_awal": sebelum["roc_auc"], "auc_baru": sesudah["roc_auc"]})


def uji_mlp(A=None, B=None, units=(32,), act="relu", dropout=0.0, **kw):
    A = Xtr if A is None else A
    B = Xva if B is None else B
    keras.utils.set_random_seed(SEED)
    m = buat_mlp(A.shape[1], units, act, dropout)
    latih(m, A, B, **kw)
    return evaluasi(y_val, prob(m, B))


dasar = uji_mlp()

# E1 - preprocessing
A, B, _ = siapkan(scaler=MinMaxScaler())
catat(1, "Apakah jenis scaling berpengaruh?",
      "StandardScaler -> MinMaxScaler", dasar, uji_mlp(A, B))

# E2 - fitur
A, B, _ = siapkan(drop_cols=("TotalCharges",))
catat(2, "Apakah TotalCharges redundan?",
      "Hapus fitur TotalCharges", dasar, uji_mlp(A, B))

# E3 - neuron/layer
catat(3, "Apakah jaringan lebih besar lebih baik?",
      "(32,) -> (128,64)", dasar, uji_mlp(units=(128, 64)))

# E4 - aktivasi
catat(4, "Bagaimana pengaruh fungsi aktivasi?",
      "relu -> tanh", dasar, uji_mlp(act="tanh"))

# E5 - optimizer
catat(5, "Adam atau SGD?", "adam -> sgd (lr sama)",
      dasar, uji_mlp(opt="sgd"))

# E6 - learning rate
catat(6, "Apa akibat learning rate besar?",
      "lr 0.001 -> 0.1", dasar, uji_mlp(lr=0.1))

# E7 - batch size
catat(7, "Apakah batch size besar menurunkan kinerja?",
      "batch 64 -> 512", dasar, uji_mlp(batch=512))

# E8 - dropout (tanpa early stopping agar overfitting terlihat)
tanpa = uji_mlp(units=(128, 64), epochs=60, early=False)
pakai = uji_mlp(units=(128, 64), epochs=60, early=False, dropout=0.5)
catat(8, "Apakah dropout mengurangi overfitting?",
      "dropout 0 -> 0.5", tanpa, pakai)

# E9 - class imbalance
bobot = {0: 1.0, 1: float((y_train == 0).sum() / (y_train == 1).sum())}
catat(9, "Apakah class weight menaikkan recall churn?",
      f"class_weight churn = {bobot[1]:.2f}", dasar, uji_mlp(class_weight=bobot))

# E10 - threshold (model terbaik dipilih dari PR-AUC validasi)
terbaik = hasil_val["pr_auc"].idxmax()
p = prob_val[terbaik]
grid = np.arange(0.10, 0.91, 0.05)
BIAYA_FN, BIAYA_FP = 5, 1      # ASUMSI SIMULASI: satuan biaya relatif


def biaya(y_true, p, thr):
    tn, fp, fn, tp = confusion_matrix(y_true, (p >= thr).astype(int)).ravel()
    return fn * BIAYA_FN + fp * BIAYA_FP


thr_opt = float(min(grid, key=lambda t: biaya(y_val, p, t)))
catat(10, f"Threshold berapa yang meminimalkan biaya? ({terbaik})",
      f"threshold 0.50 -> {thr_opt:.2f}",
      evaluasi(y_val, p, 0.5), evaluasi(y_val, p, thr_opt))
print(f"Biaya simulasi: {biaya(y_val, p, 0.5)} -> {biaya(y_val, p, thr_opt)}")

tabel = pd.DataFrame(catatan)
print("\n=== RINGKASAN 10 EKSPERIMEN ===")
print(tabel.round(4).to_string(index=False))
tabel.to_csv("ringkasan_eksperimen.csv", index=False)

# %% 7. EVALUASI AKHIR PADA DATA TEST (dipakai satu kali)
prob_test = {"Logistic Regression": logreg.predict_proba(Xte)[:, 1],
             "MLP (ANN)": prob(mlp, Xte),
             "Deep MLP + Dropout": prob(deep, Xte),
             "Tabular Transformer": prob(trans, Xte)}
hasil_test = pd.DataFrame({k: evaluasi(y_test, q) for k, q in prob_test.items()}).T
print("\n=== HASIL TEST (threshold 0.5) ===")
print(hasil_test.round(4))
hasil_test.to_csv("hasil_model.csv")

p_test = prob_test[terbaik]
print(f"\nModel terpilih: {terbaik} | threshold: {thr_opt:.2f}")
print(evaluasi(y_test, p_test, thr_opt))
cm = confusion_matrix(y_test, (p_test >= thr_opt).astype(int))
print("Confusion matrix [[TN FP],[FN TP]]:\n", cm)

plt.figure(figsize=(6, 4))
plt.plot(hist_deep.history["loss"], label="train")
plt.plot(hist_deep.history["val_loss"], label="validasi")
plt.xlabel("epoch")
plt.ylabel("binary cross-entropy")
plt.title("Learning curve Deep MLP")
plt.legend()
plt.tight_layout()
plt.savefig("learning_curve.png", dpi=150)
plt.show()

# %% 8. KEPUTUSAN BISNIS
seg = X_test[["Contract", "MonthlyCharges"]].copy()
seg["prob_churn"] = p_test
median_tagihan = X_train["MonthlyCharges"].median()


def keputusan(r):
    if r.prob_churn < thr_opt:
        return "3. Pertahankan layanan normal"
    if r.MonthlyCharges >= median_tagihan:
        return "1. Hubungi oleh tim retensi (prioritas)"
    if r.Contract == "Month-to-month":
        return "2. Tawarkan kontrak tahunan berdiskon"
    return "3b. Kirim survei kepuasan otomatis"


seg["keputusan"] = seg.apply(keputusan, axis=1)
seg["churn_aktual"] = y_test
ringkas = seg.groupby("keputusan").agg(
    jumlah=("prob_churn", "size"),
    rata_prob=("prob_churn", "mean"),
    churn_aktual=("churn_aktual", "mean"))
print("\n=== KEPUTUSAN BISNIS (data test) ===")
print(ringkas.round(3))
ringkas.to_csv("keputusan_bisnis.csv")

# %% 9. MENYIMPAN ARTEFAK MODEL
deep.save("model_deep_mlp.keras")
mlp.save("model_mlp.keras")
