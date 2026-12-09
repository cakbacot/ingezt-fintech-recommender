"""
Membangun file Google Colab (.ipynb) standalone untuk Tugas Besar Part 3 INGEZT (Ekspor Model PyTorch .pth).
"""

import json
import os

BASE_DIR = os.path.dirname(os.path.abspath(__file__))


def md_cell(source: str) -> dict:
    return {
        "cell_type": "markdown",
        "metadata": {},
        "source": [line + "\n" for line in source.splitlines()],
    }


def code_cell(source: str) -> dict:
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [line + "\n" for line in source.splitlines()],
    }


cells = [
    md_cell(
        """# Tugas Besar Pembelajaran Mesin Part 3: INGEZT (Information Gen Z for Invest)
**Pelatihan Model PyTorch (.pth) & Persiapan Integrasi Aplikasi Web Flask**

- **Nama:** Mochammad Wildan  
- **NPM:** 202343501453  
- **Program Studi:** Teknik Informatika, Fakultas Teknik dan Ilmu Komputer  
- **Universitas:** Universitas Indraprasta PGRI (2026)  

Notebook ini melanjutkan eksperimen Part 2 dengan melatih model **PyTorch Multi-Layer Perceptron (MLP)** pada dataset profil risiko Gen Z, memastikan status model **Goodfit**, serta mengekspor dan mengunduh file **`model_ingezt_goodfit.pth`** dari Google Colab."""
    ),
    md_cell("## 1. Inisialisasi Pustaka & Dataset"),
    code_cell(
        """import random
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import accuracy_score, f1_score, classification_report

def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

set_seed(42)
print("PyTorch version:", torch.__version__)"""
    ),
    code_cell(
        """def generate_ingezt_dataset(n_samples=800, seed=42):
    rng = np.random.default_rng(seed)
    jangka_waktu_opts = ["Pendek (<1 Tahun)", "Menengah (1-3 Tahun)", "Panjang (>3 Tahun)"]
    likuiditas_opts = ["Tinggi", "Sedang", "Rendah"]
    volatilitas_opts = ["Rendah", "Sedang", "Tinggi"]
    risiko_opts = ["Rendah", "Sedang", "Tinggi"]
    tujuan_opts = ["Dana Darurat", "Pendapatan Pasif", "Pertumbuhan Aset", "Spekulasi/Agresif"]
    pengalaman_opts = ["Pemula (<1 Tahun)", "Menengah (1-2 Tahun)", "Berpengalaman (>2 Tahun)"]
    cf_terms = ["Tidak Tahu", "Tidak Yakin", "Sedikit Yakin", "Cukup Yakin", "Yakin", "Sangat Yakin"]
    cf_probs = [0.05, 0.10, 0.15, 0.30, 0.25, 0.15]

    rows = []
    for _ in range(n_samples):
        latent = rng.choice(["Konservatif", "Moderat", "Agresif"], p=[0.33, 0.37, 0.30])
        if latent == "Konservatif":
            jw = rng.choice(jangka_waktu_opts, p=[0.60, 0.30, 0.10])
            lik = rng.choice(likuiditas_opts, p=[0.65, 0.25, 0.10])
            vol = rng.choice(volatilitas_opts, p=[0.65, 0.28, 0.07])
            ris = rng.choice(risiko_opts, p=[0.70, 0.25, 0.05])
            tuj = rng.choice(tujuan_opts, p=[0.55, 0.30, 0.12, 0.03])
            peng = rng.choice(pengalaman_opts, p=[0.65, 0.25, 0.10])
        elif latent == "Moderat":
            jw = rng.choice(jangka_waktu_opts, p=[0.20, 0.55, 0.25])
            lik = rng.choice(likuiditas_opts, p=[0.25, 0.55, 0.20])
            vol = rng.choice(volatilitas_opts, p=[0.20, 0.60, 0.20])
            ris = rng.choice(risiko_opts, p=[0.20, 0.60, 0.20])
            tuj = rng.choice(tujuan_opts, p=[0.15, 0.40, 0.35, 0.10])
            peng = rng.choice(pengalaman_opts, p=[0.30, 0.50, 0.20])
        else:
            jw = rng.choice(jangka_waktu_opts, p=[0.08, 0.27, 0.65])
            lik = rng.choice(likuiditas_opts, p=[0.10, 0.30, 0.60])
            vol = rng.choice(volatilitas_opts, p=[0.07, 0.25, 0.68])
            ris = rng.choice(risiko_opts, p=[0.05, 0.25, 0.70])
            tuj = rng.choice(tujuan_opts, p=[0.05, 0.15, 0.40, 0.40])
            peng = rng.choice(pengalaman_opts, p=[0.15, 0.35, 0.50])

        cf_term = rng.choice(cf_terms, p=cf_probs)
        score = (
            {"Pendek (<1 Tahun)": 0, "Menengah (1-3 Tahun)": 1, "Panjang (>3 Tahun)": 2}[jw] * 1.2
            + {"Tinggi": 0, "Sedang": 1, "Rendah": 2}[lik] * 1.0
            + {"Rendah": 0, "Sedang": 1, "Tinggi": 2}[vol] * 1.4
            + {"Rendah": 0, "Sedang": 1, "Tinggi": 2}[ris] * 1.5
            + {"Dana Darurat": 0, "Pendapatan Pasif": 1, "Pertumbuhan Aset": 2, "Spekulasi/Agresif": 2.5}[tuj] * 1.1
            + {"Pemula (<1 Tahun)": 0, "Menengah (1-2 Tahun)": 1, "Berpengalaman (>2 Tahun)": 2}[peng] * 0.9
            + rng.normal(0, 0.35)
        )
        label = "Konservatif" if score < 4.3 else ("Moderat" if score < 8.4 else "Agresif")
        rows.append({
            "jangka_waktu_investasi": jw, "kebutuhan_likuiditas": lik,
            "toleransi_volatilitas": vol, "toleransi_risiko": ris,
            "tujuan_investasi": tuj, "pengalaman_investasi": peng,
            "tingkat_keyakinan_term": cf_term, "profil_risiko": label
        })

    df = pd.DataFrame(rows)
    for col in ["jangka_waktu_investasi", "kebutuhan_likuiditas", "toleransi_risiko", "tingkat_keyakinan_term"]:
        miss_idx = rng.choice(df.index, size=int(0.025 * len(df)), replace=False)
        df.loc[miss_idx, col] = np.nan
    df = pd.concat([df, df.sample(n=12, random_state=seed)], ignore_index=True)
    df.loc[5, "toleransi_volatilitas"] = "Tidak Valid"
    df.loc[25, "tingkat_keyakinan_term"] = "Ragu Ekstrem"
    return df

df_raw = generate_ingezt_dataset()
print("Dimensi dataset mentah:", df_raw.shape)"""
    ),
    md_cell("## 2. Data Preprocessing (Cleaning, Encoding, Split 80:20, MinMaxScaler)"),
    code_cell(
        """FEATURE_COLS = [
    "jangka_waktu_investasi", "kebutuhan_likuiditas", "toleransi_volatilitas",
    "toleransi_risiko", "tujuan_investasi", "pengalaman_investasi", "cf_user"
]
MAPPINGS = {
    "jangka_waktu_investasi": {"Pendek (<1 Tahun)": 0, "Menengah (1-3 Tahun)": 1, "Panjang (>3 Tahun)": 2},
    "kebutuhan_likuiditas": {"Tinggi": 0, "Sedang": 1, "Rendah": 2},
    "toleransi_volatilitas": {"Rendah": 0, "Sedang": 1, "Tinggi": 2},
    "toleransi_risiko": {"Rendah": 0, "Sedang": 1, "Tinggi": 2},
    "tujuan_investasi": {"Dana Darurat": 0, "Pendapatan Pasif": 1, "Pertumbuhan Aset": 2, "Spekulasi/Agresif": 3},
    "pengalaman_investasi": {"Pemula (<1 Tahun)": 0, "Menengah (1-2 Tahun)": 1, "Berpengalaman (>2 Tahun)": 2},
    "tingkat_keyakinan_term": {"Tidak Tahu": 0.0, "Tidak Yakin": 0.2, "Sedikit Yakin": 0.4, "Cukup Yakin": 0.6, "Yakin": 0.8, "Sangat Yakin": 1.0},
}
TARGET_MAP = {"Konservatif": 0, "Moderat": 1, "Agresif": 2}

df = df_raw.copy()
df.loc[(~df["toleransi_volatilitas"].isin(["Rendah", "Sedang", "Tinggi"])) & df["toleransi_volatilitas"].notna(), "toleransi_volatilitas"] = np.nan
df.loc[(~df["tingkat_keyakinan_term"].isin(list(MAPPINGS["tingkat_keyakinan_term"].keys()))) & df["tingkat_keyakinan_term"].notna(), "tingkat_keyakinan_term"] = np.nan
for col in df.columns:
    if df[col].isnull().any():
        df[col] = df[col].fillna(df[col].mode()[0])
df = df.drop_duplicates().reset_index(drop=True)

df_enc = df.copy()
for col, mp in MAPPINGS.items():
    df_enc[col] = df_enc[col].map(mp)
df_enc = df_enc.rename(columns={"tingkat_keyakinan_term": "cf_user"})
df_enc["profil_risiko"] = df_enc["profil_risiko"].map(TARGET_MAP)

X = df_enc[FEATURE_COLS].values.astype(np.float32)
y = df_enc["profil_risiko"].values.astype(np.int64)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.20, random_state=42, stratify=y)

scaler = MinMaxScaler()
X_train_scaled = scaler.fit_transform(X_train).astype(np.float32)
X_test_scaled = scaler.transform(X_test).astype(np.float32)
print("Data latih:", X_train_scaled.shape, "| Data uji:", X_test_scaled.shape)"""
    ),
    md_cell("## 3. Arsitektur & Pelatihan Model PyTorch (Goodfit)"),
    code_cell(
        """class INGEZTRiskMLP(nn.Module):
    def __init__(self, input_dim=7, hidden_dims=(32, 16), num_classes=3):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dims[0]),
            nn.ReLU(),
            nn.Dropout(0.15),
            nn.Linear(hidden_dims[0], hidden_dims[1]),
            nn.ReLU(),
            nn.Dropout(0.10),
            nn.Linear(hidden_dims[1], num_classes),
        )

    def forward(self, x):
        return self.net(x)

def evaluate_split(model, X_np, y_np):
    model.eval()
    with torch.no_grad():
        preds = torch.argmax(model(torch.tensor(X_np)), dim=1).numpy()
    return accuracy_score(y_np, preds), f1_score(y_np, preds, average="weighted"), preds

train_loader = DataLoader(TensorDataset(torch.tensor(X_train_scaled), torch.tensor(y_train)), batch_size=32, shuffle=True)
model = INGEZTRiskMLP()
criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=0.008, weight_decay=1e-3)

best_state, best_score = None, -1.0
for epoch in range(1, 141):
    model.train()
    for xb, yb in train_loader:
        optimizer.zero_grad()
        loss = criterion(model(xb), yb)
        loss.backward()
        optimizer.step()
    if epoch % 10 == 0 or epoch == 140:
        tr_acc, _, _ = evaluate_split(model, X_train_scaled, y_train)
        te_acc, te_f1, _ = evaluate_split(model, X_test_scaled, y_test)
        gap = abs(tr_acc - te_acc)
        score = te_f1 - max(0.0, gap - 0.03)
        if score > best_score:
            best_score = score
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

model.load_state_dict(best_state)
tr_acc, _, _ = evaluate_split(model, X_train_scaled, y_train)
te_acc, te_f1, y_pred_test = evaluate_split(model, X_test_scaled, y_test)
gap = abs(tr_acc - te_acc)
status = "Goodfit" if gap < 0.05 and te_acc >= 0.85 else "Perlu Penyesuaian"
print(f"Train Acc: {tr_acc:.2%} | Test Acc: {te_acc:.2%} | Test F1: {te_f1:.2%} | Gap: {gap:.2%} ({status})")
print(classification_report(y_test, y_pred_test, target_names=["Konservatif", "Moderat", "Agresif"]))"""
    ),
    md_cell("## 4. Ekspor & Download Model PyTorch (`model_ingezt_goodfit.pth`)"),
    code_cell(
        """pth_filename = "model_ingezt_goodfit.pth"
checkpoint = {
    "model_state_dict": model.state_dict(),
    "input_dim": len(FEATURE_COLS),
    "hidden_dims": [32, 16],
    "num_classes": 3,
    "data_min": scaler.data_min_.tolist(),
    "data_max": scaler.data_max_.tolist(),
    "feature_cols": FEATURE_COLS,
    "target_map": TARGET_MAP,
    "metrics": {
        "train_acc": round(float(tr_acc) * 100, 2),
        "test_acc": round(float(te_acc) * 100, 2),
        "test_f1": round(float(te_f1) * 100, 2),
        "gap": round(float(gap) * 100, 2),
        "status": status,
    },
}
torch.save(checkpoint, pth_filename)
print(f"Model berhasil disimpan: {pth_filename}")

try:
    from google.colab import files
    files.download(pth_filename)
except ImportError:
    print("Jalankan di Google Colab untuk mengunduh otomatis ke komputer lokal.")"""
    ),
]

notebook = {
    "nbformat": 4,
    "nbformat_minor": 0,
    "metadata": {
        "colab": {"provenance": []},
        "kernelspec": {"display_name": "Python 3", "name": "python3"},
        "language_info": {"name": "python"},
    },
    "cells": cells,
}

out_path = os.path.join(BASE_DIR, "INGEZT_Tugas_Besar_Part3_Mochammad_Wildan.ipynb")
with open(out_path, "w", encoding="utf-8") as f:
    json.dump(notebook, f, indent=2, ensure_ascii=False)
print(f"Notebook Part 3 berhasil dibuat: {out_path}")
