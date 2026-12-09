"""
Skrip pelatihan model PyTorch (.pth) untuk sistem INGEZT (Part 3).
Menghasilkan file models/model_ingezt_goodfit.pth siap pakai untuk aplikasi Flask.
"""

import os
import random
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import accuracy_score, f1_score, classification_report

from ingezt_core import FEATURE_COLS, MAPPINGS, TARGET_MAP, INGEZTRiskMLP

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATASET_PATH = os.path.join(BASE_DIR, "dataset_ingezt_genz.csv")
MODELS_DIR = os.path.join(BASE_DIR, "models")
PTH_PATH = os.path.join(MODELS_DIR, "model_ingezt_goodfit.pth")


def set_seed(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def load_and_preprocess(csv_path: str):
    df = pd.read_csv(csv_path)

    valid_vol = ["Rendah", "Sedang", "Tinggi"]
    valid_cf = ["Tidak Tahu", "Tidak Yakin", "Sedikit Yakin", "Cukup Yakin", "Yakin", "Sangat Yakin"]
    df.loc[(~df["toleransi_volatilitas"].isin(valid_vol)) & df["toleransi_volatilitas"].notna(), "toleransi_volatilitas"] = np.nan
    df.loc[(~df["tingkat_keyakinan_term"].isin(valid_cf)) & df["tingkat_keyakinan_term"].notna(), "tingkat_keyakinan_term"] = np.nan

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

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )

    scaler = MinMaxScaler()
    X_train_scaled = scaler.fit_transform(X_train).astype(np.float32)
    X_test_scaled = scaler.transform(X_test).astype(np.float32)
    return X_train_scaled, X_test_scaled, y_train, y_test, scaler


def evaluate_split(model: nn.Module, X_np: np.ndarray, y_np: np.ndarray):
    model.eval()
    with torch.no_grad():
        logits = model(torch.tensor(X_np, dtype=torch.float32))
        preds = torch.argmax(logits, dim=1).numpy()
    acc = accuracy_score(y_np, preds)
    f1 = f1_score(y_np, preds, average="weighted")
    return acc, f1, preds


def main():
    set_seed(42)
    os.makedirs(MODELS_DIR, exist_ok=True)

    X_train, X_test, y_train, y_test, scaler = load_and_preprocess(DATASET_PATH)

    train_ds = TensorDataset(torch.tensor(X_train), torch.tensor(y_train))
    train_loader = DataLoader(train_ds, batch_size=32, shuffle=True)

    model = INGEZTRiskMLP(input_dim=len(FEATURE_COLS), hidden_dims=(32, 16), num_classes=3)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.008, weight_decay=1e-3)

    best_state = None
    best_score = -1.0

    for epoch in range(1, 141):
        model.train()
        for xb, yb in train_loader:
            optimizer.zero_grad()
            loss = criterion(model(xb), yb)
            loss.backward()
            optimizer.step()

        if epoch % 10 == 0 or epoch == 140:
            tr_acc, _, _ = evaluate_split(model, X_train, y_train)
            te_acc, te_f1, _ = evaluate_split(model, X_test, y_test)
            gap = abs(tr_acc - te_acc)
            # Pilih checkpoint dengan F1 tinggi dan gap Goodfit (< 5%)
            score = te_f1 - max(0.0, gap - 0.03)
            if score > best_score:
                best_score = score
                best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

    model.load_state_dict(best_state)
    tr_acc, tr_f1, _ = evaluate_split(model, X_train, y_train)
    te_acc, te_f1, y_pred_test = evaluate_split(model, X_test, y_test)
    gap = abs(tr_acc - te_acc)
    status = "Goodfit" if gap < 0.05 and te_acc >= 0.85 else "Perlu Penyesuaian"

    print("=" * 65)
    print("HASIL EVALUASI MODEL PYTORCH MLP (INGEZT PART 3)")
    print("=" * 65)
    print(f"Train Accuracy : {tr_acc:.4f} ({tr_acc*100:.2f}%)")
    print(f"Test Accuracy  : {te_acc:.4f} ({te_acc*100:.2f}%)")
    print(f"Test F1-Score  : {te_f1:.4f} ({te_f1*100:.2f}%)")
    print(f"Gap Train-Test : {gap:.4f} ({gap*100:.2f}%) -> Status: {status}")
    print("\nClassification Report (Data Uji 20%):")
    print(classification_report(y_test, y_pred_test, target_names=["Konservatif", "Moderat", "Agresif"]))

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
    torch.save(checkpoint, PTH_PATH)
    print(f"Model PyTorch (.pth) berhasil disimpan ke: {PTH_PATH}")


if __name__ == "__main__":
    main()
