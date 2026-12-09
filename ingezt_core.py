"""
Modul inti INGEZT (Information Gen Z for Invest).
Menyediakan definisi arsitektur PyTorch MLP, pemetaan fitur, dan mesin inferensi Certainty Factor (CF).
"""

import numpy as np
import torch
import torch.nn as nn

FEATURE_COLS = [
    "jangka_waktu_investasi",
    "kebutuhan_likuiditas",
    "toleransi_volatilitas",
    "toleransi_risiko",
    "tujuan_investasi",
    "pengalaman_investasi",
    "cf_user",
]

MAPPINGS = {
    "jangka_waktu_investasi": {
        "Pendek (<1 Tahun)": 0,
        "Menengah (1-3 Tahun)": 1,
        "Panjang (>3 Tahun)": 2,
    },
    "kebutuhan_likuiditas": {
        "Tinggi": 0,
        "Sedang": 1,
        "Rendah": 2,
    },
    "toleransi_volatilitas": {
        "Rendah": 0,
        "Sedang": 1,
        "Tinggi": 2,
    },
    "toleransi_risiko": {
        "Rendah": 0,
        "Sedang": 1,
        "Tinggi": 2,
    },
    "tujuan_investasi": {
        "Dana Darurat": 0,
        "Pendapatan Pasif": 1,
        "Pertumbuhan Aset": 2,
        "Spekulasi/Agresif": 3,
    },
    "pengalaman_investasi": {
        "Pemula (<1 Tahun)": 0,
        "Menengah (1-2 Tahun)": 1,
        "Berpengalaman (>2 Tahun)": 2,
    },
    "tingkat_keyakinan_term": {
        "Tidak Tahu": 0.0,
        "Tidak Yakin": 0.2,
        "Sedikit Yakin": 0.4,
        "Cukup Yakin": 0.6,
        "Yakin": 0.8,
        "Sangat Yakin": 1.0,
    },
}

TARGET_MAP = {"Konservatif": 0, "Moderat": 1, "Agresif": 2}
INV_TARGET_MAP = {v: k for k, v in TARGET_MAP.items()}

EXPERT_RULES = {
    "Konservatif": {
        "Deposito": [0.90, 0.85, 0.80],
        "Emas Digital": [0.75, 0.70, 0.65],
        "Reksa Dana": [0.65, 0.60, 0.55],
        "Saham": [0.25, 0.20, 0.15],
        "Cryptocurrency": [0.10, 0.05, 0.05],
    },
    "Moderat": {
        "Reksa Dana": [0.88, 0.82, 0.80],
        "Emas Digital": [0.78, 0.72, 0.70],
        "Saham": [0.68, 0.65, 0.60],
        "Deposito": [0.55, 0.50, 0.45],
        "Cryptocurrency": [0.30, 0.25, 0.20],
    },
    "Agresif": {
        "Saham": [0.92, 0.88, 0.85],
        "Cryptocurrency": [0.82, 0.78, 0.75],
        "Reksa Dana": [0.65, 0.60, 0.55],
        "Emas Digital": [0.45, 0.40, 0.35],
        "Deposito": [0.20, 0.15, 0.15],
    },
}

INSTRUMENT_NOTES = {
    "Deposito": "Risiko sangat rendah, likuiditas terjamin, cocok untuk dana darurat dan tujuan jangka pendek.",
    "Emas Digital": "Aset lindung nilai (safe haven) terhadap inflasi dengan volatilitas rendah–menengah.",
    "Reksa Dana": "Diversifikasi otomatis oleh Manajer Investasi berizin OJK, ideal untuk pemula hingga menengah.",
    "Saham": "Potensi imbal hasil jangka panjang tinggi dengan fluktuasi harga harian yang perlu dipantau.",
    "Cryptocurrency": "Aset digital bervolatilitas sangat tinggi; hanya disarankan untuk porsi modal berisiko tinggi.",
}


class INGEZTRiskMLP(nn.Module):
    """Multi-Layer Perceptron (MLP) PyTorch untuk klasifikasi 3 kelas profil risiko Gen Z."""

    def __init__(self, input_dim: int = 7, hidden_dims: tuple[int, int] = (32, 16), num_classes: int = 3):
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

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def hitung_cf_gejala(cf_pakar: float, cf_user: float) -> float:
    """Persamaan CF tunggal: CF_gejala = CF(H,E) * CF_user."""
    return cf_pakar * cf_user


def combine_cf(cf_list: list[float]) -> float:
    """Menggabungkan beberapa nilai CF_gejala secara berurutan: CF1 + CF2 * (1 - CF1)."""
    if not cf_list:
        return 0.0
    cf_comb = cf_list[0]
    for cf_next in cf_list[1:]:
        cf_comb = cf_comb + cf_next * (1.0 - cf_comb)
    return cf_comb


def compute_cf_recommendations(cf_user_values: list[float], profil_risiko: str) -> list[dict]:
    """Menghitung peringkat 5 instrumen multisektor berdasarkan profil risiko & CF_user."""
    rows = []
    for instrumen, cf_pakar_list in EXPERT_RULES[profil_risiko].items():
        cf_gejala_list = [hitung_cf_gejala(p, u) for p, u in zip(cf_pakar_list, cf_user_values)]
        cf_akhir = combine_cf(cf_gejala_list)
        rows.append(
            {
                "instrumen": instrumen,
                "cf_decimal": round(float(cf_akhir), 4),
                "cf_percent": round(float(cf_akhir) * 100.0, 2),
                "note": INSTRUMENT_NOTES[instrumen],
            }
        )
    rows.sort(key=lambda item: item["cf_decimal"], reverse=True)
    return rows


def load_pth_bundle(pth_path: str) -> dict:
    """Memuat model PyTorch (.pth) beserta parameter normalisasi dan metadata evaluasi."""
    checkpoint = torch.load(pth_path, map_location=torch.device("cpu"), weights_only=True)
    hidden_dims = tuple(checkpoint.get("hidden_dims", [32, 16]))
    model = INGEZTRiskMLP(
        input_dim=int(checkpoint.get("input_dim", 7)),
        hidden_dims=(int(hidden_dims[0]), int(hidden_dims[1])),
        num_classes=int(checkpoint.get("num_classes", 3)),
    )
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    return {
        "model": model,
        "data_min": np.array(checkpoint["data_min"], dtype=np.float32),
        "data_max": np.array(checkpoint["data_max"], dtype=np.float32),
        "feature_cols": checkpoint.get("feature_cols", FEATURE_COLS),
        "metrics": checkpoint.get("metrics", {}),
    }


def predict_risk_profile(bundle: dict, encoded_features: list[float]) -> dict:
    """Melakukan normalisasi MinMax dan inferensi kelas profil risiko menggunakan model PyTorch."""
    x = np.array(encoded_features, dtype=np.float32)
    denom = np.where((bundle["data_max"] - bundle["data_min"]) == 0, 1.0, bundle["data_max"] - bundle["data_min"])
    x_scaled = (x - bundle["data_min"]) / denom
    x_tensor = torch.tensor(x_scaled, dtype=torch.float32).unsqueeze(0)

    with torch.no_grad():
        logits = bundle["model"](x_tensor)
        probs = torch.softmax(logits, dim=1).squeeze(0).numpy()

    pred_idx = int(np.argmax(probs))
    return {
        "profil_risiko": INV_TARGET_MAP[pred_idx],
        "probabilities": {
            INV_TARGET_MAP[i]: round(float(probs[i]) * 100.0, 2) for i in range(len(probs))
        },
    }
