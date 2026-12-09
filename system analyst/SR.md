# System Requirements Specification (SRS / SR)
## INGEZT — Information Gen Z for Invest

| Atribut Dokumen | Keterangan |
| :--- | :--- |
| **Penyusun** | Mochammad Wildan (NPM: 202343501453) |
| **Versi Dokumen** | `v1.2` (Living Document — Tugas Besar Pembelajaran Mesin Part 3) |
| **Basis Kode Acuan** | `app.py`, `ingezt_core.py`, `train_pytorch_model.py`, `templates/index.html`, `static/style.css` |

---

## Changelog Dokumen
| Versi | Tanggal | Ringkasan Perubahan |
| :--- | :--- | :--- |
| `v1.0` | 2026-12-09 | Spesifikasi awal FR-01 s/d FR-07 dan NFR-01 s/d NFR-05. |
| `v1.1` | 2026-12-09 | Penambahan arsitektur sistem, kontrak API JSON lengkap, matriks aturan pakar, dan *Traceability Matrix*. |
| `v1.2` | 2026-12-09 | Penyelarasan contoh response `POST /predict` dengan hasil uji aktual model `model_ingezt_goodfit.pth`. |

---

## 1. Arsitektur Sistem Saat Ini
```text
[Browser Client (index.html + style.css + Fetch JS)]
        │  GET /  (Render UI & Metrik Model)
        │  POST /predict (JSON Payload)
        ▼
[Flask Web Server (app.py)]
        │
        ├──► [ingezt_core.py]
        │       ├── MAPPINGS & Validasi Input
        │       ├── INGEZTRiskMLP (PyTorch 7 -> 32 -> 16 -> 3)
        │       ├── MinMax Normalization (data_min, data_max)
        │       └── Certainty Factor Engine (EXPERT_RULES + combine_cf)
        │
        └──► [models/model_ingezt_goodfit.pth]
                └── model_state_dict, data_min, data_max, metrics
```

---

## 2. Kebutuhan Fungsional (Functional Requirements)

| ID | Kebutuhan | Input | Proses Sistem | Output / Kondisi Berhasil |
| :--- | :--- | :--- | :--- | :--- |
| **FR-01** | Pemuatan Artefak Model `.pth` | File `models/model_ingezt_goodfit.pth` | Memanggil `load_pth_bundle()` dengan `torch.load(..., weights_only=True)`, membangun `INGEZTRiskMLP`, memuat `state_dict`, dan mengaktifkan `model.eval()`. | Objek `MODEL_BUNDLE` siap di memori saat startup Flask. |
| **FR-02** | Render Halaman Utama | Request `GET /` | Mengirim `MAPPINGS` dan `MODEL_BUNDLE["metrics"]` ke `templates/index.html`. | HTTP `200 OK` dengan form kuesioner lengkap. |
| **FR-03** | Penerimaan & Validasi Input | Request `POST /predict` (JSON atau Form) | Membaca 6 field kriteria + 3 field `cf_term_1..3` (default `"Yakin"`, `"Cukup Yakin"`, `"Yakin"`). | Jika kunci tidak valid/hilang, mengembalikan HTTP `400` JSON `{"error": ...}`. |
| **FR-04** | Encoding & Agregasi $CF_{user}$ | Nilai string kategori | Memetakan ke nilai numerik via `MAPPINGS`; menghitung `cf_user_avg = sum(cf_values) / 3`. | Vector 7 fitur bertipe `float32`. |
| **FR-05** | Normalisasi Min-Max | Vector 7 fitur + `data_min`, `data_max` | Menghitung `(x - data_min) / denom` (dengan penjagaan pembagi nol `denom == 0 -> 1.0`). | Tensor input ter-skala `[0, 1]` berdimensi `(1, 7)`. |
| **FR-06** | Inferensi PyTorch MLP | Tensor `(1, 7)` | Menjalankan *forward pass* dalam `torch.no_grad()`, menghitung `softmax(logits, dim=1)`, dan `argmax(probs)`. | `profil_risiko` (`Konservatif`/`Moderat`/`Agresif`) + persentase probabilitas tiap kelas. |
| **FR-07** | Mesin Inferensi Certainty Factor | `cf_values` (list 3 float) & `profil_risiko` | Untuk setiap instrumen pada `EXPERT_RULES[profil_risiko]`: `cf_gejala = cf_pakar * cf_user`, lalu digabung berurutan `cf_comb = cf_comb + cf_next * (1 - cf_comb)`. | Daftar 5 instrumen terurut menurun berdasarkan `cf_decimal`. |
| **FR-08** | Pelatihan Ulang Model Lokal | `dataset_ingezt_genz.csv` | Menjalankan `train_pytorch_model.py` (cleaning, encoding, split 80:20, `MinMaxScaler` fit pada train, training 140 epoch Adam + `weight_decay=1e-3`). | Checkpoint `.pth` baru tersimpan beserta metrik Goodfit. |

---

## 3. Kontrak API (Endpoint Specification)

### `GET /`
- **Deskripsi:** Menampilkan halaman antarmuka pengguna INGEZT.
- **Response:** `text/html` (`templates/index.html`).

### `POST /predict`
- **Content-Type:** `application/json` (atau `application/x-www-form-urlencoded`)
- **Contoh Request JSON:**
```json
{
  "jangka_waktu_investasi": "Menengah (1-3 Tahun)",
  "kebutuhan_likuiditas": "Sedang",
  "toleransi_volatilitas": "Sedang",
  "toleransi_risiko": "Sedang",
  "tujuan_investasi": "Pendapatan Pasif",
  "pengalaman_investasi": "Menengah (1-2 Tahun)",
  "cf_term_1": "Yakin",
  "cf_term_2": "Cukup Yakin",
  "cf_term_3": "Yakin"
}
```
- **Response `200 OK` (Hasil Uji Aktual):**
```json
{
  "profil_risiko": "Moderat",
  "probabilities": {
    "Konservatif": 0.08,
    "Moderat": 95.04,
    "Agresif": 4.88
  },
  "cf_values": [0.8, 0.6, 0.8],
  "cf_avg": 0.73,
  "recommendations": [
    {
      "instrumen": "Reksa Dana",
      "cf_decimal": 0.9459,
      "cf_percent": 94.59,
      "note": "Diversifikasi otomatis oleh Manajer Investasi berizin OJK, ideal untuk pemula hingga menengah."
    }
  ]
}
```
- **Response `400 Bad Request`:**
```json
{
  "error": "Input tidak valid atau tidak lengkap: 'toleransi_risiko'"
}
```

---

## 4. Basis Pengetahuan Certainty Factor (`EXPERT_RULES`)
| Profil Risiko | Instrumen | $CF_{pakar,1}$ | $CF_{pakar,2}$ | $CF_{pakar,3}$ |
| :--- | :--- | :---: | :---: | :---: |
| **Konservatif** | Deposito | 0.90 | 0.85 | 0.80 |
| **Konservatif** | Emas Digital | 0.75 | 0.70 | 0.65 |
| **Konservatif** | Reksa Dana | 0.65 | 0.60 | 0.55 |
| **Konservatif** | Saham | 0.25 | 0.20 | 0.15 |
| **Konservatif** | Cryptocurrency | 0.10 | 0.05 | 0.05 |
| **Moderat** | Reksa Dana | 0.88 | 0.82 | 0.80 |
| **Moderat** | Emas Digital | 0.78 | 0.72 | 0.70 |
| **Moderat** | Saham | 0.68 | 0.65 | 0.60 |
| **Moderat** | Deposito | 0.55 | 0.50 | 0.45 |
| **Moderat** | Cryptocurrency | 0.30 | 0.25 | 0.20 |
| **Agresif** | Saham | 0.92 | 0.88 | 0.85 |
| **Agresif** | Cryptocurrency | 0.82 | 0.78 | 0.75 |
| **Agresif** | Reksa Dana | 0.65 | 0.60 | 0.55 |
| **Agresif** | Emas Digital | 0.45 | 0.40 | 0.35 |
| **Agresif** | Deposito | 0.20 | 0.15 | 0.15 |

---

## 5. Kebutuhan Non-Fungsional (Non-Functional Requirements)
| ID | Kategori | Spesifikasi Terukur |
| :--- | :--- | :--- |
| **NFR-01** | Performa | Latensi inferensi + perhitungan CF $\le 500\text{ ms}$ pada CPU standar. |
| **NFR-02** | Keamanan | `torch.load(..., weights_only=True)` wajib aktif untuk mencegah eksekusi kode arbitrer saat memuat `.pth`. |
| **NFR-03** | Reprodusibilitas | Seed acak dikunci (`seed=42`) pada Python, NumPy, dan PyTorch saat pelatihan. |
| **NFR-04** | Pemeliharaan | Tidak ada duplikasi definisi `INGEZTRiskMLP` atau `EXPERT_RULES`; semua diimpor dari `ingezt_core.py`. |
| **NFR-05** | Portabilitas | Dapat dijalankan pada Python $\ge 3.10$ menggunakan `pip install -r requirements.txt`. |
| **NFR-06** | Responsivitas UI | Layout CSS Grid otomatis berpindah ke 1 kolom pada lebar layar $\le 900\text{ px}$ dan $\le 640\text{ px}$. |

---

## 6. Requirement Traceability Matrix (RTM)
| ID PRD | ID SR | Implementasi Kode |
| :--- | :--- | :--- |
| `F-01` | `FR-01`, `FR-02` | `app.py` (`index`), `ingezt_core.py` (`load_pth_bundle`), `templates/index.html` |
| `F-02`, `F-03` | `FR-03`, `FR-04` | `ingezt_core.py` (`MAPPINGS`), `app.py` (`predict`), `templates/index.html` |
| `F-04` | `FR-05`, `FR-06`, `FR-07` | `ingezt_core.py` (`predict_risk_profile`, `compute_cf_recommendations`), `templates/index.html` (JS `fetch`) |
| `KPI Goodfit` | `FR-08`, `NFR-03` | `train_pytorch_model.py`, `build_colab_part3_notebook.py` |
