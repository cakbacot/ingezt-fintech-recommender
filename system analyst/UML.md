# Unified Modeling Language (UML)
## INGEZT — Information Gen Z for Invest

| Atribut Dokumen | Keterangan |
| :--- | :--- |
| **Penyusun** | Mochammad Wildan (NPM: 202343501453) |
| **Versi Dokumen** | `v1.1` (Living Document — Tugas Besar Pembelajaran Mesin Part 3) |

---

## Changelog Dokumen
| Versi | Tanggal | Ringkasan Perubahan |
| :--- | :--- | :--- |
| `v1.0` | 2026-12-09 | Use Case, Activity, Sequence, dan Class Diagram awal. |
| `v1.1` | 2026-12-09 | Penambahan spesifikasi Use Case, State Machine Diagram UI, dan Deployment Diagram. |

---

## 1. Use Case Diagram & Spesifikasi

```mermaid
flowchart LR
    User(["Investor Gen Z"])
    Dev(["Data Scientist / Developer"])

    subgraph INGEZT_System["Sistem INGEZT (Colab + Flask + PyTorch)"]
        UC1["UC-01: Latih & Ekspor Model PyTorch (.pth)"]
        UC2["UC-02: Lihat Status & Metrik Model"]
        UC3["UC-03: Isi Kuesioner & Skala CF_user"]
        UC4["UC-04: Klasifikasi Profil Risiko (MLP)"]
        UC5["UC-05: Hitung Peringkat Certainty Factor"]
    end

    Dev --> UC1
    User --> UC2
    User --> UC3
    UC3 --> UC4
    UC4 --> UC5
```

### Spesifikasi Use Case Utama (`UC-03` s/d `UC-05`)
- **Aktor:** Investor Gen Z
- **Precondition:** Server Flask aktif (`python app.py`) dan `models/model_ingezt_goodfit.pth` berhasil dimuat.
- **Main Flow:**
  1. Pengguna membuka `http://127.0.0.1:5000`.
  2. Pengguna memilih 6 kriteria profil risiko dan 3 tingkat keyakinan ($CF_{user}$).
  3. Pengguna menekan tombol **Analisis Profil & Rekomendasi**.
  4. Frontend mengirim `POST /predict` berisi JSON payload.
  5. Backend melakukan validasi, encoding, normalisasi MinMax, inferensi `INGEZTRiskMLP`, serta perhitungan `compute_cf_recommendations`.
  6. UI menampilkan badge profil risiko, probabilitas *Softmax*, dan peringkat 5 instrumen.
- **Exception Flow:** Jika ada field kosong/tidak valid, server mengembalikan HTTP `400` dan UI menampilkan pesan peringatan.

---

## 2. Activity Diagram

```mermaid
flowchart TD
    A(["Mulai"]) --> B["Buka Halaman Utama (GET /)"]
    B --> C["Render Form Kuesioner & Metrik Model .pth"]
    C --> D["Pengguna Memilih 6 Kriteria & 3 CF_user"]
    D --> E["Klik Submit -> Kirim POST /predict"]
    E --> F{"Semua Key Input Valid?"}
    F -- "Tidak" --> G["Return HTTP 400 JSON Error"]
    G --> H["Tampilkan Alert Error di Browser"]
    H --> D
    F -- "Ya" --> I["Encode Input via MAPPINGS & Hitung cf_user_avg"]
    I --> J["Normalisasi MinMax (data_min, data_max)"]
    J --> K["Forward Pass INGEZTRiskMLP + Softmax"]
    K --> L["Hitung CF_gejala & combine_cf untuk 5 Instrumen"]
    L --> M["Urutkan Instrumen Descending berdasarkan cf_decimal"]
    M --> N["Return HTTP 200 JSON"]
    N --> O["Update DOM: Badge Profil, Probabilitas & Peringkat CF"]
    O --> P(["Selesai"])
```

---

## 3. Sequence Diagram

```mermaid
sequenceDiagram
    actor User as Investor Gen Z
    participant UI as Browser (templates/index.html)
    participant Flask as Flask App (app.py)
    participant Core as ingezt_core.py
    participant PTH as INGEZTRiskMLP (.pth)

    User->>UI: Buka halaman /
    UI->>Flask: GET /
    Flask-->>UI: Render index.html + metrics dari MODEL_BUNDLE

    User->>UI: Isi kuesioner & klik Analisis
    UI->>Flask: POST /predict (JSON)
    Flask->>Core: Mapping 6 kriteria + 3 cf_term ke float
    Flask->>Core: predict_risk_profile(MODEL_BUNDLE, encoded_features)
    Core->>Core: MinMax scaling
    Core->>PTH: model(x_tensor) -> logits -> softmax
    PTH-->>Core: probs & pred_idx
    Core-->>Flask: {profil_risiko, probabilities}
    Flask->>Core: compute_cf_recommendations(cf_values, profil_risiko)
    Core-->>Flask: 5 instrumen terurut (cf_decimal, cf_percent, note)
    Flask-->>UI: 200 OK JSON
    UI-->>User: Tampilkan hasil analisis & grafik bar
```

---

## 4. Class & Module Diagram

```mermaid
classDiagram
    class INGEZTRiskMLP {
        +nn.Sequential net
        +__init__(input_dim=7, hidden_dims=(32,16), num_classes=3)
        +forward(x: Tensor) Tensor
    }

    class IngezCore {
        +list FEATURE_COLS
        +dict MAPPINGS
        +dict TARGET_MAP
        +dict INV_TARGET_MAP
        +dict EXPERT_RULES
        +dict INSTRUMENT_NOTES
        +hitung_cf_gejala(cf_pakar, cf_user) float
        +combine_cf(cf_list) float
        +compute_cf_recommendations(cf_user_values, profil_risiko) list
        +load_pth_bundle(pth_path) dict
        +predict_risk_profile(bundle, encoded_features) dict
    }

    class FlaskApp {
        +dict MODEL_BUNDLE
        +index() HTML
        +predict() JSON
    }

    class PyTorchTrainer {
        +set_seed(seed=42)
        +load_and_preprocess(csv_path) tuple
        +evaluate_split(model, X_np, y_np) tuple
        +main() void
    }

    FlaskApp --> IngezCore : mengimpor
    PyTorchTrainer --> IngezCore : mengimpor
    IngezCore --> INGEZTRiskMLP : membungkus
```

---

## 5. State Machine Diagram (Siklus Interaksi UI)

```mermaid
stateDiagram-v2
    [*] --> Idle : Halaman dimuat (Empty State)
    Idle --> Submitting : Klik "Analisis Profil & Rekomendasi"
    Submitting --> Rendered : HTTP 200 OK (JSON valid)
    Submitting --> ErrorAlert : HTTP 400 / Network Error
    ErrorAlert --> Idle : Tutup alert
    Rendered --> Submitting : Ubah input & analisis ulang
```

---

## 6. Deployment / Component Diagram

```mermaid
flowchart TB
    subgraph Training["Lingkungan Pelatihan (Google Colab / Lokal)"]
        NB["INGEZT_Tugas_Besar_Part3_Mochammad_Wildan.ipynb"]
        TR["train_pytorch_model.py"]
        CSV["dataset_ingezt_genz.csv"]
        CSV --> NB
        CSV --> TR
        NB -->|"Download .pth"| PTH_FILE["models/model_ingezt_goodfit.pth"]
        TR -->|"Simpan .pth"| PTH_FILE
    end

    subgraph Runtime["Lingkungan Aplikasi Web (Flask)"]
        APP["app.py (Port 5000)"]
        CORE["ingezt_core.py"]
        HTML["templates/index.html & static/style.css"]
        PTH_FILE --> CORE
        CORE --> APP
        HTML --> APP
    end

    Browser["Web Browser Pengguna"] <-->|"HTTP / JSON"| APP
```
