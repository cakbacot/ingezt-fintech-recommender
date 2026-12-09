# INGEZT — Information Gen Z for Invest

Aplikasi web berbasis **Flask** yang mengintegrasikan model klasifikasi **PyTorch (`.pth`)** dan mesin inferensi **Certainty Factor (CF)** untuk merekomendasikan instrumen investasi multisektor sesuai profil risiko Generasi Z.

- **Penyusun:** Mochammad Wildan (NPM: `202343501453`)
- **Program Studi:** Teknik Informatika — Universitas Indraprasta PGRI (2026)

---

## 1. Konteks Masalah & Solusi
Tingginya adopsi layanan *fintech* di kalangan Generasi Z belum sepenuhnya diimbangi literasi pengelolaan risiko (data OJK mencatat 51,26% utang *outstanding* P2P *Fintech Lending* berasal dari kelompok usia 19–34 tahun). Kuesioner profil risiko konvensional yang bersifat biner ("Ya/Tidak") kurang mampu menangkap keraguan psikologis investor pemula.

**INGEZT** menggabungkan dua pendekatan:
1. **PyTorch MLP (`INGEZTRiskMLP`, `.pth`)**: Mengklasifikasikan 6 kriteria preferensi dan tingkat keyakinan pengguna ke dalam 3 kelas profil risiko (**Konservatif**, **Moderat**, **Agresif**).
2. **Certainty Factor Engine**: Menghitung tingkat kepastian rekomendasi (0–100%) pada 5 instrumen multisektor (**Deposito**, **Emas Digital**, **Reksa Dana**, **Saham**, **Cryptocurrency**).

---

## 2. Arsitektur & Dokumentasi Sistem
Dokumentasi perancangan dan analisis sistem dikelola secara terstruktur pada direktori [`system analyst/`](system%20analyst/):

| Dokumen | Ringkasan | Tautan |
| :--- | :--- | :--- |
| **Product Requirements Document** | Latar belakang bisnis, KPI, persona pengguna, *acceptance criteria*, dan roadmap | [PRD.md](system%20analyst/PRD.md) |
| **Software Development Life Cycle** | Metodologi *Iterative Waterfall–CRISP-DM*, *Entry/Exit Criteria*, QA Plan, dan mitigasi risiko | [SDLC.md](system%20analyst/SDLC.md) |
| **System Requirements Specification** | Arsitektur sistem, FR/NFR, kontrak API JSON, matriks `EXPERT_RULES`, dan *Traceability Matrix* | [SR.md](system%20analyst/SR.md) |
| **Unified Modeling Language** | Use Case, Activity, Sequence, Class, State Machine, dan Deployment Diagram | [UML.md](system%20analyst/UML.md) |
| **Entity Relationship Diagram** | Model data konseptual 8 entitas, kamus data, dan skrip DDL MySQL 8.0 | [ERD.md](system%20analyst/ERD.md) |

---

## 3. Evaluasi Model PyTorch (`models/model_ingezt_goodfit.pth`)
| Metrik | Nilai | Keterangan |
| :--- | :---: | :--- |
| Train Accuracy (80% Data) | `93.36%` | Konvergensi stabil |
| Test Accuracy (20% Data) | `93.94%` | Memenuhi target (`>= 85%`) |
| Test F1-Score (Weighted) | `93.93%` | Seimbang antar kelas |
| Gap Train–Test | `0.58%` | **Goodfit** (`< 5%`) |

---

## 4. Struktur Repositori
```text
.
├── app.py                                           # Server Flask (GET /, POST /predict)
├── ingezt_core.py                                   # INGEZTRiskMLP, MAPPINGS, & Certainty Factor engine
├── train_pytorch_model.py                           # Skrip pelatihan & ekspor model .pth
├── models/model_ingezt_goodfit.pth                  # Model PyTorch terlatih (Goodfit)
├── templates/index.html                             # Antarmuka kuesioner & hasil rekomendasi
├── static/style.css                                 # Stylesheet responsif
├── system analyst/                                  # PRD, SDLC, SR, UML, ERD (v1.2)
├── INGEZT_Tugas_Besar_Part3_Mochammad_Wildan.ipynb  # Notebook Google Colab ekspor .pth
└── requirements.txt                                 # Dependensi Python
```

---

## 5. Menjalankan Aplikasi Secara Lokal
```bash
pip install -r requirements.txt
python app.py
```
Akses aplikasi melalui browser pada `http://127.0.0.1:5000`.
