# Software Development Life Cycle (SDLC)
## INGEZT — Information Gen Z for Invest

| Atribut Dokumen | Keterangan |
| :--- | :--- |
| **Penyusun** | Mochammad Wildan (NPM: 202343501453) |
| **Versi Dokumen** | `v1.2` (Living Document — Tugas Besar Pembelajaran Mesin Part 3) |
| **Metodologi** | *Iterative Waterfall-Hybrid* + *CRISP-DM* |

---

## Changelog Dokumen
| Versi | Tanggal | Ringkasan Perubahan |
| :--- | :--- | :--- |
| `v1.0` | 2026-12-09 | Pemetaan SDLC Part 1 s/d Part 4. |
| `v1.1` | 2026-12-09 | Penambahan *Entry/Exit Criteria*, Protokol *Living Documentation*, Matriks Pengujian, dan Manajemen Risiko. |
| `v1.2` | 2026-12-09 | Pencatatan hasil aktual QA Plan untuk model PyTorch `.pth` dan endpoint Flask (`app.test_client()`). |

---

## 1. Alur Metodologi Hybrid (SDLC + CRISP-DM)

```mermaid
flowchart LR
    P1["Part 1: Planning & Analysis<br/>(Business & Data Understanding)"]
    P2["Part 2: Data & ML Modeling<br/>(Data Prep, Modeling, Evaluation)"]
    P3["Part 3: Build & Integration<br/>(PyTorch .pth, Flask UI, GitHub)"]
    P4["Part 4: Finalization & Scaling<br/>(MySQL Persistence & Production)"]

    P1 --> P2 --> P3 --> P4
    P3 -. "Feedback & Revisi" .-> P2
```

---

## 2. Rincian Fase, Kriteria Masuk/Keluar, & Artefak

| Fase | Entry Criteria | Aktivitas Utama | Exit Criteria / Deliverables |
| :--- | :--- | :--- | :--- |
| **Part 1: Planning & Requirement Analysis** | Topik & studi kasus disetujui | Identifikasi masalah finansial Gen Z, perumusan 6 fitur kriteria + skala $CF_{user}$, perancangan awal PRD/SR/ERD/UML. | Dokumen rancangan Part 1 & baseline aturan pakar OJK. |
| **Part 2: Data Preparation & Baseline Modeling** | Dataset & fitur terdefinisi | Generasi/pengumpulan 800 sampel (`dataset_ingezt_genz.csv`), cleaning (imputasi modus, deduplikasi, anomali), encoding, split 80:20, `MinMaxScaler`, tuning Decision Tree & Random Forest. | `INGEZT_Tugas_Besar_Part2_Mochammad_Wildan.ipynb`, `model_ingezt_goodfit.pkl`, `Tugas_Besar_Part2_...pdf`. |
| **Part 3: PyTorch Export & Web App Build** *(Aktif)* | Model Goodfit tervalidasi | Konversi pipeline ke **PyTorch MLP** (`INGEZTRiskMLP`), pembuatan notebook Colab Part 3, ekspor & unduh `model_ingezt_goodfit.pth`, pembangunan web **Flask + HTML/CSS**, unggah ke GitHub. | `INGEZT_Tugas_Besar_Part3_Mochammad_Wildan.ipynb`, `models/model_ingezt_goodfit.pth`, `app.py`, `ingezt_core.py`, `templates/`, `static/`, repo GitHub & PDF Part 3. |
| **Part 4: Persistence & Final Release** | Aplikasi web berjalan & repo GitHub aktif | Integrasi database MySQL sesuai `ERD.md`, penambahan halaman riwayat/login (opsional), uji beban, dan finalisasi laporan. | Rilis final aplikasi & dokumentasi lengkap Part 4. |

---

## 3. Protokol *Living Documentation* (Pemeliharaan Folder `system analyst/`)
Setiap kali sistem mengalami perubahan pada kode atau arsitektur, dokumentasi di `system analyst/` **wajib** diperbarui mengikuti aturan berikut:
1. **Perubahan Fitur / UI (`templates/index.html`, `static/style.css`):** Perbarui `PRD.md` (Bagian 4) dan naikkan versi minor changelog.
2. **Perubahan Endpoint / Logika Inferensi (`app.py`, `ingezt_core.py`):** Perbarui kontrak API dan `EXPERT_RULES` pada `SR.md` serta diagram Sequence/Class pada `UML.md`.
3. **Perubahan Skema Data / Penambahan Database (`MySQL`):** Perbarui `ERD.md` (diagram + DDL SQL).
4. **Perubahan Fase / Rilis Baru:** Perbarui status fase dan matriks pengujian pada `SDLC.md`.

---

## 4. Matriks Pengujian & Kualitas (QA Plan)
| Jenis Uji | Target Pengujian | Kriteria Lulus | Status Terakhir |
| :--- | :--- | :--- | :--- |
| **Model Goodfit Test** | `train_pytorch_model.py` & Colab Part 3 | `Test Acc >= 85%` dan `|Train Acc - Test Acc| < 5%`. | **Lulus** (`Train 93.36%`, `Test 93.94%`, `F1 93.93%`, `Gap 0.58%`) |
| **Endpoint Smoke Test** | `GET /` | Mengembalikan status `200 OK` dengan metrik model `.pth` ter-render. | **Lulus** (`200 OK`, metrik `93.94%` tampil) |
| **Prediction API Test** | `POST /predict` (skenario Konservatif, Moderat, Agresif) | Mengembalikan `200 OK`, label kelas sesuai, probabilitas berjumlah ~100%, dan 5 instrumen terurut descending. | **Lulus** (Konservatif `99.71%` → Deposito `95.06%`; Moderat `95.04%` → Reksa Dana `94.59%`; Agresif `99.88%` → Saham `99.64%`) |
| **Negative Input Test** | `POST /predict` (payload tidak lengkap/tidak valid) | Mengembalikan `400 Bad Request` dengan pesan error JSON yang jelas. | Terimplementasi di `app.py` |
| **Responsive UI Test** | Browser desktop (`1280px`) & mobile (`375px`) | Tidak ada horizontal overflow; form dan panel hasil tersusun rapi. | Siap uji browser |

---

## 5. Manajemen Risiko Teknis
| Risiko | Dampak | Mitigasi |
| :--- | :--- | :--- |
| Ketidakcocokan versi `torch` antara Colab dan lokal | Gagal memuat `.pth` | Menyimpan parameter scaler sebagai `list` standar dan memuat checkpoint dengan `weights_only=True`. |
| *Data Leakage* saat normalisasi | Evaluasi akurasi bias (*over-optimistic*) | `MinMaxScaler.fit()` hanya dijalankan pada `X_train`, lalu `transform()` pada `X_test`. |
| *Overfitting* pada MLP | Performa buruk pada input pengguna baru | Menggunakan `Dropout(0.15)` / `Dropout(0.10)`, `weight_decay=1e-3`, dan pemilihan checkpoint berbasis skor F1 + penalti gap. |
