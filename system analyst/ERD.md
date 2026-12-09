# Entity Relationship Diagram (ERD) & Spesifikasi Basis Data
## INGEZT — Information Gen Z for Invest

| Atribut Dokumen | Keterangan |
| :--- | :--- |
| **Penyusun** | Mochammad Wildan (NPM: 202343501453) |
| **Versi Dokumen** | `v1.2` (Living Document — Mencakup Model Konseptual Part 3 & Rancangan DDL MySQL Part 4) |

---

## Changelog Dokumen
| Versi | Tanggal | Ringkasan Perubahan |
| :--- | :--- | :--- |
| `v1.0` | 2026-12-09 | ERD konseptual awal (6 entitas utama). |
| `v1.1` | 2026-12-09 | Penambahan entitas `USER` dan `MODEL_REGISTRY`, kamus data lengkap, serta skrip DDL MySQL 8.0 untuk evolusi Part 4. |
| `v1.2` | 2026-12-09 | Melengkapi skrip DDL MySQL 8.0 untuk `model_registry`, `risk_prediction`, dan `instrument_recommendation` agar selaras dengan diagram ERD. |

---

## 1. Diagram ERD (Mermaid)

```mermaid
erDiagram
    USER ||--o{ INVESTOR_ASSESSMENT : mengisi
    INVESTOR_ASSESSMENT ||--|| RISK_PREDICTION : menghasilkan
    MODEL_REGISTRY ||--o{ RISK_PREDICTION : digunakan_oleh
    RISK_PROFILE ||--o{ RISK_PREDICTION : mengklasifikasikan
    RISK_PROFILE ||--|{ EXPERT_CF_RULE : memiliki
    INSTRUMENT ||--|{ EXPERT_CF_RULE : dinilai_pada
    RISK_PREDICTION ||--|{ INSTRUMENT_RECOMMENDATION : memiliki
    INSTRUMENT ||--o{ INSTRUMENT_RECOMMENDATION : direkomendasikan_dalam

    USER {
        int user_id PK
        string full_name
        string email UK
        string password_hash
        int birth_year
        datetime created_at
    }

    INVESTOR_ASSESSMENT {
        int assessment_id PK
        int user_id FK
        string jangka_waktu_investasi
        string kebutuhan_likuiditas
        string toleransi_volatilitas
        string toleransi_risiko
        string tujuan_investasi
        string pengalaman_investasi
        float cf_user_1
        float cf_user_2
        float cf_user_3
        float cf_user_avg
        datetime created_at
    }

    MODEL_REGISTRY {
        int model_id PK
        string model_name
        string artifact_path
        float train_acc
        float test_acc
        float test_f1
        float gap_pct
        string status
        datetime trained_at
    }

    RISK_PROFILE {
        int profile_id PK
        string profile_name UK
        string description
    }

    RISK_PREDICTION {
        int prediction_id PK
        int assessment_id FK
        int profile_id FK
        int model_id FK
        float prob_konservatif
        float prob_moderat
        float prob_agresif
        datetime predicted_at
    }

    INSTRUMENT {
        int instrument_id PK
        string instrument_name UK
        string risk_category
        text note
    }

    EXPERT_CF_RULE {
        int rule_id PK
        int profile_id FK
        int instrument_id FK
        float cf_pakar_1
        float cf_pakar_2
        float cf_pakar_3
    }

    INSTRUMENT_RECOMMENDATION {
        int recommendation_id PK
        int prediction_id FK
        int instrument_id FK
        int rank_order
        float cf_decimal
        float cf_percent
    }
```

---

## 2. Kamus Data (Data Dictionary)

### 2.1 `INVESTOR_ASSESSMENT` (Saat ini diproses *in-memory* oleh `app.py`)
| Kolom | Tipe | Constraint | Sumber / Nilai Valid |
| :--- | :--- | :--- | :--- |
| `assessment_id` | `INT` | `PK, AUTO_INCREMENT` | ID unik sesi kuesioner |
| `user_id` | `INT` | `FK -> USER.user_id` (Nullable di Part 3) | Opsional untuk mode guest |
| `jangka_waktu_investasi` | `VARCHAR(40)` | `NOT NULL` | `Pendek (<1 Tahun)`, `Menengah (1-3 Tahun)`, `Panjang (>3 Tahun)` |
| `kebutuhan_likuiditas` | `VARCHAR(20)` | `NOT NULL` | `Tinggi`, `Sedang`, `Rendah` |
| `toleransi_volatilitas` | `VARCHAR(20)` | `NOT NULL` | `Rendah`, `Sedang`, `Tinggi` |
| `toleransi_risiko` | `VARCHAR(20)` | `NOT NULL` | `Rendah`, `Sedang`, `Tinggi` |
| `tujuan_investasi` | `VARCHAR(40)` | `NOT NULL` | `Dana Darurat`, `Pendapatan Pasif`, `Pertumbuhan Aset`, `Spekulasi/Agresif` |
| `pengalaman_investasi` | `VARCHAR(40)` | `NOT NULL` | `Pemula (<1 Tahun)`, `Menengah (1-2 Tahun)`, `Berpengalaman (>2 Tahun)` |
| `cf_user_1..3` | `DECIMAL(3,2)` | `NOT NULL, CHECK (0.0 <= val <= 1.0)` | Nilai dari `MAPPINGS["tingkat_keyakinan_term"]` |
| `cf_user_avg` | `DECIMAL(4,2)` | `NOT NULL` | Rata-rata `cf_user_1..3` sebagai fitur ke-7 model |

### 2.2 `MODEL_REGISTRY` (Saat ini tersimpan di metadata `.pth`)
| Kolom | Tipe | Keterangan |
| :--- | :--- | :--- |
| `model_id` | `INT PK` | Identitas versi model |
| `artifact_path` | `VARCHAR(255)` | `models/model_ingezt_goodfit.pth` |
| `train_acc`, `test_acc`, `test_f1`, `gap_pct` | `DECIMAL(5,2)` | Metrik evaluasi yang dibaca dari `checkpoint["metrics"]` |
| `status` | `VARCHAR(30)` | `Goodfit` / `Perlu Penyesuaian` |

### 2.3 `RISK_PROFILE`, `INSTRUMENT`, & `EXPERT_CF_RULE`
- **`RISK_PROFILE`**: Berisi 3 baris master (`0: Konservatif`, `1: Moderat`, `2: Agresif`) sesuai `TARGET_MAP`.
- **`INSTRUMENT`**: Berisi 5 baris master (`Deposito`, `Emas Digital`, `Reksa Dana`, `Saham`, `Cryptocurrency`) sesuai `INSTRUMENT_NOTES`.
- **`EXPERT_CF_RULE`**: Berisi 15 baris kombinasi (`3 profil x 5 instrumen`) sesuai `EXPERT_RULES` di `ingezt_core.py`.

---

## 3. Rancangan Skema DDL MySQL 8.0 (Siap Integrasi Part 4)
```sql
CREATE DATABASE IF NOT EXISTS ingezt_db CHARACTER SET utf8mb4 COLLATE utf8mb4_unicode_ci;
USE ingezt_db;

CREATE TABLE risk_profile (
    profile_id TINYINT PRIMARY KEY,
    profile_name VARCHAR(30) NOT NULL UNIQUE,
    description TEXT
);

CREATE TABLE instrument (
    instrument_id INT AUTO_INCREMENT PRIMARY KEY,
    instrument_name VARCHAR(50) NOT NULL UNIQUE,
    risk_category VARCHAR(30) NOT NULL,
    note TEXT NOT NULL
);

CREATE TABLE expert_cf_rule (
    rule_id INT AUTO_INCREMENT PRIMARY KEY,
    profile_id TINYINT NOT NULL,
    instrument_id INT NOT NULL,
    cf_pakar_1 DECIMAL(4,2) NOT NULL,
    cf_pakar_2 DECIMAL(4,2) NOT NULL,
    cf_pakar_3 DECIMAL(4,2) NOT NULL,
    UNIQUE KEY uq_profile_instrument (profile_id, instrument_id),
    FOREIGN KEY (profile_id) REFERENCES risk_profile(profile_id),
    FOREIGN KEY (instrument_id) REFERENCES instrument(instrument_id)
);

CREATE TABLE investor_assessment (
    assessment_id BIGINT AUTO_INCREMENT PRIMARY KEY,
    jangka_waktu_investasi VARCHAR(40) NOT NULL,
    kebutuhan_likuiditas VARCHAR(20) NOT NULL,
    toleransi_volatilitas VARCHAR(20) NOT NULL,
    toleransi_risiko VARCHAR(20) NOT NULL,
    tujuan_investasi VARCHAR(40) NOT NULL,
    pengalaman_investasi VARCHAR(40) NOT NULL,
    cf_user_1 DECIMAL(3,2) NOT NULL,
    cf_user_2 DECIMAL(3,2) NOT NULL,
    cf_user_3 DECIMAL(3,2) NOT NULL,
    cf_user_avg DECIMAL(4,2) NOT NULL,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE model_registry (
    model_id INT AUTO_INCREMENT PRIMARY KEY,
    model_name VARCHAR(80) NOT NULL,
    artifact_path VARCHAR(255) NOT NULL,
    train_acc DECIMAL(5,2) NOT NULL,
    test_acc DECIMAL(5,2) NOT NULL,
    test_f1 DECIMAL(5,2) NOT NULL,
    gap_pct DECIMAL(5,2) NOT NULL,
    status VARCHAR(30) NOT NULL,
    trained_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE risk_prediction (
    prediction_id BIGINT AUTO_INCREMENT PRIMARY KEY,
    assessment_id BIGINT NOT NULL UNIQUE,
    profile_id TINYINT NOT NULL,
    model_id INT NOT NULL,
    prob_konservatif DECIMAL(5,2) NOT NULL,
    prob_moderat DECIMAL(5,2) NOT NULL,
    prob_agresif DECIMAL(5,2) NOT NULL,
    predicted_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    FOREIGN KEY (assessment_id) REFERENCES investor_assessment(assessment_id),
    FOREIGN KEY (profile_id) REFERENCES risk_profile(profile_id),
    FOREIGN KEY (model_id) REFERENCES model_registry(model_id)
);

CREATE TABLE instrument_recommendation (
    recommendation_id BIGINT AUTO_INCREMENT PRIMARY KEY,
    prediction_id BIGINT NOT NULL,
    instrument_id INT NOT NULL,
    rank_order TINYINT NOT NULL,
    cf_decimal DECIMAL(5,4) NOT NULL,
    cf_percent DECIMAL(5,2) NOT NULL,
    FOREIGN KEY (prediction_id) REFERENCES risk_prediction(prediction_id),
    FOREIGN KEY (instrument_id) REFERENCES instrument(instrument_id)
);
```
