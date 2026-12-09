# Product Requirements Document (PRD)
## INGEZT — Information Gen Z for Invest

| Atribut Dokumen | Keterangan |
| :--- | :--- |
| **Nama Produk** | INGEZT (*Information Gen Z for Invest*) |
| **Penyusun** | Mochammad Wildan (NPM: 202343501453) |
| **Institusi** | Teknik Informatika, Universitas Indraprasta PGRI (2026) |
| **Versi Dokumen** | `v1.2` (Living Document — Tugas Besar Pembelajaran Mesin Part 3) |
| **Status** | Aktif & Berkembang mengikuti iterasi sistem |

---

## Changelog Dokumen
| Versi | Tanggal | Fase Proyek | Ringkasan Perubahan |
| :--- | :--- | :--- | :--- |
| `v1.0` | 2026-12-09 | Part 3 Awal | Spesifikasi MVP aplikasi web Flask + PyTorch (`.pth`) + Certainty Factor. |
| `v1.1` | 2026-12-09 | Part 3 Detail | Penambahan kriteria penerimaan (*acceptance criteria*), persona pengguna, rincian metrik, dan roadmap Part 4. |
| `v1.2` | 2026-12-09 | Part 3 Terverifikasi | Pembaruan metrik aktual model PyTorch `.pth` (`Test Acc 93.94%`, `Gap 0.58%` Goodfit) dan hasil uji aplikasi Flask. |

---

## 1. Latar Belakang & Pernyataan Masalah
Generasi Z (kelahiran 1997–2012) mencakup **26,46%** populasi Indonesia dan mendominasi pertumbuhan investor ritel. Namun, terdapat paradoks antara tingginya adopsi *fintech* dengan rendahnya literasi pengelolaan dana:
- Hanya **24,8%** yang menganggarkan pengeluaran tetap.
- Sebanyak **34,2%** tidak pernah membuat perencanaan pengeluaran.
- Hanya **21%** yang disiplin menabung di awal bulan dan **16,5%** yang mencatat pengeluaran secara rinci.
- Data Otoritas Jasa Keuangan (OJK) menunjukkan **51,26%** utang *outstanding* pada layanan *P2P Fintech Lending* berasal dari kelompok usia 19–34 tahun akibat perilaku impulsif dan fenomena *Fear of Missing Out* (FOMO).

Kuesioner profil risiko tradisional yang bersifat biner ("Ya/Tidak") gagal menangkap keraguan psikologis investor pemula. Oleh karena itu, **INGEZT** menggabungkan:
1. **Klasifikasi Machine Learning (PyTorch MLP `.pth`)** untuk memetakan 6 kriteria perilaku + tingkat keyakinan ke dalam 3 kelas profil risiko (**Konservatif**, **Moderat**, **Agresif**).
2. **Mesin Inferensi Certainty Factor (CF)** untuk menghitung tingkat kepastian rekomendasi pada **5 instrumen multisektor** (**Deposito**, **Emas Digital**, **Reksa Dana**, **Saham**, **Cryptocurrency**).

---

## 2. Tujuan Produk & Metrik Keberhasilan
| Tujuan | Indikator Keberhasilan (KPI) | Target |
| :--- | :--- | :--- |
| Klasifikasi profil risiko yang akurat & tidak *overfit* | Status evaluasi model PyTorch pada data uji (20%) | *Goodfit* (`Gap < 5%`, `Test Acc >= 85%`) — **Tercapai:** `Test Acc 93.94%`, `Test F1 93.93%`, `Gap 0.58%` |
| Penanganan ketidakpastian jawaban pengguna | Dukungan skala $CF_{user}$ pada 3 aspek kuesioner | 6 tingkat kualitatif (`0.0` s/d `1.0`) |
| Rekomendasi instrumen multisektor yang terukur | Peringkat 5 instrumen beserta skor CF & catatan edukatif | 100% skenario profil menghasilkan peringkat terurut |
| Pengalaman pengguna web yang cepat & responsif | Waktu respons endpoint `POST /predict` lokal | `< 500 ms` tanpa *reload* halaman |

---

## 3. Persona Pengguna
1. **Mahasiswa / *First-Jobber* Gen Z (End User):**
   - *Kebutuhan:* Ingin mulai berinvestasi dengan modal terbatas namun bingung memilih instrumen yang sesuai profil risiko dan masih ragu dengan jawaban kuesionernya.
   - *Manfaat INGEZT:* Mendapatkan klasifikasi profil risiko yang objektif plus peringkat instrumen lengkap dengan persentase kepastian dan penjelasan risikonya.
2. **Data Scientist / Pengembang (Maintainer):**
   - *Kebutuhan:* Melatih ulang model di Google Colab, mengunduh artefak `.pth`, dan mengintegrasikannya ke aplikasi web tanpa duplikasi logika preprocessing.
   - *Manfaat INGEZT:* Arsitektur modular (`ingezt_core.py`, `train_pytorch_model.py`, `app.py`) dengan satu sumber kebenaran (*single source of truth*).
3. **Dosen / Evaluator Akademik:**
   - *Kebutuhan:* Memverifikasi alur CRISP-DM dari Colab hingga aplikasi web berjalan dengan UI dan model tertanam di repositori GitHub.

---

## 4. Spesifikasi Fitur & Kriteria Penerimaan (*Acceptance Criteria*)

### F-01: Header Status Model Terintegrasi
- **Deskripsi:** Menampilkan nama sistem, ringkasan metode (*PyTorch `.pth` + Certainty Factor*), lokasi file model (`models/model_ingezt_goodfit.pth`), serta metrik evaluasi (*Test Acc*, *Test F1*, dan *Status Goodfit*).
- **Acceptance Criteria:**
  - *Given* server Flask berjalan dan berhasil memuat `models/model_ingezt_goodfit.pth`, *when* pengguna membuka `GET /`, *then* kartu status model menampilkan nilai `test_acc`, `test_f1`, dan `status` yang tersimpan di checkpoint `.pth`.

### F-02: Kuesioner 6 Kriteria Profil Risiko
- **Deskripsi:** Form input dropdown untuk 6 fitur utama:
  1. `jangka_waktu_investasi`: `Pendek (<1 Tahun)`, `Menengah (1-3 Tahun)`, `Panjang (>3 Tahun)`
  2. `kebutuhan_likuiditas`: `Tinggi`, `Sedang`, `Rendah`
  3. `toleransi_volatilitas`: `Rendah`, `Sedang`, `Tinggi`
  4. `toleransi_risiko`: `Rendah`, `Sedang`, `Tinggi`
  5. `tujuan_investasi`: `Dana Darurat`, `Pendapatan Pasif`, `Pertumbuhan Aset`, `Spekulasi/Agresif`
  6. `pengalaman_investasi`: `Pemula (<1 Tahun)`, `Menengah (1-2 Tahun)`, `Berpengalaman (>2 Tahun)`
- **Acceptance Criteria:**
  - *Given* pengguna berada pada halaman utama, *when* pengguna memilih kombinasi dari keenam dropdown, *then* seluruh opsi sesuai dengan `MAPPINGS` pada `ingezt_core.py`.

### F-03: Input Skala Keyakinan Pengguna ($CF_{user}$)
- **Deskripsi:** Tiga dropdown keyakinan (`cf_term_1`: Horizon & Likuiditas, `cf_term_2`: Toleransi Risiko, `cf_term_3`: Tujuan Investasi) dengan skala:
  - `Tidak Tahu` (`0.0`), `Tidak Yakin` (`0.2`), `Sedikit Yakin` (`0.4`), `Cukup Yakin` (`0.6`), `Yakin` (`0.8`), `Sangat Yakin` (`1.0`).
- **Acceptance Criteria:**
  - Rata-rata ketiga nilai $CF_{user}$ dikirim sebagai fitur ke-7 (`cf_user`) ke model PyTorch, sementara ketiganya secara individual digunakan dalam perhitungan `compute_cf_recommendations`.

### F-04: Panel Hasil Prediksi & Peringkat Rekomendasi
- **Deskripsi:** Menampilkan hasil inferensi asinkron tanpa memuat ulang halaman:
  - Badge profil risiko (`Konservatif` biru, `Moderat` hijau, `Agresif` kuning/amber).
  - Rata-rata nilai $CF_{user}$.
  - Bar probabilitas *Softmax* PyTorch untuk ketiga kelas.
  - Daftar peringkat 5 instrumen multisektor dengan persentase kepastian, nilai `CF` desimal, progress bar, dan catatan edukatif.

---

## 5. Roadmap Evolusi Produk (Living Scope)
| Fase | Status | Cakupan |
| :--- | :--- | :--- |
| **Part 1** | Selesai | Perumusan masalah, kerangka CRISP-DM, identifikasi variabel dan aturan CF. |
| **Part 2** | Selesai | Pipeline dataset 800 sampel (+ noise/anomali), preprocessing 4 tahap, Decision Tree & Random Forest tuning, ekspor `.pkl`. |
| **Part 3** | **Aktif** | Penambahan PyTorch MLP (`.pth`), notebook Colab Part 3, aplikasi web Flask + HTML/CSS, dan publikasi ke GitHub. |
| **Part 4** | Rencana | Integrasi database MySQL (sesuai `ERD.md`), autentikasi pengguna, riwayat konsultasi, dan deployment produksi. |
