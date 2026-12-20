# Asisten Resep Masakan Rumahan Indonesia (Proyek 2 Fine-Tuning Local LLM, Kelompok 5)

Fase saat ini: **pemrosesan data**. Fine-tuning dan deployment menyusul.

Isi repo:

| Path | Isi |
|---|---|
| `prep_data.ipynb` | Notebook persiapan data (Colab), lihat catatan di bawah |
| `data/raw/` | 8 CSV mentah Kaggle (ayam, ikan, kambing, sapi, tahu, telur, tempe, udang) |
| `data/processed/` | `resep_bersih.csv`, `resep_terpilih.csv` |
| `data/final/` | `train.jsonl`, `val.jsonl`, `test.jsonl` (format chat `messages`), `metadata_sampel.csv`, `config_dataset.json`, `system_prompt.txt` |
| `data/evaluasi/` | 50 soal uji, rubrik penilaian, lembar skor manual |
| `data/analisis/` | Ringkasan dan grafik per tahap |
| `referensi/` | Panduan proyek dari dosen |

## Data

Salinan folder Drive kelompok per 19 Desember 2026.

| | Jumlah |
|---|---|
| Resep mentah | 21.077 |
| Resep bersih (semua dipakai) | 12.901, 9 kategori: ayam, ikan, kambing, sapi, tahu, telur, tempe, udang, lainnya |
| Sampel train / val / test | 15.689 / 875 / 876 |
| Soal uji | 50 (30 cara bikin, 10 dari bahan, 10 luar topik), semuanya dari split test |

Sumber:

| Dataset Kaggle | Lisensi | Keterangan |
|---|---|---|
| [canggih/indonesian-food-recipes](https://www.kaggle.com/datasets/canggih/indonesian-food-recipes) | CC0: Public Domain | Resep Cookpad, 8 CSV di `data/raw/` |
| [nandarifqah/dataset-resep-makanan](https://www.kaggle.com/datasets/nandarifqah/dataset-resep-makanan) | Unknown | Tanpa URL dan Loves; kategori ditebak dari judul |
| [nandarifqah/final-nlp-resep-makanan](https://www.kaggle.com/datasets/nandarifqah/final-nlp-resep-makanan) | Unknown | Sama seperti di atas |

Catatan:

- `prep_data.ipynb` di repo ini masih versi lama (seleksi 500 resep per kategori berdasarkan Loves, tanpa dataset tambahan). Data di `data/` dihasilkan versi yang lebih baru dan belum diunggah. File mentah kedua dataset nandarifqah juga belum ada di `data/raw/`.
- 3.312 resep (26%), termasuk seluruh kategori `lainnya`, berasal dari dua dataset berlisensi Unknown.
- Contoh penolakan (luar topik) di train: 80 dari 15.689 sampel (0,51%).
- Sebagian nama menu masih kotor, misalnya 57 judul memakai angka 2 untuk kata ulang ("Bola2 Ayam Isi Telur Puyuh", "Rica2 Daging Sapi").
- File data ditandai `-text` di `.gitattributes` agar isinya tidak diubah Git (md5 `system_prompt.txt`: `25ea8b10828b4154d62bd787a01c644b`).
