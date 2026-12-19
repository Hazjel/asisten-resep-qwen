# Ringkasan Dataset: Asisten Resep Masakan Rumahan Indonesia

- Sumber: Kaggle `canggih/indonesian-food-recipes` (resep Cookpad, 8 kategori)
- Data tambahan: `nandarifqah/dataset-resep-makanan`, `nandarifqah/final-nlp-resep-makanan` (kategori ditebak dari judul)
- Model target: `Qwen/Qwen2.5-1.5B-Instruct`, Unsloth QLoRA, max_seq_length 2048
- SEED: 42 | Metode seleksi: **semua** 
- Metode hitung token: tokenizer Qwen/Qwen2.5-1.5B-Instruct

## 1. Jumlah data per tahap
| tahap | jumlah | dibuang |
|---|---|---|
| 0. Data mentah (gabungan 8 CSV) | 21,077 | 0 |
| 1. Buang judul/bahan/langkah kosong | 21,029 | 48 |
| 2. Buang judul ber-emoji/aneh | 20,208 | 821 |
| 3. Buang duplikat URL (lintas kategori) | 19,583 | 625 |
| 4. Pecah & bersihkan bahan/langkah (tidak kosong) | 19,583 | 0 |
| 5. Saring 3-25 bahan & 3-15 langkah | 18,336 | 1,247 |
| 6. Buang duplikat judul & isi | 12,901 | 5,435 |
| 7. Seleksi (semua) | 12,901 | 0 |

Alasan judul dibuang:
| alasan_judul | jumlah |
|---|---|
| mengandung emoji | 683 |
| terlalu banyak kata | 62 |
| panjang judul di luar batas | 30 |
| huruf berulang (enakkkk) | 25 |
| terlalu banyak simbol/angka | 16 |
| berisi tautan/mention | 5 |

## 2. Distribusi kategori
| kategori | Setelah dibersihkan | Setelah seleksi |
|---|---|---|
| ayam | 1,549 | 1,549 |
| ikan | 1,852 | 1,852 |
| kambing | 1,056 | 1,056 |
| lainnya | 2,075 | 2,075 |
| sapi | 1,352 | 1,352 |
| tahu | 1,354 | 1,354 |
| telur | 1,373 | 1,373 |
| tempe | 1,076 | 1,076 |
| udang | 1,214 | 1,214 |

## 3. Rata-rata bahan & langkah (resep terpilih)
- Rata-rata bahan: **11.4** (median 11)
- Rata-rata langkah: **5.5** (median 5)

| kategori | resep | rata_bahan | rata_langkah | median_loves |
|---|---|---|---|---|
| ayam | 1,549 | 12.6 | 5.8 | 5.0 |
| ikan | 1,852 | 11.9 | 5.4 | 5.0 |
| kambing | 1,056 | 13.7 | 5.6 | 5.0 |
| lainnya | 2,075 | 10.3 | 5.3 | 0.0 |
| sapi | 1,352 | 12.9 | 5.7 | 6.0 |
| tahu | 1,354 | 11.1 | 5.6 | 6.0 |
| telur | 1,373 | 9.7 | 5.2 | 6.0 |
| tempe | 1,076 | 10.5 | 5.3 | 6.0 |
| udang | 1,214 | 10.7 | 5.5 | 6.0 |

## 4. Komposisi split (jumlah sampel)
| split | cara_bikin | dari_bahan | luar_topik | total |
|---|---|---|---|---|
| train | 11,607 | 4,002 | 80 | 15,689 |
| val | 647 | 218 | 10 | 875 |
| test | 647 | 219 | 10 | 876 |

Split dilakukan per resep (berstrata kategori) sebelum pertanyaan dibuat; kebocoran resep_id/URL/judul dicek dengan assert.

## 5. Panjang token per sampel
| tipe | jumlah | rata-rata | median | p95 | maks |
|---|---|---|---|---|---|
| cara_bikin | 12,901.0 | 492.8 | 475.0 | 705.0 | 1,500.0 |
| dari_bahan | 4,439.0 | 519.4 | 499.0 | 741.0 | 1,454.0 |
| luar_topik | 100.0 | 223.8 | 223.0 | 252.0 | 267.0 |

Seluruh sampel <= 2048 token (sampel lebih panjang dibuang: 0).

## Grafik
![tahap](01_jumlah_per_tahap.png)
![kategori](02_distribusi_kategori.png)
![bahan-langkah](03_bahan_langkah.png)
![split](04_komposisi_split.png)
![token](05_panjang_token.png)
