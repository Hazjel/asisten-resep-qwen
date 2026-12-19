# Asisten Resep Masakan Rumahan Indonesia (Proyek 2 Fine-Tuning Local LLM, Kelompok 5)

Chatbot resep berbasis Qwen2.5-1.5B-Instruct yang di-fine-tune dengan QLoRA (Unsloth), di-export ke GGUF q4_k_m, lalu dijalankan lokal dengan Ollama dan UI Gradio.

Isi repo:

| Path | Isi |
|---|---|
| `deploy/Modelfile.dasar` | Model dasar `qwen2.5:1.5b-instruct-q4_K_M` + SYSTEM prompt training + parameter demo |
| `deploy/Modelfile.finetuned` | Sama persis, hanya `FROM` menunjuk ke GGUF hasil fine-tuning |
| `deploy/app.py` | UI Gradio: Chat, Perbandingan sebelum/sesudah, Uji 50 soal |
| `deploy/export_gguf_colab.py` | Sel Colab: adapter LoRA → GGUF q4_k_m → Ollama |
| `deploy/test_app.py` | Cek cepat tanpa Ollama (md5 SYSTEM, riwayat chat, lembar skor) |
| `prep_data.ipynb` | Notebook persiapan data (Colab), lihat catatan di bagian Data |
| `data/` | Dataset: `raw/`, `processed/`, `final/` (train/val/test JSONL), `evaluasi/` (50 soal uji, rubrik, lembar skor), `analisis/` |
| `docs/` | Draf bab laporan deployment, screenshot |

Diuji di Windows 11, RTX 3060 Laptop 6 GB, Ollama 0.40.24, Python 3.12.3, Gradio 6.34.0.

## 1. Persiapan

1. Pasang [Ollama](https://ollama.com/download) dan pastikan servernya jalan (aplikasi Ollama di tray, atau `ollama serve`).
2. Pasang Python 3.10+ lalu dependensi UI:

   ```bash
   python -m venv .venv
   .venv\Scripts\activate          # Linux/macOS: source .venv/bin/activate
   pip install -r deploy/requirements.txt
   ```

3. Data sudah ada di `data/` (lihat bagian Data). Aplikasi membaca `data/evaluasi/soal_uji.jsonl` dan `data/evaluasi/lembar_skor_manual.csv` (hanya untuk tab Uji 50 soal). Kalau data ada di folder lain, set `RESEP_DATA_DIR`.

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

## 2. Model dasar (sebelum fine-tuning)

```bash
ollama pull qwen2.5:1.5b-instruct-q4_K_M          # ~1 GB, sama dengan qwen2.5:1.5b
ollama create resep-dasar -f deploy/Modelfile.dasar
ollama show resep-dasar                            # quantization Q4_K_M
ollama run resep-dasar "Resep tahu goreng dong."
```

## 3. Model fine-tuned

1. Export GGUF di Colab dengan `deploy/export_gguf_colab.py` (sel 1–5).
2. Unduh GGUF ke `models/resep-finetuned-Q4_K_M.gguf` (folder `models/` tidak di-commit karena GitHub menolak file > 100 MB). Lokasi unduhan: *menunggu keputusan kelompok (HF Hub / Drive)*.
3. Import:

   ```bash
   ollama create resep-finetuned -f deploy/Modelfile.finetuned
   ollama show resep-finetuned
   ```

## 4. Menjalankan UI

```bash
python deploy/app.py
```

Buka http://127.0.0.1:7860.

- **Chat:** percakapan dengan riwayat; pilih model fine-tuned atau model dasar. Setiap jawaban menampilkan waktu, jumlah token, dan kecepatan.
- **Perbandingan:** satu pertanyaan dikirim ke kedua model, hasilnya berdampingan.
- **Uji 50 soal:** menjawab 50 soal uji dengan dekoding deterministik (temperature 0, seed 42, repeat_penalty 1.1, maks 768 token), lalu menulis `outputs/jawaban_<model>.jsonl` dan `outputs/lembar_skor_terisi.csv`. File di `data/` tidak diubah.

Tanpa UI: `python deploy/app.py --eval model_dasar` (atau `--eval finetuned`).

Variabel lingkungan (opsional): `OLLAMA_HOST`, `RESEP_MODEL_DASAR` (default `resep-dasar`), `RESEP_MODEL_FINETUNED` (default `resep-finetuned`), `RESEP_DATA_DIR` (default `data`), `RESEP_OUT_DIR` (default `outputs`).

Waktu respons dicatat di `outputs/log_respons.csv`.

## 5. Cek

```bash
python deploy/test_app.py          # SYSTEM di Modelfile = SYSTEM training (md5 25ea8b10828b4154d62bd787a01c644b)
```

## Masalah umum

| Gejala | Penyebab | Solusi |
|---|---|---|
| `Tidak bisa terhubung ke Ollama` | Server Ollama belum jalan | Buka aplikasi Ollama atau `ollama serve` |
| `Model resep-finetuned belum ada di Ollama` | GGUF belum di-import | Langkah 3 di atas |
| Jawaban pertama lambat (puluhan detik) | Model baru dimuat ke GPU | Normal; jawaban berikutnya ±3 detik |
| UI hanya menampilkan "Error" | Fungsi chat Gradio bukan generator | Sudah diperbaiki di `app.py` (lihat `docs/BAB-INSTALASI-DEPLOYMENT.md`) |
