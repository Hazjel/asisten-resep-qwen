# Asisten Resep Masakan Rumahan Indonesia

Chatbot resep yang berjalan sepenuhnya di laptop, tanpa API berbayar. Model dasarnya Qwen2.5-1.5B-Instruct, di-fine-tune dengan QLoRA pada resep Cookpad, lalu dijalankan lewat Ollama dengan UI Gradio.

Proyek 2 Fine-Tuning Local LLM, Kelompok 5: Mikhael (data dan evaluasi), Reevanza Abel (fine-tuning), Jian Hazel Sitorus (deployment).

> **Status 28 Desember 2026.** Data, training, dan aplikasi sudah selesai, dan model fine-tuned sudah diuji di Ollama. File GGUF-nya (986 MB) ada di [halaman Release](https://github.com/Hazjel/asisten-resep-qwen/releases).

![Tampilan aplikasi](docs/assets/dep01_ui_awal.png)

## Menjalankan demo

Yang dibutuhkan: [Ollama](https://ollama.com/download) 0.40 ke atas, Python 3.11 ke atas, dan sekitar 3 GB ruang kosong di luar Ollama. GPU tidak wajib: satu jawaban rata-rata selesai dalam 1,5 detik di RTX 3060 Laptop (3,2 detik saat laptop panas), atau sekitar 7 detik di CPU saja. Diuji di Windows 11 dengan Ollama 0.40.25 dan 0.40.26.

Semua perintah dijalankan dari folder repo.

1. Ambil repo.

   ```
   git clone https://github.com/Hazjel/asisten-resep-qwen
   cd asisten-resep-qwen
   ```

2. Buka aplikasi Ollama, lalu pasang model dasar.

   ```
   ollama pull qwen2.5:1.5b-instruct-q4_K_M
   ollama create resep-dasar -f deploy/Modelfile.dasar
   ```

3. Unduh model fine-tuned (986 MB) ke folder `models/`, lalu pasang. Tanpa file ini aplikasinya tetap jalan, tetapi hanya dengan model dasar.

   ```
   curl.exe -L --create-dirs -o models/asisten-resep-qwen25-1.5b-q4_k_m.gguf https://github.com/Hazjel/asisten-resep-qwen/releases/download/v1.0/asisten-resep-qwen25-1.5b-q4_k_m.gguf
   ollama create resep-finetuned -f deploy/Modelfile.finetuned
   ```

   Di Linux/macOS, ganti `curl.exe` dengan `curl`.

4. Pasang UI dan jalankan.

   ```
   python -m venv .venv
   .venv\Scripts\python -m pip install -r deploy/requirements.txt
   .venv\Scripts\python deploy/app.py
   ```

   Buka http://127.0.0.1:7860. Di Linux/macOS, ganti `.venv\Scripts\python` dengan `.venv/bin/python`.

5. Periksa pemasangannya. Semua bagian harus `OK`; `DILEWATI` berarti modelnya belum dibuat di Ollama.

   ```
   .venv\Scripts\python deploy/test_app.py
   ```

UI-nya punya empat tab: **Chat** (5 pertanyaan contoh; model mengingat satu giliran terakhir), **Opsi Menu dari Bahan** (tulis bahan yang ada, pilih menunya, lalu model fine-tuned menulis resepnya), **Perbandingan** (satu pertanyaan ke model dasar dan fine-tuned), dan **Uji 50 soal** (skor otomatis sebelum dan sesudah). Naskah demo ada di [docs/bab_deployment.md](docs/bab_deployment.md).

## Kalau ada masalah

| Gejala | Solusi |
|---|---|
| `Tidak bisa terhubung ke Ollama` | Buka aplikasi Ollama atau jalankan `ollama serve` |
| `Model resep-… belum ada di Ollama` | Jalankan perintah `ollama create` yang tertulis di pesan itu, dari folder repo |
| `Error: 400 Bad Request: invalid model name` saat `ollama create resep-finetuned` | File GGUF belum ada di `models/` atau namanya berbeda dari langkah 3 |
| `Error: no Modelfile or safetensors files found` | Perintahnya dijalankan dari folder lain. Pindah dulu ke folder repo |
| Jawaban pertama lama | Ollama sedang memuat model. Panaskan dulu: `ollama run resep-finetuned "halo"` |
| Jawaban makin lama makin lambat | Laptop kepanasan. Pasang charger, tutup aplikasi berat, beri jeda. Cek dengan `nvidia-smi` |
| `Cannot find empty port` | Port 7860 terpakai. Tambahkan `--port 7861` di belakang perintah `app.py` |

## Isi repo

| Path | Isi |
|---|---|
| `prep_data.ipynb` | Pembersihan data, pembuatan percakapan, soal uji, dan evaluasi |
| `data/raw/` | Resep mentah dari Kaggle |
| `data/processed/`, `data/analisis/` | Resep bersih, ringkasan, dan grafik per tahap |
| `data/final/` | `train`, `val`, `test` format chat, dan `system_prompt.txt` |
| `data/evaluasi/` | 50 soal uji, rubrik, dan lembar skor kosong |
| `training/` | Notebook QLoRA, log, kurva loss, jawaban sebelum dan sesudah ([README](training/README.md)) |
| `deploy/` | Konversi GGUF, Modelfile, UI, dan evaluasi di Ollama |
| `docs/` | Draf bab laporan dan screenshot |

## Data

| | Jumlah |
|---|---|
| Resep mentah | 21.077 |
| Resep bersih, semua dipakai | 12.888 dalam 9 kategori |
| Sampel train / val / test | 15.675 / 882 / 870 |
| Contoh penolakan di train | 80 (0,51%) |
| Soal uji | 50 dari split test: 30 cara bikin, 10 dari bahan, 10 luar topik |

| Dataset Kaggle | Lisensi |
|---|---|
| [canggih/indonesian-food-recipes](https://www.kaggle.com/datasets/canggih/indonesian-food-recipes) | CC0: Public Domain |
| [nandarifqah/dataset-resep-makanan](https://www.kaggle.com/datasets/nandarifqah/dataset-resep-makanan) | Unknown |
| [nandarifqah/final-nlp-resep-makanan](https://www.kaggle.com/datasets/nandarifqah/final-nlp-resep-makanan) | Unknown |

3.308 resep bersih (26%) berasal dari dua dataset berlisensi Unknown. File data ditandai `-text` di `.gitattributes` supaya Git tidak mengubah isinya.

## Hasil fine-tuning

QLoRA r=16, alpha=16, satu epoch di RTX 4050 Laptop. Skor otomatis pada 50 soal uji:

| | Model dasar (notebook) | Fine-tuned (notebook) | Model dasar (Ollama) | Fine-tuned (Ollama) |
|---|---|---|---|---|
| Resep sesuai format | 7/40 | 36/40 | 14/40 | 40/40 |
| Luar topik ditolak | 1/10 | 9/10 | 2/10 | 10/10 |
| ROUGE-L (kemiripan dengan resep asli) | 0,131 | 0,275 | 0,183 | 0,254 |
| Terpotong di batas 768 token | 19/50 | 5/50 | 5/50 | 0/50 |

Kolom *notebook* dijalankan di Hugging Face sebelum model dikonversi (`training/artifacts/baseline_50_soal.csv` dan `finetuned_50_soal.csv`). Kolom *Ollama* memakai model yang sama dengan demo. Rinciannya ada di [docs/bab_deployment.md](docs/bab_deployment.md).

Skor ini tidak menilai apakah resepnya benar. Isinya masih bisa keliru, misalnya Roti Goreng Tuna tanpa tuna.

## Membuat GGUF dari adapter

Tidak perlu dikerjakan kalau hanya ingin memakai aplikasinya, karena GGUF-nya sudah ada di [halaman Release](https://github.com/Hazjel/asisten-resep-qwen/releases). Prosesnya di CPU, sekitar 1 menit, dan butuh 5 GB RAM serta 8 GB ruang sementara. Model dasar 16-bit (3,1 GB) diunduh otomatis dari Hugging Face kalau belum ada.

```
git clone --depth 1 --filter=blob:none --sparse --branch v1.2.0 https://github.com/ggml-org/llama.cpp ../llama.cpp
git -C ../llama.cpp sparse-checkout set gguf-py conversion
.venv\Scripts\python -m pip install -r deploy/requirements-konversi.txt
.venv\Scripts\python deploy/konversi_gguf.py <folder lora_adapter> --llama-cpp ../llama.cpp
```

Skrip ini menolak adapter yang konfigurasinya berbeda dari `training/artifacts/handoff_config/`, lalu menggabungkannya ke model dasar dan mengkuantisasi ke Q4_K_M. Bobot dan GGUF tidak di-commit karena GitHub menolak file di atas 100 MiB.

## Evaluasi di Ollama

```
.venv\Scripts\python deploy/evaluasi.py model_dasar
.venv\Scripts\python deploy/evaluasi.py finetuned
```

Jawaban dan lembar skor ditulis ke `outputs/`. File di `data/` tidak diubah.

## Batasan

- Takaran, waktu masak, dan bahan bisa keliru. Cek ulang sebelum memasak.
- Benda yang bukan makanan, misalnya sabun atau semen, tetap dibuatkan resep. Jangan diikuti.
- Modelnya kecil (1,5 miliar parameter) dan hanya dilatih untuk resep Indonesia.
- Permintaan mengubah resep belum tentu dituruti. Versi "tidak pedas" misalnya masih memakai cabai.
