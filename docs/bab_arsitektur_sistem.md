# Bab X — Arsitektur Sistem

> **Status Draf**: Draf awal oleh Reevanza Abel Desta Arifin (ML / Fine-Tuning Engineer, Kelompok 5). Bagian yang bergantung pada hasil eksekusi aktual (misalnya ukuran file GGUF final atau latensi lokal di Ollama) ditandai sebagai `[TBD — diisi setelah eksekusi]`.

## 1. Gambaran Umum Sistem

Sistem yang dibangun adalah **Chatbot Kustom Asisten Resep Masakan Rumahan Indonesia** yang berjalan secara **lokal** tanpa ketergantungan pada API berbayar. Sistem dirancang untuk menangani tiga ruang lingkup interaksi utama:

1. **Pencarian cara membuat menu tertentu** (*cara bikin*): pengguna menyebutkan nama masakan (misalnya *"gimana cara bikin ayam bakar kecap?"*), dan sistem merespons secara terstruktur dengan nama menu bercetak tebal (`**Nama Menu**`), daftar **Bahan:**, dan langkah bernomor **Cara membuat:**.
2. **Rekomendasi menu dari bahan tersedia** (*dari bahan*): pengguna menyebutkan 2–3 bahan utama yang ada di dapur (misalnya *"aku punya tempe sama telur, bisa masak apa?"*), dan sistem menyarankan menu yang relevan beserta resep lengkapnya.
3. **Penolakan sopan di luar topik** (*luar topik*): pertanyaan yang tidak berkaitan dengan masakan (termasuk percobaan *prompt injection* untuk mengubah peran asisten) ditolak secara sopan dan diarahkan kembali ke topik resep masakan rumahan Indonesia.

## 2. Diagram Arsitektur End-to-End

Alur kerja sistem terbagi menjadi empat subsistem utama: **Persiapan Data**, **Fine-Tuning QLoRA & Evaluasi Sebelum–Sesudah**, **Konversi & Serving Lokal (Ollama)**, serta **Antarmuka Pengguna (Gradio)**.

```mermaid
flowchart LR
    subgraph S1["1. Persiapan Data (Mikhael)"]
        RAW["Dataset Kaggle<br/>21.077 Resep Mentah"] --> CLEAN["Cleaning & Dedup<br/>12.888 Resep Bersih"]
        CLEAN --> JSONL["Format Chat JSONL<br/>train: 15.675 | val: 882 | test: 870<br/>+ 50 Soal Uji (split test)"]
    end

    subgraph S2["2. Fine-Tuning & Uji Model (Reevanza)"]
        BASE["Base Model 4-bit<br/>Qwen 2.5 1.5B Instruct"] --> BASE_EVAL["Inferensi Baseline<br/>50 Soal Uji (CSV)"]
        JSONL --> QLORA["Unsloth QLoRA Fine-Tuning<br/>r=16, alpha=16, 7 linear layers<br/>train_on_responses_only"]
        BASE --> QLORA
        QLORA --> ADAPTER["Adapter LoRA +<br/>Log & Kurva Loss"]
        ADAPTER --> FT_EVAL["Inferensi Fine-Tuned<br/>50 Soal Uji (CSV)"]
    end

    subgraph S3["3. Evaluasi Gate (QA / Mikhael)"]
        BASE_EVAL --> GATE{"Skor Naik?<br/>Format, ROUGE-L/BERTScore,<br/>Skor Manual, Penolakan"}
        FT_EVAL --> GATE
        GATE -- "Belum naik" --> QLORA
    end

    subgraph S4["4. Deployment Lokal (Jian)"]
        GATE -- "Ya (Lolos)" --> GGUF["Merge Adapter &<br/>Quantize GGUF (q4_k_m)"]
        GGUF --> OLLAMA["Ollama Local Server<br/>Modelfile + ChatML + SYSTEM"]
        OLLAMA --> GRADIO["Gradio ChatInterface<br/>Chat Riwayat + Tab Perbandingan"]
    end
```

## 3. Komponen Utama & Justifikasi Pemilihan Teknologi

| Komponen | Pilihan Teknologi | Justifikasi Teknis |
|---|---|---|
| **Backbone LLM Utama** | `Qwen/Qwen2.5-1.5B-Instruct` | Berukuran ringan (1,5 miliar parameter) sehingga efisien dilatih dengan QLoRA 4-bit di GPU T4 (15 GB VRAM) dan responsif saat dijalankan secara lokal di laptop mahasiswa via Ollama; memiliki dukungan multibahasa (termasuk bahasa Indonesia) dan kepatuhan instruksi yang baik di kelasnya. |
| **Backbone Cadangan** | `Llama 3.2 3B Instruct` | Disiapkan sebagai alternatif apabila hasil evaluasi bahasa Indonesia atau kepatuhan format pada Qwen 2.5 1.5B belum memenuhi target. |
| **Framework Fine-Tuning** | Unsloth + Transformers + TRL + PEFT | Unsloth mengoptimalkan kernel backpropagation dan manajemen memori QLoRA 4-bit sehingga penggunaan VRAM jauh lebih rendah dan waktu training lebih cepat dibandingkan pipeline Hugging Face standar, dengan dukungan bawaan `train_on_responses_only`. |
| **Metode Adaptasi** | QLoRA (4-bit NF4 + LoRA `r=16`, `alpha=16`) | Membekukan bobot dasar terkuantisasi 4-bit dan hanya melatih matriks adaptor berperingkat rendah pada seluruh 7 proyeksi linear Transformer (`q_proj`, `k_proj`, `v_proj`, `o_proj`, `gate_proj`, `up_proj`, `down_proj`). |
| **Format Serving Lokal** | GGUF (`q4_k_m`) + Ollama | Format GGUF kuantisasi 4-bit (`q4_k_m`) menjaga keseimbangan kualitas output dan ukuran file (~1 GB untuk kelas 1,5B) sehingga dapat berjalan lancar di RAM/VRAM laptop lokal melalui Ollama. |
| **Antarmuka Pengguna** | Gradio `ChatInterface` | Menyediakan UI web lokal yang mudah direplikasi dengan dukungan riwayat percakapan serta tab perbandingan jawaban **model dasar vs model fine-tuned** secara berdampingan. |

## 4. Kontrak Konsistensi Prompt & Chat Template (Antar-Tahap)

Salah satu titik kegagalan paling umum pada proyek fine-tuning LLM adalah **ketidaksesuaian chat template atau system prompt** antara tahap preprocessing data, tahap training, dan tahap deployment di Ollama. Untuk mencegah hal ini, seluruh anggota Kelompok 5 mengunci kontrak berikut:

1. **System Prompt Tunggal (`data/final/system_prompt.txt`)** dengan checksum **MD5 `25ea8b10828b4154d62bd787a01c644b`**:
   > *"Kamu adalah Asisten Resep Masakan Rumahan Indonesia. Kamu membantu pengguna menjelaskan cara membuat masakan rumahan Indonesia dan menyarankan menu dari bahan yang mereka punya. Jawab dalam bahasa Indonesia yang ramah dan jelas. Untuk resep, tulis nama menu dengan huruf tebal, lalu bagian Bahan berupa daftar dan bagian Cara membuat berupa langkah bernomor. Jika pertanyaan di luar topik masakan, tolak dengan sopan lalu ajak pengguna kembali bertanya seputar resep."*
2. **Format ChatML Qwen 2.5**:
   Setiap sampel percakapan diformat menggunakan token khusus `<|im_start|>` dan `<|im_end|>`:
   ```text
   <|im_start|>system
   {SYSTEM_PROMPT}<|im_end|>
   <|im_start|>user
   {pertanyaan_pengguna}<|im_end|>
   <|im_start|>assistant
   {jawaban_asisten}<|im_end|>
   ```
3. **Parameter Inferensi yang Diselaraskan**:
   - `temperature = 0.3` (menjaga konsistensi struktur resep dan menekan halusinasi takaran)
   - `top_p = 0.9`, `repeat_penalty = 1.05`
   - `num_ctx = 2048` (mencakup 100% panjang sampel dataset karena `token_maks = 1.495`, `p95 = 716`)
   - `num_predict = 768` dan stop tokens `<|im_end|>`, `<|im_start|>`

## 5. Batasan Sistem & Mitigasi Risiko

- **Risiko halusinasi takaran bahan**: LLM dapat menghasilkan estimasi takaran yang sedikit berbeda dari resep sumber. Dimigasi dengan `temperature = 0.3` serta peringatan *"takaran perkiraan"* pada UI Gradio.
- **Variasi kualitas resep sumber (Cookpad)**: Resep buatan pengguna memiliki gaya penulisan dan ejaan yang beragam. Dimigasi melalui tahap pembersihan data (filter jumlah bahan 3–25, langkah 3–15, penghapusan emoji/duplikat).
- **Ketidakseimbangan porsi contoh `luar_topik`**: Di `data/final/train.jsonl`, sampel penolakan berjumlah 80 dari 15.675 sampel (0,51%). Dimigasi dengan pemantauan khusus pada 10 soal uji `luar_topik` (termasuk *prompt injection*) dan opsi eksperimen *in-memory oversampling* apabila tingkat penolakan menurun setelah fine-tuning.
- **Catatan lisensi dataset**: Dataset utama (`canggih/indonesian-food-recipes`) berlisensi `CC0: Public Domain`, sedangkan dua dataset tambahan (`nandarifqah/*`, 26% resep bersih) berstatus lisensi `Unknown` dan dicatat secara transparan pada laporan.
