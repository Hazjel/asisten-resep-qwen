# Folder `training/` — ML / Fine-Tuning (Reevanza Abel Desta Arifin)

Folder ini berisi notebook dan skrip pendukung untuk eksperimen **baseline inference**, **QLoRA fine-tuning** (`Qwen/Qwen2.5-1.5B-Instruct` menggunakan Unsloth), **post-fine-tuning inference** pada 50 soal uji, serta **pengemasan artefak serah-terima** untuk Jian (Deployment) dan QA/Mikhael (Evaluasi & Laporan).

## Isi Folder

| File | Fungsi |
|---|---|
| `01_finetune_qwen25_unsloth.ipynb` | Notebook utama (siap jalan di Google Colab GPU T4 / Kaggle T4x2) untuk baseline, training QLoRA (`train_on_responses_only`), kurva loss, inferensi sesudah fine-tuning, dan ekspor artefak serah-terima |
| `verify_dataset.py` | Skrip lokal untuk memverifikasi integritas `data/final/*.jsonl`, `data/evaluasi/soal_uji.jsonl`, hash MD5 `system_prompt.txt`, dan memastikan 0 kebocoran resep antara train dan val/test/soal uji |
| `plot_loss.py` | Skrip lokal untuk membuat ulang grafik `kurva_loss.png` dari `training_loss_log.csv` |
| `package_handoff.py` | Skrip lokal untuk menggabungkan `baseline_50_soal.csv` dan `finetuned_50_soal.csv` menjadi `perbandingan_sebelum_sesudah.csv` dan `lembar_skor_manual_terisi.csv` tanpa menimpa file di `data/evaluasi/` |

## Alur Eksekusi Singkat

1. **Verifikasi dataset lokal** (sebelum upload/clone ke Colab):
   ```powershell
   python training/verify_dataset.py
   ```
2. **Jalankan notebook di Google Colab (Runtime → Change runtime type → T4 GPU)**:
   - Buka `training/01_finetune_qwen25_unsloth.ipynb`.
   - Clone repo GitHub atau mount Google Drive yang berisi `data/final/` dan `data/evaluasi/`.
   - Jalankan berurutan dari Tahap 1 s.d. Tahap 9:
     - **Tahap 1–2**: Instalasi Unsloth & verifikasi data + MD5 `system_prompt.txt` (`25ea8b10828b4154d62bd787a01c644b`).
     - **Tahap 3–4**: Muat model dasar `Qwen/Qwen2.5-1.5B-Instruct` (4-bit) & jalankan inferensi **baseline** ke 50 soal uji → simpan `baseline_50_soal.csv`.
     - **Tahap 5–6**: Konfigurasi LoRA (`r=16`, `alpha=16`, semua 7 linear layers), aktifkan `train_on_responses_only`, verifikasi masking token label `-100`, lalu jalankan training QLoRA sambil memantau train & validation loss.
     - **Tahap 7**: Ekspor `training_loss_log.csv`, `kurva_loss.png`, dan `tabel_hyperparameter.csv/.md`.
     - **Tahap 8**: Jalankan inferensi **model fine-tuned** ke 50 soal uji yang sama → simpan `finetuned_50_soal.csv`, `perbandingan_sebelum_sesudah.csv`, dan `lembar_skor_manual_terisi.csv`.
     - **Tahap 9**: Simpan paket serah-terima deployment (`lora_adapter/`, `system_prompt.txt`, `chat_template_qwen25.jinja`, `Modelfile_template.txt`, `deployment_manifest.json`) + opsional ekspor GGUF `q4_k_m`.
3. **Ambil screenshot penting untuk laporan**:
   - Output GPU (`nvidia-smi`), verifikasi dataset, contoh masking `train_on_responses_only`, log training per step/epoch, grafik `kurva_loss.png`, contoh perbandingan jawaban sebelum vs sesudah, serta setiap error yang muncul beserta solusinya.

## Daftar Artefak Serah-Terima

### 1. Paket Deployment (`handoff_deploy/`)
- `handoff_deploy/lora_adapter/` (dibagikan via Google Drive / Hugging Face Hub; jangan commit file `.safetensors` besar ke Git)
- `handoff_deploy/system_prompt.txt` (MD5 harus `25ea8b10828b4154d62bd787a01c644b`)
- `handoff_deploy/chat_template_qwen25.jinja`
- `handoff_deploy/Modelfile_template.txt`
- `handoff_deploy/deployment_manifest.json`

### 2. Ke QA / Laporan (Mikhael / Anggota ke-4)
- `handoff_qa/baseline_50_soal.csv`
- `handoff_qa/finetuned_50_soal.csv`
- `handoff_qa/perbandingan_sebelum_sesudah.csv`
- `handoff_qa/lembar_skor_manual_terisi.csv`
- `handoff_qa/training_loss_log.csv`
- `handoff_qa/kurva_loss.png`
- `handoff_qa/tabel_hyperparameter.csv` & `tabel_hyperparameter.md`
- `handoff_qa/training_summary.json`

> **Catatan `.gitignore`**: File bobot besar (`*.gguf`, `*.safetensors`, folder `models/`, `outputs/`) sudah diabaikan oleh `.gitignore` repo. Simpan file ringan (CSV, PNG, JSON ringkasan, notebook `.ipynb`) di repo Git, sedangkan bobot adapter/GGUF dibagikan via Google Drive / Hugging Face Hub.
