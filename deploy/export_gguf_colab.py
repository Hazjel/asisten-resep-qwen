# Export adapter LoRA -> GGUF q4_k_m -> Ollama.
# Dipakai bersama Reevanza (training) dan Jian (deployment).
# Jalankan di Colab/Kaggle (GPU T4) per sel (# %%), di runtime yang sama dengan notebook training
# atau runtime baru yang memuat folder adapter. API dicek di dokumentasi Unsloth (save_pretrained_gguf).

# %% [1] Hanya kalau runtime baru: pasang Unsloth dan muat adapter yang sudah disimpan.
# Kalau masih di runtime training (variabel `model` dan `tokenizer` ada), lewati sel ini.
# !pip install unsloth
from unsloth import FastLanguageModel

ADAPTER_DIR = "lora_resep"  # folder hasil model.save_pretrained(...) di notebook training
model, tokenizer = FastLanguageModel.from_pretrained(
    model_name=ADAPTER_DIR,  # Unsloth membaca base model (Qwen2.5-1.5B-Instruct) dari adapter_config.json
    max_seq_length=2048,
    load_in_4bit=True,
)

# %% [2] Pastikan chat template dan SYSTEM sama dengan saat training.
import hashlib

# system_prompt.txt = data/final/system_prompt.txt dari Drive, unggah ke runtime.
contoh = [{"role": "system", "content": open("system_prompt.txt", encoding="utf-8").read()},
          {"role": "user", "content": "Resep tahu goreng dong."}]
print(tokenizer.apply_chat_template(contoh, tokenize=False, add_generation_prompt=True))
# Harus terlihat <|im_start|>system ... <|im_end|> ... <|im_start|>assistant
assert hashlib.md5(contoh[0]["content"].encode()).hexdigest() == "25ea8b10828b4154d62bd787a01c644b"

# %% [3] Simpan adapter (kecil, aman untuk Drive/HF) lalu merge + kuantisasi ke GGUF q4_k_m (~1 GB).
model.save_pretrained(ADAPTER_DIR)
tokenizer.save_pretrained(ADAPTER_DIR)
model.save_pretrained_gguf("gguf_resep", tokenizer, quantization_method="q4_k_m")

# %% [4] Cari file GGUF yang dihasilkan, beri nama tetap, cetak ukuran dan md5 untuk dicatat di laporan.
import glob, os, shutil

ggufs = [p for p in glob.glob("gguf_resep*/**/*.gguf", recursive=True) + glob.glob("*.gguf")
         if "q4_k_m" in p.lower()]
print(ggufs)
assert len(ggufs) == 1, "Pilih file q4_k_m yang benar secara manual"
shutil.copy(ggufs[0], "resep-finetuned-Q4_K_M.gguf")
print(os.path.getsize("resep-finetuned-Q4_K_M.gguf") / 1e6, "MB")
# !md5sum resep-finetuned-Q4_K_M.gguf

# %% [5] Simpan ke Drive kelompok (folder pilihan kelompok). Upload ke HF hanya setelah kelompok setuju.
# from google.colab import drive; drive.mount("/content/drive")
# !cp resep-finetuned-Q4_K_M.gguf "/content/drive/MyDrive/<folder kelompok>/"
# !cp -r lora_resep "/content/drive/MyDrive/<folder kelompok>/"

# %% [6] Di laptop (bukan Colab): import ke Ollama.
#   1. Taruh file di  models/resep-finetuned-Q4_K_M.gguf  (folder models/ di root repo, tidak di-commit).
#   2. ollama create resep-finetuned -f deploy/Modelfile.finetuned
#   3. ollama show resep-finetuned         -> quantization Q4_K_M, template source gguf_chat_template
#   4. ollama show resep-finetuned --system   -> md5 harus 25ea8b10828b4154d62bd787a01c644b
#   5. ollama run resep-finetuned "Resep tahu goreng dong."
