"""Adapter LoRA -> gabung ke model dasar -> GGUF Q4_K_M untuk Ollama. Cukup CPU, tanpa Colab.

    python deploy/konversi_gguf.py <folder lora_adapter> --llama-cpp <folder llama.cpp>

Hasilnya models/asisten-resep-qwen25-1.5b-q4_k_m.gguf (sekitar 1 GB). Setelah itu:

    ollama create resep-finetuned -f deploy/Modelfile.finetuned

Kenapa harus GGUF utuh: Ollama 0.40 sudah tidak menerima ADAPTER (LoRA), dan `ollama create --quantize`
hanya untuk model MLX. Jadi adapter digabung dulu, baru dikonversi dan dikuantisasi dengan alat llama.cpp.
"""
import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
HANDOFF = ROOT / "training" / "artifacts" / "handoff_config"
KELUARAN = ROOT / "models" / "asisten-resep-qwen25-1.5b-q4_k_m.gguf"
# Adapter dilatih di atas versi bnb-4bit; penggabungan memakai bobot presisi penuh dari model yang sama.
MODEL_DASAR = "Qwen/Qwen2.5-1.5B-Instruct"


def periksa_adapter(folder):
    """Pastikan folder ini adapter yang diserahkan Reevanza, bukan checkpoint lain."""
    for nama in ["adapter_config.json", "adapter_model.safetensors"]:
        if not (folder / nama).is_file():
            sys.exit(f"Tidak ada {nama} di {folder}. Minta folder lora_adapter/ lengkap (bobotnya sekitar 74 MB).")
    cfg, acuan = (json.loads((d / "adapter_config.json").read_text(encoding="utf-8")) for d in [folder, HANDOFF])
    for k in ["base_model_name_or_path", "r", "lora_alpha", "target_modules"]:
        a, b = (sorted(c[k]) if isinstance(c[k], list) else c[k] for c in [cfg, acuan])
        if a != b:
            sys.exit(f"adapter_config.json beda dengan training/artifacts/handoff_config: {k} = {a}, seharusnya {b}")
    return cfg


def cari_llama_quantize():
    """llama-quantize ikut terpasang bersama Ollama, di folder lib/ollama."""
    exe = "llama-quantize" + (".exe" if os.name == "nt" else "")
    if shutil.which(exe):
        return shutil.which(exe)
    ollama = shutil.which("ollama")
    for induk in Path(ollama).resolve().parents if ollama else []:
        if (induk / "lib" / "ollama" / exe).is_file():
            return str(induk / "lib" / "ollama" / exe)
    sys.exit("llama-quantize tidak ditemukan. Perbarui Ollama, atau unduh rilis llama.cpp dan tambahkan ke PATH.")


def jalankan(*perintah):
    """Jalankan alat llama.cpp. Keluarannya panjang, jadi hanya ditampilkan kalau gagal."""
    p = subprocess.run([str(x) for x in perintah], stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                       text=True, encoding="utf-8", errors="replace")
    if p.returncode:
        sys.exit(f"{p.stdout[-3000:]}\nGagal, kode {p.returncode}: {perintah[0]}")


def gabungkan(adapter, cfg, keluar):
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(MODEL_DASAR)
    if tok.chat_template != (HANDOFF / "chat_template_qwen25.jinja").read_text(encoding="utf-8"):
        sys.exit("Template chat model dasar berbeda dengan template saat training. Jangan lanjut.")
    model = AutoModelForCausalLM.from_pretrained(MODEL_DASAR, dtype=torch.bfloat16)
    model = PeftModel.from_pretrained(model, str(adapter))
    # Kalau nama bobot tidak cocok, PEFT hanya memberi peringatan dan lora_B tetap nol, sehingga hasil
    # gabungan = model dasar. Pastikan semua layer benar-benar terisi.
    lora_b = [p for n, p in model.named_parameters() if "lora_B" in n]
    harus = model.config.num_hidden_layers * len(cfg["target_modules"])
    terisi = sum(bool(p.any()) for p in lora_b)
    if terisi != harus:
        sys.exit(f"Bobot LoRA yang terisi hanya {terisi} dari {harus} modul. File adapter rusak atau belum terlatih.")
    print(f"   {terisi} modul LoRA terisi")
    model.merge_and_unload(safe_merge=True).save_pretrained(keluar)
    tok.save_pretrained(keluar)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("adapter", type=Path, help="folder lora_adapter/ dari Reevanza")
    ap.add_argument("--llama-cpp", type=Path, required=True, help="folder llama.cpp (berisi convert_hf_to_gguf.py)")
    ap.add_argument("--keluaran", type=Path, default=KELUARAN)
    a = ap.parse_args()

    cfg = periksa_adapter(a.adapter)
    konverter = a.llama_cpp / "convert_hf_to_gguf.py"
    if not konverter.is_file():
        sys.exit(f"Tidak ada {konverter}. Lihat README bagian Membuat GGUF dari adapter.")
    quantize = cari_llama_quantize()
    if shutil.disk_usage(tempfile.gettempdir()).free < 8e9:
        sys.exit(f"Butuh sekitar 8 GB kosong di {tempfile.gettempdir()}. Arahkan variabel TMP/TMPDIR ke drive lain.")
    a.keluaran.parent.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory(prefix="resep-gguf-") as tmp:
        print("1/3 Menggabungkan adapter ke model dasar", flush=True)
        gabungkan(a.adapter, cfg, f"{tmp}/gabungan")
        print("2/3 Mengubah ke GGUF 16-bit", flush=True)
        jalankan(sys.executable, konverter, f"{tmp}/gabungan", "--outtype", "bf16", "--outfile", f"{tmp}/bf16.gguf",
                 "--model-name", "Asisten Resep Qwen2.5 1.5B")
        print("3/3 Kuantisasi Q4_K_M", flush=True)
        jalankan(quantize, f"{tmp}/bf16.gguf", a.keluaran, "Q4_K_M")

    with open(a.keluaran, "rb") as f:
        sha = hashlib.file_digest(f, "sha256").hexdigest()
    print(f"\nSelesai: {a.keluaran}\n{a.keluaran.stat().st_size / 1e6:.0f} MB, sha256 {sha}")
    print("Berikutnya: ollama create resep-finetuned -f deploy/Modelfile.finetuned")


if __name__ == "__main__":
    main()
