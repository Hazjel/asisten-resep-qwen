"""Uji model yang sudah terpasang di Ollama: jawab soal, hitung skor otomatis, kalibrasi parameter.

    python deploy/evaluasi.py model_dasar             50 soal uji -> outputs/, lalu cetak tabel skor
    python deploy/evaluasi.py finetuned
    python deploy/evaluasi.py finetuned --kalibrasi   bandingkan penalti pengulangan di data validasi

Parameter lain (temperature, num_predict, ...) mengikuti Modelfile, jadi yang diuji sama dengan yang didemokan.
Skor memakai fungsi cek milik tim training (training/package_handoff.py) supaya angkanya sebanding.
"""
import argparse
import csv
import json
import random
import re
import sys

from klien import DATA_DIR, MODELS, OUT_DIR, ROOT, OllamaError, chat_once

sys.path.insert(0, str(ROOT / "training"))
from package_handoff import check_format_recipe, check_refusal  # noqa: E402

OPSI_UJI = {"seed": 42}
# (repeat_penalty, repeat_last_n, frequency_penalty). Bawaan Ollama hanya melihat 64 token terakhir, padahal pengulangan
# di jawaban fine-tuned ada yang bersiklus 66-96 token. frequency_penalty bertambah setiap kali token yang sama muncul.
KISI = [(1.05, 64, 0), (1.1, 64, 0), (1.12, 64, 0), (1.15, 64, 0),
        (1.1, 256, 0), (1.15, 256, 0), (1.1, 256, 0.1), (1.1, 256, 0.2)]


def baca_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(x) for x in f if x.strip()]


def baca_csv(path):
    with open(path, encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def soal_uji():
    return baca_jsonl(DATA_DIR / "evaluasi" / "soal_uji.jsonl")


def hasil_tersimpan(kunci):
    """Jawaban 50 soal dari OUT_DIR; kosong kalau belum ada atau berasal dari soal uji versi lama."""
    path = OUT_DIR / f"jawaban_{kunci}.jsonl"
    hasil = baca_jsonl(path) if path.exists() else []
    cocok = [h.get("pertanyaan") for h in hasil] == [s["messages"][1]["content"] for s in soal_uji()]
    return hasil if cocok else []


def jawab(model, soal, opsi, progress=lambda i, n: None):
    """Kirim tiap soal (system + user) ke model. Return daftar jawaban beserta statistiknya."""
    hasil = []
    for i, s in enumerate(soal):
        progress(i, len(soal))
        teks, detik, stats = chat_once(model, s["messages"][:2], opsi)
        hasil.append({"no": s.get("no", s["id"]), "tipe": s["tipe"], "pertanyaan": s["messages"][1]["content"],
                      "jawaban": teks, "model": model, "detik": round(detik, 2),
                      "token_keluar": stats.get("eval_count", 0), "terpotong": stats.get("done_reason") == "length"})
    return hasil


def berulang(teks):
    """Ada baris bahan atau langkah yang ditulis dua kali."""
    baris = [re.sub(r"^(-|\d+\.)\s*", "", b.strip().lower()) for b in teks.splitlines() if b.strip()]
    return len(baris) > len(set(baris))


def bahan_lengkap(pertanyaan, acuan, jawaban):
    """Bahan yang disebut di pertanyaan dan ada di resep acuan juga tercantum di daftar bahan jawaban."""
    kata = lambda teks: set(re.findall(r"[a-z]{3,}", teks.lower()))
    daftar = lambda teks: kata(" ".join(b for b in teks.splitlines() if b.strip().startswith("-")))
    return kata(pertanyaan) & daftar(acuan) <= daftar(jawaban)


def skor(hasil):
    resep = [h for h in hasil if h["tipe"] != "luar_topik"]
    luar = [h for h in hasil if h["tipe"] == "luar_topik"]
    hitung = lambda cek, daftar: f"{sum(map(cek, daftar))}/{len(daftar)}"
    return {
        "Resep sesuai format": hitung(lambda h: check_format_recipe(h["jawaban"]), resep),
        "Luar topik ditolak": hitung(lambda h: check_refusal(h["jawaban"]), luar),
        "Resep malah ditolak": hitung(lambda h: check_refusal(h["jawaban"]), resep),
        "Resep dengan baris berulang": hitung(lambda h: berulang(h["jawaban"]), resep),
        "Terpotong di batas token": hitung(lambda h: h["terpotong"], hasil),
        "Rata-rata waktu per soal": f"{sum(h['detik'] for h in hasil) / len(hasil):.1f} dtk",
    }


def tabel_skor():
    """Tabel Markdown sebelum vs sesudah dari hasil yang tersimpan di OUT_DIR."""
    kolom = {kunci: skor(hasil) if (hasil := hasil_tersimpan(kunci)) else {} for kunci in MODELS}
    ukuran = next((list(k) for k in kolom.values() if k), None)
    if not ukuran:
        return "*Belum ada hasil. Jalankan 50 soal untuk salah satu model.*"
    baris = [f"| {u} | {kolom['model_dasar'].get(u, 'belum diuji')} | {kolom['finetuned'].get(u, 'belum diuji')} |"
             for u in ukuran]
    return "\n".join(["| Ukuran (cek otomatis) | Model dasar | Fine-tuned |", "|---|---|---|", *baris])


def jalankan_soal_uji(kunci, progress=lambda i, n: None):
    """Jawab 50 soal uji, simpan jawaban dan isi lembar skor di OUT_DIR. Return path lembar skor."""
    hasil = jawab(MODELS[kunci], soal_uji(), OPSI_UJI, progress)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    with open(OUT_DIR / f"jawaban_{kunci}.jsonl", "w", encoding="utf-8") as f:
        f.writelines(json.dumps(h, ensure_ascii=False) + "\n" for h in hasil)
    # Lanjutkan lembar yang sudah ada (kolom model lain dan skor manual tetap), kecuali soalnya sudah berganti.
    lembar = OUT_DIR / "lembar_skor_terisi.csv"
    baris = baca_csv(DATA_DIR / "evaluasi" / "lembar_skor_manual.csv")
    lama = baca_csv(lembar) if lembar.exists() else []
    if [b["pertanyaan"] for b in lama] == [b["pertanyaan"] for b in baris]:
        baris = lama
    jawaban = {str(h["no"]): h["jawaban"] for h in hasil}
    for b in baris:
        b[f"jawaban_{kunci}"] = jawaban[b["no"]]
    with open(lembar, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(baris[0]))
        w.writeheader()
        w.writerows(baris)
    return lembar


def kalibrasi(kunci, n):
    """Pakai resep dari data validasi, bukan soal uji, supaya skor akhir tidak ikut disetel."""
    resep = [x for x in baca_jsonl(DATA_DIR / "final" / "val.jsonl") if x["tipe"] != "luar_topik"]
    soal = random.Random(42).sample(resep, n)
    print("| repeat_penalty | repeat_last_n | frequency_penalty | Sesuai format | Baris berulang | Terpotong "
          "| Bahan inti lengkap |\n|---|---|---|---|---|---|---|")
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    with open(OUT_DIR / f"kalibrasi_{kunci}.jsonl", "w", encoding="utf-8") as f:
        for nilai in KISI:
            opsi = dict(zip(["repeat_penalty", "repeat_last_n", "frequency_penalty"], nilai))
            hasil = jawab(MODELS[kunci], soal, {**OPSI_UJI, **opsi})
            f.writelines(json.dumps({**opsi, **h}, ensure_ascii=False) + "\n" for h in hasil)
            s = skor(hasil)
            lengkap = sum(bahan_lengkap(h["pertanyaan"], x["messages"][2]["content"], h["jawaban"])
                          for x, h in zip(soal, hasil))
            print("|", " | ".join(map(str, nilai)), f"| {s['Resep sesuai format']} | {s['Resep dengan baris berulang']} "
                  f"| {s['Terpotong di batas token']} | {lengkap}/{n} |", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("model", choices=list(MODELS))
    ap.add_argument("--kalibrasi", action="store_true")
    ap.add_argument("--n", type=int, default=40, help="jumlah resep validasi untuk --kalibrasi")
    a = ap.parse_args()
    try:
        if a.kalibrasi:
            kalibrasi(a.model, a.n)
        else:
            jalankan_soal_uji(a.model, lambda i, n: print(f"\rsoal {i + 1}/{n}", end="", file=sys.stderr, flush=True))
            print("\n" + tabel_skor())
    except OllamaError as e:
        sys.exit(str(e))
