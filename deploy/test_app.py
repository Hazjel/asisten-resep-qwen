"""Cek cepat:  python deploy/test_app.py

Bagian 1-5 jalan tanpa Ollama. Bagian 6 memeriksa model yang sudah terpasang di Ollama laptop ini.
"""
import csv
import hashlib
import json
import re
import tempfile
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import app
import evaluasi
import klien

HERE = Path(__file__).parent
MD5_TRAINING = "25ea8b10828b4154d62bd787a01c644b"  # system_prompt_md5 di training/artifacts/training_summary.json
md5 = lambda teks: hashlib.md5(teks.encode()).hexdigest()

# 1. SYSTEM sama dengan data training, dan kedua Modelfile hanya beda di FROM.
badan = [re.split(r"^FROM .*$", (HERE / n).read_text(encoding="utf-8"), flags=re.M)[1]
         for n in ["Modelfile.dasar", "Modelfile.finetuned"]]
assert badan[0] == badan[1], "isi Modelfile selain FROM harus sama"
assert md5(re.search(r'^SYSTEM """(.*?)"""', badan[0], re.S | re.M).group(1)) == MD5_TRAINING
PARAMETER = set(re.findall(r"^PARAMETER (\S+) (.+?)\s*$", badan[0], re.M))
# GGUF fine-tuned membawa general.sampling.* yang ikut dibaca Ollama, GGUF model dasar tidak. Jadi semua ditulis.
assert {"temperature", "top_k", "top_p", "repeat_penalty", "repeat_last_n"} <= {nama for nama, _ in PARAMETER}
print("1. Modelfile: OK")

# 2. Riwayat Gradio (str atau list blok) -> resep terakhir buatan model itu saja, tanpa statistik.
riwayat = [{"role": "user", "content": "resep tempe"},
           {"role": "assistant", "content": "**Tempe Goreng**" + app.FOOTER + "resep-dasar · 1.0 dtk"},
           {"role": "user", "content": [{"type": "text", "text": "resep tahu"}]},
           {"role": "assistant", "content": "**Tahu Goreng**" + app.FOOTER + "resep-dasar · 1.0 dtk"},
           {"role": "user", "content": "politik"},
           {"role": "assistant", "content": "Maaf, di luar topik." + app.FOOTER + "resep-dasar · 1.0 dtk"},
           {"role": "user", "content": "gagal"}, {"role": "assistant", "content": app.GAGAL + "server mati"}]
assert app.ke_pesan(riwayat, "lagi", "resep-dasar") == [{"role": "user", "content": "resep tahu"},
                                                        {"role": "assistant", "content": "**Tahu Goreng**"},
                                                        {"role": "user", "content": "lagi"}]
assert app.ke_pesan(riwayat, "lagi", "resep-finetuned") == [{"role": "user", "content": "lagi"}]
print("2. Riwayat chat: OK")

# 3. Uji 50 soal: skor benar, lembar skor terisi tanpa menghapus kolom model lain.
RESEP = "**Tahu**\n\nBahan:\n- tahu\n\nCara membuat:\n1. Goreng."
assert evaluasi.berulang(RESEP + "\n2. Tiriskan.\n3. Goreng.") and not evaluasi.berulang(RESEP)
assert evaluasi.bahan_lengkap("resep tahu", RESEP, RESEP) and not evaluasi.bahan_lengkap("resep tahu", RESEP, "- tempe")
with tempfile.TemporaryDirectory() as d:
    d = Path(d)
    (d / "evaluasi").mkdir()
    soal = [{"no": i, "id": f"id{i}", "tipe": t, "messages": [{}, {"content": q}]}
            for i, t, q in [(1, "cara_bikin", "tahu"), (2, "luar_topik", "politik")]]
    (d / "evaluasi" / "soal_uji.jsonl").write_text("\n".join(map(json.dumps, soal)), encoding="utf-8")
    (d / "evaluasi" / "lembar_skor_manual.csv").write_text(
        "no,pertanyaan,jawaban_model_dasar,jawaban_finetuned\n1,tahu,,\n2,politik,,\n", encoding="utf-8")
    asli = evaluasi.DATA_DIR, evaluasi.OUT_DIR, evaluasi.chat_once
    evaluasi.DATA_DIR, evaluasi.OUT_DIR = d, d / "out"
    (d / "out").mkdir()  # sisa hasil dari soal uji versi lama harus diabaikan
    (d / "out" / "jawaban_model_dasar.jsonl").write_text('{"no": 1, "jawaban": "lama"}', encoding="utf-8")
    (d / "out" / "lembar_skor_terisi.csv").write_text(
        "no,pertanyaan,jawaban_model_dasar,jawaban_finetuned\n1,soal lama,lama,lama\n", encoding="utf-8")
    assert "Belum ada hasil" in evaluasi.tabel_skor()
    evaluasi.chat_once = lambda model, pesan, opsi: ("Jawabannya 42.", 1.0, {"eval_count": 768, "done_reason": "length"})
    evaluasi.jalankan_soal_uji("model_dasar")
    assert "| Resep sesuai format | 0/1 | belum diuji |" in evaluasi.tabel_skor()
    evaluasi.chat_once = lambda model, pesan, opsi: (
        RESEP if pesan[1]["content"] == "tahu" else "Maaf, di luar topik.", 1.0, {"done_reason": "stop"})
    lembar = evaluasi.jalankan_soal_uji("finetuned")
    for harus in ["| Resep sesuai format | 0/1 | 1/1 |", "| Luar topik ditolak | 0/1 | 1/1 |",
                  "| Resep malah ditolak | 0/1 | 0/1 |", "| Terpotong di batas token | 2/2 | 0/2 |"]:
        assert harus in evaluasi.tabel_skor(), evaluasi.tabel_skor()
    with open(lembar, encoding="utf-8", newline="") as f:
        baris = list(csv.DictReader(f))
    assert [(b["pertanyaan"], b["jawaban_model_dasar"]) for b in baris] == [("tahu", "Jawabannya 42."),
                                                                            ("politik", "Jawabannya 42.")]
    assert baris[0]["jawaban_finetuned"] == RESEP
    evaluasi.DATA_DIR, evaluasi.OUT_DIR, evaluasi.chat_once = asli
print("3. Uji 50 soal dan skor: OK")

# 4. Bahan -> pilihan menu: paling banyak bahan cocok dulu, lalu yang disebut di nama menu, lalu yang paling disukai.
with tempfile.TemporaryDirectory() as d:
    (Path(d) / "processed").mkdir()
    with open(Path(d) / "processed" / "resep_bersih.csv", "w", encoding="utf-8", newline="") as f:
        csv.writer(f).writerows([["nama_menu", "bahan", "Loves"],
                                 ["Tempe Goreng", '["1 papan tempe", "3 butir kemiri"]', "999"],
                                 ["Stek Tempe", '["tempe", "telur", "kecap manis"]', "900"],
                                 ["Oseng Tempe Telur", '["tempe", "2 butir telor", "Kecap manis"]', "1"],
                                 ["Mie Ayam", '["mie", "ayam"]', "5"]])
    asli, app.DATA_DIR = app.DATA_DIR, Path(d)
    app.resep_bersih.cache_clear()
    assert app.cari_menu("Tempe, telur dan kecap") == [("Oseng Tempe Telur (3/3 bahan)", "Oseng Tempe Telur"),
                                                       ("Stek Tempe (3/3 bahan)", "Stek Tempe"),
                                                       ("Tempe Goreng (1/3 bahan)", "Tempe Goreng")]
    assert app.cari_menu("tempe telur") == app.cari_menu("tempe, telur"), "lupa koma tetap jalan"
    assert app.cari_menu("mi") == [("Mie Ayam (1/1 bahan)", "Mie Ayam")], "mi = mie, tetapi bukan bagian dari kemiri"
    assert len(app.cari_menu("tempe", 1)) == 1 and app.cari_menu("durian") == app.cari_menu(" , ") == []
    app.DATA_DIR = asli
    app.resep_bersih.cache_clear()
print("4. Opsi menu dari bahan: OK")

# 5. Kegagalan Ollama menjadi petunjuk di UI, bukan kotak "Error".
class OllamaPalsu(BaseHTTPRequestHandler):
    def do_POST(self):
        model = json.loads(self.rfile.read(int(self.headers["Content-Length"])))["model"]
        self.send_response(404 if model == "resep-finetuned" else 200)
        self.end_headers()
        self.wfile.write({"resep-finetuned": b'{"error":"not found"}', "putus": b'{"message":{"content":"Bah"}}\n',
                          "rusak": b'{"error":"out of memory"}\n'}[model])

    def log_message(self, *a):
        pass


server = HTTPServer(("127.0.0.1", 0), OllamaPalsu)
threading.Thread(target=server.serve_forever, daemon=True).start()
url_asli, klien.OLLAMA_URL = klien.OLLAMA_URL, f"http://127.0.0.1:{server.server_port}"
klien.MODELS["finetuned"], model_asli = "resep-finetuned", klien.MODELS["finetuned"]
for model, petunjuk in [("resep-finetuned", "ollama create resep-finetuned -f deploy/Modelfile.finetuned"),
                        ("putus", "terputus di tengah jawaban"), ("rusak", "out of memory")]:
    try:
        klien.chat_once(model, [])
        raise AssertionError(f"{model} seharusnya gagal")
    except klien.OllamaError as e:
        assert petunjuk in str(e), e
server.shutdown()
server.server_close()
assert list(app.tanya("chat", "finetuned", [{"role": "user", "content": "x"}]))[-1].startswith(
    app.GAGAL + "Tidak bisa terhubung ke Ollama")
klien.OLLAMA_URL, klien.MODELS["finetuned"] = url_asli, model_asli
print("5. Penanganan error: OK")

# 6. Model di laptop ini: kuantisasi, SYSTEM, dan prompt yang benar-benar dikirim sama dengan saat training.
from jinja2 import Environment  # noqa: E402  (ikut terpasang bersama Gradio)

system = (klien.ROOT / "data" / "final" / "system_prompt.txt").read_text(encoding="utf-8")
template = Environment(trim_blocks=True, lstrip_blocks=True).from_string(
    (klien.ROOT / "training/artifacts/handoff_config/chat_template_qwen25.jinja").read_text(encoding="utf-8"))
chat = [{"role": "user", "content": "Resep tahu dong."}, {"role": "assistant", "content": RESEP},
        {"role": "user", "content": "Kalau tempe?"}]
for model in klien.MODELS.values():
    try:
        rincian = klien.info(model)
    except klien.OllamaError as e:
        print(f"6. {model}: DILEWATI. {e}")
        continue
    assert rincian["details"]["quantization_level"] == "Q4_K_M", rincian["details"]
    assert md5(rincian["system"]) == MD5_TRAINING, "SYSTEM beda, ulangi ollama create"
    terpasang = {tuple(x.split(None, 1)) for x in rincian["parameters"].splitlines()}
    assert terpasang == PARAMETER, f"{model}: parameter beda dengan Modelfile, ulangi ollama create"
    with klien._kirim("/api/chat", {"model": model, "messages": chat, "stream": False, "_debug_render_only": True}, 120) as r:
        prompt = json.load(r).get("_debug_info", {}).get("rendered_template")
    harus = template.render(messages=[{"role": "system", "content": system}, *chat], add_generation_prompt=True)
    assert prompt == harus, f"Prompt beda dengan training:\n{prompt!r}\n{harus!r}"
    print(f"6. {model}: OK (Q4_K_M, SYSTEM dan prompt sama dengan training)")
