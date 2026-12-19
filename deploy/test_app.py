"""Cek cepat tanpa Ollama:  python deploy/test_app.py"""
import csv
import hashlib
import json
import re
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
import app  # noqa: E402

MD5_TRAINING = "25ea8b10828b4154d62bd787a01c644b"  # system_prompt_md5 di data/final/config_dataset.json

# 1. SYSTEM di kedua Modelfile identik dengan data training.
for name in ["Modelfile.dasar", "Modelfile.finetuned"]:
    sys_txt = re.search(r'^SYSTEM """(.*?)"""', (HERE / name).read_text(encoding="utf-8"), re.S | re.M).group(1)
    assert hashlib.md5(sys_txt.encode()).hexdigest() == MD5_TRAINING, name

# 2. Riwayat Gradio 5 (str) dan 6 (list blok) -> pesan Ollama, footer statistik dibuang.
hist = [{"role": "user", "content": [{"type": "text", "text": "resep tahu"}]},
        {"role": "assistant", "content": "**Tahu Goreng**" + app.FOOTER + "1.0 dtk"}]
assert app.to_messages(hist, "lagi") == [
    {"role": "user", "content": "resep tahu"},
    {"role": "assistant", "content": "**Tahu Goreng**"},
    {"role": "user", "content": "lagi"}]

# 3. Uji 50 soal: jawaban per nomor, lembar skor diisi tanpa menghapus kolom model lain.
with tempfile.TemporaryDirectory() as d:
    d = Path(d)
    (d / "evaluasi").mkdir()
    soal = [{"no": i, "messages": [{"role": "user", "content": f"q{i}"}]} for i in (1, 2)]
    (d / "evaluasi" / "soal_uji.jsonl").write_text("\n".join(json.dumps(s) for s in soal), encoding="utf-8")
    with open(d / "evaluasi" / "lembar_skor_manual.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["no", "pertanyaan", "jawaban_model_dasar", "jawaban_finetuned"])
        w.writerows([[1, "q1", "", ""], [2, "q2", "", ""]])
    app.DATA_DIR, app.OUT_DIR = d, d / "out"
    app.chat_once = lambda model, msgs, opt: (f"{model}:{msgs[-1]['content']}", 0.5, {"eval_count": 3})
    app.jalankan_soal_uji("model_dasar")
    app.jalankan_soal_uji("finetuned")
    rows = list(csv.DictReader(open(d / "out" / "lembar_skor_terisi.csv", encoding="utf-8")))
    assert [r["jawaban_model_dasar"] for r in rows] == ["resep-dasar:q1", "resep-dasar:q2"], rows
    assert rows[1]["jawaban_finetuned"] == "resep-finetuned:q2", rows
    j = [json.loads(x) for x in open(d / "out" / "jawaban_finetuned.jsonl", encoding="utf-8")]
    assert j[0]["no"] == 1 and j[0]["jawaban"] == "resep-finetuned:q1"

print("OK: SYSTEM md5 cocok, riwayat chat, lembar skor")
