"""UI Gradio Asisten Resep Masakan Rumahan Indonesia (model lokal via Ollama).

Jalankan:  python deploy/app.py            (UI di http://127.0.0.1:7860)
Uji 50 soal tanpa UI:  python deploy/app.py --eval model_dasar
"""
import argparse
import csv
import json
import os
import time
import urllib.error
import urllib.request
from pathlib import Path

OLLAMA_URL = os.environ.get("OLLAMA_HOST", "http://127.0.0.1:11434").rstrip("/")
if not OLLAMA_URL.startswith("http"):
    OLLAMA_URL = "http://" + OLLAMA_URL
MODELS = {
    "model_dasar": os.environ.get("RESEP_MODEL_DASAR", "resep-dasar"),
    "finetuned": os.environ.get("RESEP_MODEL_FINETUNED", "resep-finetuned"),
}
DATA_DIR = Path(os.environ.get("RESEP_DATA_DIR", "data"))
OUT_DIR = Path(os.environ.get("RESEP_OUT_DIR", "outputs"))
# Dekoding untuk 50 soal uji: deterministik, setara sel evaluasi di prep_data.ipynb
# (do_sample=False, repetition_penalty=1.1, max_new_tokens=768). Dipakai sama untuk kedua model.
EVAL_OPTIONS = {"temperature": 0, "seed": 42, "repeat_penalty": 1.1, "num_predict": 768}
FOOTER = "\n\n---\n⏱ "
PERINGATAN = ("⚠️ **Takaran perkiraan.** Resep dibuat oleh model AI dari data Cookpad. "
              "Takaran, waktu masak, dan bahan bisa keliru. Cek ulang sebelum memasak.")


class OllamaError(Exception):
    pass


def chat_stream(model, messages, options=None):
    """Kirim chat ke Ollama, yield (teks_sejauh_ini, statistik_atau_None)."""
    body = json.dumps({"model": model, "messages": messages, "stream": True,
                       "options": options or {}}).encode()
    req = urllib.request.Request(f"{OLLAMA_URL}/api/chat", body, {"Content-Type": "application/json"})
    try:
        resp = urllib.request.urlopen(req, timeout=300)
    except urllib.error.HTTPError as e:
        detail = e.read().decode(errors="replace")
        if e.code == 404:
            raise OllamaError(f"Model `{model}` belum ada di Ollama. Buat dulu: "
                              f"`ollama create {model} -f deploy/Modelfile.<dasar|finetuned>` ({detail})") from e
        raise OllamaError(f"Ollama menolak permintaan (HTTP {e.code}): {detail}") from e
    except (urllib.error.URLError, ConnectionError) as e:
        raise OllamaError(f"Tidak bisa terhubung ke Ollama di {OLLAMA_URL}. "
                          f"Jalankan aplikasi Ollama atau `ollama serve`. ({e})") from e
    text = ""
    with resp:
        for line in resp:
            if not line.strip():
                continue
            part = json.loads(line)
            if "error" in part:
                raise OllamaError(f"Ollama error: {part['error']}")
            text += part.get("message", {}).get("content", "")
            yield text, (part if part.get("done") else None)


def chat_once(model, messages, options=None):
    text, stats, t0 = "", {}, time.perf_counter()
    for text, done in chat_stream(model, messages, options):
        stats = done or stats
    return text, time.perf_counter() - t0, stats


def stat_line(detik, stats):
    n = stats.get("eval_count", 0)
    dur = stats.get("eval_duration", 0) / 1e9
    tps = f" · {n / dur:.1f} token/dtk" if dur else ""
    return f"{detik:.1f} dtk · {n} token{tps}"


def to_messages(history, message):
    """Riwayat Gradio (konten str atau list blok) -> pesan Ollama, tanpa footer statistik."""
    msgs = []
    for h in history:
        c = h["content"]
        if isinstance(c, list):
            c = "".join(b.get("text", "") for b in c if isinstance(b, dict))
        msgs.append({"role": h["role"], "content": str(c).split(FOOTER)[0]})
    return msgs + [{"role": "user", "content": message}]


def log_respons(tab, model, pertanyaan, detik, stats):
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    path = OUT_DIR / "log_respons.csv"
    baru = not path.exists()
    with open(path, "a", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        if baru:
            w.writerow(["waktu", "tab", "model", "pertanyaan", "detik", "token_keluar", "token_per_detik"])
        n, dur = stats.get("eval_count", 0), stats.get("eval_duration", 0) / 1e9
        w.writerow([time.strftime("%Y-%m-%d %H:%M:%S"), tab, model, pertanyaan,
                    f"{detik:.2f}", n, f"{n / dur:.1f}" if dur else ""])


def jalankan_soal_uji(kunci, progress=lambda i, n: None):
    """Jawab 50 soal uji dengan satu model, tulis ke OUT_DIR. Return (path_jsonl, path_csv, ringkasan)."""
    model = MODELS[kunci]
    soal_path = DATA_DIR / "evaluasi" / "soal_uji.jsonl"
    lembar_path = DATA_DIR / "evaluasi" / "lembar_skor_manual.csv"
    soal = [json.loads(x) for x in open(soal_path, encoding="utf-8") if x.strip()]
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out_jsonl = OUT_DIR / f"jawaban_{kunci}.jsonl"
    jawaban, total = {}, 0.0
    with open(out_jsonl, "w", encoding="utf-8") as f:
        for i, s in enumerate(soal):
            progress(i, len(soal))
            teks, detik, stats = chat_once(model, s["messages"], EVAL_OPTIONS)
            total += detik
            jawaban[int(s["no"])] = teks
            # Format {"no", "jawaban"} dibaca sel evaluasi prep_data.ipynb; kolom lain tambahan.
            f.write(json.dumps({"no": s["no"], "jawaban": teks, "model": model, "detik": round(detik, 2),
                                "token_keluar": stats.get("eval_count")}, ensure_ascii=False) + "\n")
    # Lembar skor: isi kolom jawaban model ini, pertahankan kolom yang sudah terisi sebelumnya.
    out_csv = OUT_DIR / "lembar_skor_terisi.csv"
    sumber = out_csv if out_csv.exists() else lembar_path
    with open(sumber, encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    kolom = f"jawaban_{kunci}"
    for r in rows:
        r[kolom] = jawaban.get(int(r["no"]), "")
    with open(out_csv, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    return out_jsonl, out_csv, f"{len(soal)} soal, {model}, total {total:.0f} dtk (rata-rata {total / len(soal):.1f} dtk/soal)"


def build_ui():
    import gradio as gr

    def _chat(message, history, model):
        t0, text, stats = time.perf_counter(), "", {}
        try:
            for text, done in chat_stream(model, to_messages(history, message)):
                stats = done or stats
                yield text
        except OllamaError as e:
            yield f"❌ {e}"
            return
        detik = time.perf_counter() - t0
        log_respons("chat", model, message, detik, stats)
        yield text + FOOTER + f"{model} · {stat_line(detik, stats)}"

    def chat_fn(message, history, kunci):  # harus fungsi generator agar Gradio streaming
        yield from _chat(message, history, MODELS[kunci])

    def banding_fn(pertanyaan):
        hasil = ["", ""]
        for i, kunci in enumerate(["model_dasar", "finetuned"]):
            model, t0, stats = MODELS[kunci], time.perf_counter(), {}
            try:
                for teks, done in chat_stream(model, [{"role": "user", "content": pertanyaan}]):
                    stats = done or stats
                    hasil[i] = teks
                    yield hasil[0], hasil[1]
                detik = time.perf_counter() - t0
                log_respons("perbandingan", model, pertanyaan, detik, stats)
                hasil[i] += FOOTER + stat_line(detik, stats)
            except OllamaError as e:
                hasil[i] = f"❌ {e}"
            yield hasil[0], hasil[1]

    def uji_fn(kunci, progress=gr.Progress()):
        try:
            j, c, ringkas = jalankan_soal_uji(kunci, lambda i, n: progress(i / n, desc=f"Soal {i + 1}/{n}"))
        except (OllamaError, FileNotFoundError) as e:
            return f"❌ {e}", None
        return f"✅ {ringkas}\n\nJawaban: `{j}`\n\nLembar skor: `{c}`", str(c)

    contoh = ["Gimana cara bikin ayam bakar kecap?", "Aku punya tempe sama telur, bisa masak apa?",
              "Resep rendang sapi dong.", "Siapa presiden Indonesia?"]
    with gr.Blocks(title="Asisten Resep Masakan Rumahan Indonesia") as demo:
        gr.Markdown("# 🍳 Asisten Resep Masakan Rumahan Indonesia\nQwen2.5-1.5B-Instruct + QLoRA, berjalan lokal lewat Ollama.")
        gr.Markdown(PERINGATAN)
        with gr.Tab("Chat"):
            pilihan_model = gr.Radio([("Fine-tuned", "finetuned"), ("Model dasar", "model_dasar")],
                                     value="finetuned", label="Model")
            gr.ChatInterface(chat_fn, additional_inputs=[pilihan_model],
                             examples=[[c, "finetuned"] for c in contoh])
        with gr.Tab("Perbandingan"):
            gr.Markdown(f"Pertanyaan yang sama dikirim ke `{MODELS['model_dasar']}` lalu `{MODELS['finetuned']}`. "
                        "Kedua model memakai kuantisasi Q4_K_M, SYSTEM prompt, dan parameter yang sama.")
            q = gr.Textbox(label="Pertanyaan", placeholder=contoh[1])
            btn = gr.Button("Bandingkan", variant="primary")
            with gr.Row():
                with gr.Column():
                    gr.Markdown(f"### Sebelum fine-tuning (`{MODELS['model_dasar']}`)")
                    kiri = gr.Markdown(container=True)
                with gr.Column():
                    gr.Markdown(f"### Sesudah fine-tuning (`{MODELS['finetuned']}`)")
                    kanan = gr.Markdown(container=True)
            gr.Examples(contoh, q)
            btn.click(banding_fn, q, [kiri, kanan])
            q.submit(banding_fn, q, [kiri, kanan])
        with gr.Tab("Uji 50 soal"):
            gr.Markdown(f"Menjawab `{DATA_DIR / 'evaluasi' / 'soal_uji.jsonl'}` dengan dekoding deterministik "
                        f"`{EVAL_OPTIONS}`. Hasil ditulis ke `{OUT_DIR}/` (file Drive tidak diubah).")
            kunci = gr.Radio([("Model dasar", "model_dasar"), ("Fine-tuned", "finetuned")], value="model_dasar",
                             label="Model")
            jalan = gr.Button("Jalankan 50 soal", variant="primary")
            status = gr.Markdown()
            berkas = gr.File(label="Lembar skor terisi")
            jalan.click(uji_fn, kunci, [status, berkas])
    return demo


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--eval", choices=list(MODELS), help="jawab 50 soal uji tanpa UI")
    ap.add_argument("--port", type=int, default=7860)
    a = ap.parse_args()
    if a.eval:
        print(jalankan_soal_uji(a.eval, lambda i, n: print(f"soal {i + 1}/{n}", flush=True))[2])
    else:
        build_ui().launch(server_name="127.0.0.1", server_port=a.port)
