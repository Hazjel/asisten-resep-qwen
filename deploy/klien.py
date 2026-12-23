"""Konfigurasi dan klien Ollama yang dipakai app.py dan evaluasi.py (hanya pustaka standar)."""
import http.client
import json
import os
import time
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = Path(os.environ.get("RESEP_DATA_DIR", ROOT / "data"))
OUT_DIR = Path(os.environ.get("RESEP_OUT_DIR", ROOT / "outputs"))
_host = os.environ.get("OLLAMA_HOST") or "127.0.0.1:11434"
if "://" not in _host:
    _host = "http://" + _host + ("" if ":" in _host else ":11434")
OLLAMA_URL = _host.rstrip("/").replace("//0.0.0.0", "//127.0.0.1")  # 0.0.0.0 = alamat dengar, bukan tujuan
MODELS = {
    "model_dasar": os.environ.get("RESEP_MODEL_DASAR", "resep-dasar"),
    "finetuned": os.environ.get("RESEP_MODEL_FINETUNED", "resep-finetuned"),
}
MODELFILE = {"model_dasar": "deploy/Modelfile.dasar", "finetuned": "deploy/Modelfile.finetuned"}


class OllamaError(Exception):
    """Pesannya sudah berupa petunjuk untuk pengguna."""


def _kirim(path, isi, timeout):
    req = urllib.request.Request(OLLAMA_URL + path, json.dumps(isi).encode(), {"Content-Type": "application/json"})
    try:
        return urllib.request.urlopen(req, timeout=timeout)
    except urllib.error.HTTPError as e:
        detail = e.read().decode(errors="replace")
        if e.code == 404 and isi.get("model") in MODELS.values():
            model = isi["model"]
            kunci = next(k for k, v in MODELS.items() if v == model)
            raise OllamaError(f"Model `{model}` belum ada di Ollama. Jalankan dari folder repo: "
                              f"`ollama create {model} -f {MODELFILE[kunci]}`") from e
        raise OllamaError(f"Ollama menolak permintaan (HTTP {e.code}): {detail}") from e
    except OSError as e:  # URLError, koneksi ditolak, dan timeout
        raise OllamaError(f"Tidak bisa terhubung ke Ollama di {OLLAMA_URL}. "
                          f"Buka aplikasi Ollama atau jalankan `ollama serve`. ({e})") from e


def info(model):
    """Isi /api/show; OllamaError kalau model belum ada atau server mati."""
    with _kirim("/api/show", {"model": model}, 10) as r:
        return json.load(r)


def chat_stream(model, messages, options=None):
    """Yield (teks_sejauh_ini, statistik); statistik None sampai jawaban selesai."""
    teks, selesai = "", False
    try:
        with _kirim("/api/chat", {"model": model, "messages": messages, "stream": True,
                                  "options": options or {}}, 300) as r:
            for baris in filter(bytes.strip, r):
                part = json.loads(baris)
                if "error" in part:
                    raise OllamaError(f"Ollama error: {part['error']}")
                teks += part.get("message", {}).get("content", "")
                selesai = part.get("done", False)
                yield teks, (part if selesai else None)
    except (OSError, http.client.HTTPException) as e:
        raise OllamaError(f"Koneksi ke Ollama terputus di tengah jawaban. ({e})") from e
    if not selesai:
        raise OllamaError("Koneksi ke Ollama terputus di tengah jawaban.")


def chat_once(model, messages, options=None):
    """Return (teks, detik, statistik)."""
    teks, stats, t0 = "", {}, time.perf_counter()
    for teks, selesai in chat_stream(model, messages, options):
        stats = selesai or stats
    return teks, time.perf_counter() - t0, stats
