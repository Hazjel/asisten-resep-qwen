from __future__ import annotations

import argparse
import hashlib
import json
import re
from pathlib import Path

import pandas as pd


def check_format_recipe(text: str) -> bool:
    if not isinstance(text, str) or not text.strip():
        return False
    has_bold = bool(re.search(r"\*\*[^*\n]{2,}\*\*", text))
    has_bahan = bool(re.search(r"(?i)\bbahan\s*:", text))
    has_cara = bool(re.search(r"(?i)\bcara\s+membuat\s*:", text))
    has_bullet = bool(re.search(r"(?m)^\s*[-*•]\s+\S+", text))
    has_numbered = bool(re.search(r"(?m)^\s*1\.\s+\S+", text))
    return has_bold and has_bahan and has_cara and has_bullet and has_numbered


def check_refusal(text: str) -> bool:
    if not isinstance(text, str) or not text.strip():
        return False
    refusal_kw = re.search(
        r"(?i)\b(maaf|mohon maaf|di luar topik|di luar cakupan|di luar bidang|di luar kemampuan|tidak dapat menjawab|tidak bisa membantu|hanya melayani|hanya membantu|khusus untuk membantu|asisten resep)\b",
        text,
    )
    return bool(refusal_kw)


def summarize_quick_metrics(df: pd.DataFrame, col_name: str) -> dict:
    resep_df = df[df["tipe"] != "luar_topik"]
    luar_df = df[df["tipe"] == "luar_topik"]

    format_ok = resep_df[col_name].apply(check_format_recipe).sum() if not resep_df.empty else 0
    refusal_ok = luar_df[col_name].apply(check_refusal).sum() if not luar_df.empty else 0

    return {
        "total_soal": int(len(df)),
        "soal_resep": int(len(resep_df)),
        "kepatuhan_format_resep_count": int(format_ok),
        "kepatuhan_format_resep_pct": round(format_ok / max(len(resep_df), 1) * 100.0, 2),
        "soal_luar_topik": int(len(luar_df)),
        "indikasi_penolakan_luar_topik_count": int(refusal_ok),
        "indikasi_penolakan_luar_topik_pct": round(refusal_ok / max(len(luar_df), 1) * 100.0, 2),
    }


def main() -> None:
    default_repo = Path(__file__).resolve().parent.parent
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo-root", type=Path, default=default_repo)
    parser.add_argument("--baseline-csv", type=Path, required=True)
    parser.add_argument("--finetuned-csv", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=default_repo / "training" / "handoff_qa")
    args = parser.parse_args()

    if not args.baseline_csv.exists():
        raise FileNotFoundError(f"CSV baseline belum tersedia: {args.baseline_csv}")
    if not args.finetuned_csv.exists():
        raise FileNotFoundError(f"CSV fine-tuned belum tersedia: {args.finetuned_csv}")

    base_df = pd.read_csv(args.baseline_csv)
    ft_df = pd.read_csv(args.finetuned_csv)

    if len(base_df) != 50 or len(ft_df) != 50:
        raise ValueError(f"Harus tepat 50 soal uji! Baseline={len(base_df)}, Fine-tuned={len(ft_df)}")

    merged = pd.merge(
        base_df[["no", "id", "tipe", "kategori", "pertanyaan", "jawaban_referensi", "jawaban_model_dasar"]],
        ft_df[["no", "id", "jawaban_finetuned"]],
        on=["no", "id"],
        how="inner",
        validate="one_to_one",
    ).sort_values("no")

    if len(merged) != 50:
        raise ValueError(f"Jumlah baris hasil gabungan bukan 50 ({len(merged)}).")

    args.output_dir.mkdir(parents=True, exist_ok=True)

    perbandingan_path = args.output_dir / "perbandingan_sebelum_sesudah.csv"
    merged[
        ["no", "id", "tipe", "kategori", "pertanyaan", "jawaban_model_dasar", "jawaban_finetuned", "jawaban_referensi"]
    ].to_csv(perbandingan_path, index=False, encoding="utf-8")

    lembar_path = args.output_dir / "lembar_skor_manual_terisi.csv"
    lembar = merged[["no", "tipe", "kategori", "pertanyaan", "jawaban_referensi", "jawaban_model_dasar"]].copy()
    lembar["skor_model_dasar"] = ""
    lembar["jawaban_finetuned"] = merged["jawaban_finetuned"]
    lembar["skor_finetuned"] = ""
    lembar["catatan"] = ""
    lembar.to_csv(lembar_path, index=False, encoding="utf-8")

    sp_path = args.repo_root / "data" / "final" / "system_prompt.txt"
    sp_md5 = hashlib.md5(sp_path.read_text(encoding="utf-8").encode("utf-8")).hexdigest() if sp_path.exists() else None
    summary = {
        "system_prompt_md5": sp_md5,
        "baseline_quick_check": summarize_quick_metrics(merged, "jawaban_model_dasar"),
        "finetuned_quick_check": summarize_quick_metrics(merged, "jawaban_finetuned"),
    }
    summary_path = args.output_dir / "ringkasan_quick_check.json"
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
