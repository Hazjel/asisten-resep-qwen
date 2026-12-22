from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path


def md5_text(text: str) -> str:
    return hashlib.md5(text.encode("utf-8")).hexdigest()


def load_jsonl(path: Path) -> list[dict]:
    rows: list[dict] = []
    with path.open("r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise ValueError(f"JSON tidak valid di {path.name} baris {line_no}: {exc}") from exc
    return rows


def extract_recipe_base_id(sample_id: str) -> str:
    if sample_id.endswith("-cara"):
        return sample_id[:-5]
    if sample_id.endswith("-bahan"):
        return sample_id[:-6]
    return sample_id


def check_messages_schema(
    rows: list[dict],
    expected_roles: tuple[str, ...],
    expected_system_prompt: str,
    split_name: str,
) -> dict:
    role_errors = 0
    empty_content = 0
    system_mismatch = 0
    tipe_counter: Counter[str] = Counter()

    for row in rows:
        tipe_counter[str(row.get("tipe", "unknown"))] += 1
        msgs = row.get("messages")
        if not isinstance(msgs, list):
            role_errors += 1
            continue
        roles = tuple(m.get("role") for m in msgs)
        if roles != expected_roles:
            role_errors += 1
        for m in msgs:
            content = m.get("content")
            if not isinstance(content, str) or not content.strip():
                empty_content += 1
        if msgs and msgs[0].get("role") == "system":
            if msgs[0].get("content") != expected_system_prompt:
                system_mismatch += 1

    return {
        "split": split_name,
        "rows": len(rows),
        "tipe_counts": dict(tipe_counter),
        "role_errors": role_errors,
        "empty_content": empty_content,
        "system_prompt_mismatch": system_mismatch,
    }


def main() -> None:
    default_repo = Path(__file__).resolve().parent.parent
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo-root", type=Path, default=default_repo)
    parser.add_argument("--output-json", type=Path, default=None)
    args = parser.parse_args()

    repo_root: Path = args.repo_root.resolve()
    data_final = repo_root / "data" / "final"
    data_eval = repo_root / "data" / "evaluasi"

    required_files = [
        data_final / "train.jsonl",
        data_final / "val.jsonl",
        data_final / "test.jsonl",
        data_final / "system_prompt.txt",
        data_final / "config_dataset.json",
        data_eval / "soal_uji.jsonl",
        data_eval / "soal_uji.csv",
        data_eval / "lembar_skor_manual.csv",
    ]
    missing = [str(p.relative_to(repo_root)) for p in required_files if not p.exists()]
    if missing:
        raise FileNotFoundError(f"File wajib belum tersedia: {missing}")

    system_prompt = (data_final / "system_prompt.txt").read_text(encoding="utf-8")
    actual_md5 = md5_text(system_prompt)
    config = json.loads((data_final / "config_dataset.json").read_text(encoding="utf-8"))
    expected_md5 = config.get("system_prompt_md5")

    train_rows = load_jsonl(data_final / "train.jsonl")
    val_rows = load_jsonl(data_final / "val.jsonl")
    test_rows = load_jsonl(data_final / "test.jsonl")
    soal_rows = load_jsonl(data_eval / "soal_uji.jsonl")

    checks = [
        check_messages_schema(train_rows, ("system", "user", "assistant"), system_prompt, "train"),
        check_messages_schema(val_rows, ("system", "user", "assistant"), system_prompt, "val"),
        check_messages_schema(test_rows, ("system", "user", "assistant"), system_prompt, "test"),
        check_messages_schema(soal_rows, ("system", "user"), system_prompt, "soal_uji"),
    ]

    train_ids = {r["id"] for r in train_rows}
    val_ids = {r["id"] for r in val_rows}
    test_ids = {r["id"] for r in test_rows}
    soal_ids = {r["id"] for r in soal_rows}

    train_recipe_ids = {extract_recipe_base_id(r["id"]) for r in train_rows if r.get("tipe") != "luar_topik"}
    val_recipe_ids = {extract_recipe_base_id(r["id"]) for r in val_rows if r.get("tipe") != "luar_topik"}
    test_recipe_ids = {extract_recipe_base_id(r["id"]) for r in test_rows if r.get("tipe") != "luar_topik"}
    soal_recipe_ids = {extract_recipe_base_id(r["id"]) for r in soal_rows if r.get("tipe") != "luar_topik"}

    leakage = {
        "train_vs_val_sample_id": len(train_ids & val_ids),
        "train_vs_test_sample_id": len(train_ids & test_ids),
        "train_vs_soal_uji_sample_id": len(train_ids & soal_ids),
        "train_vs_val_recipe_id": len(train_recipe_ids & val_recipe_ids),
        "train_vs_test_recipe_id": len(train_recipe_ids & test_recipe_ids),
        "train_vs_soal_uji_recipe_id": len(train_recipe_ids & soal_recipe_ids),
        "soal_uji_subset_of_test": soal_ids.issubset(test_ids),
    }

    luar_topik_train = checks[0]["tipe_counts"].get("luar_topik", 0)
    luar_topik_ratio = round(luar_topik_train / max(len(train_rows), 1) * 100.0, 3)

    report = {
        "repo_root": str(repo_root),
        "model_target": config.get("model"),
        "max_seq_length": config.get("max_seq_length"),
        "seed": config.get("seed"),
        "system_prompt_md5_actual": actual_md5,
        "system_prompt_md5_config": expected_md5,
        "system_prompt_md5_match": actual_md5 == expected_md5,
        "splits": checks,
        "leakage": leakage,
        "warnings": [],
    }

    if luar_topik_ratio < 1.0:
        report["warnings"].append(
            f"luar_topik_train={luar_topik_train}/{len(train_rows)} ({luar_topik_ratio}%)"
        )

    all_ok = (
        report["system_prompt_md5_match"]
        and all(
            c["role_errors"] == 0 and c["empty_content"] == 0 and c["system_prompt_mismatch"] == 0
            for c in checks
        )
        and leakage["train_vs_val_sample_id"] == 0
        and leakage["train_vs_test_sample_id"] == 0
        and leakage["train_vs_soal_uji_sample_id"] == 0
        and leakage["train_vs_val_recipe_id"] == 0
        and leakage["train_vs_test_recipe_id"] == 0
        and leakage["train_vs_soal_uji_recipe_id"] == 0
        and leakage["soal_uji_subset_of_test"]
    )
    report["status"] = "OK" if all_ok else "FAILED"

    print(json.dumps(report, indent=2, ensure_ascii=False))

    if args.output_json is not None:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        args.output_json.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    if not all_ok:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
