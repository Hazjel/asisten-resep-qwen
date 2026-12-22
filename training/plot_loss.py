from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


def plot_loss_curve(log_csv: Path, output_png: Path, title: str) -> None:
    if not log_csv.exists():
        raise FileNotFoundError(f"File log CSV tidak ditemukan: {log_csv}")

    df = pd.read_csv(log_csv)
    if "step" not in df.columns:
        raise ValueError("Kolom 'step' wajib ada di CSV log training.")

    train_df = df.dropna(subset=["train_loss"]) if "train_loss" in df.columns else pd.DataFrame()
    eval_df = df.dropna(subset=["eval_loss"]) if "eval_loss" in df.columns else pd.DataFrame()

    if train_df.empty and eval_df.empty:
        raise ValueError("Tidak ada data train_loss maupun eval_loss yang dapat diplot.")

    plt.figure(figsize=(9, 5), dpi=180)
    if not train_df.empty:
        plt.plot(
            train_df["step"],
            train_df["train_loss"],
            label="Training Loss",
            color="#2563eb",
            linewidth=1.8,
            alpha=0.85,
        )
    if not eval_df.empty:
        plt.plot(
            eval_df["step"],
            eval_df["eval_loss"],
            label="Validation Loss",
            color="#dc2626",
            linewidth=2.2,
            marker="o",
            markersize=5,
        )
        best_idx = eval_df["eval_loss"].idxmin()
        best_step = eval_df.loc[best_idx, "step"]
        best_val = eval_df.loc[best_idx, "eval_loss"]
        max_step = float(df["step"].max())
        near_right = best_step >= max_step * 0.72
        xytext = (-155, 22) if near_right else (12, 16)
        plt.scatter([best_step], [best_val], color="#16a34a", zorder=5, s=65)
        plt.annotate(
            f"Best Val: {best_val:.4f} (step {int(best_step)})",
            xy=(best_step, best_val),
            xytext=xytext,
            textcoords="offset points",
            fontsize=9,
            bbox={"boxstyle": "round,pad=0.3", "fc": "#f0fdf4", "ec": "#16a34a"},
            arrowprops={"arrowstyle": "->", "color": "#16a34a", "lw": 1.2},
        )

    plt.title(title, fontsize=12, fontweight="bold")
    plt.xlabel("Step", fontsize=10)
    plt.ylabel("Loss", fontsize=10)
    plt.grid(True, linestyle="--", alpha=0.35)
    plt.legend(frameon=True)
    plt.tight_layout()

    output_png.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_png, dpi=180)
    plt.close()
    print(f"Saved: {output_png}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--log-csv", type=Path, required=True)
    parser.add_argument("--output-png", type=Path, required=True)
    parser.add_argument(
        "--title",
        type=str,
        default="Kurva Training & Validation Loss - Qwen 2.5 1.5B Instruct (QLoRA)",
    )
    args = parser.parse_args()
    plot_loss_curve(args.log_csv, args.output_png, args.title)


if __name__ == "__main__":
    main()
