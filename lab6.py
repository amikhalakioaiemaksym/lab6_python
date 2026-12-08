"""Лабораторна робота №6. Варіант 16: аналіз кінопрокату (симуляція)."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

SEED = 16  # фіксоване зерно: при кожному запуску дані однакові
FILMS = 40
GENRES = ["Comedy", "Drama", "Action", "Thriller"]

FOLDER = Path(__file__).resolve().parent
CSV_FILE = FOLDER / "variant_16.csv"
BAR_PLOT = FOLDER / "variant_16_profit_by_genre.png"
SCATTER_PLOT = FOLDER / "variant_16_budget_vs_box_office.png"

PROFIT_COLOR = "#2a78d6"
LOSS_COLOR = "#e34948"


# ---------- Частина 1: генерація та збереження даних (NumPy) ----------

def generate_data() -> None:
    rng = np.random.default_rng(SEED)

    genre = rng.choice(GENRES, size=FILMS)
    budget = rng.uniform(10, 200, size=FILMS)
    # Коефіцієнт окупності: менше 1 — фільм збитковий, більше 1 — прибутковий
    multiplier = rng.lognormal(mean=0.2, sigma=0.6, size=FILMS)
    box_office = budget * multiplier

    df = pd.DataFrame({
        "genre": genre,
        "budget_millions": budget.round(2),
        "box_office_millions": box_office.round(2),
    })
    df.to_csv(CSV_FILE, index=False)


# ---------- Частина 2: читання та аналіз даних (Pandas) ----------

def analyze_data() -> tuple[pd.DataFrame, pd.Series]:
    df = pd.read_csv(CSV_FILE)
    df = df.dropna()  # очищення на випадок пропусків

    df["profit"] = df["box_office_millions"] - df["budget_millions"]
    df["is_profitable"] = df["profit"] > 0
    df["roi"] = df["profit"] / df["budget_millions"]

    mean_profit = (df.groupby("genre")["profit"]
                   .mean()
                   .sort_values(ascending=False))
    profitable_percent = df["is_profitable"].mean() * 100
    median_roi = (df.groupby("genre")["roi"]
                  .median()
                  .sort_values(ascending=False))

    print("Перші 5 рядків:")
    print(df.head().round(2).to_string(index=False))
    print("\nСередній прибуток за жанрами, млн:")
    print(mean_profit.round(2).to_string())
    print(f"\nВідсоток прибуткових фільмів: {profitable_percent:.1f}%")
    print("\nМедіанний ROI за жанрами, %:")
    print((median_roi * 100).round(1).to_string())

    return df, mean_profit


# ---------- Частина 3: візуалізація (Matplotlib) ----------

def plot_mean_profit(mean_profit: pd.Series) -> None:
    fig, ax = plt.subplots(figsize=(8, 5))
    colors = np.where(mean_profit > 0, PROFIT_COLOR, LOSS_COLOR)
    bars = ax.bar(mean_profit.index, mean_profit.values,
                  color=colors, width=0.6)
    ax.bar_label(bars, fmt="%.1f", padding=3)
    ax.axhline(0, color="black", linewidth=0.8)
    ax.margins(y=0.1)
    ax.set_title("Середній прибуток фільмів за жанрами (симуляція)")
    ax.set_xlabel("Жанр")
    ax.set_ylabel("Середній прибуток, млн")
    fig.tight_layout()
    fig.savefig(BAR_PLOT, dpi=150)


def plot_budget_vs_box_office(df: pd.DataFrame) -> None:
    fig, ax = plt.subplots(figsize=(8, 5))
    groups = [
        (True, "Прибуткові", PROFIT_COLOR, "o"),
        (False, "Збиткові", LOSS_COLOR, "X"),
    ]
    for flag, label, color, marker in groups:
        part = df[df["is_profitable"] == flag]
        ax.scatter(part["budget_millions"], part["box_office_millions"],
                   color=color, marker=marker, s=55, label=label)

    # Вище лінії збори перевищують бюджет, нижче — фільм збитковий
    limit = df["budget_millions"].max()
    ax.plot([0, limit], [0, limit], "--", color="gray",
            label="Збори = бюджет")

    ax.set_title("Касові збори залежно від бюджету (симуляція)")
    ax.set_xlabel("Бюджет, млн")
    ax.set_ylabel("Касові збори, млн")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(SCATTER_PLOT, dpi=150)


def main() -> None:
    generate_data()
    df, mean_profit = analyze_data()
    plot_mean_profit(mean_profit)
    plot_budget_vs_box_office(df)
    plt.show()


if __name__ == "__main__":
    main()
