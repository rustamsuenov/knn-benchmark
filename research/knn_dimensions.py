"""Как размерность и объём данных влияют на скорость поиска соседей.

Данные синтетические: точки равномерно распределены в единичном кубе.
Все методы точные, поэтому расстояния до соседей должны совпадать;
скрипт это проверяет и останавливается при расхождении.
"""
import argparse
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.neighbors import NearestNeighbors
from threadpoolctl import threadpool_limits

ALGORITHMS = ["brute", "kd_tree", "ball_tree"]
RESULTS = Path(__file__).resolve().parent.parent / "results"


def measure(n, d, queries=500, k=5, repeats=7, seed=42):
    """Время построения и поиска для каждого метода на одних и тех же данных."""
    rng = np.random.default_rng(seed)
    X = rng.random((n, d))
    Q = rng.random((queries, d))

    rows, reference = [], None
    # Один поток для всех: иначе brute получает преимущество за счёт
    # параллельных вычислений, а деревья работают в одном потоке.
    with threadpool_limits(limits=1):
        for algorithm in ALGORITHMS:
            model = NearestNeighbors(n_neighbors=k, algorithm=algorithm, n_jobs=1)
            t0 = time.perf_counter()
            model.fit(X)
            fit_ms = (time.perf_counter() - t0) * 1000

            model.kneighbors(Q)  # прогрев, в замер не входит
            times = []
            for _ in range(repeats):
                t0 = time.perf_counter()
                distances, _ = model.kneighbors(Q)
                times.append((time.perf_counter() - t0) * 1000)

            if reference is None:
                reference = distances
            elif not np.allclose(distances, reference, atol=1e-6):
                raise RuntimeError(f"{algorithm}: расстояния не совпали с brute")

            rows.append({
                "n": n, "d": d, "algorithm": algorithm,
                "fit_ms": fit_ms,
                "query_ms_median": float(np.median(times)),
                "query_ms_min": min(times),
                "query_ms_max": max(times),
            })
    return rows


def plot(df, x, title, xlabel, path):
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for algorithm, marker in zip(ALGORITHMS, "osD"):
        part = df[df["algorithm"] == algorithm]
        ax.plot(part[x], part["query_ms_median"], marker=marker, label=algorithm)
    ax.set_xscale("log", base=2 if x == "d" else 10)
    ax.set_yscale("log")
    if x == "d":
        ticks = sorted(df["d"].unique())
        ax.set_xticks(ticks, [str(t) for t in ticks])
    ax.set(xlabel=xlabel, ylabel="Время поиска для 500 запросов, мс", title=title)
    ax.grid(alpha=0.3)
    ax.legend()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=RESULTS)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)

    by_d = pd.DataFrame(
        row for d in [2, 4, 8, 12, 16, 32, 64] for row in measure(20_000, d)
    )
    by_n = pd.DataFrame(
        row for n in [1_000, 3_000, 10_000, 30_000, 100_000] for row in measure(n, 4)
    )
    by_d.to_csv(args.output / "dimensions.csv", index=False, float_format="%.3f")
    by_n.to_csv(args.output / "sizes.csv", index=False, float_format="%.3f")
    plot(by_d, "d", "Влияние размерности (n = 20 000, k = 5)", "Размерность d",
         args.output / "dimensions.png")
    plot(by_n, "n", "Влияние объёма данных (d = 4, k = 5)", "Число точек n",
         args.output / "sizes.png")

    for name, df, x in [("Размерность", by_d, "d"), ("Объём", by_n, "n")]:
        print(f"\n{name}, медиана времени поиска, мс")
        print(df.pivot(index=x, columns="algorithm", values="query_ms_median")[ALGORITHMS].round(1))


if __name__ == "__main__":
    main()
