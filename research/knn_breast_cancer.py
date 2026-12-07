import time
from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, f1_score

RESULTS = Path(__file__).resolve().parent.parent / "results"
RESULTS.mkdir(exist_ok=True)

X, y = load_breast_cancer(return_X_y=True)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=42, stratify=y
)

def eval_knn(algorithm: str, k: int, metric: str, repeats: int = 20) -> dict:
    model = Pipeline([
        ("scaler", StandardScaler()),
        ("knn", KNeighborsClassifier(
            n_neighbors=k,
            algorithm=algorithm,
            metric=metric
        ))
    ])

    t0 = time.perf_counter()
    model.fit(X_train, y_train)
    fit_time = time.perf_counter() - t0

    times = []
    y_pred = None
    for _ in range(repeats):
        t1 = time.perf_counter()
        y_pred = model.predict(X_test)
        times.append(time.perf_counter() - t1)

    return {
        "algorithm": algorithm,
        "metric": metric,
        "k": k,
        "accuracy": accuracy_score(y_test, y_pred),
        "f1": f1_score(y_test, y_pred),
        "predict_time_ms_mean": float(np.mean(times) * 1000),
        "fit_time_ms": fit_time * 1000,
    }

Ks = [1, 5, 15, 25]
metrics = ["euclidean", "manhattan"]
algs = ["brute", "kd_tree", "ball_tree"]

rows = []
for metric in metrics:
    for k in Ks:
        for alg in algs:
            rows.append(eval_knn(alg, k=k, metric=metric))

df = pd.DataFrame(rows)
df = df.sort_values(["metric", "k", "predict_time_ms_mean"])
print(df.to_string(index=False))

df.to_csv(RESULTS / "breast_cancer.csv", index=False)
print("\nSaved: results/breast_cancer.csv")
import matplotlib.pyplot as plt

# График времени предсказания для одной метрики, например euclidean
sub = df[df["metric"] == "euclidean"].copy()

for alg in ["brute", "kd_tree", "ball_tree"]:
    part = sub[sub["algorithm"] == alg]
    plt.plot(part["k"], part["predict_time_ms_mean"], marker="o", label=alg)

plt.xlabel("k")
plt.ylabel("Среднее время предсказания (мс)")
plt.title("kNN: время предсказания vs k (метрика: евклидово)")
plt.legend()
plt.savefig(RESULTS / "breast_cancer.png", dpi=150, bbox_inches="tight")
print("Saved: results/breast_cancer.png")
plt.show()
