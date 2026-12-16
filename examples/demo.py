"""Demo: classify synthetic points with the C core, then benchmark it
against a pure-Python implementation of the same algorithm."""
import math
import random
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python"))
from cknn import KNNClassifier  # noqa: E402


def make_data(n_per_class=200, seed=42):
    rng = random.Random(seed)
    X, y = [], []
    for label, (cx, cy) in enumerate([(0, 0), (6, 6), (0, 8)]):
        for _ in range(n_per_class):
            X.append([rng.gauss(cx, 1.2), rng.gauss(cy, 1.2)])
            y.append(label)
    return X, y


def python_predict(X, y, query, k):
    distances = sorted(
        (math.dist(row, query), label) for row, label in zip(X, y)
    )
    votes = {}
    for _, label in distances[:k]:
        votes[label] = votes.get(label, 0) + 1
    return max(votes, key=votes.get)


def main():
    X, y = make_data()
    X_train, y_train = X[:450], y[:450]
    X_test, y_test = X[450:], y[450:]

    clf = KNNClassifier(k=5).fit(X_train, y_train)
    print(f"C core accuracy on {len(X_test)} test points: "
          f"{clf.score(X_test, y_test):.1%}")

    queries = X_test * 20  # 3000 predictions for the benchmark
    start = time.perf_counter()
    c_predictions = clf.predict(queries)
    c_time = time.perf_counter() - start

    start = time.perf_counter()
    py_predictions = [python_predict(X_train, y_train, q, 5) for q in queries]
    py_time = time.perf_counter() - start

    agree = sum(1 for a, b in zip(c_predictions, py_predictions) if a == b)
    print(f"C and Python agree on {agree}/{len(queries)} predictions")
    print(f"C core:      {c_time:.3f}s")
    print(f"Pure Python: {py_time:.3f}s")
    if c_time > 0:
        print(f"Speedup: {py_time / c_time:.1f}x")


if __name__ == "__main__":
    main()
