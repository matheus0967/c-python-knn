# c-python-knn

A **k-nearest neighbours (k-NN) classifier** with the heavy work in **C11**
and a friendly **Python** API on top, connected through `ctypes`.

Python validates input and offers a scikit-learn-style interface; the C core
computes distances, sorts neighbours and runs the majority vote. No ML
libraries, no dependencies beyond a C compiler and Python 3.

## Why C + Python?

This project shows the pattern real ML libraries use: a fast native core
with a productive Python layer. The benchmark in `examples/demo.py` compares
both implementations of the same algorithm on 3,000 predictions:

```text
C core accuracy on 150 test points: 100.0%
C and Python agree on 3000/3000 predictions
C core:      0.167s
Pure Python: 0.541s
Speedup: 3.2x
```

An honest detail: the first version rebuilt the C arrays on every prediction
and was *slower* than pure Python (0.7x). Caching the marshalled training
data in `fit()` fixed that — measuring beats assuming.

## Quick start

```bash
python build.py          # compile the C core (gcc/clang)
python examples/demo.py  # accuracy + C vs Python benchmark
```

```python
import sys
sys.path.insert(0, "python")
from cknn import KNNClassifier

clf = KNNClassifier(k=3).fit([[0, 0], [0, 1], [10, 10], [10, 11]], [0, 0, 1, 1])
clf.predict([[0.2, 0.1], [10.4, 10.2]])   # -> [0, 1]
clf.score([[0, 0], [10, 10]], [0, 1])     # -> 1.0
```

On Windows, run the same commands in PowerShell (`python build.py`, then
`python examples\demo.py`); you need gcc or clang on PATH.

## How it works

| Layer | File | Responsibility |
|---|---|---|
| C core | `src/cknn.c`, `include/cknn.h` | Euclidean distances, neighbour sort, majority vote, input validation |
| Python API | `python/cknn.py` | `fit` / `predict` / `score`, ctypes bridge, friendly errors |
| Build | `build.py` | Compiles the shared library for Linux/macOS/Windows |
| Demo | `examples/demo.py` | Synthetic 3-class data, accuracy, C vs Python benchmark |

Safety details worth noticing:

- NaN and infinite values are rejected in **both** layers — in C, NaN
  comparisons are always false, so a naive range check would silently
  accept them and poison every distance.
- Ties are deterministic: equal distances keep training order, and a tied
  vote goes to the label with the closest neighbour.
- `k` larger than the training set, wrong feature counts and predicting
  before `fit()` all raise clear Python errors instead of crashing.

## Tests

```bash
python -m unittest discover -s tests   # 6 Python tests (builds the C core)
make test                              # 8 C tests, -Wall -Wextra -Wpedantic -Werror
```

## Author

Matheus Garcia — AI student at FIAP, Systems Development at ETEC.
More projects: [github.com/matheus0967](https://github.com/matheus0967)
