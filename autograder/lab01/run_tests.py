#!/usr/bin/env python3
"""
Gradescope autograder for Lab 1 (Vectors, Matrices & Tensors).

Executes the student's notebook robustly (each code cell in try/except, IPython
magics and shell/`!pip` lines stripped), then runs HIDDEN tests against the
resulting namespace. Where possible, tests recompute the expected answer or probe
a function on fresh random inputs, so hard-coding the visible self-check values
does not pass.

Local use:   python run_tests.py /path/to/folder_with_notebook
Gradescope:  reads /autograder/submission, writes /autograder/results/results.json
"""
import matplotlib
matplotlib.use("Agg")

import os, sys, glob, json
import numpy as np
import nbformat
import minitransformer as mt


# ---------------------------------------------------------------- namespace
def load_namespace(nb_path):
    nb = nbformat.read(nb_path, as_version=4)
    ns = {}
    for cell in nb.cells:
        if cell.cell_type != "code":
            continue
        src = "\n".join(
            ln for ln in cell.source.splitlines()
            if not ln.strip().startswith(("!", "%", "get_ipython"))
        )
        try:
            exec(src, ns)
        except Exception:
            pass          # keep going -> maximum partial credit
    return ns


def approx(a, b, tol=1e-6):
    return np.allclose(np.asarray(a, dtype=float), np.asarray(b, dtype=float), atol=tol)


# ---------------------------------------------------------------- tests
TESTS = []
def test(name, pts):
    def deco(fn):
        TESTS.append((name, pts, fn)); return fn
    return deco


@test("Part 1 — vector ops & dot product", 14)
def t1(ns):
    x, y = ns.get("x"), ns.get("y")
    assert x is not None and y is not None, "x and y must be defined"
    x, y = np.asarray(x), np.asarray(y)
    assert approx(ns["s"], x + y), "s should be the entrywise sum x + y"
    assert approx(ns["t"], 3 * x), "t should be 3 * x"
    assert int(ns["d"]) == int(x @ y), "d should be the dot product x @ y"
    return "vector addition, scalar multiple, and dot product all correct"


@test("Part 2 — matrix indexing & transpose", 14)
def t2(ns):
    A = np.asarray(ns.get("A"))
    assert tuple(ns.get("shp")) == (3, 3), "shp should be (3, 3)"
    assert approx(ns["At"], A.T), "At should be A transposed"
    assert approx(ns["row2"], A[1, :]), "row2 should be A[1, :] (0-indexed 2nd row)"
    assert approx(ns["col3"], A[:, 2]), "col3 should be A[:, 2] (0-indexed 3rd column)"
    return "shape, transpose, row and column slicing all correct"


@test("Part 3 — green channel slice", 12)
def t3(ns):
    g = np.asarray(ns.get("green"))
    img = mt.load_sample_image()
    assert g.shape == img.shape[:2], "green should be an H x W matrix"
    assert approx(g, img[:, :, 1]), "green must be channel index 1 (0-indexed: R=0, G=1, B=2)"
    return "green channel correctly sliced"


@test("Part 4 — grayscale via dot product", 14)
def t4(ns):
    gray = np.asarray(ns.get("gray"))
    img = mt.load_sample_image()
    w = np.array([0.2989, 0.5870, 0.1140])
    assert gray.shape == img.shape[:2], "gray should be H x W (channels collapsed)"
    assert approx(gray, img @ w, tol=1e-4), "gray should be the channel dot product img @ weights"
    return "grayscale computed as the channel dot product"


@test("Part 5 — cosine similarity function (fresh random inputs)", 22)
def t5(ns):
    f = ns.get("cos_sim")
    assert callable(f), "cos_sim must be defined as a function"
    rng = np.random.default_rng(20240517)
    for _ in range(5):
        a, b = rng.standard_normal(7), rng.standard_normal(7)
        ref = (a @ b) / (np.linalg.norm(a) * np.linalg.norm(b))
        assert approx(f(a, b), ref), "cos_sim is wrong on random inputs"
    assert approx(f(np.array([1., 2., 3.]), np.array([1., 2., 3.])), 1.0), \
        "cos_sim of a vector with itself must be 1"
    assert approx(f(np.array([1., 0.]), np.array([0., 1.])), 0.0), \
        "orthogonal vectors must give 0"
    return "cos_sim matches the reference on fresh random and edge-case inputs"


@test("Part 5 — similarity matrix structure", 10)
def t6(ns):
    S = np.asarray(ns.get("S"))
    assert S.shape == (6, 6), "S should be 6 x 6"
    assert approx(np.diag(S), np.ones(6)), "the diagonal should be all 1"
    assert approx(S, S.T), "cosine similarity is symmetric, so S == S.T"
    assert S[0, 1] > 0.8 and S[0, 3] < 0.3, "the animal/vehicle cluster structure is missing"
    return "similarity matrix has the correct clustered structure"


@test("Part 6 — linear layer on a sequence", 14)
def t7(ns):
    Y = np.asarray(ns.get("Y"))
    X = np.asarray(ns.get("X"))
    W = np.asarray(ns.get("W"))
    assert Y.shape == (3, 4), "Y should have shape (3, 4)"
    assert approx(Y, X @ W), "Y should be the matrix product X @ W"
    return "linear layer Y = X @ W correct"


# ---------------------------------------------------------------- run
def main():
    sub = sys.argv[1] if len(sys.argv) > 1 else "/autograder/submission"
    nbs = sorted(glob.glob(os.path.join(sub, "*.ipynb")))
    results = []
    if not nbs:
        results.append({"name": "Submission", "score": 0, "max_score": 100,
                        "output": "No .ipynb notebook found in the submission.",
                        "visibility": "visible"})
        ns = {}
    else:
        ns = load_namespace(nbs[0])
        for name, pts, fn in TESTS:
            try:
                msg = fn(ns)
                results.append({"name": name, "score": pts, "max_score": pts,
                                "output": msg or "Passed", "visibility": "visible"})
            except Exception as e:
                results.append({"name": name, "score": 0, "max_score": pts,
                                "output": f"{type(e).__name__}: {e}", "visibility": "visible"})

    total = sum(r["score"] for r in results)
    out = {"score": total, "tests": results,
           "visibility": "visible", "stdout_visibility": "hidden"}

    if os.path.isdir("/autograder"):
        os.makedirs("/autograder/results", exist_ok=True)
        path = "/autograder/results/results.json"
    else:
        path = "results_local.json"
    with open(path, "w") as f:
        json.dump(out, f, indent=2)
    print(f"wrote {path}  |  score {total}/100")


if __name__ == "__main__":
    main()
