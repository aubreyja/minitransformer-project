#!/usr/bin/env python3
"""Gradescope autograder for Lab 3 (Systems of Linear Equations).
Hidden tests recompute from deterministic helpers and probe classify() on fresh
systems, so hard-coding the visible values does not pass."""
import matplotlib
matplotlib.use("Agg")
import os, sys, glob, json
import numpy as np
import nbformat
import minitransformer as mt


def load_namespace(nb_path):
    nb = nbformat.read(nb_path, as_version=4)
    ns = {}
    for cell in nb.cells:
        if cell.cell_type != "code":
            continue
        src = "\n".join(ln for ln in cell.source.splitlines()
                        if not ln.strip().startswith(("!", "%", "get_ipython")))
        try:
            exec(src, ns)
        except Exception:
            pass
    return ns


def approx(a, b, tol=1e-6):
    return np.allclose(np.asarray(a, dtype=float), np.asarray(b, dtype=float), atol=tol)


TESTS = []
def test(name, pts):
    def deco(fn):
        TESTS.append((name, pts, fn)); return fn
    return deco


@test("Part 1 — solve a square system", 20)
def t1(ns):
    A, b = mt.sample_system("unique")
    x = np.asarray(ns.get("x"))
    assert x.shape == (3,), "x should have 3 entries"
    assert approx(x, [2, 3, -1]), "the unique solution is (2, 3, -1)"
    assert approx(A @ x, b), "A @ x should equal b"
    return "square system solved and verified"


@test("Part 2 — classify() on the three cases + fresh systems", 35)
def t2(ns):
    f = ns.get("classify")
    assert callable(f), "classify must be defined as a function"
    assert f(*mt.sample_system("unique")) == "unique", "unique case misclassified"
    assert f(*mt.sample_system("infinite")) == "infinite", "infinite case misclassified"
    assert f(*mt.sample_system("inconsistent")) == "inconsistent", "inconsistent case misclassified"
    # fresh, unseen systems (anti-hard-coding)
    rng = np.random.default_rng(99)
    A = rng.standard_normal((4, 4))                      # invertible w.p. 1
    assert f(A, rng.standard_normal(4)) == "unique", "random invertible system should be 'unique'"
    Ad = np.array([[1., 2.], [2., 4.]])
    assert f(Ad, np.array([1., 2.])) == "infinite", "rank-deficient consistent system -> 'infinite'"
    assert f(Ad, np.array([1., 3.])) == "inconsistent", "rank-deficient inconsistent system -> 'inconsistent'"
    return "classify() correct on the samples and on fresh systems"


@test("Part 3 — recover a layer's weights", 25)
def t3(ns):
    X = mt.random_linear(5, 5, seed=3)
    W_true = mt.random_linear(5, 5, seed=4)
    W_rec = np.asarray(ns.get("W_rec"))
    assert W_rec.shape == (5, 5), "W_rec should be 5 x 5"
    assert approx(W_rec, W_true), "solving X W = Y should recover W_true"
    assert approx(W_rec, np.linalg.solve(X, X @ W_true)), "W_rec must match the recompute"
    return "weights recovered by solving X W = Y"


@test("Part 4 — least squares on an overdetermined system", 20)
def t4(ns):
    rng = np.random.default_rng(0)
    xdata = np.linspace(0, 10, 14)
    ydata = 1.1 * xdata + 2 + rng.normal(0, 1.3, xdata.size)
    M = np.column_stack([xdata, np.ones_like(xdata)])
    w_ref, *_ = np.linalg.lstsq(M, ydata, rcond=None)
    slope = float(ns.get("slope")); intercept = float(ns.get("intercept"))
    assert abs(slope - w_ref[0]) < 1e-6 and abs(intercept - w_ref[1]) < 1e-6, \
        "slope/intercept should be the least-squares solution"
    return "least-squares best fit computed correctly"


def main():
    sub = sys.argv[1] if len(sys.argv) > 1 else "/autograder/submission"
    nbs = sorted(glob.glob(os.path.join(sub, "*.ipynb")))
    results = []
    if not nbs:
        results.append({"name": "Submission", "score": 0, "max_score": 100,
                        "output": "No .ipynb notebook found.", "visibility": "visible"})
    else:
        ns = load_namespace(nbs[0])
        for name, pts, fn in TESTS:
            try:
                results.append({"name": name, "score": pts, "max_score": pts,
                                "output": fn(ns) or "Passed", "visibility": "visible"})
            except Exception as e:
                results.append({"name": name, "score": 0, "max_score": pts,
                                "output": f"{type(e).__name__}: {e}", "visibility": "visible"})
    total = sum(r["score"] for r in results)
    out = {"score": total, "tests": results, "visibility": "visible", "stdout_visibility": "hidden"}
    path = "/autograder/results/results.json" if os.path.isdir("/autograder") else "results_local.json"
    os.makedirs(os.path.dirname(path), exist_ok=True) if os.path.isdir("/autograder") else None
    with open(path, "w") as f:
        json.dump(out, f, indent=2)
    print(f"wrote {path}  |  score {total}/100")


if __name__ == "__main__":
    main()
