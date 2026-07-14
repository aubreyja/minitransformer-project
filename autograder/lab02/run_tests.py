#!/usr/bin/env python3
"""
Gradescope autograder for Lab 2 (Matrix Multiplication & Transpose).

Executes the student's notebook robustly, then runs HIDDEN tests. Values are
recomputed from the deterministic project helpers, so hard-coding the visible
self-check numbers does not pass.

Local:      python run_tests.py /path/to/folder_with_notebook
Gradescope: reads /autograder/submission, writes /autograder/results/results.json
"""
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
        src = "\n".join(
            ln for ln in cell.source.splitlines()
            if not ln.strip().startswith(("!", "%", "get_ipython"))
        )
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


@test("Part 1 — matrix multiplication & one entry", 15)
def t1(ns):
    A, B = np.asarray(ns.get("A")), np.asarray(ns.get("B"))
    assert A is not None and B is not None, "A and B must be defined"
    C = np.asarray(ns.get("C"))
    assert C.shape == (2, 2), "shape rule: (2,3) @ (3,2) -> (2,2)"
    assert approx(C, A @ B), "C should be the matrix product A @ B"
    assert int(ns.get("e00")) == int((A @ B)[0, 0]), "e00 should be entry (0,0) of AB"
    return "matrix product and the row-column entry are correct"


@test("Part 2 — three views agree", 15)
def t2(ns):
    A, B = np.asarray(ns["A"]), np.asarray(ns["B"])
    assert approx(ns.get("col0"), (A @ B)[:, 0]), "col0 should be column 0 of AB"
    assert approx(ns.get("AB_outer"), A @ B), "the outer-product sum should equal AB"
    return "column view and outer-product view both reconstruct AB"


@test("Part 3 — transpose & the reversal rule", 15)
def t3(ns):
    A, B = np.asarray(ns["A"]), np.asarray(ns["B"])
    assert np.asarray(ns.get("At")).shape == (3, 2), "transpose swaps the shape"
    assert approx(ns.get("At"), A.T), "At should be A.T"
    assert approx(ns.get("lhs"), ns.get("rhs")), "(AB)^T must equal B^T A^T"
    assert approx(ns.get("lhs"), (A @ B).T), "and both equal (AB)^T"
    return "(A B)^T = B^T A^T verified"


@test("Part 4 — sentence as a matrix + linear layer", 15)
def t4(ns):
    X, W, Y = np.asarray(ns.get("X")), np.asarray(ns.get("W")), np.asarray(ns.get("Y"))
    Xr = mt.sample_sentence(dim=8)[1]
    assert X.shape == (6, 8), "X should be (6, 8)"
    assert approx(X, Xr), "X should come from mt.sample_sentence(dim=8)"
    assert Y.shape == (6, 8), "Y should be (6, 8)"
    assert approx(Y, X @ W), "Y should be the linear layer X @ W"
    return "sequence matrix and linear layer correct"


@test("Part 5 — raw attention scores Q Kᵀ", 25)
def t5(ns):
    X = np.asarray(ns.get("X"))
    Q, K, scores = np.asarray(ns.get("Q")), np.asarray(ns.get("K")), np.asarray(ns.get("scores"))
    Wq, Wk = mt.random_linear(8, 8, seed=1), mt.random_linear(8, 8, seed=2)
    assert Q.shape == (6, 8) and K.shape == (6, 8), "Q and K are (n, d) = (6, 8)"
    assert approx(Q, X @ Wq), "Q should be X @ Wq"
    assert approx(K, X @ Wk), "K should be X @ Wk"
    assert scores.shape == (6, 6), "scores are token-by-token (6, 6)"
    assert approx(scores, Q @ K.T), "scores should be Q @ K.T"
    assert approx(scores, (X @ Wq) @ (X @ Wk).T), "scores must match the full recompute"
    return "raw attention scores Q K^T computed correctly"


@test("Part 6 — Gram matrix (symmetry via transpose)", 15)
def t6(ns):
    X, G = np.asarray(ns.get("X")), np.asarray(ns.get("G"))
    assert G.shape == (6, 6), "Gram matrix is n x n = (6, 6)"
    assert approx(G, X @ X.T), "G should be X @ X.T"
    assert approx(G, G.T), "X X^T is always symmetric"
    return "Gram matrix correct and symmetric"


def main():
    sub = sys.argv[1] if len(sys.argv) > 1 else "/autograder/submission"
    nbs = sorted(glob.glob(os.path.join(sub, "*.ipynb")))
    results = []
    if not nbs:
        results.append({"name": "Submission", "score": 0, "max_score": 100,
                        "output": "No .ipynb notebook found in the submission.",
                        "visibility": "visible"})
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
