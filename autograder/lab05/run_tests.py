#!/usr/bin/env python3
"""Gradescope autograder for Lab 5 (LU Factorization)."""
import matplotlib
matplotlib.use("Agg")
import os, sys, glob, json
import numpy as np
import nbformat

A_FIXED = np.array([[2., 1, 1, 0],
                    [4,  3, 3, 1],
                    [8,  7, 9, 5],
                    [6,  7, 9, 8]])
B_FIXED = [1., 2, 3, 4]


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


@test("Part 1 — the PLU decomposition", 25)
def t1(ns):
    P, L, U = np.asarray(ns.get("P")), np.asarray(ns.get("L")), np.asarray(ns.get("U"))
    assert approx(P @ L @ U, A_FIXED), "P @ L @ U must reproduce A"
    assert ns.get("check") is True or ns.get("check") == True, "check should verify P@L@U == A"
    assert approx(np.tril(L), L) and approx(np.diag(L), 1), "L is unit lower-triangular"
    assert approx(np.triu(U), U), "U is upper-triangular"
    return "A = P L U verified"


@test("Part 2 — solve with the factorization", 25)
def t2(ns):
    x = np.asarray(ns.get("x"))
    assert x.shape == (4,), "x should have 4 entries"
    assert approx(A_FIXED @ x, B_FIXED), "A @ x should equal b"
    assert approx(x, np.linalg.solve(A_FIXED, B_FIXED)), "x should match np.linalg.solve"
    return "system solved via lu_solve"


@test("Part 3 — factor once, solve many", 25)
def t3(ns):
    X = np.asarray(ns.get("X"))
    B = np.random.default_rng(0).standard_normal((4, 50))
    assert X.shape == (4, 50), "X should be (4, 50)"
    assert approx(A_FIXED @ X, B), "A @ X should reproduce all 50 right-hand sides"
    return "one factorization, fifty solves"


@test("Part 4 — determinant from LU", 25)
def t4(ns):
    detA = float(ns.get("detA"))
    assert abs(detA - np.linalg.det(A_FIXED)) < 1e-6, "determinant from LU should match np.linalg.det"
    return "determinant read from the factorization"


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
