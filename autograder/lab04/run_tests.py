#!/usr/bin/env python3
"""Gradescope autograder for Lab 4 (Row Reduction)."""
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


@test("Part 1 — RREF and rank", 25)
def t1(ns):
    assert list(ns.get("pivots")) == [0, 2], "pivot columns should be [0, 2]"
    assert int(ns.get("rank")) == 2, "rank should be 2 (number of pivots)"
    return "rank read correctly from the pivots"


@test("Part 2 — pivot vs free columns", 25)
def t2(ns):
    assert list(ns.get("free")) == [1, 3], "free columns should be [1, 3]"
    assert len(ns.get("pivots")) + len(ns.get("free")) == 4, "every column is pivot or free"
    return "pivot and free columns separated correctly"


@test("Part 3 — solvability from the augmented RREF", 25)
def t3(ns):
    assert ns.get("inconsistent") is False, "the 'unique' system is consistent"
    piv = list(ns.get("piv_aug"))
    assert int(ns.get("last_col")) == 3, "last_col should be the augmented column index 3"
    assert (3 in piv) == bool(ns.get("inconsistent")), "inconsistency must match 'last column is a pivot'"
    # and the reduction itself is correct
    A, b = mt.sample_system("unique")
    _, piv_ref = mt.rref(np.column_stack([A, b]))
    assert piv == list(piv_ref), "augmented RREF pivots are wrong"
    return "consistency correctly detected from the augmented RREF"


@test("Part 4 — rank of a low-rank weight matrix", 25)
def t4(ns):
    rng = np.random.default_rng(7)
    W = rng.standard_normal((20, 4)) @ rng.standard_normal((4, 20))
    assert int(ns.get("rank_W")) == 4, "W is secretly rank 4"
    assert int(ns.get("rank_W")) == np.linalg.matrix_rank(W), "rank_W must match matrix_rank(W)"
    return "hidden low rank correctly measured"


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
