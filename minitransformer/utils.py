"""
mt_utils.py  --  shared helpers for the MATH/DATA 412 "mini transformer" project.

This module grows over the semester. In Lab 1 it just provides a sample image,
some plotting helpers, and a few toy datasets so you can focus on the linear
algebra (the parts marked # TODO in the notebook), not the plumbing.

NumPy-first. PyTorch parallels arrive later in the course.
"""

import numpy as np
import matplotlib.pyplot as plt


# ----------------------------------------------------------------------
# Sample image (no internet required)
# ----------------------------------------------------------------------
def load_sample_image(as_float=True):
    """Return a sample RGB image as an array of shape (H, W, 3).

    Tries a bundled matplotlib sample; falls back to a synthetic image so
    this always works offline. If as_float, values are in [0, 1].
    """
    img = None
    try:
        import matplotlib.cbook as cbook
        with cbook.get_sample_data("grace_hopper.jpg") as f:
            img = plt.imread(f)
    except Exception:
        img = _synthetic_image()
    img = np.asarray(img)
    if img.ndim == 2:                      # grayscale -> 3 channels
        img = np.stack([img] * 3, axis=-1)
    img = img[:, :, :3]                    # drop alpha if present
    if as_float and img.dtype != np.float64:
        img = img.astype(np.float64) / 255.0
    return img


def _synthetic_image(h=128, w=128):
    """A simple RGB gradient image, used only if no sample image is available."""
    yy, xx = np.mgrid[0:h, 0:w]
    r = xx / (w - 1)
    g = yy / (h - 1)
    b = 0.5 * (1 - r) + 0.5 * g
    return (255 * np.stack([r, g, b], axis=-1)).astype(np.uint8)


# ----------------------------------------------------------------------
# Plotting helpers
# ----------------------------------------------------------------------
def show_image(img, title="", cmap=None, ax=None):
    """Display an image (2-D grayscale or 3-D RGB) array."""
    created = False
    if ax is None:
        fig, ax = plt.subplots(figsize=(4, 4)); created = True
    ax.imshow(np.clip(img, 0, 1) if img.dtype.kind == "f" else img, cmap=cmap)
    ax.set_title(title); ax.axis("off")
    if created:
        plt.show()


def show_channels(img):
    """Show the R, G, B channels of an RGB image side by side."""
    names = ["Red", "Green", "Blue"]
    cmaps = ["Reds", "Greens", "Blues"]
    fig, axes = plt.subplots(1, 4, figsize=(11, 3))
    show_image(img, title="RGB", ax=axes[0])
    for c in range(3):
        axes[c + 1].imshow(img[:, :, c], cmap=cmaps[c])
        axes[c + 1].set_title(f"{names[c]} channel"); axes[c + 1].axis("off")
    plt.tight_layout(); plt.show()


def show_similarity(S, labels, title="Cosine similarity"):
    """Heatmap of a similarity matrix with labeled rows/columns."""
    fig, ax = plt.subplots(figsize=(5, 4.2))
    im = ax.imshow(S, cmap="RdBu_r", vmin=-1, vmax=1)
    for (i, j), v in np.ndenumerate(S):
        ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=9,
                color="white" if abs(v) > 0.6 else "black")
    ax.set_xticks(range(len(labels))); ax.set_yticks(range(len(labels)))
    ax.set_xticklabels(labels, rotation=40, ha="right"); ax.set_yticklabels(labels)
    ax.set_title(title)
    fig.colorbar(im, fraction=0.046, pad=0.04)
    plt.tight_layout(); plt.show()


# ----------------------------------------------------------------------
# Toy data for the "find similar things" task
# ----------------------------------------------------------------------
def sample_item_vectors():
    """Six 5-dim 'embedding' vectors with two clusters (animals vs vehicles).

    Returns (labels, V) where V has shape (6, 5).
    """
    labels = ["cat", "kitten", "dog", "car", "truck", "bus"]
    rng = np.random.default_rng(7)
    animal = np.array([1.0, 0.9, 0.2, 0.1, 0.0])
    vehicle = np.array([0.1, 0.0, 0.2, 1.0, 0.9])
    V = np.array([(animal if i < 3 else vehicle) + 0.12 * rng.standard_normal(5)
                  for i in range(6)])
    return labels, V


def toy_embeddings(dim=5, seed=1):
    """A tiny word -> vector lookup, to preview 'a sentence is a matrix'."""
    rng = np.random.default_rng(seed)
    words = ["the", "cat", "sat", "on", "mat", "dog", "ran"]
    return {w: rng.standard_normal(dim) for w in words}


def random_linear(d_in, d_out, seed=0, scale=0.5):
    """A random weight matrix W of shape (d_in, d_out) for a linear layer y = x @ W."""
    rng = np.random.default_rng(seed)
    return scale * rng.standard_normal((d_in, d_out))


def show_matrix(M, title="", cmap="viridis", annot=False, xticklabels=None,
                yticklabels=None, ax=None):
    """Heatmap of a matrix. Handy for visualizing products, transposes, and
    (later) attention-score matrices."""
    M = np.asarray(M, dtype=float)
    created = False
    if ax is None:
        fig, ax = plt.subplots(figsize=(4.4, 3.7)); created = True
    im = ax.imshow(M, cmap=cmap)
    if annot:
        thr = M.mean()
        for (i, j), v in np.ndenumerate(M):
            ax.text(j, i, f"{v:.2g}", ha="center", va="center", fontsize=8,
                    color="white" if v < thr else "black")
    if xticklabels is not None:
        ax.set_xticks(range(len(xticklabels)))
        ax.set_xticklabels(xticklabels, rotation=40, ha="right")
    if yticklabels is not None:
        ax.set_yticks(range(len(yticklabels))); ax.set_yticklabels(yticklabels)
    ax.set_title(title)
    if created:
        fig.colorbar(im, fraction=0.046, pad=0.04); plt.tight_layout(); plt.show()
    return ax


def sample_sentence(dim=8, seed=1):
    """A short toy sentence as a sequence matrix X of shape (n, dim):
    one embedding row per token. Returns (tokens, X)."""
    tokens = ["the", "cat", "sat", "on", "the", "mat"]
    E = toy_embeddings(dim=dim, seed=seed)
    X = np.stack([E[w] for w in tokens])
    return tokens, X


def sample_system(kind="unique"):
    """A 3x3 linear system (A, b) illustrating each solvability case.

    kind = 'unique'       -> exactly one solution, x = (2, 3, -1)
           'infinite'     -> consistent, infinitely many solutions
           'inconsistent' -> no solution
    """
    if kind == "unique":
        A = np.array([[2., 1., -1.], [-3., -1., 2.], [-2., 1., 2.]])
        b = np.array([8., -11., -3.])
    elif kind == "infinite":
        A = np.array([[1., 1., 1.], [2., 2., 2.], [1., 0., -1.]])
        b = np.array([3., 6., -1.])
    elif kind == "inconsistent":
        A = np.array([[1., 1., 1.], [2., 2., 2.], [1., 0., -1.]])
        b = np.array([3., 7., -1.])
    else:
        raise ValueError("kind must be 'unique', 'infinite', or 'inconsistent'")
    return A, b


def rref(M, tol=1e-9):
    """Numeric reduced row echelon form.

    Returns (R, pivot_columns). rank(M) == len(pivot_columns). Uses partial
    pivoting for numerical stability; entries below `tol` are snapped to 0.
    """
    R = np.array(M, dtype=float)
    m, n = R.shape
    pivots = []
    r = 0
    for c in range(n):
        if r >= m:
            break
        piv = r + int(np.argmax(np.abs(R[r:, c])))
        if abs(R[piv, c]) < tol:
            continue
        R[[r, piv]] = R[[piv, r]]
        R[r] = R[r] / R[r, c]
        for i in range(m):
            if i != r:
                R[i] = R[i] - R[i, c] * R[r]
        pivots.append(c)
        r += 1
    R[np.abs(R) < tol] = 0.0
    return R, pivots
