"""
minitransformer -- shared package for the MATH/DATA 412 semester-long project.

Import it as:

    import minitransformer as mt

It grows over the course. In Module 1 it provides sample data and plotting
helpers so students focus on the linear algebra (the # TODO lines), not the
plumbing. Later modules add attention, layers, and a tiny trainer.
"""

__version__ = "0.3.0"

from .utils import (
    load_sample_image,
    show_image,
    show_channels,
    show_similarity,
    show_matrix,
    sample_item_vectors,
    toy_embeddings,
    random_linear,
    sample_sentence,
    sample_system,
    rref,
)

__all__ = [
    "load_sample_image",
    "show_image",
    "show_channels",
    "show_similarity",
    "show_matrix",
    "sample_item_vectors",
    "toy_embeddings",
    "random_linear",
    "sample_sentence",
    "sample_system",
    "rref",
    "__version__",
]
