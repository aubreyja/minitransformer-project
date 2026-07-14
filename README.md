# MATH/DATA 412 — Mini-Transformer Project

A semester-long, from-scratch build. Each lab adds one linear-algebra component
until — by the end of the course — you have assembled and trained a small
**transformer**. NumPy first; PyTorch when we start training.

## Quickstart (Google Colab)

Put this at the top of every lab notebook (it's already in the ones we ship):

```python
# --- Colab bootstrap: install the course package ---
try:
    import minitransformer as mt
except ImportError:
    import subprocess, sys
    subprocess.run([sys.executable, "-m", "pip", "install", "-q",
                    "git+https://github.com/USERNAME/minitransformer-project.git"],
                   check=True)          # <-- replace USERNAME with the course repo owner
    import minitransformer as mt
```

That one cell works on a fresh Colab VM every session — no Drive mounting, no
manual uploads.

## Local install (for developing / testing)

```bash
git clone https://github.com/USERNAME/minitransformer-project.git
cd minitransformer-project
pip install -e .
```

## Repository layout

```
minitransformer-project/
├── minitransformer/          # the installable package (grows each module)
│   ├── __init__.py
│   └── utils.py              # sample data, plotting, toy datasets
├── labs/                     # student notebooks + solution keys
│   └── lab01/
│       ├── Lab01_VectorsMatricesTensors.ipynb   # student (with # TODOs)
│       └── Lab01_Solutions.ipynb                # answer key
├── autograder/               # Gradescope autograders (one per lab)
│   ├── lab01/                # run_autograder, setup.sh, run_tests.py, ...
│   └── README.md             # how to build the .zip and configure Gradescope
├── pyproject.toml
└── README.md
```

## Using AI assistants

AI help is allowed and encouraged **as a tool** — but you must understand what you
submit. Every lab ends with a short **"AI use"** cell: note the tool, what you
asked, and what you changed. The Gradescope autograder runs hidden tests, so a
blind copy-paste will not pass.

## Publishing your portfolio (end of course)

Fork this repo, keep your completed labs and your finished mini transformer, and
push it to your own GitHub as a portfolio project. A clean, well-documented
"I built a transformer from linear algebra" repo is a genuinely strong artifact.
