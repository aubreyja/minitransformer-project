# Gradescope autograders

One autograder per lab. Each grades the student's uploaded notebook with **hidden
tests** that recompute expected answers or probe functions on fresh inputs, so
hard-coding the visible self-check values does not pass.

## Build the upload zip

From the repo root:

```bash
bash autograder/make_zip.sh lab01
# -> autograder/build/autograder_lab01.zip
```

The zip bundles the `minitransformer` package, so grading needs no network access.

## Configure the Gradescope assignment

1. Create a **Programming Assignment** in Gradescope.
2. Under *Configure Autograder*, choose **"Upload an autograder zip"** and upload
   `autograder_lab01.zip`. Base image: any recent Ubuntu + Python 3.
3. Gradescope runs `setup.sh` once (installs deps + the bundled package), then
   `run_autograder` on each submission. Results are written to
   `/autograder/results/results.json`.
4. Tell students to submit the single file
   `Lab01_VectorsMatricesTensors.ipynb`.

## Scoring

`run_tests.py` awards partial credit per part (100 points total for lab 1) and
returns a per-test breakdown with a helpful message on each failure. Cells are
executed independently (errors are caught), so a mistake in one part does not
zero out the others.

## Testing an autograder locally (no Gradescope)

```bash
pip install -e .                       # install the package
python autograder/lab01/run_tests.py labs/lab01     # grade the folder's notebook
cat results_local.json
```

Grade the solution key -> 100; grade the blank student notebook -> ~0.

## Adding a new lab

Copy `autograder/lab01/` to `autograder/labNN/`, edit the test functions in
`run_tests.py` to match that lab's `# TODO` variables/functions, then
`bash autograder/make_zip.sh labNN`.
