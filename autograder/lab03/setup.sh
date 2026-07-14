#!/usr/bin/env bash
# Gradescope build step: runs once when the autograder image is built.
set -euo pipefail
pip3 install -r /autograder/source/requirements.txt
# Install the bundled course package (copied into the zip as ./pkg by make_zip.sh)
pip3 install /autograder/source/pkg
