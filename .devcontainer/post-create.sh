#!/usr/bin/env bash
set -euo pipefail

python3 -m venv .venv
.venv/bin/pip install --upgrade pip setuptools wheel numpy
.venv/bin/pip install --no-build-isolation -e .
.venv/bin/python -m kproof doctor
