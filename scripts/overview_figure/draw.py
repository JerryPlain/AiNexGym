#!/usr/bin/env python
"""Typeset the overview figure of the README -> docs/assets/overview.pdf and overview.png

    python scripts/overview_figure/draw.py

This needs lualatex with TikZ, unicode-math and the STIX Two fonts (on CTAN: stix2-otf), and PyMuPDF. The robots in
``pictures/`` and the values, curves and paths in ``numbers.tex`` come from recorded runs: one observation and one second
of the knee with the trained policy, eight robots of the training, one robot after 0, 100, 400 and 3000 iterations of the
same training, and three robots with different turn commands. The pushed robots in (d) come from ``docs/data/compare.json``.
"""

from __future__ import annotations

import subprocess
import tempfile
from pathlib import Path

import pymupdf

HERE = Path(__file__).resolve().parent
ASSETS = HERE.parents[1] / "docs/assets"


def main() -> None:
    with tempfile.TemporaryDirectory() as folder:
        command = ["lualatex", "-interaction=nonstopmode", "-halt-on-error", f"-output-directory={folder}"]
        run = subprocess.run([*command, "overview.tex"], cwd=HERE, capture_output=True, text=True)
        if run.returncode:
            raise SystemExit(run.stdout[run.stdout.find("\n!") :][:1500])
        pdf = (Path(folder) / "overview.pdf").read_bytes()
    (ASSETS / "overview.pdf").write_bytes(pdf)
    pymupdf.open(stream=pdf)[0].get_pixmap(dpi=330).save(ASSETS / "overview.png")


if __name__ == "__main__":
    main()
