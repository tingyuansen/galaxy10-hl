"""The code of the classifier and its 3,760 fitted values on one page of three columns (fig_code). Needs pdflatex."""

import re
import subprocess
import tempfile
import textwrap
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
SOURCE, WIDTH, SIZE, LEAD, HEIGHT = HERE.parent / "galaxy10", 119, 2.65, 3.047, 8.346  # characters, points and inches
NOTES = dict(
    columns="the 256 features, by their place among the 5,496", mean="the centre of each feature",
    spread="the spread of each feature", scale="the scale of each feature after the arcsinh",
    left="256 x 10 coefficients of the example galaxies", right="10 x 16 coefficients of the vote fractions",
    intercept="16 intercepts",
)

model = np.load(SOURCE / "classifier.npz")
code = re.sub(r"\n\s*\n+", "\n\n", (SOURCE / "page.py").read_text().strip("\n"))
lines = ["# ===== galaxy10/page.py =====", code, ""]
lines += ["# The 3,760 fitted values of galaxy10/classifier.npz, to four significant figures."]
for key, note in NOTES.items():
    text = " ".join(f"{x:d}" if key == "columns" else f"{x:.4g}" for x in model[key].ravel())
    lines += [f"# {key}: {note}", *textwrap.wrap(text, WIDTH)]
tex = rf"""\documentclass{{article}}
\usepackage[paperwidth=7.1in,paperheight={HEIGHT}in,margin=0.02in]{{geometry}}
\usepackage[T1]{{fontenc}}\usepackage{{lmodern}}\usepackage{{textcomp,upquote,fancyvrb,multicol}}
\pagestyle{{empty}}\setlength{{\columnsep}}{{0.09in}}\setlength{{\parindent}}{{0pt}}
\begin{{document}}\begin{{multicols*}}{{3}}
\begin{{Verbatim}}[fontsize=\fontsize{{{SIZE}pt}}{{{LEAD}pt}}\selectfont]
""" + "\n".join([*lines, r"\end{Verbatim}", r"\end{multicols*}\end{document}"])
with tempfile.TemporaryDirectory() as folder:
    (Path(folder) / "code.tex").write_text(tex)
    subprocess.run(["pdflatex", "-interaction=batchmode", "-halt-on-error", "code.tex"], cwd=folder, check=True)
    (HERE / "fig_code.pdf").write_bytes((Path(folder) / "code.pdf").read_bytes())
