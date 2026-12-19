# Compile the Phase 2 conference paper

Import this ZIP as a new Overleaf project, select main.tex as the main document, and compile with pdfLaTeX. The project uses the standard LaTeX proceedings class (proc), BibTeX numbered citations and vector PDF figures.

For a local TeX Live installation, run:

    latexmk -pdf main.tex

Or run pdflatex main.tex, bibtex main, then pdflatex main.tex twice. All figure PDFs are included. The compiler does not need Python or a network connection.

To regenerate the figures from the included experiment outputs, run python make_figures.py in a Python environment with numpy, pandas and matplotlib installed. Figure labels show folds 1–5, corresponding to indices 0–4 in folds.csv. The article reports modeled feature-extraction energy per window. The original Phase 2 implementation package contains training code and the data-preparation workflow.
