# EVA paper

[Read the paper (PDF)](conference_101719.pdf). LaTeX sources and figures are included below.

- `conference_101719.tex`: main document.
- `References.bib`: bibliography database.
- `conference_101719.bbl`: generated bibliography, explicitly included by the current document.
- `IEEEtran.cls`: IEEE conference document class.
- `figures/`: figures and the alarm workflow diagram.

Compile from this directory using a LaTeX installation with IEEEtran bibliography support:

```sh
pdflatex conference_101719.tex
bibtex conference_101719
pdflatex conference_101719.tex
pdflatex conference_101719.tex
```

Re-run BibTeX after bibliography changes and commit the updated `.bbl` with the sources. The main paper PDF is published; temporary compilation files remain local.

This directory is part of the EVA-KWS repository, not an Overleaf submodule; changes are versioned with the rest of the project.
